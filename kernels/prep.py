"""Kaggle CPU kernel: stream video shards from Hugging Face (PE-Video or VidProM Pika), cut them into 112x64 clips and write one clip pack; no GPU quota used."""

import csv
import json
import multiprocessing as mp
import os
import sys
import tempfile
import threading
import time
import zlib

SOURCE = "pe"
NAME = "gdclips-pe-pilot"
SHARDS = ["train/000000.tar"]
MAX_CLIPS = 0
MAX_HOURS = 10.0
MAX_BYTES = 17e9
WINDOWS = 3
WORKERS = 4
OUT = os.environ.get("GD_OUT", "/kaggle/working")
REPOS = {"pe": "https://huggingface.co/datasets/facebook/PE-Video/resolve/main/",
         "pika": "https://huggingface.co/datasets/WenhaoWang/VidProM/resolve/main/"}
PROMPTS_CSV = REPOS["pika"] + "VidProM_unique.csv"

from data import captions, clips, stream, video  # noqa: E402

SCRATCH = "/dev/shm" if os.path.isdir("/dev/shm") else tempfile.gettempdir()


def work(task):
    vid, data, texts = task
    path = os.path.join(SCRATCH, f"gd-{os.getpid()}.mp4")
    try:
        with open(path, "wb") as f:
            f.write(data)
        found, why = video.clips_from(path, WINDOWS)
    except Exception as e:
        found, why = [], f"error:{type(e).__name__}"
    finally:
        if os.path.exists(path):
            os.remove(path)
    val = int(zlib.crc32(vid.encode()) % 100 == 0)
    out = [(clips.to_strip(c), {"id": f"{SOURCE}-{vid}-{i}", "src": SOURCE, "texts": texts,
                                "speed": round(speed, 3), "val": val})
           for i, (c, speed) in enumerate(found)]
    return why, out


def load_prompts():
    path = os.path.join(tempfile.gettempdir(), "vidprom.csv")
    if not os.path.exists(path):
        stream.download(PROMPTS_CSV, path)
    csv.field_size_limit(1 << 26)
    prompts, seen = {}, 0
    with open(path, newline="", encoding="utf-8", errors="replace") as f:
        for row in csv.DictReader(f):
            seen += 1
            if captions.pika_safe(row):
                text = captions.pika_text(row.get("prompt"))
                if text:
                    prompts[row["uuid"]] = text
    print(f"prompts: {len(prompts):,} usable of {seen:,}", flush=True)
    return prompts


def tasks(stats, gate, stop):
    prompts = load_prompts() if SOURCE == "pika" else None
    for shard in SHARDS:
        if stop.is_set():
            return
        stats["shards"] += 1
        print(f"shard {shard}", flush=True)
        pending = {}
        try:
            for name, data in stream.tar_members(REPOS[SOURCE] + shard):
                if stop.is_set():
                    return
                base, ext = os.path.splitext(os.path.basename(name))
                if SOURCE == "pe":
                    if ext == ".json":
                        try:
                            pending[base] = captions.pe_texts(json.loads(data))
                        except ValueError:
                            pending[base] = []
                        continue
                    texts = pending.pop(base, [])
                else:
                    text = prompts.get(base[5:] if base.startswith("pika-") else base, "")
                    texts = [text] if text else []
                if ext != ".mp4":
                    continue
                stats["videos"] += 1
                if not texts:
                    stats["no_text"] += 1
                    continue
                gate.acquire()
                yield base, data, texts
        except Exception as e:
            stats["shard_errors"] += 1
            print(f"shard {shard} failed: {type(e).__name__}: {e}", flush=True)


def main():
    t0 = time.time()
    stats = {"shards": 0, "videos": 0, "no_text": 0, "shard_errors": 0}
    reasons = {}
    gate, stop = threading.Semaphore(WORKERS * 6), threading.Event()
    writer = clips.PackWriter(os.path.join(OUT, NAME), SOURCE)
    last = 0
    with mp.Pool(WORKERS) as pool:
        for why, out in pool.imap_unordered(work, tasks(stats, gate, stop)):
            gate.release()
            reasons[why] = reasons.get(why, 0) + 1
            for strip, row in out:
                writer.add(strip, row)
            hours = (time.time() - t0) / 3600
            if len(writer) - last >= 2000:
                last = len(writer)
                print(f"{len(writer):,} clips  {stats['videos']:,} videos  {writer.offsets[-1] / 1e9:.2f} GB  "
                      f"{hours:.2f} h  {len(writer) / max(hours, 1e-6) / 3600:.1f} clips/s  {reasons}", flush=True)
            if (MAX_CLIPS and len(writer) >= MAX_CLIPS) or hours >= MAX_HOURS or writer.offsets[-1] >= MAX_BYTES:
                stop.set()
    meta = writer.close({"shards": SHARDS[: stats["shards"]], "stats": stats, "reasons": reasons,
                         "hours": round((time.time() - t0) / 3600, 3)})
    print(json.dumps(meta), flush=True)
    if meta["n"] == 0:
        raise SystemExit("no clips written")


if __name__ == "__main__":
    main()
