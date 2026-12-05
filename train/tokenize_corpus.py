"""Clip packs -> training corpus: every clip becomes six token grids (three vertical bands, each also mirrored) from the frozen tokenizer, and its captions become fixed-length BPE ids."""

import argparse
import json
import os
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import text_tokenizer  # noqa: E402
from data.clips import BAND, Pack  # noqa: E402
from model.maskgit import DreamConfig  # noqa: E402
from model.vqvae3d import VideoVQ, to_model  # noqa: E402
from train.clipset import ClipSet  # noqa: E402

BANDS = (8, 16, 24)
VARIANTS = len(BANDS) * 2
TEXTS = 2
KIND = "gdream-tokens"


def load_vq(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    model = VideoVQ(**ck["arch"]).to(dev).eval()
    model.load_state_dict(ck["model"])
    return model, ck["step"]


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--vqvae", required=True)
    p.add_argument("--tokenizer", default="")
    p.add_argument("--out", default="tokens")
    p.add_argument("--batch", type=int, default=64)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--vocab", type=int, default=8192)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    cfg = DreamConfig()
    model, vq_step = load_vq(a.vqvae, dev)
    if model.arch["n_codes"] != cfg.n_video:
        raise SystemExit(f"tokenizer has {model.arch['n_codes']} codes, the generator expects {cfg.n_video}")

    tok_path = a.tokenizer or os.path.join(a.out, "text.json")
    if not a.tokenizer:
        texts = [t for prefix in a.data for row in Pack(prefix).rows() for t in row["texts"]]
        text_tokenizer.train(texts, a.vocab, tok_path)
        print(f"text tokenizer trained on {len(texts):,} captions", flush=True)
    tok = text_tokenizer.load(tok_path)
    if tok.get_vocab_size() > cfg.n_text:
        raise SystemExit(f"text vocabulary {tok.get_vocab_size()} exceeds {cfg.n_text}")

    usage = torch.zeros(cfg.n_video, dtype=torch.long)
    total = 0
    for prefix in a.data:
        t0 = time.time()
        name = "gdtok-" + os.path.basename(prefix)
        rows = Pack(prefix).rows()
        n = len(rows)
        video = np.lib.format.open_memmap(os.path.join(a.out, name + "_video.npy"), mode="w+", dtype=np.uint16,
                                          shape=(n, VARIANTS, cfg.video_len))
        text = np.zeros((n, TEXTS, cfg.text_len), dtype=np.uint16)
        text_n = np.zeros(n, dtype=np.uint8)
        val = np.zeros(n, dtype=np.uint8)
        too_long = 0
        for i, row in enumerate(rows):
            val[i] = int(bool(row.get("val")))
            for j, t in enumerate(row["texts"][:TEXTS]):
                too_long += len(tok.encode(t).ids) > cfg.text_len
                text[i, j] = text_tokenizer.encode(tok, t, cfg.text_len, cfg.n_special)
                text_n[i] = j + 1
        dl = DataLoader(ClipSet([prefix], "all", augment=False), batch_size=a.batch, shuffle=False, num_workers=a.workers)
        at = 0
        with torch.no_grad():
            for batch in dl:
                x = to_model(batch.to(dev))
                parts = []
                for y in BANDS:
                    band = x[:, :, :, y: y + BAND]
                    for clip in (band, band.flip(-1)):
                        with torch.autocast(dev, enabled=dev == "cuda"):
                            parts.append(model.encode(clip).reshape(len(batch), -1))
                ids = torch.stack(parts, dim=1)
                usage += torch.bincount(ids.reshape(-1).cpu(), minlength=cfg.n_video)
                video[at: at + len(batch)] = ids.cpu().numpy().astype(np.uint16)
                at += len(batch)
        video.flush()
        del video
        if at != n:
            raise SystemExit(f"{prefix}: encoded {at} clips of {n}")
        np.save(os.path.join(a.out, name + "_text.npy"), text)
        np.savez(os.path.join(a.out, name + "_rows.npz"), text_n=text_n, val=val)
        json.dump({"kind": KIND, "n": n, "variants": VARIANTS, "video_len": cfg.video_len, "text_len": cfg.text_len,
                   "texts": TEXTS, "vq_step": int(vq_step), "pack": os.path.basename(prefix),
                   "captions_truncated": int(too_long)},
                  open(os.path.join(a.out, name + "_meta.json"), "w"), indent=1)
        total += n
        print(f"{name}: {n:,} clips in {time.time() - t0:.0f} s, {too_long:,} captions longer than {cfg.text_len} tokens", flush=True)
    live = int((usage > 0).sum())
    probs = usage.float() / usage.sum().clamp(min=1)
    perplexity = float(torch.exp(-(probs * (probs + 1e-12).log()).sum()))
    print(f"corpus: {total:,} clips, codes used {live}/{cfg.n_video}, perplexity {perplexity:.0f}", flush=True)
    json.dump({"clips": total, "codes_used": live, "perplexity": perplexity, "vq_step": int(vq_step)},
              open(os.path.join(a.out, "corpus.json"), "w"), indent=1)
    if total * VARIANTS * cfg.video_len >= 5_000_000 and live < cfg.n_video // 8:
        raise SystemExit("codebook collapsed: fewer than an eighth of the codes are in use")
    return total


if __name__ == "__main__":
    main()
