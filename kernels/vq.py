"""Kaggle GPU kernel: copy the mounted clip packs to local disk, then train the video tokenizer, one variant per GPU in its own process, and keep the variant with the best validation PSNR; with a mounted vqvae.pt it resumes that one instead."""

import glob
import json
import os
import shutil
import time

import torch

MAX_HOURS = 3.0
STEPS = 30000
BATCH = 32
CODES = 4096
EXPECT_RESUME = False
LOG_EVERY = 100
VARIANTS = {"b": {"enc": [128, 256], "dec": [320, 160, 64]}, "c": {"enc": [128, 256], "dec": [384, 192, 96]}}
INPUT = os.environ.get("GD_INPUT", "/kaggle/input")
WORK = os.environ.get("GD_OUT", "/kaggle/working")
LOCAL = os.environ.get("GD_LOCAL", "/tmp/gdream-packs")
CODE = os.environ.get("GD_CODE", "/tmp/gdream")

from data import clips  # noqa: E402
from train import fleet  # noqa: E402

gpus = torch.cuda.device_count()
if not gpus and not os.environ.get("GD_ALLOW_CPU"):
    raise SystemExit("no GPU in this session")
if gpus:
    print(f"GPU: {torch.cuda.get_device_name(0)} x{gpus}", flush=True)
packs = clips.find_packs(INPUT)
if not packs:
    raise SystemExit(f"no clip packs under {INPUT}: {sorted(os.listdir(INPUT))}")
metas = [clips.Pack(p).meta for p in packs]
total, size = sum(m["n"] for m in metas), sum(m["bytes"] for m in metas)
print(f"{len(packs)} packs, {total:,} clips, {size / 1e9:.1f} GB: {[os.path.basename(p) for p in packs]}", flush=True)
os.makedirs(LOCAL, exist_ok=True)
free = shutil.disk_usage(LOCAL).free
if free > size + 3e9:
    t0 = time.time()
    packs = clips.localize(packs, LOCAL)
    print(f"packs copied to {LOCAL} in {time.time() - t0:.0f} s ({free / 1e9:.0f} GB were free)", flush=True)
else:
    print(f"only {free / 1e9:.0f} GB free at {LOCAL}, reading the packs where they are mounted", flush=True)

old = sorted(glob.glob(f"{INPUT}/**/vqvae.pt", recursive=True))
if len(old) > 1 or (EXPECT_RESUME and not old):
    raise SystemExit(f"expected {'one' if EXPECT_RESUME else 'at most one'} earlier vqvae.pt, found {old}")
before = torch.load(old[0], map_location="cpu", weights_only=False)["step"] if old else 0
runs = {"resumed": None} if old else dict(VARIANTS)
slots = max(gpus, 1)
workers = os.environ.get("GD_WORKERS", str(max(1, (os.cpu_count() or 4) // min(slots, len(runs)) - 1)))


def command(name, arch):
    out = os.path.join(WORK, "runs", name)
    os.makedirs(out, exist_ok=True)
    args = [os.path.join(CODE, "train", "train_vqvae.py"), "--data", *packs, "--out", out,
            "--steps", str(STEPS), "--batch", str(BATCH), "--codes", str(CODES), "--max-hours", str(MAX_HOURS),
            "--workers", workers, "--log-every", str(LOG_EVERY)]
    if arch is None:
        args += ["--resume", old[0]]
        old_log = os.path.join(os.path.dirname(old[0]), "vq_log.jsonl")
        if os.path.exists(old_log):
            shutil.copy(old_log, os.path.join(out, "vq_log.jsonl"))
    else:
        args += ["--arch", json.dumps(arch)]
    return args


names = list(runs)
fleet.run({n: command(n, runs[n]) for n in names}, gpus)

scores = {}
for n in names:
    out = os.path.join(WORK, "runs", n)
    if not os.path.exists(os.path.join(out, "vqvae.pt")):
        continue
    rows = [json.loads(line) for line in open(os.path.join(out, "vq_log.jsonl"))]
    evals = [r for r in rows if "val_psnr" in r]
    ck = torch.load(os.path.join(out, "vqvae.pt"), map_location="cpu", weights_only=False)
    scores[n] = {"val_psnr": evals[-1]["val_psnr"], "step": ck["step"], "arch": ck["arch"]}
if not scores:
    raise SystemExit("no tokenizer run produced a checkpoint")
best = max(scores, key=lambda n: scores[n]["val_psnr"])
if scores[best]["step"] <= before:
    raise SystemExit(f"the tokenizer did not advance: step {before} -> {scores[best]['step']}")
for n in names:
    out = os.path.join(WORK, "runs", n)
    if n == best:
        for f in os.listdir(out):
            shutil.move(os.path.join(out, f), os.path.join(WORK, f))
    elif os.path.isdir(out):
        keep = os.path.join(WORK, f"other-{n}")
        os.makedirs(keep, exist_ok=True)
        for f in sorted(os.listdir(out)):
            if f == "vq_log.jsonl" or f.startswith("recon."):
                shutil.move(os.path.join(out, f), os.path.join(keep, f))
shutil.rmtree(os.path.join(WORK, "runs"))
with open(os.path.join(WORK, "vq_choice.json"), "w") as f:
    json.dump({"best": best, "runs": scores}, f, indent=1)
print(f"kept {best}: " + json.dumps({n: [s["val_psnr"], s["step"]] for n, s in scores.items()}), flush=True)
print(f"tokenizer step {before} -> {scores[best]['step']}", flush=True)
