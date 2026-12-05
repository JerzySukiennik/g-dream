"""Kaggle GPU kernel: train the video tokenizer on every mounted clip pack, resuming from a mounted vqvae.pt when there is one."""

import glob
import os
import shutil

import torch

MAX_HOURS = 3.0
STEPS = 30000
BATCH = 32
CODES = 4096
EXPECT_RESUME = False
INPUT = os.environ.get("GD_INPUT", "/kaggle/input")
WORK = os.environ.get("GD_OUT", "/kaggle/working")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from data import clips  # noqa: E402
from train import train_vqvae  # noqa: E402

if not torch.cuda.is_available() and not os.environ.get("GD_ALLOW_CPU"):
    raise SystemExit("no GPU in this session")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}", flush=True)
packs = clips.find_packs(INPUT)
if not packs:
    raise SystemExit(f"no clip packs under {INPUT}: {sorted(os.listdir(INPUT))}")
total = sum(clips.Pack(p).meta["n"] for p in packs)
print(f"{len(packs)} packs, {total:,} clips: {[os.path.basename(p) for p in packs]}", flush=True)

old = sorted(glob.glob(f"{INPUT}/**/vqvae.pt", recursive=True))
if EXPECT_RESUME and len(old) != 1:
    raise SystemExit(f"expected exactly one earlier vqvae.pt, found {old}")
before = torch.load(old[0], map_location="cpu", weights_only=False)["step"] if old else 0
args = ["--data", *packs, "--out", WORK, "--steps", str(STEPS), "--batch", str(BATCH), "--codes", str(CODES),
        "--max-hours", str(MAX_HOURS), "--workers", os.environ.get("GD_WORKERS", "3")]
if old:
    args += ["--resume", old[0]]
    old_log = os.path.join(os.path.dirname(old[0]), "vq_log.jsonl")
    if os.path.exists(old_log):
        shutil.copy(old_log, os.path.join(WORK, "vq_log.jsonl"))
after = train_vqvae.main(args)
if after <= before:
    raise SystemExit(f"the tokenizer did not advance: step {before} -> {after}")
print(f"tokenizer step {before} -> {after}", flush=True)
