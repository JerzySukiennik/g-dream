"""Kaggle GPU kernel: one training session of the generator on the tokenized corpus, resuming the mounted checkpoint, ending with sample clips from the new checkpoint."""

import glob
import json
import os
import shutil

import torch

SESSION_HOURS = 9.0
STEPS = 60000
BATCH = 64
EXPECT_RESUME = False
LAYERS = 12
WIDTH = 640
SAMPLE_STEPS = 16
SAMPLE_SEEDS = 2
INPUT = os.environ.get("GD_INPUT", "/kaggle/input")
WORK = os.environ.get("GD_OUT", "/kaggle/working")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from train import sample, train_maskgit  # noqa: E402

if not torch.cuda.is_available() and not os.environ.get("GD_ALLOW_CPU"):
    raise SystemExit("no GPU in this session")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)} x{torch.cuda.device_count()}", flush=True)
corpus = sorted(glob.glob(f"{INPUT}/**/corpus.json", recursive=True))
if not corpus:
    raise SystemExit(f"no tokenized corpus under {INPUT}: {sorted(os.listdir(INPUT))}")
vq_steps = {json.load(open(c))["vq_step"] for c in corpus}
if len(vq_steps) != 1:
    raise SystemExit(f"corpora come from different tokenizers: {vq_steps}")
root = os.path.dirname(corpus[0])
vq, text = os.path.join(root, "vqvae.pt"), os.path.join(root, "text.json")
if not (os.path.exists(vq) and os.path.exists(text)):
    raise SystemExit(f"{root} lacks vqvae.pt or text.json")
print(f"{len(corpus)} corpus parts, tokenizer step {vq_steps.pop()}", flush=True)

old = sorted(glob.glob(f"{INPUT}/**/maskgit.pt", recursive=True))
if len(old) > 1 or (EXPECT_RESUME and not old):
    raise SystemExit(f"expected {'one' if EXPECT_RESUME else 'at most one'} earlier maskgit.pt, found {old}")
before = torch.load(old[0], map_location="cpu", weights_only=False)["step"] if old else 0
args = ["--data", INPUT, "--out", WORK, "--steps", str(STEPS), "--batch", str(BATCH), "--max-hours", str(SESSION_HOURS),
        "--layers", str(LAYERS), "--width", str(WIDTH)]
if old:
    args += ["--resume", old[0]]
    old_log = os.path.join(os.path.dirname(old[0]), "log.jsonl")
    if os.path.exists(old_log):
        shutil.copy(old_log, os.path.join(WORK, "log.jsonl"))
after = train_maskgit.main(args)
if after <= before:
    raise SystemExit(f"the generator did not advance: step {before} -> {after}")
print(f"generator step {before} -> {after}", flush=True)
for extend in (0, 1):
    sample.main(["--ckpt", os.path.join(WORK, "maskgit.pt"), "--vqvae", vq, "--tokenizer", text, "--out", WORK,
                 "--steps", str(SAMPLE_STEPS), "--seeds", str(SAMPLE_SEEDS), "--extend", str(extend)])
print("session finished", flush=True)
