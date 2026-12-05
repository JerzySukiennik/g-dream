"""Kaggle GPU kernel: one training session of the generator on the tokenized corpus, one process per GPU, resuming the mounted checkpoint, ending with sample clips from the new checkpoint."""

import glob
import json
import os
import shutil
import subprocess
import sys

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
CODE = os.environ.get("GD_CODE", "/tmp/gdream")

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from train import fleet, sample  # noqa: E402

gpus = torch.cuda.device_count()
if not gpus and not os.environ.get("GD_ALLOW_CPU"):
    raise SystemExit("no GPU in this session")
if gpus:
    print(f"GPU: {torch.cuda.get_device_name(0)} x{gpus}", flush=True)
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
ckpt = os.path.join(WORK, "maskgit.pt")


def at_step(path):
    return torch.load(path, map_location="cpu", weights_only=False)["step"] if os.path.exists(path) else 0


def train(processes, hours):
    args = [os.path.join(CODE, "train", "train_maskgit.py"), "--data", INPUT, "--out", WORK, "--steps", str(STEPS),
            "--batch", str(BATCH), "--max-hours", str(round(hours, 3)), "--layers", str(LAYERS), "--width", str(WIDTH)]
    if old and not os.path.exists(ckpt):
        args += ["--resume", old[0]]
    if processes > 1:
        args = ["-m", "torch.distributed.run", "--nproc_per_node", str(processes), *args]
    proc = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"})
    try:
        fleet.relay("train", proc.stdout)
        return proc.wait(timeout=600)
    except subprocess.TimeoutExpired:
        proc.kill()
        return -1


before = at_step(old[0]) if old else 0
if old:
    old_log = os.path.join(os.path.dirname(old[0]), "log.jsonl")
    if os.path.exists(old_log):
        shutil.copy(old_log, os.path.join(WORK, "log.jsonl"))
code = train(max(gpus, int(os.environ.get("GD_PROCESSES", "1"))), SESSION_HOURS)
after = at_step(ckpt)
if code != 0 and after <= before and gpus > 1:
    print(f"training in {gpus} processes exited with code {code}, falling back to one process", flush=True)
    code = train(1, SESSION_HOURS - 0.2)
    after = at_step(ckpt)
if after <= before:
    raise SystemExit(f"the generator did not advance: step {before} -> {after} (exit code {code})")
print(f"generator step {before} -> {after}", flush=True)
for extend in (0, 1):
    sample.main(["--ckpt", ckpt, "--vqvae", vq, "--tokenizer", text, "--out", WORK,
                 "--steps", str(SAMPLE_STEPS), "--seeds", str(SAMPLE_SEEDS), "--extend", str(extend)])
print("session finished", flush=True)
