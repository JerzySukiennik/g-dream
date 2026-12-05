"""Kaggle GPU kernel: one training session of the generator on the tokenized corpus, one process per GPU, resuming the mounted checkpoint, ending with sample clips from the new checkpoint."""

import glob
import json
import os
import shutil
import signal
import subprocess
import sys
import threading

import torch

SESSION_HOURS = 9.0
STEPS = 60000
BATCH = 64
EXPECT_RESUME = False
LAYERS = 12
WIDTH = 640
SAMPLE_STEPS = 16
SAMPLE_SEEDS = 2
TRIAL_STEPS = 20
INPUT = os.environ.get("GD_INPUT", "/kaggle/input")
WORK = os.environ.get("GD_OUT", "/kaggle/working")
CODE = os.environ.get("GD_CODE", "/tmp/gdream")
SCRATCH = os.environ.get("GD_SCRATCH", "/tmp/gdream-scratch")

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


def at_step(path):
    return torch.load(path, map_location="cpu", weights_only=False)["step"] if os.path.exists(path) else 0


found = sorted(glob.glob(f"{INPUT}/**/maskgit.pt", recursive=True))
if EXPECT_RESUME and not found:
    raise SystemExit("expected an earlier maskgit.pt, found none")
old = max(found, key=at_step) if found else ""
ckpt = os.path.join(WORK, "maskgit.pt")


def train(processes, hours, out=WORK, steps=STEPS, grace=1500):
    args = [os.path.join(CODE, "train", "train_maskgit.py"), "--data", INPUT, "--out", out, "--steps", str(steps),
            "--batch", str(BATCH), "--max-hours", str(round(hours, 3)), "--layers", str(LAYERS), "--width", str(WIDTH)]
    if old and out == WORK and not os.path.exists(ckpt):
        args += ["--resume", old]
    if processes > 1:
        args = ["-m", "torch.distributed.run", "--nproc_per_node", str(processes), *args]
    proc = subprocess.Popen([sys.executable, *args], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                            env={**os.environ, "PYTHONUNBUFFERED": "1"}, start_new_session=True)
    guard = threading.Timer(hours * 3600 + grace, os.killpg, (proc.pid, signal.SIGKILL))
    guard.start()
    fleet.relay("train", proc.stdout)
    code = proc.wait()
    guard.cancel()
    return code


before = at_step(old)
if old:
    print(f"resuming {old} at step {before}", flush=True)
    old_log = os.path.join(os.path.dirname(old), "log.jsonl")
    if os.path.exists(old_log):
        shutil.copy(old_log, os.path.join(WORK, "log.jsonl"))
processes = max(gpus, int(os.environ.get("GD_PROCESSES", "1")))
if processes > 1:
    trial = os.path.join(SCRATCH, "trial")
    shutil.rmtree(trial, ignore_errors=True)
    if train(processes, 0.05, trial, TRIAL_STEPS, 240) != 0 or at_step(os.path.join(trial, "maskgit.pt")) != TRIAL_STEPS:
        print(f"the trial in {processes} processes failed, training in one process", flush=True)
        processes = 1
code = train(processes, SESSION_HOURS)
after = at_step(ckpt)
if after <= before:
    raise SystemExit(f"the generator did not advance: step {before} -> {after} (exit code {code})")
print(f"generator step {before} -> {after}", flush=True)
for extend in (0, 1):
    sample.main(["--ckpt", ckpt, "--vqvae", vq, "--tokenizer", text, "--out", WORK,
                 "--steps", str(SAMPLE_STEPS), "--seeds", str(SAMPLE_SEEDS), "--extend", str(extend)])
print("session finished", flush=True)
