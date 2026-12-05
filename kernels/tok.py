"""Kaggle GPU kernel: with the frozen tokenizer, turn every mounted clip pack into the generator's corpus (video token grids plus BPE captions) and carry vqvae.pt along."""

import glob
import os
import shutil

import torch

INPUT = os.environ.get("GD_INPUT", "/kaggle/input")
WORK = os.environ.get("GD_OUT", "/kaggle/working")
MIN_VQ_STEP = 1000

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from data import clips  # noqa: E402
from train import tokenize_corpus  # noqa: E402

if not torch.cuda.is_available() and not os.environ.get("GD_ALLOW_CPU"):
    raise SystemExit("no GPU in this session")
packs = clips.find_packs(INPUT)
vq = sorted(glob.glob(f"{INPUT}/**/vqvae.pt", recursive=True))
text = sorted(glob.glob(f"{INPUT}/**/text.json", recursive=True))
if not packs or len(vq) != 1 or len(text) > 1:
    raise SystemExit(f"need clip packs, exactly one vqvae.pt and at most one text.json: packs {len(packs)}, vqvae {vq}, text {text}")
step = torch.load(vq[0], map_location="cpu", weights_only=False)["step"]
if step < MIN_VQ_STEP:
    raise SystemExit(f"tokenizer is only at step {step}")
total = sum(clips.Pack(p).meta["n"] for p in packs)
print(f"{len(packs)} packs, {total:,} clips, tokenizer step {step}", flush=True)
extra = []
if text:
    shutil.copy(text[0], os.path.join(WORK, "text.json"))
    extra = ["--tokenizer", os.path.join(WORK, "text.json")]
done = tokenize_corpus.main(["--data", *packs, "--vqvae", vq[0], "--out", WORK,
                             "--workers", os.environ.get("GD_WORKERS", "3"), *extra])
if done != total:
    raise SystemExit(f"tokenized {done} clips of {total}")
shutil.copy(vq[0], os.path.join(WORK, "vqvae.pt"))
print("corpus ready", flush=True)
