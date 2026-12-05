"""Kaggle GPU kernel: with the frozen tokenizer, turn every mounted clip pack into the generator's corpus (video token grids plus BPE captions), one group of packs per GPU, and carry vqvae.pt along."""

import glob
import json
import os
import shutil
import time

import torch

INPUT = os.environ.get("GD_INPUT", "/kaggle/input")
WORK = os.environ.get("GD_OUT", "/kaggle/working")
LOCAL = os.environ.get("GD_LOCAL", "/tmp/gdream-packs")
CODE = os.environ.get("GD_CODE", "/tmp/gdream")
MIN_VQ_STEP = 1000
VOCAB = 8192

os.environ["TOKENIZERS_PARALLELISM"] = "false"
from data import clips, text_tokenizer  # noqa: E402
from train import fleet  # noqa: E402

gpus = torch.cuda.device_count()
if not gpus and not os.environ.get("GD_ALLOW_CPU"):
    raise SystemExit("no GPU in this session")
packs = clips.find_packs(INPUT)
vq = sorted(glob.glob(f"{INPUT}/**/vqvae.pt", recursive=True))
text = sorted(glob.glob(f"{INPUT}/**/text.json", recursive=True))
if not packs or len(vq) != 1 or len(text) > 1:
    raise SystemExit(f"need clip packs, exactly one vqvae.pt and at most one text.json: packs {len(packs)}, vqvae {vq}, text {text}")
step = torch.load(vq[0], map_location="cpu", weights_only=False)["step"]
if step < MIN_VQ_STEP:
    raise SystemExit(f"tokenizer is only at step {step}")
metas = [clips.Pack(p).meta for p in packs]
total, size = sum(m["n"] for m in metas), sum(m["bytes"] for m in metas)
print(f"{len(packs)} packs, {total:,} clips, {size / 1e9:.1f} GB, tokenizer step {step}", flush=True)
os.makedirs(LOCAL, exist_ok=True)
if shutil.disk_usage(LOCAL).free > size + 3e9:
    t0 = time.time()
    packs = clips.localize(packs, LOCAL)
    print(f"packs copied to {LOCAL} in {time.time() - t0:.0f} s", flush=True)

words = os.path.join(WORK, "text.json")
if text:
    shutil.copy(text[0], words)
else:
    captions = [t for p in packs for row in clips.Pack(p).rows() for t in row["texts"]]
    text_tokenizer.train(captions, VOCAB, words)
    print(f"text tokenizer trained on {len(captions):,} captions", flush=True)

groups = [[] for _ in range(min(max(gpus, 1), len(packs)))]
loads = [0] * len(groups)
for n, p in sorted(zip((m["n"] for m in metas), packs), reverse=True):
    k = loads.index(min(loads))
    groups[k].append(p)
    loads[k] += n
workers = os.environ.get("GD_WORKERS", str(max(1, (os.cpu_count() or 4) // len(groups) - 1)))
jobs = {f"part{k}": [os.path.join(CODE, "train", "tokenize_corpus.py"), "--data", *group, "--vqvae", vq[0], "--tokenizer", words,
                     "--out", os.path.join(WORK, f"part{k}"), "--workers", workers] for k, group in enumerate(groups)}
codes = fleet.run(jobs, gpus)
if any(codes.values()):
    raise SystemExit(f"tokenization failed: {codes}")

usage = torch.zeros(0, dtype=torch.long)
done = 0
for name in jobs:
    part = os.path.join(WORK, name)
    info = json.load(open(os.path.join(part, "corpus.json")))
    counts = torch.tensor(info["usage"])
    usage = counts if not len(usage) else usage + counts
    done += info["clips"]
    for f in os.listdir(part):
        if f.startswith("gdtok-"):
            shutil.move(os.path.join(part, f), os.path.join(WORK, f))
    shutil.rmtree(part)
if done != total:
    raise SystemExit(f"tokenized {done} clips of {total}")
live = int((usage > 0).sum())
probs = usage.float() / usage.sum().clamp(min=1)
perplexity = float(torch.exp(-(probs * (probs + 1e-12).log()).sum()))
print(f"corpus: {done:,} clips, codes used {live}/{len(usage)}, perplexity {perplexity:.0f}", flush=True)
if int(usage.sum()) >= 5_000_000 and live < len(usage) // 8:
    raise SystemExit("codebook collapsed: fewer than an eighth of the codes are in use")
json.dump({"clips": done, "codes_used": live, "perplexity": perplexity, "vq_step": int(step)},
          open(os.path.join(WORK, "corpus.json"), "w"), indent=1)
shutil.copy(vq[0], os.path.join(WORK, "vqvae.pt"))
print("corpus ready", flush=True)
