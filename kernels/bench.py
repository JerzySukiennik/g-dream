"""Kaggle GPU kernel: measure how fast the clip loader feeds batches and how fast tokenizer variants and the generator train on this hardware, to size them before a long run."""

import json
import os
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

VARIANTS = {"default": {}}
BATCH = 32
WARM = 4
TIMED = 12
LOADER_BATCHES = 60
LOADER_WORKERS = [3, 4]
GENERATOR = [[1, 32], [1, 48], [2, 64], [2, 96]]
INPUT = os.environ.get("GD_INPUT", "/kaggle/input")

from data import clips  # noqa: E402
from model.maskgit import DreamConfig, DreamMaskGIT, build_inputs  # noqa: E402
from model.vqvae3d import VideoVQ, to_model  # noqa: E402
from train.clipset import ClipSet  # noqa: E402
from train.train_vqvae import recon_loss  # noqa: E402

dev = "cuda" if torch.cuda.is_available() else "cpu"
if dev == "cpu" and not os.environ.get("GD_ALLOW_CPU"):
    raise SystemExit("no GPU in this session")
n_gpu = max(torch.cuda.device_count(), 1)
print(f"device {dev} x{n_gpu}, {os.cpu_count()} CPUs", flush=True)
torch.backends.cudnn.benchmark = True


def train_rate(kw, channels_last, parallel, batch):
    model = VideoVQ(**kw).to(dev)
    if channels_last:
        model.encoder.to(memory_format=torch.channels_last_3d)
        model.decoder.to(memory_format=torch.channels_last_3d)
    enc, dec = model.encoder, model.decoder
    if parallel:
        enc, dec = nn.DataParallel(enc), nn.DataParallel(dec)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    x = to_model(torch.randint(0, 256, (batch, 32, 32, 112, 3), dtype=torch.uint8, device=dev))
    for i in range(WARM + TIMED):
        if i == WARM:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        with torch.autocast(dev, enabled=dev == "cuda"):
            q, commit, _ = model.quant(enc(x))
            out = dec(q)
        rec, motion, edges = recon_loss(out, x)
        loss = rec + motion + 0.5 * edges + 0.25 * commit
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    if dev == "cuda":
        torch.cuda.synchronize()
    rate = TIMED * batch / (time.time() - t0)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0.0
    del model, enc, dec, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return round(rate, 1), round(peak, 1)


def generator_rate(parallel, batch):
    cfg = DreamConfig()
    raw = DreamMaskGIT(cfg).to(dev)
    model = nn.DataParallel(raw) if parallel else raw
    opt = torch.optim.AdamW(raw.parameters(), lr=1e-4)
    scaler = torch.cuda.amp.GradScaler(enabled=dev == "cuda")
    text = torch.randint(cfg.n_special, cfg.n_special + cfg.n_text, (batch, cfg.text_len), device=dev)
    video = torch.randint(0, cfg.n_video, (batch, cfg.video_len), device=dev)
    for i in range(WARM + TIMED):
        if i == WARM:
            if dev == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
        seq, hidden = build_inputs(text, video, cfg, 0.1, 0.25)
        with torch.autocast(dev, enabled=dev == "cuda"):
            loss = model(seq, video, hidden).mean()
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
    if dev == "cuda":
        torch.cuda.synchronize()
    rate = TIMED * batch / (time.time() - t0)
    peak = torch.cuda.max_memory_allocated() / 2 ** 30 if dev == "cuda" else 0.0
    del model, raw, opt
    if dev == "cuda":
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    return round(rate, 1), round(peak, 1)


for gpus, batch in GENERATOR:
    if gpus > n_gpu:
        continue
    try:
        rate, peak = generator_rate(gpus > 1, batch)
    except RuntimeError as e:
        print(json.dumps({"generator_gpus": gpus, "batch": batch, "error": str(e)[:120]}), flush=True)
        torch.cuda.empty_cache()
        continue
    print(json.dumps({"generator_gpus": gpus, "batch": batch, "clips_per_s": rate, "peak_gb": peak}), flush=True)

packs = clips.find_packs(INPUT)
if packs:
    data = ClipSet(packs, "train")
    for workers in LOADER_WORKERS:
        dl = DataLoader(data, batch_size=BATCH, shuffle=True, num_workers=workers, drop_last=True)
        it = iter(dl)
        for _ in range(5):
            next(it)
        t0 = time.time()
        for _ in range(LOADER_BATCHES):
            next(it)
        print(json.dumps({"loader_workers": workers, "clips_per_s": round(LOADER_BATCHES * BATCH / (time.time() - t0), 1),
                          "clips": len(data)}), flush=True)
        del it, dl

for name, kw in VARIANTS.items():
    modes = [(True, n_gpu > 1, BATCH), (False, n_gpu > 1, BATCH)]
    if name == next(iter(VARIANTS)) and n_gpu > 1:
        modes.append((True, False, BATCH // 2))
    for channels_last, parallel, batch in modes:
        try:
            rate, peak = train_rate(kw, channels_last, parallel, batch)
        except RuntimeError as e:
            print(json.dumps({"variant": name, "error": str(e)[:200]}), flush=True)
            continue
        print(json.dumps({"variant": name, "channels_last": channels_last, "gpus": n_gpu if parallel else 1, "batch": batch,
                          "clips_per_s": rate, "peak_gb": peak}), flush=True)
print("bench finished", flush=True)
