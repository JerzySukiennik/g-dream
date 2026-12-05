"""Train the video tokenizer on clip packs, on one device: L1 on pixels, on frame-to-frame change and on spatial edges, plus codebook commitment; no pretrained perceptual loss, no discriminator."""

import argparse
import json
import math
import os
import sys
import time

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.vqvae3d import VideoVQ, to_model, to_pixels  # noqa: E402
from train import media  # noqa: E402
from train.clipset import ClipSet, center_band  # noqa: E402


def lr_at(step, total, base, warmup, clock=0.0):
    if step < warmup:
        return base * (step + 1) / warmup
    t = max((step - warmup) / max(total - warmup, 1), clock)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


def recon_loss(out, x):
    out = out.float()
    rec = F.l1_loss(out, x)
    motion = F.l1_loss(out[:, :, 1:] - out[:, :, :-1], x[:, :, 1:] - x[:, :, :-1])
    edges = (F.l1_loss(out[..., 1:, :] - out[..., :-1, :], x[..., 1:, :] - x[..., :-1, :])
             + F.l1_loss(out[..., 1:] - out[..., :-1], x[..., 1:] - x[..., :-1]))
    return rec, motion, edges


def psnr(a, b):
    mse = (a.float() - b.float()).pow(2).mean().clamp(min=1e-8)
    return float(10 * torch.log10(255.0 ** 2 / mse))


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", nargs="+", required=True)
    p.add_argument("--out", default="run")
    p.add_argument("--steps", type=int, default=20000)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--workers", type=int, default=3)
    p.add_argument("--codes", type=int, default=4096)
    p.add_argument("--arch", default="{}", help="JSON overrides for VideoVQ, ignored when resuming")
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--max-hours", type=float, default=0.0)
    p.add_argument("--resume", default="")
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    os.makedirs(a.out, exist_ok=True)
    train = ClipSet(a.data, "train")
    val = ClipSet(a.data, "val", augment=False)
    if len(train) < a.batch or len(val) == 0:
        raise SystemExit(f"too little data: {len(train)} train clips, {len(val)} val clips")
    print(f"clips: {len(train):,} train, {len(val):,} val from {len(a.data)} packs", flush=True)
    dl = DataLoader(train, batch_size=a.batch, shuffle=True, num_workers=a.workers, drop_last=True,
                    pin_memory=amp, persistent_workers=a.workers > 0)
    fixed = torch.stack([center_band(val[i]) for i in range(0, len(val), max(1, len(val) // 16))][:16])

    torch.backends.cudnn.benchmark = True
    ckpt = os.path.join(a.out, "vqvae.pt")
    source = ckpt if os.path.exists(ckpt) else a.resume
    ck = torch.load(source, map_location="cpu", weights_only=False) if source else None
    model = VideoVQ(**(ck["arch"] if ck else {"n_codes": a.codes, **json.loads(a.arch)})).to(dev)
    if amp:
        model.encoder.to(memory_format=torch.channels_last_3d)
        model.decoder.to(memory_format=torch.channels_last_3d)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    step = 0
    if ck:
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        print(f"resumed from {source} at step {step}", flush=True)
    enc, dec = model.encoder, model.decoder
    n_params = sum(q.numel() for q in model.parameters()) / 1e6
    print(f"tokenizer: {n_params:.1f}M parameters, {json.dumps(model.arch)}, device {dev}", flush=True)

    def evaluate():
        model.eval()
        outs = []
        with torch.no_grad():
            for i in range(0, len(fixed), 8):
                x = to_model(fixed[i: i + 8].to(dev))
                with torch.autocast(dev, enabled=amp):
                    q, _, idx = model.quant(enc(x))
                    outs.append(to_pixels(dec(q)).cpu())
        model.train()
        return torch.cat(outs)

    def save():
        blob = {"model": model.state_dict(), "opt": opt.state_dict(), "step": step, "arch": model.arch}
        torch.save(blob, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    t0, seen = time.time(), set()
    mark, mark_step, waited = t0, step, 0.0
    log = open(os.path.join(a.out, "vq_log.jsonl"), "a")
    it = iter(dl)
    model.train()
    done = step >= a.steps
    while not done:
        tick = time.time()
        try:
            batch = next(it)
        except StopIteration:
            it = iter(dl)
            batch = next(it)
        waited += time.time() - tick
        x = to_model(batch.to(dev, non_blocking=True))
        clock = (time.time() - t0) / 3600 / a.max_hours if a.max_hours else 0.0
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, a.warmup, clock)
        with torch.autocast(dev, enabled=amp):
            q, commit, idx = model.quant(enc(x))
            out = dec(q)
        rec, motion, edges = recon_loss(out, x)
        loss = rec + motion + 0.5 * edges + 0.25 * commit
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {float(loss)} at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        seen.update(idx.unique().tolist())

        hours = (time.time() - t0) / 3600
        done = step >= a.steps or bool(a.max_hours and hours >= a.max_hours)
        if step % a.log_every == 0 or done:
            span = max(time.time() - mark, 1e-6)
            live = int((model.quant.cluster_size > 1.0).sum())
            row = {"step": step, "loss": round(loss.item(), 4), "rec": round(rec.item(), 4),
                   "motion": round(motion.item(), 4), "edges": round(edges.item(), 4),
                   "commit": round(commit.item(), 4), "codes_seen": len(seen), "codes_live": live,
                   "lr": round(opt.param_groups[0]["lr"], 7),
                   "clips_per_s": round((step - mark_step) * a.batch / span, 1), "loader_wait": round(waited / span, 2),
                   "hours": round(hours, 3)}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            seen = set()
            mark, mark_step, waited = time.time(), step, 0.0
        if step % a.eval_every == 0 or done:
            out_px = evaluate()
            score = psnr(out_px, fixed)
            print(f"  EVAL step {step}: val PSNR {score:.2f} dB", flush=True)
            log.write(json.dumps({"step": step, "val_psnr": round(score, 3)}) + "\n")
            log.flush()
            save()
            rows = [[fixed[i].numpy(), out_px[i].numpy()] for i in range(min(8, len(fixed)))]
            media.write_sheet(rows, os.path.join(a.out, f"recon_{step:06d}.png"))
            if done:
                frames = media.grid_frames(rows, scale=4)
                media.write_mp4(frames, os.path.join(a.out, "recon.mp4"))
                media.write_webp(frames, os.path.join(a.out, "recon.webp"))
    print(f"done at step {step} after {(time.time() - t0) / 3600:.2f} h", flush=True)
    return step


if __name__ == "__main__":
    main()
