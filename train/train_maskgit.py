"""Train the masked video-token transformer on the tokenized corpus; caption dropout from step zero, and every evaluation measures how much the caption actually lowers the loss. Under torchrun every GPU gets its own process and the gradients are averaged."""

import argparse
import glob
import json
import math
import os
import sys
import time

import numpy as np
import torch
import torch.distributed as dist

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.maskgit import DreamConfig, DreamMaskGIT, build_inputs  # noqa: E402

KIND = "gdream-tokens"


class Corpus:
    def __init__(self, root):
        self.video, self.text, self.text_n, val = [], [], [], []
        for meta_path in sorted(glob.glob(os.path.join(root, "**", "gdtok-*_meta.json"), recursive=True)):
            meta = json.load(open(meta_path))
            if meta.get("kind") != KIND:
                continue
            base = meta_path[: -len("_meta.json")]
            rows = np.load(base + "_rows.npz")
            video = np.load(base + "_video.npy")
            if len(video) != meta["n"] or len(rows["val"]) != meta["n"]:
                raise SystemExit(f"{base}: arrays do not match the {meta['n']} clips in its meta")
            self.video.append(video)
            self.text.append(np.load(base + "_text.npy"))
            self.text_n.append(rows["text_n"])
            val.append(rows["val"])
        if not self.video:
            raise SystemExit(f"no tokenized packs under {root}")
        self.sizes = np.array([len(v) for v in self.video])
        self.starts = np.concatenate([[0], np.cumsum(self.sizes)])
        val = np.concatenate(val).astype(bool)
        self.train_idx, self.val_idx = np.where(~val)[0], np.where(val)[0]
        self.variants = self.video[0].shape[1]

    def batch(self, idx, rng, dev):
        idx = np.sort(idx)
        pack = np.searchsorted(self.starts, idx, side="right") - 1
        local = idx - self.starts[pack]
        video = np.empty((len(idx), self.video[0].shape[2]), dtype=np.int64)
        text = np.empty((len(idx), self.text[0].shape[2]), dtype=np.int64)
        for i, (p, j) in enumerate(zip(pack, local)):
            video[i] = self.video[p][j, rng.integers(self.variants)]
            text[i] = self.text[p][j, rng.integers(max(int(self.text_n[p][j]), 1))]
        return torch.from_numpy(text).to(dev), torch.from_numpy(video).to(dev)


def lr_at(step, total, base, warmup):
    if step < warmup:
        return base * (step + 1) / warmup
    t = (step - warmup) / max(total - warmup, 1)
    return base * (0.1 + 0.9 * 0.5 * (1 + math.cos(math.pi * min(t, 1.0))))


@torch.no_grad()
def val_loss(model, cfg, corpus, dev, amp, batch, batches=20, blank=False):
    model.eval()
    rng = np.random.default_rng(1)
    gen = torch.Generator(device=dev).manual_seed(1)
    total = 0.0
    for _ in range(batches):
        text, video = corpus.batch(corpus.val_idx[rng.integers(len(corpus.val_idx), size=batch)], rng, dev)
        if blank:
            text = torch.zeros_like(text)
        seq, hidden = build_inputs(text, video, cfg, drop_p=0.0, prefix_p=0.0, generator=gen)
        with torch.autocast(dev, enabled=amp):
            total += float(model(seq, video, hidden).mean())
    model.train()
    return total / batches


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", default="run")
    p.add_argument("--steps", type=int, default=120000)
    p.add_argument("--batch", type=int, default=64, help="clips per step, summed over all GPUs")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--warmup", type=int, default=1000)
    p.add_argument("--text-dropout", type=float, default=0.1)
    p.add_argument("--prefix-p", type=float, default=0.25)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--eval-every", type=int, default=1000)
    p.add_argument("--max-hours", type=float, default=0.0)
    p.add_argument("--resume", default="")
    p.add_argument("--layers", type=int, default=12)
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    rank, world = int(os.environ.get("LOCAL_RANK", "0")), int(os.environ.get("WORLD_SIZE", "1"))
    lead = rank == 0
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    amp = dev == "cuda"
    if world > 1:
        dist.init_process_group("nccl" if amp else "gloo")
        if amp:
            torch.cuda.set_device(rank)
    os.makedirs(a.out, exist_ok=True)
    corpus = Corpus(a.data)
    share = a.batch // world
    if lead:
        print(f"corpus: {len(corpus.train_idx):,} train clips, {len(corpus.val_idx):,} val clips, "
              f"{corpus.variants} variants each", flush=True)
    if len(corpus.train_idx) < a.batch or len(corpus.val_idx) == 0:
        raise SystemExit("corpus too small to train on")

    cfg = DreamConfig(n_layer=a.layers, n_embd=a.width, n_head=a.width // 64, ffn_hidden=int(a.width * 2.7) // 64 * 64)
    raw = DreamMaskGIT(cfg).to(dev)
    decay = [q for q in raw.parameters() if q.dim() >= 2]
    plain = [q for q in raw.parameters() if q.dim() < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": 0.1}, {"params": plain, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    scaler = torch.cuda.amp.GradScaler(enabled=amp)
    step = 0
    ckpt = os.path.join(a.out, "maskgit.pt")
    source = ckpt if os.path.exists(ckpt) else a.resume
    if source:
        ck = torch.load(source, map_location="cpu", weights_only=False)
        raw.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        step = ck["step"]
        if lead:
            print(f"resumed from {source} at step {step}", flush=True)
    if world > 1:
        model = torch.nn.parallel.DistributedDataParallel(raw, device_ids=[rank] if amp else None)
        mode = f"{world} processes"
    elif amp and torch.cuda.device_count() > 1:
        model = torch.nn.DataParallel(raw)
        mode = f"DataParallel x{torch.cuda.device_count()}"
    else:
        model, mode = raw, "one device"
    if lead:
        print(f"generator: {sum(q.numel() for q in raw.parameters()) / 1e6:.1f}M parameters, sequence {cfg.block_size}, "
              f"vocabulary {cfg.vocab_size}, device {dev}, {mode}", flush=True)

    def save():
        blob = {"model": raw.state_dict(), "opt": opt.state_dict(), "step": step, "cfg": cfg.__dict__}
        torch.save(blob, ckpt + ".tmp")
        os.replace(ckpt + ".tmp", ckpt)

    torch.manual_seed(step * 2 + rank + 5)
    rng = np.random.default_rng([step + 17, rank])
    log = open(os.path.join(a.out, "log.jsonl"), "a") if lead else None
    t0, running = time.time(), []
    mark, mark_step = t0, step
    done = step >= a.steps
    model.train()
    while not done:
        text, video = corpus.batch(corpus.train_idx[rng.integers(len(corpus.train_idx), size=share)], rng, dev)
        seq, hidden = build_inputs(text, video, cfg, a.text_dropout, a.prefix_p)
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a.steps, a.lr, a.warmup)
        with torch.autocast(dev, enabled=amp):
            loss = model(seq, video, hidden).mean()
        if not torch.isfinite(loss):
            raise SystemExit(f"loss is {float(loss)} at step {step}")
        opt.zero_grad(set_to_none=True)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(raw.parameters(), 1.0)
        scaler.step(opt)
        scaler.update()
        step += 1
        running.append(loss.item())

        hours = (time.time() - t0) / 3600
        done = step >= a.steps or bool(a.max_hours and hours >= a.max_hours)
        if world > 1:
            flag = torch.tensor([int(done)], device=dev)
            dist.broadcast(flag, 0)
            done = bool(flag.item())
        if not lead:
            continue
        if step % a.log_every == 0 or done:
            row = {"step": step, "loss": round(sum(running) / len(running), 4), "lr": round(opt.param_groups[0]["lr"], 7),
                   "clips_per_s": round((step - mark_step) * share * world / max(time.time() - mark, 1e-6), 1),
                   "hours": round(hours, 3)}
            print(json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            running = []
            mark, mark_step = time.time(), step
        if step % a.eval_every == 0 or done:
            with_text = val_loss(raw, cfg, corpus, dev, amp, share)
            without = val_loss(raw, cfg, corpus, dev, amp, share, blank=True)
            row = {"step": step, "val": round(with_text, 4), "val_blank": round(without, 4), "gap": round(without - with_text, 4)}
            print("  EVAL " + json.dumps(row), flush=True)
            log.write(json.dumps(row) + "\n")
            log.flush()
            save()
            mark, mark_step = time.time(), step
    if world > 1:
        dist.destroy_process_group()
    if lead:
        print(f"done at step {step} after {(time.time() - t0) / 3600:.2f} h", flush=True)
    return step


if __name__ == "__main__":
    main()
