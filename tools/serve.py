#!/usr/bin/env python3
"""Serve G-Dream to Dream on this machine: POST /scene with {"prompt": "..."} answers with one clip as an MP4 (112x32 enlarged four times with hard pixels, frames blended from 8 up to 24 a second). One clip at a time on two threads, so the laptop stays quiet.

    nice -n 10 python tools/serve.py --weights Niepotrzebne/wagi --port 8991
    curl -s localhost:8991/scene -d '{"prompt": "A campfire burning in the dark"}' -o clip.mp4
"""

import argparse
import json
import os
import random
import subprocess
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from tokenizers import Tokenizer

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
from data import text_tokenizer  # noqa: E402
from train.sample import dream, load_generator  # noqa: E402
from train.tokenize_corpus import load_vq  # noqa: E402

FPS = 8
OUT_FPS = 24
ENLARGE = 4
MAX_PROMPT = 600
LOCK = threading.Lock()
NET = {}


def load_text(path):
    try:
        return text_tokenizer.load(str(path))
    except Exception:
        spec = json.loads(path.read_text(encoding="utf-8"))
        spec["model"]["merges"] = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]
        return Tokenizer.from_str(json.dumps(spec))


def load(weights, dev, steps, scale):
    weights = Path(weights)
    for name in ("maskgit.pt", "vqvae.pt", "text.json"):
        if not (weights / name).is_file():
            raise SystemExit(f"{weights} lacks {name}")
    model, cfg, step = load_generator(str(weights / "maskgit.pt"), dev)
    vq, _ = load_vq(str(weights / "vqvae.pt"), dev)
    NET.update(model=model, cfg=cfg, vq=vq, tok=load_text(weights / "text.json"), dev=dev, step=step,
               steps=steps, scale=scale, clips=0)


def render(prompt, seed, extend):
    frames = dream(NET["model"], NET["cfg"], NET["vq"], NET["tok"], [prompt], NET["dev"], seed=seed, steps=NET["steps"],
                   scale=NET["scale"], extend=extend)[0]
    return frames


def to_mp4(frames):
    t, h, w, _ = frames.shape
    fd, path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        look = f"scale={w * ENLARGE}:{h * ENLARGE}:flags=neighbor,framerate=fps={OUT_FPS}:interp_start=0:interp_end=255:scene=100"
        p = subprocess.run(["ffmpeg", "-v", "error", "-y", "-threads", "1", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w}x{h}",
                            "-r", str(FPS), "-i", "-", "-vf", look, "-c:v", "libx264", "-preset", "medium", "-crf", "14",
                            "-pix_fmt", "yuv420p", "-movflags", "+faststart", path],
                           input=frames.tobytes(), capture_output=True)
        if p.returncode != 0:
            raise RuntimeError(p.stderr.decode(errors="replace")[-300:])
        return Path(path).read_bytes()
    finally:
        os.unlink(path)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt, *args):
        return

    def answer(self, status, body, kind="application/json", extra=None):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("content-type", kind)
        self.send_header("content-length", str(len(body)))
        self.send_header("cache-control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.rstrip("/") not in ("", "/status"):
            self.answer(404, {"error": "not found"})
            return
        cfg = NET["cfg"]
        self.answer(200, {"model": "g-dream", "step": NET["step"], "device": NET["dev"], "threads": torch.get_num_threads(),
                          "frames": cfg.grid_t * 4, "fps": FPS, "busy": LOCK.locked(), "clips": NET["clips"]})

    def do_POST(self):
        if self.path.rstrip("/") != "/scene":
            self.answer(404, {"error": "not found"})
            return
        size = int(self.headers.get("content-length") or 0)
        if size <= 0 or size > 20000:
            self.answer(413, {"error": "bad size"})
            return
        try:
            body = json.loads(self.rfile.read(size))
            prompt = " ".join(str(body.get("prompt") or "").split())[:MAX_PROMPT]
            seed = int(body["seed"]) if body.get("seed") is not None else random.randrange(2 ** 31)
            extend = min(2, max(0, int(body.get("extend") or 0)))
        except (ValueError, TypeError, AttributeError):
            self.answer(400, {"error": "bad request"})
            return
        if not prompt:
            self.answer(400, {"error": "empty prompt"})
            return
        t0 = time.time()
        try:
            with LOCK:
                frames = render(prompt, seed, extend)
                film = to_mp4(frames)
                NET["clips"] += 1
        except Exception as e:
            print(f"failed: {e}", flush=True)
            self.answer(500, {"error": "render failed"})
            return
        took = time.time() - t0
        print(f"{took:5.1f}s  seed {seed}  {len(frames) / FPS:.0f}s clip  {len(film) // 1024} kB  {prompt[:90]}", flush=True)
        self.answer(200, film, "video/mp4", {"x-gdream-step": NET["step"], "x-gdream-seed": seed, "x-gdream-seconds": len(frames) / FPS,
                                           "x-gdream-took": round(took, 1)})


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(REPO / "Niepotrzebne/wagi"))
    p.add_argument("--port", type=int, default=8991)
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--scale", type=float, default=4.0)
    p.add_argument("--device", default="cpu", choices=("cpu", "cuda"))
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    torch.set_num_interop_threads(1)
    load(a.weights, a.device, a.steps, a.scale)
    print(f"G-Dream step {NET['step']} on {a.device} with {a.threads} threads, http://127.0.0.1:{a.port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", a.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
