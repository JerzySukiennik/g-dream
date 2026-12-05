"""Video file -> fixed clips of 32 frames at 112x64: ffmpeg decodes, crops to 1.75:1 and shrinks; long videos give several windows at natural speed, short ones are stretched."""

import json
import subprocess

import numpy as np

from data.clips import FRAMES, FPS, H, W

ASPECT = W / H
MIN_ASPECT = 1.2
MIN_SECONDS = 2.5
MAX_SECONDS = 40.0
MIN_MOTION = 0.6
MIN_CONTRAST = 6.0


def probe(path):
    r = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                        "stream=width,height,r_frame_rate,duration,nb_frames:format=duration",
                        "-of", "json", path], capture_output=True, text=True, timeout=30)
    try:
        info = json.loads(r.stdout)
        s = info["streams"][0]
        num, den = s["r_frame_rate"].split("/")
        fps = float(num) / float(den)
        dur = float(s.get("duration") or info["format"]["duration"])
        return int(s["width"]), int(s["height"]), fps, dur
    except (ValueError, KeyError, IndexError, ZeroDivisionError):
        return None


def crop_box(w, h):
    if w / h >= ASPECT:
        cw, ch = int(round(h * ASPECT)) // 2 * 2, h // 2 * 2
    else:
        cw, ch = w // 2 * 2, int(round(w / ASPECT)) // 2 * 2
    return cw, ch, (w - cw) // 2, (h - ch) // 2


def read_frames(path, w, h, out_fps, seconds):
    cw, ch, x, y = crop_box(w, h)
    vf = f"fps={out_fps:.6f},crop={cw}:{ch}:{x}:{y},scale={W}:{H}:flags=area"
    r = subprocess.run(["ffmpeg", "-v", "error", "-nostdin", "-threads", "1", "-t", f"{seconds:.3f}", "-i", path,
                        "-vf", vf, "-pix_fmt", "rgb24", "-f", "rawvideo", "-"],
                       capture_output=True, timeout=120)
    n = len(r.stdout) // (H * W * 3)
    if n == 0:
        return None
    return np.frombuffer(r.stdout[: n * H * W * 3], dtype=np.uint8).reshape(n, H, W, 3)


def stretch(frames, n=FRAMES):
    if len(frames) == n:
        return frames
    pos = np.linspace(0, len(frames) - 1, n)
    lo = np.floor(pos).astype(int)
    hi = np.minimum(lo + 1, len(frames) - 1)
    a = (pos - lo)[:, None, None, None].astype(np.float32)
    out = frames[lo].astype(np.float32) * (1 - a) + frames[hi].astype(np.float32) * a
    return np.clip(out + 0.5, 0, 255).astype(np.uint8)


def usable(clip):
    f = clip.astype(np.float32)
    if f.std() < MIN_CONTRAST:
        return False
    return float(np.abs(f[1:] - f[:-1]).mean()) >= MIN_MOTION / 4 and float(np.abs(f[-1] - f[0]).mean()) >= MIN_MOTION


def clips_from(path, max_windows=3):
    info = probe(path)
    if info is None:
        return [], "unreadable"
    w, h, fps, dur = info
    if w / h < MIN_ASPECT:
        return [], "portrait"
    if dur < MIN_SECONDS:
        return [], "short"
    span = FRAMES / FPS
    if dur >= span - 0.05:
        frames = read_frames(path, w, h, FPS, min(dur, MAX_SECONDS))
        if frames is None or len(frames) < FRAMES - 1:
            return [], "decode"
        if len(frames) < FRAMES:
            frames = np.concatenate([frames, frames[-1:]])
        count = min(max_windows, len(frames) // FRAMES)
        starts = [0] if count == 1 else [int(round(i * (len(frames) - FRAMES) / (count - 1))) for i in range(count)]
        clips, speed = [frames[s: s + FRAMES] for s in starts], 1.0
    else:
        out_fps = min(fps, FRAMES / dur)
        frames = read_frames(path, w, h, out_fps, dur)
        if frames is None or len(frames) < FRAMES // 2:
            return [], "decode"
        clips, speed = [stretch(frames[:FRAMES])], dur / span
    good = [(c, speed) for c in clips if usable(c)]
    return good, ("ok" if good else "static")
