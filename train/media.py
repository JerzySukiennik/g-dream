"""Turn clips (uint8 arrays of T,H,W,3) into things a person can look at: labelled grids as MP4, animated WebP and contact sheets, plain or blurred like the Dream slab."""

import subprocess

import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont


def font(size):
    for path in ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/System/Library/Fonts/Helvetica.ttc"):
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def upscale(frame, scale, blur=0.0):
    im = Image.fromarray(frame)
    if blur:
        im = im.filter(ImageFilter.GaussianBlur(blur))
    return im.resize((frame.shape[1] * scale, frame.shape[0] * scale), Image.BICUBIC if blur else Image.NEAREST)


def wrap(text, limit):
    lines, line = [], ""
    for word in text.split():
        if len(line) + len(word) + 1 > limit and line:
            lines.append(line)
            line = word
        else:
            line = f"{line} {word}".strip()
    return lines + [line] if line else lines


def grid_frames(rows, labels=None, scale=4, blur=0.0, pad=8, label_h=34):
    """rows: list of rows, each a list of clips shown side by side; labels: one caption per row."""
    t = min(len(c) for r in rows for c in r)
    h, w = rows[0][0].shape[1] * scale, rows[0][0].shape[2] * scale
    cols = max(len(r) for r in rows)
    lh = label_h if labels else 0
    width = pad + cols * (w + pad)
    height = pad + len(rows) * (h + lh + pad)
    f = font(13)
    base = Image.new("RGB", (width, height), (14, 14, 16))
    if labels:
        d = ImageDraw.Draw(base)
        for r, label in enumerate(labels):
            y = pad + r * (h + lh + pad) + h + 2
            for i, line in enumerate(wrap(label, max(20, width // 8))[:2]):
                d.text((pad, y + i * 15), line, fill=(215, 215, 220), font=f)
    out = []
    for i in range(t):
        im = base.copy()
        for r, row in enumerate(rows):
            for c, clip in enumerate(row):
                im.paste(upscale(clip[i], scale, blur), (pad + c * (w + pad), pad + r * (h + lh + pad)))
        out.append(np.asarray(im))
    return out


def write_mp4(frames, path, fps=8):
    h, w = frames[0].shape[:2]
    h2, w2 = h // 2 * 2, w // 2 * 2
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}",
                          "-r", str(fps), "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "16", path],
                         stdin=subprocess.PIPE)
    for fr in frames:
        p.stdin.write(np.ascontiguousarray(fr[:h2, :w2]).tobytes())
    p.stdin.close()
    return p.wait() == 0


def write_webp(frames, path, fps=8):
    ims = [Image.fromarray(f) for f in frames]
    ims[0].save(path, save_all=True, append_images=ims[1:], duration=int(1000 / fps), loop=0, quality=82, method=4)


def write_sheet(rows, path, labels=None, picks=(0, 8, 16, 24, 31), scale=3):
    stills = [[np.concatenate([clip[min(i, len(clip) - 1)] for i in picks], axis=1)[None] for clip in row] for row in rows]
    Image.fromarray(grid_frames(stills, labels, scale=scale)[0]).save(path)
