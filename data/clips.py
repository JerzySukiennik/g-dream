"""Clip packs: every clip is 32 frames of 112x64 stored as one JPEG contact strip; a pack is a .bin of strips, an offset index and a JSONL of captions."""

import glob
import io
import json
import os
import shutil

import numpy as np
from PIL import Image

FRAMES, H, W, COLS, FPS = 32, 64, 112, 4, 8
BAND = 32
ROWS = FRAMES // COLS
KIND = "gdream-clips"


def to_strip(clip, quality=85):
    tile = clip.reshape(ROWS, COLS, H, W, 3).transpose(0, 2, 1, 3, 4).reshape(ROWS * H, COLS * W, 3)
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(tile)).save(buf, "JPEG", quality=quality, subsampling=0)
    return buf.getvalue()


def from_strip(data):
    tile = np.asarray(Image.open(io.BytesIO(data)).convert("RGB"))
    return tile.reshape(ROWS, H, COLS, W, 3).transpose(0, 2, 1, 3, 4).reshape(FRAMES, H, W, 3)


class PackWriter:
    def __init__(self, prefix, source):
        os.makedirs(os.path.dirname(prefix) or ".", exist_ok=True)
        self.prefix, self.source = prefix, source
        self.bin = open(prefix + ".bin", "wb")
        self.rows = open(prefix + ".jsonl", "w", encoding="utf-8")
        self.offsets = [0]

    def add(self, strip, row):
        self.bin.write(strip)
        self.offsets.append(self.offsets[-1] + len(strip))
        self.rows.write(json.dumps(row, ensure_ascii=False) + "\n")

    def __len__(self):
        return len(self.offsets) - 1

    def close(self, extra=None):
        self.bin.close()
        self.rows.close()
        np.save(self.prefix + ".idx.npy", np.asarray(self.offsets, dtype=np.uint64))
        meta = {"kind": KIND, "n": len(self), "frames": FRAMES, "h": H, "w": W, "cols": COLS,
                "fps": FPS, "source": self.source, "bytes": self.offsets[-1]}
        meta.update(extra or {})
        with open(self.prefix + "_meta.json", "w") as f:
            json.dump(meta, f, indent=1)
        return meta


class Pack:
    def __init__(self, prefix):
        self.prefix = prefix
        self.meta = json.load(open(prefix + "_meta.json"))
        if self.meta.get("kind") != KIND:
            raise ValueError(f"{prefix} is not a clip pack")
        self.idx = np.load(prefix + ".idx.npy")
        if len(self.idx) - 1 != self.meta["n"]:
            raise ValueError(f"{prefix}: index has {len(self.idx) - 1} clips, meta says {self.meta['n']}")
        if os.path.getsize(prefix + ".bin") != int(self.idx[-1]):
            raise ValueError(f"{prefix}: .bin size does not match the index")
        self._bin = None

    def __len__(self):
        return self.meta["n"]

    def strip(self, i):
        if self._bin is None:
            self._bin = np.memmap(self.prefix + ".bin", dtype=np.uint8, mode="r")
        return bytes(self._bin[int(self.idx[i]):int(self.idx[i + 1])])

    def clip(self, i):
        return from_strip(self.strip(i))

    def rows(self):
        with open(self.prefix + ".jsonl", encoding="utf-8") as f:
            return [json.loads(line) for line in f]


def localize(prefixes, dest):
    os.makedirs(dest, exist_ok=True)
    out = []
    for prefix in prefixes:
        target = os.path.join(dest, os.path.basename(prefix))
        for ext in (".bin", ".jsonl", ".idx.npy", "_meta.json"):
            if not (os.path.exists(target + ext) and os.path.getsize(target + ext) == os.path.getsize(prefix + ext)):
                shutil.copyfile(prefix + ext, target + ext)
        out.append(target)
    return out


def find_packs(root):
    out = []
    for path in sorted(glob.glob(os.path.join(root, "**", "*_meta.json"), recursive=True)):
        try:
            if json.load(open(path)).get("kind") == KIND:
                out.append(path[: -len("_meta.json")])
        except (ValueError, OSError):
            pass
    return out
