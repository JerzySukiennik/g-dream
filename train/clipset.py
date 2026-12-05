"""Clip packs as a torch Dataset: a random 112x32 band and flip for tokenizer training, or the whole 112x64 clip for tokenization."""

import numpy as np
import torch
from torch.utils.data import Dataset

from data.clips import BAND, H, Pack


class ClipSet(Dataset):
    def __init__(self, prefixes, split="train", augment=True):
        self.packs = [Pack(p) for p in prefixes]
        self.index = []
        for pi, pack in enumerate(self.packs):
            for ci, row in enumerate(pack.rows()):
                if split == "all" or (split == "val") == bool(row.get("val")):
                    self.index.append((pi, ci))
        self.augment = augment

    def __len__(self):
        return len(self.index)

    def __getitem__(self, i):
        pi, ci = self.index[i]
        clip = self.packs[pi].clip(ci)
        if not self.augment:
            return torch.from_numpy(np.ascontiguousarray(clip))
        y = np.random.randint(0, H - BAND + 1)
        clip = clip[:, y: y + BAND]
        if np.random.rand() < 0.5:
            clip = clip[:, :, ::-1]
        return torch.from_numpy(np.ascontiguousarray(clip))


def center_band(clip):
    y = (H - BAND) // 2
    return clip[..., y: y + BAND, :, :]
