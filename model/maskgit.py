"""G-Dream's generator: G-Weird's masked-token transformer over [caption | 8x4x14 video tokens], with rotary positions split into caption, time, row and column axes."""

import math
import sys
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gpt_base import Block, RMSNorm  # noqa: E402


@dataclass
class DreamConfig:
    n_layer: int = 12
    n_head: int = 10
    n_kv_head: int = 2
    n_embd: int = 640
    ffn_hidden: int = 1728
    dropout: float = 0.0
    causal: bool = False
    label_smoothing: float = 0.1
    text_len: int = 64
    grid_t: int = 8
    grid_h: int = 4
    grid_w: int = 14
    n_text: int = 8192
    n_video: int = 4096
    n_special: int = 5
    rope_text: int = 8
    rope_t: int = 8
    rope_h: int = 4
    rope_w: int = 12
    PAD: int = 0
    MASK: int = 4

    @property
    def video_len(self):
        return self.grid_t * self.grid_h * self.grid_w

    @property
    def frame_len(self):
        return self.grid_h * self.grid_w

    @property
    def vocab_size(self):
        return self.n_special + self.n_text + self.n_video

    @property
    def block_size(self):
        return self.text_len + self.video_len

    def text_token(self, i):
        return self.n_special + i

    def video_token(self, i):
        return self.n_special + self.n_text + i


def rope_tables(cfg):
    pairs = cfg.n_embd // cfg.n_head // 2
    if cfg.rope_text + cfg.rope_t + cfg.rope_h + cfg.rope_w != pairs:
        raise ValueError(f"rotary axes must add up to {pairs} pairs")
    pos = torch.zeros(cfg.block_size, 4)
    pos[: cfg.text_len, 0] = torch.arange(1, cfg.text_len + 1)
    t, h, w = torch.meshgrid(torch.arange(cfg.grid_t), torch.arange(cfg.grid_h), torch.arange(cfg.grid_w), indexing="ij")
    pos[cfg.text_len:, 1] = t.reshape(-1)
    pos[cfg.text_len:, 2] = h.reshape(-1)
    pos[cfg.text_len:, 3] = w.reshape(-1)
    angles = []
    for axis, (n, theta) in enumerate(((cfg.rope_text, 200.0), (cfg.rope_t, 50.0), (cfg.rope_h, 20.0), (cfg.rope_w, 50.0))):
        inv = 1.0 / (theta ** (torch.arange(n).float() / n))
        angles.append(torch.outer(pos[:, axis], inv))
    angles = torch.cat(angles, dim=1)
    return angles.cos(), angles.sin()


class DreamMaskGIT(nn.Module):
    def __init__(self, config: DreamConfig):
        super().__init__()
        self.config = config
        self.tok_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.blocks = nn.ModuleList([Block(config, i) for i in range(config.n_layer)])
        self.norm_final = RMSNorm(config.n_embd)
        cos, sin = rope_tables(config)
        self.register_buffer("rope_cos", cos, persistent=False)
        self.register_buffer("rope_sin", sin, persistent=False)
        self.apply(self._init)
        for name, p in self.named_parameters():
            if name.endswith("proj.weight") or name.endswith("w_down.weight"):
                nn.init.normal_(p, mean=0.0, std=0.02 / math.sqrt(2 * config.n_layer))

    def _init(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def video_logits(self, idx):
        cfg = self.config
        x = self.tok_emb(idx)
        cos, sin = self.rope_cos.to(x.dtype), self.rope_sin.to(x.dtype)
        for block in self.blocks:
            x = block(x, cos, sin)
        x = self.norm_final(x[:, cfg.text_len:])
        lo = cfg.video_token(0)
        return F.linear(x, self.tok_emb.weight[lo: lo + cfg.n_video])

    def forward(self, idx, targets=None, mask=None):
        logits = self.video_logits(idx)
        if targets is None:
            return logits
        loss = F.cross_entropy(logits.reshape(-1, logits.size(-1)).float(), targets.reshape(-1),
                               reduction="none", label_smoothing=self.config.label_smoothing).view(targets.shape)
        return ((loss * mask).sum() / mask.sum().clamp(min=1)).unsqueeze(0)


def mask_ratio(u):
    return torch.cos(u * math.pi / 2)


def build_inputs(text, video, cfg, drop_p=0.1, prefix_p=0.25, generator=None):
    b, dev = video.size(0), video.device
    u = torch.rand(b, device=dev, generator=generator)
    k = (mask_ratio(u) * cfg.video_len).long().clamp(1, cfg.video_len)
    ranks = torch.rand(b, cfg.video_len, device=dev, generator=generator).argsort(1).argsort(1)
    hidden = ranks < k[:, None]
    if prefix_p > 0:
        keep = torch.randint(1, cfg.grid_t // 2 + 1, (b,), device=dev, generator=generator) * cfg.frame_len
        use = torch.rand(b, device=dev, generator=generator) < prefix_p
        prefix = torch.arange(cfg.video_len, device=dev)[None, :] < keep[:, None]
        hidden = torch.where(use[:, None], ~prefix, hidden)
    tokens = (video + cfg.video_token(0)).masked_fill(hidden, cfg.MASK)
    text = text.clone()
    if drop_p > 0:
        text[torch.rand(b, device=dev, generator=generator) < drop_p] = cfg.PAD
    return torch.cat([text, tokens], dim=1), hidden.float()


@torch.no_grad()
def generate(model, text_rows, cfg, steps=16, scale=4.0, temp=1.0, choice_temp=4.5, init=None, generator=None):
    dev, n = text_rows.device, text_rows.size(0)
    tokens = torch.zeros(n, cfg.video_len, dtype=torch.long, device=dev)
    decided = torch.zeros(n, cfg.video_len, dtype=torch.bool, device=dev)
    if init is not None:
        init = init.to(dev)
        if init.shape != (n, cfg.video_len):
            raise ValueError(f"init has shape {tuple(init.shape)}, expected {(n, cfg.video_len)}")
        decided, tokens = init >= 0, init.clamp(min=0)
    n0 = decided.logical_not().sum(1)
    blank = torch.full_like(text_rows, cfg.PAD)
    for step in range(steps):
        inp = torch.where(decided, tokens + cfg.video_token(0), torch.full_like(tokens, cfg.MASK))
        seq = torch.cat([torch.cat([text_rows, blank], 0), inp.repeat(2, 1)], dim=1)
        logits = model(seq).float()
        g = logits[n:] + scale * (logits[:n] - logits[n:])
        flat = F.softmax(g / max(temp, 1e-5), dim=-1).view(-1, g.size(-1))
        pick = torch.multinomial(flat, 1, generator=generator).view(n, cfg.video_len)
        conf = flat.gather(1, pick.view(-1, 1)).view(n, cfg.video_len)
        t_choice = choice_temp * (1.0 - (step + 1) / steps)
        u = torch.rand(conf.shape, device=dev, generator=generator).clamp(1e-10, 1 - 1e-7)
        conf = conf.clamp_min(1e-10).log() + t_choice * -torch.log(-torch.log(u))
        if torch.isnan(conf).any():
            raise RuntimeError("token confidence contains NaN")
        tokens = torch.where(decided, tokens, pick)
        conf = torch.where(decided, torch.full_like(conf, float("inf")), conf)
        masked_now = decided.logical_not().sum(1)
        keep_masked = (mask_ratio(torch.tensor((step + 1) / steps)).item() * n0.float()).long()
        if step == steps - 1:
            keep_masked = torch.zeros_like(keep_masked)
        keep_masked = torch.minimum(keep_masked, (masked_now - 1).clamp(min=0)).clamp(min=0)
        decided = conf.argsort(dim=1).argsort(dim=1) >= keep_masked[:, None]
    return tokens
