"""Video tokenizer: 32 frames of 112x32 <-> an 8x4x14 grid of codebook ids (4x in time, 8x in space); a patch stem, residual 3D convolutions, learned upsampling and a patch head, with an EMA codebook as in G-Weird's VQ-VAE."""

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = (8, 4, 14)
CLIP = (32, 32, 112)


def conv3(in_ch, out_ch, split):
    if not split:
        return nn.Conv3d(in_ch, out_ch, 3, padding=1)
    return nn.Sequential(nn.Conv3d(in_ch, out_ch, (1, 3, 3), padding=(0, 1, 1)),
                         nn.Conv3d(out_ch, out_ch, (3, 1, 1), padding=(1, 0, 0)))


class ResBlock3d(nn.Module):
    def __init__(self, in_ch, out_ch, split=False):
        super().__init__()
        self.norm1 = nn.GroupNorm(8, in_ch)
        self.conv1 = conv3(in_ch, out_ch, split)
        self.norm2 = nn.GroupNorm(8, out_ch)
        self.conv2 = conv3(out_ch, out_ch, split)
        self.skip = nn.Conv3d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x):
        h = self.conv1(F.silu(self.norm1(x)))
        h = self.conv2(F.silu(self.norm2(h)))
        return h + self.skip(x)


class AttnBlock3d(nn.Module):
    def __init__(self, ch, heads=4):
        super().__init__()
        self.norm = nn.GroupNorm(8, ch)
        self.qkv = nn.Conv3d(ch, ch * 3, 1)
        self.proj = nn.Conv3d(ch, ch, 1)
        self.heads = heads

    def forward(self, x):
        b, c, t, h, w = x.shape
        q, k, v = self.qkv(self.norm(x)).reshape(b, 3, self.heads, c // self.heads, t * h * w).unbind(1)
        out = F.scaled_dot_product_attention(q.transpose(2, 3), k.transpose(2, 3), v.transpose(2, 3))
        return x + self.proj(out.transpose(2, 3).reshape(b, c, t, h, w))


def stack(ch, n, split):
    return nn.Sequential(*[ResBlock3d(ch, ch, split) for _ in range(n)])


class Encoder(nn.Module):
    def __init__(self, c1, c2, dim, depth, split):
        super().__init__()
        self.stem = nn.Conv3d(3, c1, kernel_size=(2, 4, 4), stride=(2, 4, 4))
        self.low = stack(c1, depth[0], split)
        self.down = nn.Conv3d(c1, c2, 3, stride=2, padding=1)
        self.mid = nn.Sequential(ResBlock3d(c2, c2), AttnBlock3d(c2), *stack(c2, depth[1] - 1, False))
        self.norm = nn.GroupNorm(8, c2)
        self.out = nn.Conv3d(c2, dim, 1)

    def forward(self, x):
        h = self.mid(self.down(self.low(self.stem(x))))
        return self.out(F.silu(self.norm(h)))


class Decoder(nn.Module):
    def __init__(self, d3, d2, d1, dim, depth, split):
        super().__init__()
        self.inp = nn.Conv3d(dim, d3, 3, padding=1)
        self.mid = nn.Sequential(ResBlock3d(d3, d3), AttnBlock3d(d3), *stack(d3, depth[0] - 1, False))
        self.up2 = nn.ConvTranspose3d(d3, d2, (2, 2, 2), stride=(2, 2, 2))
        self.s2 = stack(d2, depth[1], split)
        self.up1 = nn.ConvTranspose3d(d2, d1, (1, 2, 2), stride=(1, 2, 2))
        self.s1 = stack(d1, depth[2], split)
        self.norm = nn.GroupNorm(8, d1)
        self.out = nn.Conv3d(d1, 24, 3, padding=1)

    def forward(self, z):
        h = self.s1(self.up1(self.s2(self.up2(self.mid(self.inp(z))))))
        h = self.out(F.silu(self.norm(h)))
        b, _, t, y, x = h.shape
        h = h.view(b, 3, 2, 2, 2, t, y, x).permute(0, 1, 5, 2, 6, 3, 7, 4)
        return h.reshape(b, 3, t * 2, y * 2, x * 2)


class Quantizer(nn.Module):
    def __init__(self, n_codes, dim, decay=0.99, eps=1e-5, restart_below=0.2, restart_every=100):
        super().__init__()
        self.n_codes, self.dim, self.decay, self.eps = n_codes, dim, decay, eps
        self.restart_below, self.restart_every = restart_below, restart_every
        embed = torch.randn(n_codes, dim)
        self.register_buffer("embed", embed)
        self.register_buffer("embed_avg", embed.clone())
        self.register_buffer("cluster_size", torch.zeros(n_codes))
        self.register_buffer("steps", torch.zeros(1))
        self.register_buffer("inited", torch.zeros(1))

    @torch.no_grad()
    def _seed(self, flat):
        idx = torch.randint(0, flat.shape[0], (self.n_codes,), device=flat.device)
        pick = flat[idx]
        if flat.shape[0] < self.n_codes:
            pick = pick + 0.01 * torch.randn_like(pick)
        self.embed.copy_(pick)
        self.embed_avg.copy_(pick)
        self.cluster_size.fill_(1.0)
        self.inited.fill_(1.0)

    @torch.no_grad()
    def _update(self, flat, idx):
        counts = torch.bincount(idx, minlength=self.n_codes).type(flat.dtype)
        sums = torch.zeros_like(self.embed_avg).index_add_(0, idx, flat)
        self.cluster_size.mul_(self.decay).add_(counts, alpha=1 - self.decay)
        self.embed_avg.mul_(self.decay).add_(sums, alpha=1 - self.decay)
        n = self.cluster_size.sum()
        cluster = (self.cluster_size + self.eps) / (n + self.n_codes * self.eps) * n
        self.embed.copy_(self.embed_avg / cluster.unsqueeze(1))
        self.steps += 1
        if int(self.steps) % self.restart_every == 0:
            dead = self.cluster_size < self.restart_below
            k = int(dead.sum())
            if k:
                pick = flat[torch.randint(0, flat.shape[0], (k,), device=flat.device)]
                self.embed[dead] = pick
                self.embed_avg[dead] = pick
                self.cluster_size[dead] = 1.0

    def forward(self, z):
        with torch.autocast(device_type=z.device.type, enabled=False):
            z = z.float()
            b, c, t, h, w = z.shape
            flat = z.permute(0, 2, 3, 4, 1).reshape(-1, c)
            if self.training and float(self.inited) == 0.0:
                self._seed(flat.detach())
            dist = flat.pow(2).sum(1, keepdim=True) - 2 * flat @ self.embed.t() + self.embed.pow(2).sum(1)
            idx = dist.argmin(1)
            q = self.embed[idx].view(b, t, h, w, c).permute(0, 4, 1, 2, 3)
            if self.training:
                self._update(flat.detach(), idx)
            commit = F.mse_loss(q.detach(), z)
            q = z + (q - z).detach()
        return q, commit, idx.view(b, t, h, w)

    def lookup(self, idx):
        return self.embed[idx].permute(0, 4, 1, 2, 3)


class VideoVQ(nn.Module):
    def __init__(self, n_codes=4096, dim=64, enc=(128, 256), dec=(320, 160, 64), enc_depth=(1, 3), dec_depth=(2, 2, 1),
                 split=True):
        super().__init__()
        self.arch = dict(n_codes=n_codes, dim=dim, enc=tuple(enc), dec=tuple(dec), enc_depth=tuple(enc_depth),
                         dec_depth=tuple(dec_depth), split=split)
        self.encoder = Encoder(enc[0], enc[1], dim, enc_depth, split)
        self.quant = Quantizer(n_codes, dim)
        self.decoder = Decoder(dec[0], dec[1], dec[2], dim, dec_depth, split)

    def forward(self, x):
        q, commit, idx = self.quant(self.encoder(x))
        return self.decoder(q), commit, idx

    @torch.no_grad()
    def encode(self, x):
        return self.quant(self.encoder(x))[2]

    @torch.no_grad()
    def decode(self, idx):
        return self.decoder(self.quant.lookup(idx))


def to_model(clips_u8):
    return clips_u8.permute(0, 4, 1, 2, 3).float().div(127.5).sub(1.0)


def to_pixels(x):
    return x.float().add(1.0).mul(127.5).round().clamp(0, 255).byte().permute(0, 2, 3, 4, 1)
