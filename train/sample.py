"""Captions -> clips: fill token grids with the generator, decode them with the tokenizer, and write a labelled grid as MP4, animated WebP and a contact sheet (raw pixels beside the diffuser look)."""

import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from data import text_tokenizer  # noqa: E402
from model.maskgit import DreamConfig, DreamMaskGIT, generate  # noqa: E402
from model.vqvae3d import to_pixels  # noqa: E402
from train import media  # noqa: E402
from train.tokenize_corpus import load_vq  # noqa: E402

PROMPTS = ["Waves rolling onto a sandy beach at sunset",
           "A forest in thick fog, the camera slowly moving forward between the trees",
           "A city street at night in the rain, neon lights reflecting on the wet road",
           "A white horse running across a green field",
           "Clouds moving fast over snowy mountains",
           "A campfire burning in the dark",
           "A jellyfish floating in deep blue water",
           "A person walking down a long empty corridor",
           "Flying over a city made of glass",
           "A giant fish swimming through the sky above a village"]


def load_generator(path, dev):
    ck = torch.load(path, map_location="cpu", weights_only=False)
    cfg = DreamConfig(**{k: v for k, v in ck["cfg"].items() if k in DreamConfig.__dataclass_fields__})
    model = DreamMaskGIT(cfg).to(dev).eval()
    model.load_state_dict(ck["model"])
    return model, cfg, ck["step"]


@torch.no_grad()
def dream(model, cfg, vq, tok, prompts, dev, seed=0, steps=16, scale=4.0, temp=1.0, extend=0, keep=2):
    text = torch.tensor([text_tokenizer.encode(tok, p, cfg.text_len, cfg.n_special) for p in prompts], device=dev)
    gen = torch.Generator(device=dev).manual_seed(seed)
    grid = (-1, cfg.grid_t, cfg.grid_h, cfg.grid_w)
    head = keep * cfg.frame_len
    with torch.autocast(dev, enabled=dev == "cuda"):
        ids = generate(model, text, cfg, steps=steps, scale=scale, temp=temp, generator=gen)
        parts = [to_pixels(vq.decode(ids.view(grid))).cpu()]
        for _ in range(extend):
            init = torch.full_like(ids, -1)
            init[:, :head] = ids[:, -head:]
            ids = generate(model, text, cfg, steps=steps, scale=scale, temp=temp, init=init, generator=gen)
            parts.append(to_pixels(vq.decode(ids.view(grid))).cpu()[:, keep * 4:])
    return torch.cat(parts, dim=1).numpy()


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--vqvae", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--out", default="samples")
    p.add_argument("--seeds", type=int, default=2)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--scale", type=float, default=4.0)
    p.add_argument("--temp", type=float, default=1.0)
    p.add_argument("--extend", type=int, default=0, help="continuations of 3 s each, grown from the last frames")
    p.add_argument("--prompts", nargs="*", default=PROMPTS)
    p.add_argument("--threads", type=int, default=0)
    a = p.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    os.makedirs(a.out, exist_ok=True)
    model, cfg, step = load_generator(a.ckpt, dev)
    vq, _ = load_vq(a.vqvae, dev)
    tok = text_tokenizer.load(a.tokenizer)
    takes = [dream(model, cfg, vq, tok, a.prompts, dev, seed, a.steps, a.scale, a.temp, a.extend) for seed in range(a.seeds)]
    rows = [[take[i] for take in takes] for i in range(len(a.prompts))]
    name = os.path.join(a.out, f"gdream-{step:06d}" + (f"-x{a.extend}" if a.extend else ""))
    frames = media.grid_frames(rows, a.prompts, scale=4)
    soft = media.grid_frames(rows, a.prompts, scale=4, blur=1.6)
    media.write_mp4(frames, name + ".mp4")
    media.write_webp(frames, name + ".webp")
    media.write_webp(soft, name + "-dyfuzor.webp")
    media.write_sheet(rows, name + ".png", a.prompts, picks=[round(i * (len(rows[0][0]) - 1) / 4) for i in range(5)])
    print(f"samples from step {step}: {name}.mp4 .webp -dyfuzor.webp .png", flush=True)


if __name__ == "__main__":
    main()
