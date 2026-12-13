#!/usr/bin/env python3
"""Export G-Dream for the browser: the guided generator step and the video decoder as ONNX graphs whose weights live in one packed file (int8 per channel with float scales, small tensors as float32), plus the caption vocabulary, and check both graphs against PyTorch.

    nice -n 10 python tools/export_web.py --weights Niepotrzebne/wagi --out Niepotrzebne/web

The browser expands the packed weights back to float32 and hands them to onnxruntime-web as external data, so the graphs run in float32 on WebGPU or WebAssembly alike.
"""

import argparse
import hashlib
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
from onnx import external_data_helper, numpy_helper

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "tools"))
from model.maskgit import DreamConfig  # noqa: E402
from train.sample import load_generator  # noqa: E402
from train.tokenize_corpus import load_vq  # noqa: E402
from serve import load_text  # noqa: E402

PACK_MIN = 4096
OPSET = 17


class Guided(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.m = model

    def forward(self, seq, scale):
        logits = self.m.video_logits(seq).float()
        g = logits[1:] + scale * (logits[:1] - logits[1:])
        return torch.softmax(g, dim=-1)


class Decode(nn.Module):
    def __init__(self, vq):
        super().__init__()
        self.vq = vq

    def forward(self, ids):
        x = self.vq.decoder(self.vq.quant.lookup(ids))
        return x.float().add(1.0).mul(127.5).round().clamp(0, 255).permute(0, 2, 3, 4, 1)


def dedupe_constants(model):
    seen, rename, keep = {}, {}, []
    for n in model.graph.node:
        if n.op_type == "Constant" and len(n.attribute) == 1 and n.attribute[0].t.ByteSize() > 1024:
            key = hashlib.sha256(n.attribute[0].t.SerializeToString()).hexdigest()
            if key in seen:
                rename[n.output[0]] = seen[key]
                continue
            seen[key] = n.output[0]
        keep.append(n)
    for n in keep:
        for i, name in enumerate(n.input):
            if name in rename:
                n.input[i] = rename[name]
    del model.graph.node[:]
    model.graph.node.extend(keep)
    return len(rename)


def to_external(path, location):
    model = onnx.load(str(path))
    dedupe_constants(model)
    external_data_helper.convert_model_to_external_data(model, all_tensors_to_one_file=True, location=location,
                                                        size_threshold=0, convert_attribute=False)
    onnx.save_model(model, str(path))
    return onnx.load(str(path), load_external_data=False)


def quantize(a):
    best = None
    axes = [0] if a.ndim > 2 else [0, 1]
    for axis in axes:
        moved = np.moveaxis(a, axis, 0).reshape(a.shape[axis], -1)
        scale = np.abs(moved).max(axis=1) / 127.0
        scale[scale == 0] = 1.0
        q = np.clip(np.round(moved / scale[:, None]), -127, 127).astype(np.int8)
        err = float(np.mean((q * scale[:, None] - moved) ** 2))
        if best is None or err < best[0]:
            best = (err, axis, q, scale.astype(np.float32))
    return best[1:]


def pack(graph_path, bin_name, out_dir):
    model = onnx.load(str(graph_path), load_external_data=False)
    raw = (out_dir / bin_name).read_bytes()
    entries, blobs, at, total = [], [], 0, 0
    for init in model.graph.initializer:
        info = {e.key: e.value for e in init.external_data}
        off, length = int(info.get("offset", 0)), int(info["length"])
        total = max(total, off + length)
        dims = list(init.dims)
        dtype = onnx.helper.tensor_dtype_to_np_dtype(init.data_type)
        a = np.frombuffer(raw[off: off + length], dtype=dtype).reshape(dims) if dims else np.frombuffer(raw[off: off + length], dtype=dtype)
        e = {"name": init.name, "offset": off, "length": length, "shape": dims}
        if dtype == np.float32 and a.size >= PACK_MIN and a.ndim >= 2:
            axis, q, scale = quantize(a)
            moved_shape = [a.shape[axis]] + [d for i, d in enumerate(a.shape) if i != axis]
            e.update(kind="q8", axis=axis, moved=moved_shape, at=at, scales=at + q.size)
            blobs += [q.tobytes(), scale.tobytes()]
            at += q.size + scale.nbytes
        else:
            e.update(kind="raw", at=at)
            blobs.append(raw[off: off + length])
            at += length
        pad = (-at) % 4
        if pad:
            blobs.append(b"\0" * pad)
            at += pad
        entries.append(e)
    packed = b"".join(blobs)
    return {"size": total, "packed": len(packed), "tensors": entries}, packed


def unpack(manifest, packed):
    out = np.zeros(manifest["size"], dtype=np.uint8)
    for e in manifest["tensors"]:
        if e["kind"] == "raw":
            out[e["offset"]: e["offset"] + e["length"]] = np.frombuffer(packed[e["at"]: e["at"] + e["length"]], dtype=np.uint8)
            continue
        moved = e["moved"]
        rows, cols = moved[0], int(np.prod(moved[1:]))
        q = np.frombuffer(packed[e["at"]: e["at"] + rows * cols], dtype=np.int8).reshape(rows, cols)
        s = np.frombuffer(packed[e["scales"]: e["scales"] + rows * 4], dtype=np.float32)
        a = np.moveaxis((q.astype(np.float32) * s[:, None]).reshape(moved), 0, e["axis"])
        out[e["offset"]: e["offset"] + e["length"]] = np.frombuffer(np.ascontiguousarray(a, dtype=np.float32).tobytes(), dtype=np.uint8)
    return out.tobytes()


def session(graph_path, bin_name, data):
    model = onnx.load(str(graph_path), load_external_data=False)
    tmp = graph_path.parent / f".check-{bin_name}"
    tmp.write_bytes(data)
    for init in model.graph.initializer:
        for e in init.external_data:
            if e.key == "location":
                e.value = tmp.name
    check = graph_path.parent / f".check-{graph_path.name}"
    onnx.save_model(model, str(check))
    try:
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 2
        return ort.InferenceSession(str(check), opts, providers=["CPUExecutionProvider"])
    finally:
        check.unlink()
        tmp.unlink()


def vocab_file(tok_path, out):
    spec = json.loads(Path(tok_path).read_text(encoding="utf-8"))
    vocab = spec["model"]["vocab"]
    words = [None] * len(vocab)
    for w, i in vocab.items():
        words[i] = w
    merges = [m if isinstance(m, str) else " ".join(m) for m in spec["model"]["merges"]]
    out.write_text(json.dumps({"vocab": words, "merges": merges, "unk": spec["model"]["unk_token"]}, ensure_ascii=False,
                              separators=(",", ":")), encoding="utf-8")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--weights", default=str(REPO / "Niepotrzebne/wagi"))
    p.add_argument("--out", default=str(REPO / "Niepotrzebne/web"))
    p.add_argument("--threads", type=int, default=2)
    a = p.parse_args()
    torch.set_num_threads(a.threads)
    weights, out = Path(a.weights), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    model, cfg, step = load_generator(str(weights / "maskgit.pt"), "cpu")
    vq, _ = load_vq(str(weights / "vqvae.pt"), "cpu")
    tok = load_text(weights / "text.json")
    guided, decode = Guided(model).eval(), Decode(vq).eval()

    rng = np.random.default_rng(0)
    text = [cfg.n_special + i for i in tok.encode("A campfire burning in the dark").ids][: cfg.text_len]
    text += [cfg.PAD] * (cfg.text_len - len(text))
    video = np.full(cfg.video_len, cfg.MASK)
    known = rng.random(cfg.video_len) < 0.5
    video[known] = cfg.video_token(0) + rng.integers(0, cfg.n_video, int(known.sum()))
    seq = torch.tensor([text + video.tolist(), [cfg.PAD] * cfg.text_len + video.tolist()], dtype=torch.long)
    scale = torch.tensor([4.0])
    ids = torch.tensor(rng.integers(0, cfg.n_video, (1, cfg.grid_t, cfg.grid_h, cfg.grid_w)), dtype=torch.long)

    with torch.no_grad():
        want_g = guided(seq, scale).numpy()
        want_d = decode(ids).numpy()
        torch.onnx.export(guided, (seq, scale), str(out / "gen.onnx"), input_names=["seq", "scale"], output_names=["probs"],
                          opset_version=OPSET, do_constant_folding=True)
        torch.onnx.export(decode, (ids,), str(out / "dec.onnx"), input_names=["ids"], output_names=["frames"],
                          opset_version=OPSET, do_constant_folding=True)

    report = {"step": step}
    files = {}
    for name, want, feeds in (("gen", want_g, {"seq": seq.numpy(), "scale": scale.numpy()}), ("dec", want_d, {"ids": ids.numpy()})):
        graph = out / f"{name}.onnx"
        to_external(graph, f"{name}.bin")
        raw = (out / f"{name}.bin").read_bytes()
        exact = session(graph, f"{name}.bin", raw).run(None, feeds)[0]
        manifest, packed = pack(graph, f"{name}.bin", out)
        approx = session(graph, f"{name}.bin", unpack(manifest, packed)).run(None, feeds)[0]
        (out / f"{name}.bin").unlink()
        (out / f"{name}.pack").write_bytes(packed)
        (out / f"{name}.json").write_text(json.dumps(manifest, separators=(",", ":")))
        if name == "gen":
            pick_t, pick_a = want.argmax(-1), approx.argmax(-1)
            report[name] = {"onnx_vs_torch": float(np.abs(exact - want).max()), "int8_vs_torch": float(np.abs(approx - want).max()),
                            "int8_top1_agree": float((pick_t == pick_a).mean()),
                            "int8_kl": float(np.mean(np.sum(want * (np.log(want + 1e-12) - np.log(approx + 1e-12)), -1)))}
        else:
            report[name] = {"onnx_vs_torch": float(np.abs(exact - want).max()), "int8_vs_torch_mean": float(np.abs(approx - want).mean()),
                            "int8_vs_torch_max": float(np.abs(approx - want).max())}
        report[name]["packed_mb"] = round(len(packed) / 1e6, 1)
        report[name]["float_mb"] = round(manifest["size"] / 1e6, 1)
        files[name] = {"graph": f"{name}.onnx", "pack": f"{name}.pack", "manifest": f"{name}.json"}

    vocab_file(weights / "text.json", out / "vocab.json")
    meta = {"model": "g-dream", "step": step, "text_len": cfg.text_len, "grid": [cfg.grid_t, cfg.grid_h, cfg.grid_w],
            "n_special": cfg.n_special, "n_text": cfg.n_text, "n_video": cfg.n_video, "pad": cfg.PAD, "mask": cfg.MASK,
            "frames": cfg.grid_t * 4, "height": 32, "width": 112, "fps": 8, "steps": 16, "scale": 4.0, "choice_temp": 4.5,
            "files": files, "vocab": "vocab.json"}
    digest = hashlib.sha256()
    meta["sizes"] = {}
    for f in sorted(out.glob("*")):
        if f.is_file() and not f.name.startswith(".") and f.name != "meta.json":
            digest.update(f.name.encode() + f.read_bytes())
            meta["sizes"][f.name] = f.stat().st_size
    meta["version"] = f"{step}-{digest.hexdigest()[:10]}"
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(json.dumps(report, indent=1))
    for f in sorted(out.glob("*")):
        print(f"{f.stat().st_size / 1e6:8.1f} MB  {f.name}")


if __name__ == "__main__":
    main()
