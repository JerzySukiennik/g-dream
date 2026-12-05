"""Kaggle GPU kernel: several drivers in one session, each stage reading the outputs of the ones before it: tokenizer, corpus, first generator session with samples."""

import os
import shutil
import subprocess
import sys

STAGES = [["vq", {"MAX_HOURS": 3.0}], ["tok", {}], ["mg", {"SESSION_HOURS": 2.0}]]
INPUT = os.environ.get("GD_INPUT", "/kaggle/input")
WORK = os.environ.get("GD_OUT", "/kaggle/working")
CODE = os.environ.get("GD_CODE", "/tmp/gdream")
STAGING = os.environ.get("GD_STAGING", "/tmp/gdream-stages")

from train import fleet  # noqa: E402

shutil.rmtree(STAGING, ignore_errors=True)
done = []
for name, overrides in STAGES:
    script = os.path.join(STAGING, f"{name}.py")
    feed = os.path.join(STAGING, f"{name}-input")
    os.makedirs(feed, exist_ok=True)
    with open(script, "w") as f:
        f.write(fleet.patched(open(os.path.join(CODE, "kernels", f"{name}.py")).read(), overrides))
    for entry in sorted(os.listdir(INPUT)):
        os.symlink(os.path.join(INPUT, entry), os.path.join(feed, f"input-{entry}"))
    for earlier in done:
        os.symlink(os.path.join(WORK, earlier), os.path.join(feed, f"stage-{earlier}"))
    out = os.path.join(WORK, name)
    os.makedirs(out, exist_ok=True)
    print(f"=== stage {name} {overrides}", flush=True)
    env = {**os.environ, "GD_INPUT": feed, "GD_OUT": out, "PYTHONPATH": CODE, "PYTHONUNBUFFERED": "1"}
    code = subprocess.call([sys.executable, script], env=env)
    if code:
        raise SystemExit(f"stage {name} exited with code {code}")
    done.append(name)
    if name == "tok" and "vq" in done:
        os.remove(os.path.join(WORK, "vq", "vqvae.pt"))
print("all stages finished", flush=True)
