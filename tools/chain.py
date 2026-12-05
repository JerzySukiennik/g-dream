#!/usr/bin/env python3
"""Run G-Dream's generator training unattended: Kaggle sessions one after another, each resuming the last checkpoint, on whichever of the two accounts has GPU quota; adapted from Fajfuzzy's chain.

Every turn asks Kaggle what exists and derives the next move. The corpus lives on the second account as kernel
outputs; before the first session on the main account it is copied there as a private dataset, and a checkpoint
that has to cross accounts travels the same way. The main account is shared with Dream, so the chain takes at
most MAIN_BUDGET hours a week from it. The state file starts with the session that made the first checkpoint
(the pipeline kernel), so the chain only ever resumes. A session that Kaggle leaves in the queue is deleted and
pushed again, at once by push.start and after QUEUE_PATIENCE seconds by a later turn.

    python tools/chain.py --once --state state/state.json     one turn (GitHub Actions)
    stop: a STOP file next to the state file, or disable the workflow
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "tools"))
import push  # noqa: E402

VENV = REPO.parent / "G-Images/.venv/bin/python"
KAGGLE = [str(VENV) if VENV.exists() else sys.executable, "-m", "kaggle"]
ACCOUNTS = {"second": {"user": "jerzysukienik", "file": Path.home() / ".kaggle-gdev/access_token", "env": "KAGGLE_TOKEN_SECOND"},
            "main": {"user": "jerzysukiennik", "file": Path.home() / ".kaggle/access_token", "env": "KAGGLE_TOKEN_MAIN"}}
HOME = "second"
CORPUS_KERNELS = ["gdream-run-1"]
PREFIX = "gdream-mg-s"
MAX_STEPS = 200000
MAIN_BUDGET = 15.0
SESSION_CAP = 11.0
SETUP_MARGIN = 0.5
MIN_USEFUL = 0.8
MAX_FAILS = 3
QUEUE_PATIENCE = 1200
BUSY = ("RUNNING", "QUEUED", "NEW_SCRIPT", "CANCEL_REQUESTED")
FAILED = ("ERROR", "CANCEL_ACKNOWLEDGED")
TMP = REPO / "Niepotrzebne/chain-tmp"
STATE = REPO / "Niepotrzebne/chain-state/state.json"


def log(msg):
    line = f"[{datetime.now():%F %H:%M}] {msg}"
    print(line, flush=True)
    with (STATE.parent / "chain.log").open("a") as f:
        f.write(line + "\n")


def token(account):
    acc = ACCOUNTS[account]
    return os.environ.get(acc["env"]) or acc["file"].read_text().strip()


def kaggle(account, *args, timeout=900):
    env = {**os.environ, "KAGGLE_API_TOKEN": token(account)}
    try:
        r = subprocess.run(KAGGLE + list(args), capture_output=True, text=True, timeout=timeout, env=env)
        return (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def status(account, name):
    out = kaggle(account, "kernels", "status", f"{ACCOUNTS[account]['user']}/{name}")
    m = re.search(r"KernelWorkerStatus\.(\w+)", out)
    return m.group(1) if m else "NONE"


def quota(account):
    m = re.search(r"^GPU\s+([\d.]+)h\s+([\d.]+)h\s+[\d.]+h\s+(\S+)", kaggle(account, "quota"), re.M)
    if not m:
        return None
    return float(m.group(1)), float(m.group(2)), datetime.fromisoformat(m.group(3)).replace(tzinfo=timezone.utc)


def hours_for(account, st):
    q = quota(account)
    if q is None:
        return 0.0
    left = q[1] - SETUP_MARGIN
    if account == "main":
        week = q[2].strftime("%F")
        if st.get("main_week") != week:
            st["main_week"], st["main_used"] = week, 0.0
        left = min(left, MAIN_BUDGET - st["main_used"])
    hours = min(left / st.get("factor", 1.05), SESSION_CAP)
    return round(hours, 1) if hours >= MIN_USEFUL else 0.0


def fetch(account, name, pattern, dest):
    shutil.rmtree(dest, ignore_errors=True)
    dest.mkdir(parents=True)
    kaggle(account, "kernels", "output", f"{ACCOUNTS[account]['user']}/{name}", "-p", str(dest),
           "--file-pattern", pattern, timeout=3600)
    return dest


def last_step(account, name, st):
    key = f"{account}/{name}"
    if key in st.setdefault("steps", {}):
        return st["steps"][key]
    path = next(fetch(account, name, r"(^|/)log\.jsonl$", TMP / "log").rglob("log.jsonl"), None)
    if not path:
        return None
    step = 0
    for line in path.read_text().splitlines():
        try:
            step = max(step, json.loads(line).get("step", 0))
        except ValueError:
            pass
    st["steps"][key] = step
    log(f"{key} ended at step {step}/{MAX_STEPS}")
    return step


def dataset_ready(account, slug):
    return "ready" in kaggle(account, "datasets", "status", f"{ACCOUNTS[account]['user']}/{slug}").lower()


def upload(account, slug, folder, note):
    user = ACCOUNTS[account]["user"]
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"id": f"{user}/{slug}", "title": slug, "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}))
    exists = "ready" in kaggle(account, "datasets", "status", f"{user}/{slug}").lower()
    args = ["datasets", "version", "-p", str(folder), "-m", note, "-q"] if exists else \
           ["datasets", "create", "-p", str(folder), "-q"]
    out = kaggle(account, *args, timeout=7200)
    log(f"dataset {user}/{slug}: {out.strip().splitlines()[-1] if out.strip() else '(no output)'}")


def ensure_corpus(account, st):
    if account == HOME:
        return [("kernel", k) for k in CORPUS_KERNELS]
    if st.get("corpus_on") != account:
        dest = TMP / "corpus"
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for k in CORPUS_KERNELS:
            part = fetch(HOME, k, r"(gdtok-.*|corpus\.json|text\.json|vqvae\.pt)$", TMP / "part")
            for f in part.rglob("*"):
                if f.is_file():
                    target = dest / (f.name if f.name in ("text.json", "vqvae.pt") or f.name.startswith("gdtok-") else f"{k}-{f.name}")
                    shutil.move(str(f), str(target))
        if not any(dest.glob("gdtok-*_video.npy")):
            log("corpus download came back empty")
            return None
        merged = [json.loads(p.read_text()) for p in dest.glob("*-corpus.json")]
        for p in dest.glob("*-corpus.json"):
            p.unlink()
        (dest / "corpus.json").write_text(json.dumps({"clips": sum(m["clips"] for m in merged), "vq_step": merged[0]["vq_step"]}))
        upload(account, "gdream-corpus", dest, "corpus")
        st["corpus_on"] = account
        return None
    return [("dataset", "gdream-corpus")] if dataset_ready(account, "gdream-corpus") else None


def ensure_checkpoint(account, prev, st):
    if prev is None:
        return []
    if prev["account"] == account:
        return [("kernel", prev["name"])]
    key = f"{prev['account']}/{prev['name']}->{account}"
    if st.get("moved") != key:
        dest = fetch(prev["account"], prev["name"], r"(^|/)(maskgit\.pt|log\.jsonl)$", TMP / "ckpt")
        if not next(dest.rglob("maskgit.pt"), None):
            log(f"no maskgit.pt in the output of {prev['name']}")
            return None
        for f in list(dest.rglob("*")):
            if f.is_file() and f.parent != dest:
                shutil.move(str(f), str(dest / f.name))
        upload(account, "gdream-ckpt", dest, f"from {prev['name']}")
        st["moved"] = key
        st["moved_at"] = time.time()
        return None
    if time.time() - st.get("moved_at", 0) < 240 or not dataset_ready(account, "gdream-ckpt"):
        return None
    return [("dataset", "gdream-ckpt")]


def launch(account, name, hours, sources, resume):
    user = ACCOUNTS[account]["user"]
    sources = list(dict.fromkeys(sources))
    out = REPO / "Niepotrzebne" / f"kernel-{name}"
    out.mkdir(parents=True, exist_ok=True)
    code = push.build("mg", name, {"SESSION_HOURS": hours, "STEPS": MAX_STEPS, "EXPECT_RESUME": resume})
    (out / "kernel.py").write_text(code, encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{name}", "title": name, "code_file": "kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{s}" for kind, s in sources if kind == "dataset"], "competition_sources": [],
        "kernel_sources": [f"{user}/{s}" for kind, s in sources if kind == "kernel"], "model_sources": []}, indent=2))
    log(f"launching {user}/{name} for {hours} h")
    return push.start(token(account), f"{user}/{name}", out, say=log)


def turn(st):
    stop, done = STATE.parent / "STOP", STATE.parent / "DONE"
    if stop.exists() or done.exists():
        return
    sessions = st.setdefault("sessions", [])
    for s in sessions:
        if s.get("status") not in ("COMPLETE",) + FAILED:
            s["status"] = status(s["account"], s["name"])
    last = sessions[-1] if sessions else None
    if last and last["status"] == "QUEUED" and "ts" in last and time.time() - last["ts"] > QUEUE_PATIENCE:
        kaggle(last["account"], "kernels", "delete", f"{ACCOUNTS[last['account']]['user']}/{last['name']}", "-y")
        log(f"{last['name']} sat in the queue for {(time.time() - last['ts']) / 60:.0f} min, pushing it again")
        sessions.pop()
    if any(s["status"] in BUSY or s["status"] == "NONE" for s in sessions[-1:]):
        print(f"busy: {sessions[-1]['name']} {sessions[-1]['status']}", flush=True)
        return
    good = [s for s in sessions if s["status"] == "COMPLETE"]
    prev = good[-1] if good else None
    if prev:
        step = last_step(prev["account"], prev["name"], st)
        if step is None:
            return
        if not prev.get("counted"):
            prev["counted"] = True
            if prev["account"] == "main":
                st["main_used"] = st.get("main_used", 0.0) + prev["hours"] + 0.3
        if step >= MAX_STEPS:
            done.write_text(f"{prev['account']}/{prev['name']} step {step}\n")
            log(f"training finished in {prev['name']}")
            return
        if len(good) >= 2 and step <= (last_step(good[-2]["account"], good[-2]["name"], st) or 0):
            stop.write_text(f"{prev['name']} did not advance past {good[-2]['name']}\n")
            log(f"STOP: {prev['name']} did not advance the training")
            return
    fails = 0
    for s in reversed(sessions):
        if s["status"] not in FAILED:
            break
        fails += 1
    if fails >= MAX_FAILS:
        stop.write_text(f"{fails} failed sessions in a row\n")
        log(f"STOP: {fails} failed sessions in a row")
        return
    for account in ACCOUNTS:
        hours = hours_for(account, st)
        if not hours:
            continue
        corpus = ensure_corpus(account, st)
        ckpt = ensure_checkpoint(account, prev, st) if corpus is not None else None
        if corpus is None or ckpt is None:
            print(f"{account}: inputs are still being moved", flush=True)
            return
        name = f"{PREFIX}{len(sessions) + 1}"
        if launch(account, name, hours, corpus + ckpt, bool(prev)):
            sessions.append({"name": name, "account": account, "hours": hours, "status": "QUEUED", "ts": time.time()})
        return
    if st.get("idle") != len(sessions):
        st["idle"] = len(sessions)
        log("no GPU quota left on either account, waiting for the weekly refresh")


def main():
    global STATE
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--state", type=Path, default=STATE)
    a = ap.parse_args()
    STATE = a.state
    STATE.parent.mkdir(parents=True, exist_ok=True)
    try:
        st = json.loads(STATE.read_text())
    except (OSError, ValueError):
        st = {"factor": 1.05}
    try:
        turn(st)
    finally:
        STATE.write_text(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
