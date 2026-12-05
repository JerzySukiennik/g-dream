#!/usr/bin/env python3
"""Run G-Dream's generator training unattended: Kaggle sessions one after another, each resuming the last checkpoint, on whichever of the two accounts has GPU quota; adapted from Fajfuzzy's chain.

Every turn asks Kaggle what exists and derives the next move. The state file starts with the session that made the
first checkpoint (the pipeline kernel BASE), so the chain only ever resumes. Once BASE is finished the clip packs it
did not see are tokenized with its tokenizer in the kernel EXTRA, and the generator sessions train on both corpora.
The corpus lives on the second account as kernel outputs; before the first session on the main account it is copied
there as a private dataset, and a checkpoint that has to cross accounts travels the same way. The main account is
shared with Dream, so the chain takes at most MAIN_BUDGET hours a week from it. A session that Kaggle leaves in the
queue is deleted and pushed again, at once by push.start and after QUEUE_PATIENCE seconds by a later turn.

    python tools/chain.py --once --state state/state.json     one turn (GitHub Actions)
    python tools/chain.py --once --dry                        say what the turn would do, push and upload nothing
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
BASE = "gdream-run-1"
EXTRA = "gdream-tok-2"
PACKS = ["gdream-prep-pe-2", "gdream-prep-pe-3", "gdream-prep-pe-4", "gdream-prep-pika-0", "gdream-prep-pika-1",
         "gdream-prep-pika-2", "gdream-prep-pika-3"]
PREFIX = "gdream-mg-s"
MAX_STEPS = 200000
MAIN_BUDGET = 15.0
SESSION_CAP = 11.0
SETUP_MARGIN = 0.5
MIN_USEFUL = 0.8
MAX_FAILS = 3
QUEUE_PATIENCE = 1200
SETTLE = 240
WORKING = ("RUNNING", "QUEUED", "NEW_SCRIPT", "CANCEL_REQUESTED", "UNKNOWN")
BUSY = WORKING + ("ABSENT",)
FAILED = ("ERROR", "CANCEL_ACKNOWLEDGED")
TMP = REPO / "Niepotrzebne/chain-tmp"
STATE = REPO / "Niepotrzebne/chain-state/state.json"
DRY = False


def log(msg):
    line = f"[{datetime.now():%F %H:%M}] {msg}"
    print(line, flush=True)
    if not DRY:
        with (STATE.parent / "chain.log").open("a") as f:
            f.write(line + "\n")


def token(account):
    acc = ACCOUNTS[account]
    return (os.environ.get(acc["env"]) or acc["file"].read_text()).strip()


def ref(account, name):
    return f"{ACCOUNTS[account]['user']}/{name}"


def kaggle(account, *args, timeout=900):
    env = {**os.environ, "KAGGLE_API_TOKEN": token(account)}
    try:
        r = subprocess.run(KAGGLE + list(args), capture_output=True, text=True, timeout=timeout, env=env)
        return (r.stdout or "") + (r.stderr or "")
    except subprocess.TimeoutExpired:
        return "TIMEOUT"


def status(account, name):
    return push.state(token(account), ref(account, name))


def delete(account, name):
    if not DRY:
        kaggle(account, "kernels", "delete", ref(account, name), "-y")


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
    kaggle(account, "kernels", "output", ref(account, name), "-p", str(dest), "--file-pattern", pattern, timeout=3600)
    return dest


def progress(account, name, st):
    key = f"{account}/{name}"
    if key in st.setdefault("steps", {}):
        return st["steps"][key], st.setdefault("vals", {}).get(key, [])
    path = next(fetch(account, name, r"(^|/)log\.jsonl$", TMP / "log").rglob("log.jsonl"), None)
    if not path:
        return None, []
    step, vals = 0, []
    for line in path.read_text().splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        step = max(step, row.get("step", 0))
        if "val" in row:
            vals.append(row["val"])
    st["steps"][key] = step
    st.setdefault("vals", {})[key] = vals[:1] + vals[-1:] if len(vals) > 1 else []
    log(f"{key} ended at step {step}/{MAX_STEPS}" + (f", validation loss {vals[0]} -> {vals[-1]}" if len(vals) > 1 else ""))
    return step, st["vals"][key]


def dataset_ready(account, slug):
    return "ready" in kaggle(account, "datasets", "status", ref(account, slug)).lower()


def upload(account, slug, folder, note):
    if DRY:
        log(f"dry: would upload {folder} as the dataset {ref(account, slug)}")
        return
    (folder / "dataset-metadata.json").write_text(json.dumps(
        {"id": ref(account, slug), "title": slug, "licenses": [{"name": "CC-BY-NC-SA-4.0"}]}))
    args = ["datasets", "version", "-p", str(folder), "-m", note, "-q"] if dataset_ready(account, slug) else \
           ["datasets", "create", "-p", str(folder), "-q"]
    out = kaggle(account, *args, timeout=7200)
    log(f"dataset {ref(account, slug)}: {out.strip().splitlines()[-1] if out.strip() else '(no output)'}")


def write_kernel(account, name, driver, overrides, sources):
    user = ACCOUNTS[account]["user"]
    sources = list(dict.fromkeys(sources))
    out = REPO / "Niepotrzebne" / f"kernel-{name}"
    out.mkdir(parents=True, exist_ok=True)
    (out / "kernel.py").write_text(push.build(driver, name, overrides), encoding="utf-8")
    (out / "kernel-metadata.json").write_text(json.dumps({
        "id": f"{user}/{name}", "title": name, "code_file": "kernel.py", "language": "python", "kernel_type": "script",
        "is_private": True, "enable_gpu": True, "enable_internet": True, "machine_shape": "NvidiaTeslaT4",
        "dataset_sources": [f"{user}/{s}" for kind, s in sources if kind == "dataset"], "competition_sources": [],
        "kernel_sources": [f"{user}/{s}" for kind, s in sources if kind == "kernel"], "model_sources": []}, indent=2))
    return out


def launch(account, name, driver, overrides, sources, note):
    out = write_kernel(account, name, driver, overrides, sources)
    listed = ", ".join(s for _, s in dict.fromkeys(sources))
    if DRY:
        log(f"dry: would push {ref(account, name)} ({note}) with {listed}")
        return False
    log(f"launching {ref(account, name)} ({note}) with {listed}")
    return push.start(token(account), ref(account, name), out, say=log)


def extra_corpus(st):
    if st.get("extra") in ("done", "skipped"):
        return True
    now = status(HOME, EXTRA)
    if now == "COMPLETE":
        st["extra"] = "done"
        log(f"{EXTRA} is finished, the corpus is {BASE} + {EXTRA}")
        return True
    if now in FAILED:
        st["extra"] = "skipped"
        log(f"{EXTRA} failed, training on the corpus of {BASE} alone")
        return True
    if now == "QUEUED" and time.time() - st.get("extra_ts", time.time()) > QUEUE_PATIENCE:
        delete(HOME, EXTRA)
        log(f"{EXTRA} sat in the queue too long, pushing it again")
        return False
    if now != "ABSENT":
        print(f"busy: {EXTRA} {now}", flush=True)
        return False
    states = {p: status(HOME, p) for p in PACKS}
    if any(s in WORKING for s in states.values()):
        print(f"waiting for the clip packs: {states}", flush=True)
        return False
    ready = [p for p, s in states.items() if s == "COMPLETE"]
    if not ready:
        st["extra"] = "skipped"
        log("none of the extra clip packs finished, training on the first corpus alone")
        return True
    if launch(HOME, EXTRA, "tok", {}, [("kernel", BASE)] + [("kernel", p) for p in ready], f"{len(ready)} packs"):
        st["extra_ts"] = time.time()
    return False


def corpus_kernels(st):
    return [BASE] + ([EXTRA] if st.get("extra") == "done" else [])


def ensure_corpus(account, st):
    kernels = corpus_kernels(st)
    if account == HOME:
        return [("kernel", k) for k in kernels]
    key = f"{account}:{'+'.join(kernels)}"
    if st.get("corpus_on") != key:
        dest = TMP / "corpus"
        shutil.rmtree(dest, ignore_errors=True)
        dest.mkdir(parents=True)
        for k in kernels:
            part = fetch(HOME, k, r"(gdtok-.*|corpus\.json|text\.json|vqvae\.pt)$", TMP / "part")
            for f in part.rglob("*"):
                if f.is_file():
                    target = dest / (f.name if f.name in ("text.json", "vqvae.pt") or f.name.startswith("gdtok-") else f"{k}-{f.name}")
                    shutil.move(str(f), str(target))
        merged = [json.loads(p.read_text()) for p in dest.glob("*-corpus.json")]
        if len(merged) != len(kernels) or not any(dest.glob("gdtok-*_video.npy")) or not (dest / "vqvae.pt").exists():
            log("corpus download came back incomplete")
            return None
        for p in dest.glob("*-corpus.json"):
            p.unlink()
        (dest / "corpus.json").write_text(json.dumps({"clips": sum(m["clips"] for m in merged), "vq_step": merged[0]["vq_step"]}))
        upload(account, "gdream-corpus", dest, "corpus")
        if not DRY:
            st["corpus_on"], st["corpus_at"] = key, time.time()
        return None
    if time.time() - st.get("corpus_at", 0) < SETTLE or not dataset_ready(account, "gdream-corpus"):
        return None
    return [("dataset", "gdream-corpus")]


def ensure_checkpoint(account, prev, st):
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
        if not DRY:
            st["moved"], st["moved_at"] = key, time.time()
        return None
    if time.time() - st.get("moved_at", 0) < SETTLE or not dataset_ready(account, "gdream-ckpt"):
        return None
    return [("dataset", "gdream-ckpt")]


def halt(text):
    log(f"STOP: {text}")
    if not DRY:
        (STATE.parent / "STOP").write_text(text + "\n")


def turn(st):
    stop, done = STATE.parent / "STOP", STATE.parent / "DONE"
    if stop.exists() or done.exists():
        return
    sessions = st.setdefault("sessions", [])
    for s in sessions:
        if s.get("status") not in ("COMPLETE",) + FAILED:
            s["status"] = status(s["account"], s["name"])
    if not sessions:
        print(f"the state has no first session ({BASE}) to resume from", flush=True)
        return
    last = sessions[-1]
    if last["status"] == "QUEUED" and "ts" in last and time.time() - last["ts"] > QUEUE_PATIENCE:
        delete(last["account"], last["name"])
        log(f"{last['name']} sat in the queue for {(time.time() - last['ts']) / 60:.0f} min, pushing it again")
        sessions.pop()
        last = sessions[-1]
    if last["status"] in BUSY:
        print(f"busy: {last['name']} {last['status']}", flush=True)
        return
    good = [s for s in sessions if s["status"] == "COMPLETE"]
    if not good:
        halt(f"{last['name']} ended with {last['status']} and there is no checkpoint to resume")
        return
    prev = good[-1]
    step, vals = progress(prev["account"], prev["name"], st)
    if step is None:
        print(f"no training log in the output of {prev['name']} yet", flush=True)
        return
    if not prev.get("counted"):
        prev["counted"] = True
        if prev["account"] == "main":
            st["main_used"] = st.get("main_used", 0.0) + prev["hours"] + 0.3
    if step >= MAX_STEPS:
        log(f"training finished in {prev['name']}")
        if not DRY:
            done.write_text(f"{prev['account']}/{prev['name']} step {step}\n")
        return
    if len(vals) == 2 and vals[1] >= vals[0]:
        halt(f"validation loss went {vals[0]} -> {vals[1]} by {prev['name']}, the generator is not learning")
        return
    if len(good) >= 2 and step <= (progress(good[-2]["account"], good[-2]["name"], st)[0] or 0):
        halt(f"{prev['name']} did not advance past {good[-2]['name']}")
        return
    fails = 0
    for s in reversed(sessions):
        if s["status"] not in FAILED:
            break
        fails += 1
    if fails >= MAX_FAILS:
        halt(f"{fails} failed sessions in a row")
        return
    if not extra_corpus(st):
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
        overrides = {"SESSION_HOURS": hours, "STEPS": MAX_STEPS, "EXPECT_RESUME": True}
        if launch(account, name, "mg", overrides, corpus + ckpt, f"{hours} h from step {step}"):
            sessions.append({"name": name, "account": account, "hours": hours, "status": "QUEUED", "ts": time.time()})
        return
    if st.get("idle") != len(sessions):
        st["idle"] = len(sessions)
        log("no GPU quota left on either account, waiting for the weekly refresh")


def main():
    global STATE, DRY
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--dry", action="store_true", help="decide and report, push and upload nothing, leave the state file alone")
    ap.add_argument("--state", type=Path, default=STATE)
    a = ap.parse_args()
    STATE, DRY = a.state, a.dry
    STATE.parent.mkdir(parents=True, exist_ok=True)
    try:
        st = json.loads(STATE.read_text())
    except (OSError, ValueError):
        st = {"factor": 1.05}
    try:
        turn(st)
    finally:
        if not DRY:
            STATE.write_text(json.dumps(st, indent=1))


if __name__ == "__main__":
    main()
