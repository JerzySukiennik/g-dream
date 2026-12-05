"""Run several commands side by side, one per GPU, each in its own process with its output relayed under its name."""

import os
import subprocess
import sys
import threading


def relay(name, pipe):
    for line in pipe:
        print(f"[{name}] {line.rstrip()}", flush=True)


def run(jobs, gpus):
    codes = {}
    slots = max(gpus, 1)
    names = list(jobs)
    for i in range(0, len(names), slots):
        wave = []
        for k, name in enumerate(names[i: i + slots]):
            env = {**os.environ, "PYTHONUNBUFFERED": "1"}
            if gpus:
                env["CUDA_VISIBLE_DEVICES"] = str(k)
            proc = subprocess.Popen([sys.executable, *jobs[name]], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                    text=True, env=env)
            thread = threading.Thread(target=relay, args=(name, proc.stdout), daemon=True)
            thread.start()
            wave.append((name, proc, thread))
        for name, proc, thread in wave:
            codes[name] = proc.wait()
            thread.join()
            if codes[name]:
                print(f"[{name}] exited with code {codes[name]}", flush=True)
    return codes
