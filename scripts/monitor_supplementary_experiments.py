#!/usr/bin/env python3
"""Monitor matched-weight and seed experiments, then refresh the final handoff."""

from __future__ import annotations

import datetime
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.monitor_revision_experiments import allowed_gpus, gpu_processes, is_revision_evaluation, max_jobs_per_gpu, output_active
from scripts.run_remaining_evaluations import PYTHON, task_command

STATE = ROOT / "runs/supplementary_monitor"
LOGS = STATE / "logs"
MODELS = ("regflow_full_seed20261120_160k", "regflow_full_seed20261121_160k",
          "regflow_full_w010_matched_160k", "regflow_full_w100_matched_160k")
DOMAINS = ("acdc20s", "test", "test242", "vali")


def main() -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    lock = (STATE / "monitor.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Supplementary monitor already running", flush=True)
        return
    marker = ROOT / "final_revision_handoff/manifests/supplementary_complete.json"
    if marker.is_file():
        current = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
        if current.returncode == 0:
            remaining = [line for line in current.stdout.splitlines() if "# regflow_supplementary_monitor" not in line]
            subprocess.run(["crontab", "-"], input="\n".join(remaining) + "\n", text=True, check=True)
        print("Supplementary handoff complete; periodic monitoring removed", flush=True)
        return
    tasks = []
    for domain in DOMAINS:
        for model in MODELS:
            arm = (model, "flow", f"runs/{model}/model.pt", 1, 1)
            out, cmd = task_command(domain, arm)
            tasks.append((arm, out, cmd))
    attempts_path = STATE / "attempts.json"
    attempts = json.loads(attempts_path.read_text()) if attempts_path.is_file() else {}
    active: dict[int, tuple[subprocess.Popen, Path, object, int]] = {}
    last_report = 0.0
    while True:
        for pid, (process, out, stream, gpu) in list(active.items()):
            result = process.poll()
            if result is not None:
                stream.close()
                if result or not (out / "summary.json").is_file():
                    attempts[out.name] = attempts.get(out.name, 0) + 1
                    attempts_path.write_text(json.dumps(attempts, indent=2) + "\n")
                    print(f"FAILED {out.name} exit={result} attempt={attempts[out.name]}", flush=True)
                else:
                    print(f"DONE {out.name} gpu={gpu}", flush=True)
                del active[pid]
        incomplete = [(arm, out, cmd) for arm, out, cmd in tasks if not (out / "summary.json").is_file()]
        if time.time() - last_report >= 1800:
            status = {"checked_at": datetime.datetime.now().astimezone().isoformat(),
                      "training_complete": {model: (ROOT / f"runs/{model}/model.pt").is_file() for model in MODELS},
                      "evaluations_complete": len(tasks) - len(incomplete), "evaluations_total": len(tasks),
                      "active": {str(pid): {"gpu": gpu, "run": out.name} for pid, (_, out, _, gpu) in active.items()},
                      "repeated_failures": {name: count for name, count in attempts.items() if count >= 3}}
            (STATE / "status.json").write_text(json.dumps(status, indent=2) + "\n")
            print(json.dumps(status), flush=True)
            last_report = time.time()
        if not incomplete and not active:
            break
        gpu_pids = gpu_processes()
        for gpu in allowed_gpus():
            existing = gpu_pids.get(gpu, [])
            if any(not is_revision_evaluation(pid) for pid in existing):
                continue
            starting = sum(1 for pid, (_, _, _, active_gpu) in active.items() if active_gpu == gpu and pid not in existing)
            slots = max_jobs_per_gpu() - len(existing) - starting
            for arm, out, cmd in incomplete:
                if slots <= 0:
                    break
                if any(out == item[1] for item in active.values()) or attempts.get(out.name, 0) >= 3 or output_active(out):
                    continue
                if not (ROOT / arm[2]).is_file():
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", REGFLOW_TVL1_WORKERS="4")
                stream = (LOGS / f"{out.name}.log").open("a")
                process = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                active[process.pid] = (process, out, stream, gpu)
                slots -= 1
                print(f"START {out.name} gpu={gpu} pid={process.pid}", flush=True)
        time.sleep(30)
    while not (ROOT / "paper_tables/revision_results/manifest.json").is_file():
        print("Waiting for the initial 80-arm handoff to finish", flush=True)
        time.sleep(30)
    while True:
        available = [gpu for gpu in allowed_gpus() if gpu not in gpu_processes()]
        if available:
            break
        time.sleep(30)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(available[0]), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (STATE / "finalize.log").open("a") as stream:
        result = subprocess.run([PYTHON, "-u", "scripts/finalize_supplementary_experiments.py"], cwd=ROOT, env=env,
                                stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Supplementary finalization failed; see {STATE / 'finalize.log'}")
    print("ALL SUPPLEMENTARY EXPERIMENTS COMPLETE", flush=True)


if __name__ == "__main__":
    main()
