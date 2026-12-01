#!/usr/bin/env python3
"""Monitor and resume independent evaluation jobs across available GPUs."""

from __future__ import annotations

import datetime
import fcntl
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_remaining_evaluations import PYTHON, arms, task_command

STATE = ROOT / "runs/revision_monitor"
LOGS = ROOT / "runs/remaining_evaluations_logs"
DOMAINS = ("acdc20s", "test", "test242", "vali")


def allowed_gpus() -> list[int]:
    config = STATE / "config.json"
    values = json.loads(config.read_text()).get("allowed_gpus", [0, 1, 2, 3]) if config.is_file() else [0, 1, 2, 3]
    if not values or any(not isinstance(value, int) or value not in range(4) for value in values):
        raise ValueError("allowed_gpus must be a nonempty list of GPU indices from 0 to 3")
    return list(dict.fromkeys(values))


def max_jobs_per_gpu() -> int:
    config = STATE / "config.json"
    value = json.loads(config.read_text()).get("max_jobs_per_gpu", 1) if config.is_file() else 1
    if not isinstance(value, int) or not 1 <= value <= 8:
        raise ValueError("max_jobs_per_gpu must be an integer between 1 and 8")
    return value


def gpu_processes() -> dict[int, list[int]]:
    gpu_result = subprocess.run(["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True, capture_output=True, check=True)
    indices = {parts[1].strip(): int(parts[0]) for line in gpu_result.stdout.splitlines() if len(parts := line.split(",")) == 2}
    proc_result = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,gpu_uuid", "--format=csv,noheader"], text=True, capture_output=True, check=True)
    processes: dict[int, list[int]] = {}
    for line in proc_result.stdout.splitlines():
        parts = [part.strip() for part in line.split(",")]
        if len(parts) == 2 and parts[1] in indices:
            processes.setdefault(indices[parts[1]], []).append(int(parts[0]))
    return processes


def is_revision_evaluation(pid: int) -> bool:
    try:
        process = Path("/proc") / str(pid)
        arguments = (process / "cmdline").read_bytes().split(b"\0")
        return process.stat().st_uid == os.getuid() and any(
            argument.startswith(str(ROOT / "runs/eval_").encode()) and argument.endswith(b"_indep_nfe1")
            for argument in arguments
        )
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False


def output_active(out: Path) -> bool:
    target = str(out)
    for process in Path("/proc").iterdir():
        if not process.name.isdigit() or int(process.name) == os.getpid():
            continue
        try:
            arguments = (process / "cmdline").read_bytes().split(b"\0")
            if target.encode() in arguments or str(out.relative_to(ROOT)).encode() in arguments:
                return True
        except (FileNotFoundError, PermissionError, ProcessLookupError):
            continue
    return False


def reuse_baseline(domain: str, name: str, out: Path) -> None:
    previous = {"basicvsr_pp_diffeo_w05": "basicvsr_pp_diffeo_w05",
                "basicvsr_pp_diffeo_w025": "basicvsr_pp_diffeo_w025"}
    if domain == "acdc20s":
        previous["baseline_basicvsr_pp"] = "basicvsr_pp"
    if name not in previous or out.exists():
        return
    source = ROOT / "runs" / f"eval_{domain}_{previous[name]}_indep"
    summary = source / "summary.json"
    if summary.is_file():
        metrics = json.loads(summary.read_text()).get("patient_mean", {})
        if "reval_dvf_epe_roi" in metrics and "tvl1_dvf_epe_roi" in metrics:
            shutil.copytree(source, out)
            (out / "reuse_source.json").write_text(json.dumps({"source": str(source)}, indent=2) + "\n")


def main() -> None:
    STATE.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)
    lock = (STATE / "monitor.lock").open("w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("Monitor already running", flush=True)
        return
    if (ROOT / "paper_tables/revision_results/manifest.json").is_file():
        current = subprocess.run(["crontab", "-l"], capture_output=True, text=True)
        if current.returncode == 0:
            remaining = [line for line in current.stdout.splitlines() if "# regflow_revision_monitor" not in line]
            subprocess.run(["crontab", "-"], input="\n".join(remaining) + "\n", text=True, check=True)
        print("Revision manifest already exists; periodic monitoring removed", flush=True)
        return
    tasks = []
    for domain in DOMAINS:
        for arm in arms():
            out, command = task_command(domain, arm)
            reuse_baseline(domain, arm[0], out)
            tasks.append((domain, arm, out, command))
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
        incomplete = [(domain, arm, out, command) for domain, arm, out, command in tasks if not (out / "summary.json").is_file()]
        if time.time() - last_report >= 1800:
            status = {"checked_at": datetime.datetime.now().astimezone().isoformat(), "completed": len(tasks) - len(incomplete),
                      "total": len(tasks), "active": {str(pid): {"gpu": gpu, "run": out.name} for pid, (_, out, _, gpu) in active.items()},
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
            for domain, arm, out, command in incomplete:
                if slots <= 0:
                    break
                if any(out == current[1] for current in active.values()) or attempts.get(out.name, 0) >= 3 or output_active(out):
                    continue
                if arm[1] != "bicubic" and not (ROOT / arm[2]).is_file():
                    continue
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", REGFLOW_TVL1_WORKERS="4")
                stream = (LOGS / f"{out.name}.log").open("a")
                process = subprocess.Popen(command, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
                active[process.pid] = (process, out, stream, gpu)
                slots -= 1
                print(f"START {out.name} gpu={gpu} pid={process.pid}", flush=True)
        time.sleep(30)

    while True:
        available = [gpu for gpu in allowed_gpus() if gpu not in gpu_processes()]
        if available:
            break
        print("Waiting for an allowed GPU to become free before profiling", flush=True)
        time.sleep(30)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(available[0]), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    with (STATE / "profile.log").open("a") as stream:
        profile = subprocess.run([PYTHON, "-u", "scripts/profile_models.py", "--out", "paper_tables/model_resource_ledger.csv"], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if profile.returncode:
        raise RuntimeError(f"Profiling failed with exit code {profile.returncode}; see {STATE / 'profile.log'}")
    env["CUDA_VISIBLE_DEVICES"] = ""
    with (STATE / "collect.log").open("a") as stream:
        result = subprocess.run([PYTHON, "-u", "scripts/collect_revision_results.py"], cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
    if result.returncode:
        raise RuntimeError(f"Collection failed with exit code {result.returncode}; see {STATE / 'collect.log'}")
    (STATE / "status.json").write_text(json.dumps({"checked_at": datetime.datetime.now().astimezone().isoformat(),
                                                  "completed": len(tasks), "total": len(tasks),
                                                  "active": {}, "state": "complete"}, indent=2) + "\n")
    print("ALL COMPLETE: paper_tables/revision_results/manifest.json", flush=True)


if __name__ == "__main__":
    main()
