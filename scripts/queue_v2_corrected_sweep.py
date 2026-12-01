#!/usr/bin/env python3
"""Train the corrected v2 grid after the documented Flow-Only VALI gate."""
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
PY = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'


def ready(gpu):
    while True:
        info = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
        print(info, flush=True)
        rows = [line.split(',') for line in info.splitlines()]
        _, uuid, free = next((int(i), u.strip(), int(m)) for i, u, m in rows if int(i) == gpu)
        jobs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
        occupied = False
        for line in jobs.splitlines():
            parts = line.split(',')
            if len(parts) != 2 or parts[0].strip() != uuid:
                continue
            pid = parts[1].strip()
            try:
                cwd = Path(f'/proc/{pid}/cwd').resolve(strict=True)
                args = Path(f'/proc/{pid}/cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
                occupied |= cwd == ROOT and any(x in args for x in ('train_', 'eval_', 'profile_models'))
            except (FileNotFoundError, PermissionError):
                continue
        if free > 10000 and not occupied:
            return
        time.sleep(30)


def worker(gpu, jobs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    for w, rho in jobs:
        name = f'v2_w{w.replace(".", "")}_rho{rho.replace(".", "")}_seed20261119'
        dest = OUT / name
        if (dest / 'model.pt').exists() and (dest / 'training_summary.json').exists():
            continue
        if dest.exists():
            raise RuntimeError(f'incomplete output: {dest}')
        ready(gpu)
        with (OUT / (name + '.log')).open('a') as log:
            subprocess.run([PY, '-u', 'scripts/train_regflow_v2.py', '--out', str(dest), '--motion-weight', w,
                            '--rho', rho, '--seed', '20261119', '--device', 'cuda'], cwd=ROOT,
                           env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    receipt = OUT / 'v2_flow_gate_receipt.json'
    while not receipt.exists():
        time.sleep(30)
    if not json.loads(receipt.read_text())['passed']:
        raise RuntimeError('Flow-Only VALI gate failed; sweep not started')
    tasks = [(w, r) for w in ('0.05', '0.15', '0.30', '0.50') for r in ('0.75', '0.85')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu, tasks[gpu::4]) for gpu in range(4)]
        for future in futures:
            future.result()
    for gpu in range(4):
        ready(gpu)
    subprocess.run([PY, '-u', 'scripts/queue_v2_vali_selection.py'], cwd=ROOT, check=True)


if __name__ == '__main__':
    main()
