#!/usr/bin/env python3
"""Fail-closed queue for v6 paired controls; never marks the v6 handoff complete."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
OUT = ROOT / 'runs_v6_media'
STATE = OUT / 'control_queue_status.json'
BRIDGE = ROOT / 'final_media_handoff_v6/diagnostics/endocardial_sharpness_per_bridge.csv'
LOCK = threading.Lock()
status = {'state': 'starting', 'workers': {}, 'note': 'Control queue only; multi-coil experiments and the v6 handoff are not included.'}


def record(**updates):
    with LOCK:
        status.update(updates)
        status['updated_unix'] = time.time()
        tmp = STATE.with_suffix('.tmp')
        tmp.write_text(json.dumps(status, indent=2) + '\n')
        tmp.replace(STATE)


def running_isoreg():
    for proc in Path('/proc').iterdir():
        if not proc.name.isdigit():
            continue
        try:
            cmd = (proc / 'cmdline').read_bytes().replace(b'\0', b' ').decode(errors='replace')
        except (OSError, ProcessLookupError):
            continue
        if 'scripts/train_regflow_sr.py' in cmd and '--arm isoreg_diffeo' in cmd:
            return True
    return False


def worker(gpu, model):
    try:
        for weight in ('0.10', '0.50'):
            name = f'{model}_diffeo_w{int(float(weight)*100):03d}_320kf'
            dest = OUT / name
            if dest.exists():
                if (dest / 'model.pt').is_file() and (dest / 'training_summary.json').is_file():
                    continue
                raise RuntimeError(f'Refusing to reuse incomplete output directory: {dest}')
            while True:
                inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.used,utilization.gpu',
                                                     '--format=csv,noheader,nounits'], text=True)
                available = []
                for line in inventory.splitlines():
                    idx, memory, utilization = (int(value.strip()) for value in line.split(','))
                    if idx in (0, 3) and memory < 2048 and utilization < 10:
                        available.append(idx)
                if available:
                    gpu = available[0]
                    break
                time.sleep(30)
            env = os.environ.copy()
            env.update(CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', REGFLOW_TVL1_WORKERS='8')
            cmd = [PYTHON, '-u', 'baselines/train_baseline.py', '--model', model, '--out', str(dest),
                   '--steps', '40000', '--batch-size', '4', '--motion-weight', weight,
                   '--reg-hr', 'runs/diffeo_reg_hr/reg_hr_frozen.pt', '--seed', '20261119', '--device', 'cuda']
            dest.mkdir(parents=True, exist_ok=False)
            with (dest / 'queue.log').open('x') as log:
                subprocess.run(['nvidia-smi'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
                with LOCK:
                    status['workers'][str(gpu)] = {'model': model, 'weight': weight, 'state': 'running'}
                record()
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not (dest / 'model.pt').is_file() or not (dest / 'training_summary.json').is_file():
                raise RuntimeError(f'Missing completed output: {dest}')
        with LOCK:
            status['workers'][str(gpu)] = {'model': model, 'state': 'complete'}
        record()
    except Exception as exc:
        with LOCK:
            status['workers'][str(gpu)] = {'model': model, 'state': 'failed', 'error': repr(exc)}
        record()


def main():
    os.chdir(ROOT)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit('Start the queue itself with CUDA_VISIBLE_DEVICES empty')
    record(state='waiting_for_isoreg')
    while running_isoreg():
        time.sleep(30)
    for name in ('isoreg_diffeo_w050_160k', 'isoreg_diffeo_w010_160k'):
        run = OUT / name
        if not (run / 'model.pt').is_file() or not (run / 'training_summary.json').is_file():
            record(state='blocked', reason=f'IsoReg training incomplete: {name}')
            return 1
    if not BRIDGE.is_file():
        record(state='blocked', reason=f'Phase A bridge diagnostic is missing: {BRIDGE}')
        return 1
    record(state='running_controls')
    # Serial dispatch avoids two workers claiming the same freshly idle device.
    worker(0, 'swinir')
    if status['workers'].get('0', {}).get('state') == 'failed':
        record(state='failed')
        return 1
    worker(0, 'i2sb')
    if any(v.get('state') != 'complete' for v in status['workers'].values()):
        record(state='failed')
        return 1
    record(state='controls_complete_v6_incomplete', reason='Multi-coil training, evaluations, statistics, manuscript and packaging remain.')
    return 0


if __name__ == '__main__':
    sys.exit(main())
