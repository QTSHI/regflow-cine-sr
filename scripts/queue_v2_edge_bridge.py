#!/usr/bin/env python3
"""Run the endocardial bridge for the selected v2 and each targeted control."""
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path
from v6_gpu_pool import run_dynamic

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
PY = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
LABELS = ('seed20261120', 'seed20261121', 'flow_only', 'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')


def worker(gpu, jobs, eta):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    for label, model in jobs:
        dest = OUT / ('v2_edge_bridge_' + label)
        receipt = dest / 'endocardial_sharpness_per_bridge_receipt.json'
        profile = OUT / ('v2_profile_' + label + '.csv')
        if receipt.exists(): continue
        if dest.exists() and not receipt.exists(): raise RuntimeError(f'incomplete output: {dest}')
        while True:
            inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                                  '--format=csv,noheader,nounits'], text=True)
            print(inventory, flush=True)
            free = {int(a): int(b) for a, b in (line.split(',') for line in inventory.splitlines())}
            if free[gpu] > 10000: break
            time.sleep(30)
        with (OUT / ('v2_edge_bridge_' + label + '.log')).open('a') as log:
            if not receipt.exists():
                cmd = [PY, '-u', 'scripts/run_v6_edge_sharpness_per_bridge.py', '--v2-checkpoint', str(model),
                       '--eta', str(eta), '--out', str(dest), '--device', 'cuda']
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def clean_gpu():
    while True:
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free,utilization.gpu',
            '--format=csv,noheader,nounits'], text=True)
        processes = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
            '--format=csv,noheader,nounits'], text=True)
        print(inventory, processes, flush=True)
        busy = {line.split(',')[0].strip() for line in processes.splitlines() if ',' in line}
        for line in inventory.splitlines():
            index, uuid, free, util = [x.strip() for x in line.split(',')]
            if uuid not in busy and int(free) > 15000 and int(util) < 5:
                return int(index), uuid
        time.sleep(30)


def main():
    selection = OUT / 'v2_vali_selection.json'
    while not selection.exists(): time.sleep(30)
    selected = json.loads(selection.read_text())['selected']
    models = [('selected_seed20261119', Path(selected['checkpoint']))]
    models += [(label, OUT / ('v2_selected_' + label) / 'model.pt') for label in LABELS]
    while not all((OUT / ('v2_k8_acdc20s_' + label) / 'summary.json').exists() for label, _ in models):
        time.sleep(30)
    run_dynamic((2, 3), models, lambda gpu, task: worker(gpu, [task], selected['eta']))
    # Finish the remaining multic oil evaluations before exclusive latency
    # measurements; profiling is serial and waits for an idle physical GPU.
    labels = ('zf', 'bicubic', 'swinir', 'basicvsr_pp', 'basicvsr_pp_w010', 'basicvsr_pp_w050',
              'i2sb', 'flow_base', 'regflow_v1', 'regflow_v2')
    while not all((OUT / f'mc_eval_{d}_{label}/summary.json').exists() and
                  (OUT / f'mc_reval2_{d}_{label}/receipt.json').exists()
                  for d in ('vali', 'test') for label in labels):
        time.sleep(30)
    for label, model in models:
        profile = OUT / ('v2_profile_' + label + '.csv')
        if profile.exists(): continue
        gpu, uuid = clean_gpu()
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        proc = subprocess.Popen([PY, '-u', 'scripts/profile_models.py', '--kind', 'v2', '--checkpoint', str(model),
                                 '--eta', str(selected['eta']), '--out', str(profile), '--device', 'cuda'], cwd=ROOT, env=env)
        conflict = False
        while proc.poll() is None:
            procs = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid',
                                             '--format=csv,noheader,nounits'], text=True)
            for line in procs.splitlines():
                parts = [x.strip() for x in line.split(',')]
                if len(parts) == 2 and parts[0] == uuid and int(parts[1]) != proc.pid:
                    conflict = True
            time.sleep(1)
        if proc.returncode != 0 or conflict:
            if profile.exists(): profile.rename(profile.with_suffix('.contended.csv'))
            raise RuntimeError(f'profile failed or had concurrent GPU compute: {label}')
    print('v2 edge bridge and latency profiles complete; multicoil and final audit remain.', flush=True)


if __name__ == '__main__':
    main()
