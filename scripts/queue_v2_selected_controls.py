#!/usr/bin/env python3
"""Train selected-seed replications and targeted controls after VALI selection."""
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path
from queue_v2_corrected_sweep import ready

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
PYTHON = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'


def worker(gpu, jobs, selected):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    for label, seed, weight, rho, extra in jobs:
        dest = OUT / ('v2_selected_' + label)
        if (dest / 'model.pt').exists() and (dest / 'training_summary.json').exists():
            continue
        if dest.exists():
            raise RuntimeError(f'incomplete or active output: {dest}')
        ready(gpu)
        args = [PYTHON, '-u', 'scripts/train_regflow_v2.py', '--out', str(dest), '--seed', str(seed),
                '--motion-weight', str(weight), '--rho', str(rho), '--device', 'cuda'] + extra
        with (OUT / ('v2_selected_' + label + '.log')).open('a') as log:
            subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    selection = OUT / 'v2_vali_selection.json'
    while not selection.exists():
        time.sleep(30)
    selected = json.loads(selection.read_text())['selected']
    w, rho = selected['weight'], selected['rho']
    jobs = [('seed20261120', 20261120, w, rho, []), ('seed20261121', 20261121, w, rho, []),
            ('flow_only', 20261119, 0., rho, []), ('iid_noise', 20261119, w, 0., []),
            ('no_stop_grad', 20261119, w, rho, ['--no-stop-grad']),
            ('open_hh', 20261119, w, rho, ['--open-hh']),
            ('det_residual', 20261119, w, rho, ['--deterministic'])]
    gpus = [int(x) for x in os.environ.get('REGFLOW_CONTROL_GPUS', '0,1,2,3').split(',')]
    if sorted(gpus) != list(range(4)):
        raise ValueError('REGFLOW_CONTROL_GPUS must be a permutation of 0,1,2,3')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu, jobs[i::4], selected) for i, gpu in enumerate(gpus)]
        for future in futures:
            future.result()
    print('Selected seed and ablation training complete; evaluations remain.', flush=True)


if __name__ == '__main__':
    main()
