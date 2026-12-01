#!/usr/bin/env python3
"""Train native multicoil baseline representatives after mc registration/codec."""
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
PY = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
SPECS = [('swinir_mc', 'swinir', 40000, 8, 0.), ('basicvsr_pp_mc', 'basicvsr_pp', 26667, 1, 0.),
         ('i2sb_mc', 'i2sb', 40000, 8, 0.), ('basicvsr_pp_diffeo_mc_w010', 'basicvsr_pp', 26667, 1, .1),
         ('basicvsr_pp_diffeo_mc_w050', 'basicvsr_pp', 26667, 1, .5)]


def worker(gpu, jobs):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    for name, model, steps, batch, weight in jobs:
        dest = OUT / name
        if (dest / 'model.pt').exists() and (dest / 'training_summary.json').exists(): continue
        if dest.exists(): raise RuntimeError(f'incomplete output: {dest}')
        while True:
            inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                                  '--format=csv,noheader,nounits'], text=True)
            print(inventory, flush=True)
            free = {int(a): int(b) for a, b in (line.split(',') for line in inventory.splitlines())}
            if free[gpu] > 10000: break
            time.sleep(30)
        cmd = [PY, '-u', 'baselines/train_baseline.py', '--model', model, '--mc-ky4',
               '--data-root', 'data/cmrx_multicoil_ky4', '--list', 'data/splits/TRAIN.txt',
               '--out', str(dest), '--steps', str(steps), '--batch-size', str(batch), '--seed', '20261119',
               '--device', 'cuda']
        if weight:
            cmd += ['--motion-weight', str(weight), '--motion-pairs', 'all', '--reg-hr', str(OUT / 'reg_hr_mc/reg_hr_frozen.pt')]
        with (OUT / (name + '.log')).open('a') as log:
            subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    # Early baseline jobs may already have completed, but the remaining jobs
    # wait until the v2 GPU evaluation pool has released its cards.
    labels = ('selected_seed20261119', 'seed20261120', 'seed20261121', 'flow_only',
              'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')
    while not all((OUT / ('v2_edge_bridge_' + label) / 'endocardial_sharpness_per_bridge_receipt.json').exists()
                  and (OUT / ('v2_profile_' + label + '.csv')).exists() for label in labels):
        time.sleep(30)
    checks = [('reg_hr_mc', 'reg_hr_frozen.pt'), ('reg_eval1_mc', 'reg_eval.pt'), ('reg_eval2_mc', 'reg_eval2.pt')]
    while not ((OUT / 'codec_mc/codec.pt').exists() and (OUT / 'codec_mc/training_summary.json').exists()
               and all((OUT / label / ckpt).exists() and (OUT / label / 'VALI_METRICS.json').exists()
                       for label, ckpt in checks)):
        time.sleep(30)
    for label, _ in checks:
        metrics = json.loads((OUT / label / 'VALI_METRICS.json').read_text())
        if metrics['warped_ncc2'] <= .85:
            raise ValueError(f'{label} failed VALI registration threshold')
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu, SPECS[gpu::4]) for gpu in range(4)]
        for future in futures: future.result()
    print('Native multicoil baseline training complete; flow models, evaluation and audit remain.', flush=True)


if __name__ == '__main__':
    main()
