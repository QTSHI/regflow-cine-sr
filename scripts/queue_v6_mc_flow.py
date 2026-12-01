#!/usr/bin/env python3
"""Train multicoil latent flow controls once native baseline training finishes."""
import concurrent.futures
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
PY = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
BASELINES = ('swinir_mc', 'basicvsr_pp_mc', 'i2sb_mc', 'basicvsr_pp_diffeo_mc_w010', 'basicvsr_pp_diffeo_mc_w050')


def worker(gpu, arm):
    dest = OUT / (arm + '_mc_ky4')
    if (dest / 'model.pt').exists() and (dest / 'training_summary.json').exists(): return
    if dest.exists(): raise RuntimeError(f'incomplete output: {dest}')
    while True:
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                              '--format=csv,noheader,nounits'], text=True)
        print(inventory, flush=True)
        free = {int(a): int(b) for a, b in (line.split(',') for line in inventory.splitlines())}
        if free[gpu] > 10000: break
        time.sleep(30)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    cmd = [PY, '-u', 'scripts/train_regflow_sr.py', '--arm', arm, '--mc-ky4', '--data-root', 'data/cmrx_multicoil_ky4',
           '--list', 'data/splits/TRAIN.txt', '--codec', str(OUT / 'codec_mc/codec.pt'), '--out', str(dest),
           '--steps', '160000', '--batch-size', '2', '--seed', '20261119', '--device', 'cuda']
    if arm == 'regflow_full': cmd += ['--reg-hr', str(OUT / 'reg_hr_mc/reg_hr_frozen.pt'), '--motion-weight', '0.50']
    with (OUT / (arm + '_mc_ky4.log')).open('a') as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    while not all((OUT / name / 'model.pt').exists() and (OUT / name / 'training_summary.json').exists()
                  for name in BASELINES):
        time.sleep(30)
    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        futures = [pool.submit(worker, gpu, arm) for gpu, arm in ((1, 'flow_base'), (2, 'regflow_full'))]
        for f in futures: f.result()
    print('Multicoil latent flow training complete; multicoil evaluation remains.', flush=True)


if __name__ == '__main__':
    main()
