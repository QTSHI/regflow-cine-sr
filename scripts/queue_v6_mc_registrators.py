#!/usr/bin/env python3
"""After v2 edge diagnostics, train independent multicoil HR registrators."""
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
PY = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
LABELS = ('selected_seed20261119', 'seed20261120', 'seed20261121', 'flow_only',
          'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')
SPECS = [('reg_hr_mc', 'scripts/train_diffeo_reg.py', 'reg_hr_frozen.pt'),
         ('reg_eval1_mc', 'scripts/train_indep_eval_reg.py', 'reg_eval.pt'),
         ('reg_eval2_mc', 'scripts/train_v6_reval2_mc.py', 'reg_eval2.pt'),
         ('codec_mc', 'scripts/train_v6_codec_mc.py', 'codec.pt')]


def worker(gpu, spec):
    label, script, checkpoint = spec
    dest = OUT / label
    if label == 'codec_mc' and (dest / checkpoint).exists() and (dest / 'training_summary.json').exists():
        return
    if (dest / checkpoint).exists() and (dest / 'VALI_METRICS.json').exists():
        metrics = json.loads((dest / 'VALI_METRICS.json').read_text())
        if metrics['warped_ncc2'] <= .85:
            raise ValueError(f'{label} failed VALI NCC2 > .85: {metrics["warped_ncc2"]}')
        return
    if dest.exists(): raise RuntimeError(f'incomplete output: {dest}')
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    while True:
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                              '--format=csv,noheader,nounits'], text=True)
        print(inventory, flush=True)
        free = {int(a): int(b) for a, b in (line.split(',') for line in inventory.splitlines())}
        if free[gpu] > 10000: break
        time.sleep(30)
    if label == 'codec_mc':
        cmd = [PY, '-u', script, '--data-root', 'data/cmrx_multicoil_ky4', '--list', 'data/splits/TRAIN.txt',
               '--out', str(dest), '--device', 'cuda']
    else:
        cmd = [PY, '-u', script, '--data-root', 'data/cmrx_multicoil_ky4', '--train-list', 'data/splits/TRAIN.txt',
               '--vali-list', 'data/splits/VALI.txt', '--out', str(dest), '--device', 'cuda']
    with (OUT / (label + '.log')).open('a') as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if label == 'codec_mc': return
    metrics = json.loads((dest / 'VALI_METRICS.json').read_text())
    if metrics['warped_ncc2'] <= .85:
        raise ValueError(f'{label} failed VALI NCC2 > .85: {metrics["warped_ncc2"]}')


def main():
    while not all((OUT / ('v2_edge_bridge_' + label) / 'endocardial_sharpness_per_bridge_receipt.json').exists()
                  and (OUT / ('v2_profile_' + label + '.csv')).exists()
                  for label in LABELS):
        time.sleep(30)
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu, spec) for gpu, spec in enumerate(SPECS)]
        for future in futures: future.result()
    print('Multicoil registrators and codec trained; VALI registration gate passed. SR model pipeline remains.', flush=True)


if __name__ == '__main__':
    main()
