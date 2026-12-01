#!/usr/bin/env python3
"""Run ACDC20s eight-sample dispersion after v2 four-domain evaluations."""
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
        dest = OUT / ('v2_k8_acdc20s_' + label)
        if (dest / 'summary.json').exists(): continue
        if dest.exists(): raise RuntimeError(f'incomplete output: {dest}')
        while True:
            inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                                  '--format=csv,noheader,nounits'], text=True)
            print(inventory, flush=True)
            free = {int(a): int(b) for a, b in (line.split(',') for line in inventory.splitlines())}
            if free[gpu] > 10000: break
            time.sleep(30)
        args = [PY, '-u', 'eval/eval_uncertainty_k8.py', '--kind', 'v2', '--checkpoint', str(model),
                '--eta', str(eta), '--acdc-dir', 'data/acdc_noleak', '--list', 'data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt',
                '--k-samples', '8', '--B', '100000', '--seed', '20261119', '--out', str(dest),
                '--label', label, '--device', 'cuda']
        with (OUT / ('v2_k8_acdc20s_' + label + '.log')).open('a') as log:
            subprocess.run(args, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    # Two K=8 jobs can run early on GPUs 2 and 3 while multicoil v2 uses GPU 0.
    # Wait for both receipts so this pool never duplicates their output paths.
    while not all((OUT / ('v2_k8_acdc20s_' + label) / 'summary.json').exists()
                  for label in ('selected_seed20261119', 'seed20261120', 'seed20261121', 'flow_only')):
        time.sleep(30)
    selection = OUT / 'v2_vali_selection.json'
    while not selection.exists(): time.sleep(30)
    selected = json.loads(selection.read_text())['selected']
    models = [('selected_seed20261119', Path(selected['checkpoint']))]
    models += [(label, OUT / ('v2_selected_' + label) / 'model.pt') for label in LABELS]
    while not all((OUT / f'v2_full_{domain}_{label}' / 'summary.json').exists() and
                  (OUT / f'v2_full_reval2_{domain}_{label}' / 'receipt.json').exists()
                  for label, _ in models for domain in ('vali', 'test', 'acdc20s', 'test242')):
        time.sleep(30)
    pending = [(label, path) for label, path in models if not (OUT / ('v2_k8_acdc20s_' + label) / 'summary.json').exists()]
    run_dynamic((2, 3), pending, lambda gpu, task: worker(gpu, [task], selected['eta']))
    print('v2 ACDC20s K=8 complete; edge bridge and multicoil remain.', flush=True)


if __name__ == '__main__':
    main()
