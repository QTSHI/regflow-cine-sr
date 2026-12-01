#!/usr/bin/env python3
"""Evaluate selected v2 and trained controls after the selected-control queue."""
import concurrent.futures
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
PY = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
CMRX = '/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr'
TEST242 = '/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test'
TEST242_LIST = '/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt'
ACDC_LIST = 'data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt'
REG = 'runs/indep_eval_reg_v3/reg_eval.pt'
LABELS = ('seed20261120', 'seed20261121', 'flow_only', 'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')


def gpu_ready(gpu):
    while True:
        result = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                          '--format=csv,noheader,nounits'], text=True)
        print(result, flush=True)
        free = {int(a): int(b) for a, b in (line.split(',') for line in result.splitlines())}
        if free[gpu] > 10000:
            return
        time.sleep(30)


def worker(gpu, jobs, eta):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', REGFLOW_TVL1_WORKERS='8')
    for label, model, domain in jobs:
        dest = OUT / f'v2_full_{domain}_{label}'
        reval = OUT / f'v2_full_reval2_{domain}_{label}'
        with (OUT / f'v2_full_{domain}_{label}.log').open('a') as log:
            if not (dest / 'summary.json').exists():
                if dest.exists(): raise RuntimeError(f'incomplete output: {dest}')
                if domain == 'acdc20s':
                    cmd = [PY, '-u', 'scripts/eval_acdc_suite.py', '--list', ACDC_LIST]
                else:
                    cmd = [PY, '-u', 'scripts/eval_cine_suite.py', '--data-root', TEST242 if domain == 'test242' else CMRX,
                           '--list', TEST242_LIST if domain == 'test242' else f'data/splits/{domain.upper()}.txt']
                    if domain == 'test242': cmd += ['--segmenter', '']
                cmd += ['--kind', 'v2', '--checkpoint', str(model), '--eta', str(eta), '--out', str(dest),
                        '--label', label, '--reg-eval', REG, '--tvl1', '--device', 'cuda']
                gpu_ready(gpu)
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
            if not (reval / 'receipt.json').exists():
                if reval.exists(): raise RuntimeError(f'incomplete output: {reval}')
                cmd = [PY, '-u', 'scripts/eval_v6_reval2_ols.py', '--kind', 'v2', '--checkpoint', str(model),
                       '--eta', str(eta), '--domain', domain, '--out', str(reval), '--device', 'cuda']
                gpu_ready(gpu)
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    # A single early multicoil worker occupies GPU 2 until its full set ends.
    while not (OUT / 'mc_early_eval_complete.txt').exists(): time.sleep(30)
    selection = OUT / 'v2_vali_selection.json'
    while not selection.exists(): time.sleep(30)
    selected = json.loads(selection.read_text())['selected']
    models = [('selected_seed20261119', Path(selected['checkpoint']))]
    models += [(label, OUT / ('v2_selected_' + label) / 'model.pt') for label in LABELS]
    while not all(path.exists() and (path.parent / 'training_summary.json').exists() for _, path in models):
        time.sleep(30)
    tasks = [(label, path, domain) for label, path in models for domain in ('vali', 'test', 'acdc20s', 'test242')]
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(worker, gpu, tasks[gpu::4], selected['eta']) for gpu in range(4)]
        for f in futures: f.result()
    print('Four-domain primary and R_eval2/OLS evaluations complete. Edge bridge, K=8 and multic to be run.', flush=True)


if __name__ == '__main__':
    main()
