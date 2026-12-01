#!/usr/bin/env python3
"""Evaluate native multicoil representatives on VALI and TEST."""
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
MODELS = [('zf', 'zf', None), ('bicubic', 'bicubic', None),
          ('swinir', 'baseline', 'swinir_mc'), ('basicvsr_pp', 'baseline', 'basicvsr_pp_mc'),
          ('basicvsr_pp_w010', 'baseline', 'basicvsr_pp_diffeo_mc_w010'),
          ('basicvsr_pp_w050', 'baseline', 'basicvsr_pp_diffeo_mc_w050'),
          ('i2sb', 'baseline', 'i2sb_mc'), ('flow_base', 'flow', 'flow_base_mc_ky4'),
          ('regflow_v1', 'flow', 'regflow_full_mc_ky4'), ('regflow_v2', 'v2', 'regflow_v2_mc_ky4')]


def worker(gpu, jobs, eta):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', REGFLOW_TVL1_WORKERS='8')
    for name, kind, directory, domain in jobs:
        dest = OUT / f'mc_eval_{domain}_{name}'
        reval = OUT / f'mc_reval2_{domain}_{name}'
        ckpt = OUT / directory / 'model.pt' if directory else None
        for output, is_reval in ((dest, False), (reval, True)):
            done = output / ('receipt.json' if is_reval else 'summary.json')
            if done.exists(): continue
            if output.exists(): raise RuntimeError(f'incomplete output: {output}')
            while True:
                inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                                      '--format=csv,noheader,nounits'], text=True)
                print(inventory, flush=True)
                free = {int(a): int(b) for a, b in (line.split(',') for line in inventory.splitlines())}
                if free[gpu] > 10000: break
                time.sleep(30)
            if is_reval:
                cmd = [PY, '-u', 'scripts/eval_v6_reval2_ols.py', '--mc-ky4', '--kind', kind,
                       '--reg-eval2', str(OUT / 'reg_eval2_mc/reg_eval2.pt'), '--domain', domain,
                       '--out', str(output), '--device', 'cuda']
            else:
                cmd = [PY, '-u', 'scripts/eval_cine_suite.py', '--mc-ky4', '--data-root', 'data/cmrx_multicoil_ky4',
                       '--list', f'data/splits/{domain.upper()}.txt', '--out', str(output), '--label', name,
                       '--reg-hr', str(OUT / 'reg_hr_mc/reg_hr_frozen.pt'), '--reg-eval', str(OUT / 'reg_eval1_mc/reg_eval.pt'),
                       '--tvl1', '--device', 'cuda']
                if kind == 'zf': cmd += ['--zf-only']
                elif kind == 'bicubic': cmd += ['--bicubic-only']
                else: cmd += ['--kind', kind]
            if ckpt: cmd += ['--checkpoint', str(ckpt)]
            if name == 'i2sb': cmd += ['--nfe', '4']
            if kind == 'v2': cmd += ['--eta', str(eta)]
            with (OUT / f'mc_eval_{domain}_{name}.log').open('a') as log:
                subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    labels = ('selected_seed20261119', 'seed20261120', 'seed20261121', 'flow_only',
              'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')
    while not all((OUT / ('v2_edge_bridge_' + label) / 'endocardial_sharpness_per_bridge_receipt.json').exists()
                  for label in labels):
        time.sleep(30)
    while not all(directory is None or ((OUT / directory / 'model.pt').exists() and
                   (OUT / directory / 'training_summary.json').exists()) for _, _, directory in MODELS):
        time.sleep(30)
    selected = json.loads((OUT / 'v2_vali_selection.json').read_text())['selected']
    jobs = [(name, kind, directory, domain) for name, kind, directory in MODELS for domain in ('vali', 'test')]
    run_dynamic((2, 3), jobs, lambda gpu, task: worker(gpu, [task], selected['eta']))
    print('Multicoil primary and R_eval2/OLS evaluations complete; audits and synthesis remain.', flush=True)


if __name__ == '__main__':
    main()
