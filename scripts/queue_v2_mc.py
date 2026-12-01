#!/usr/bin/env python3
"""Train multicoil v2 after all native baseline trainers finish."""
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
PY = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
BASELINES = ('swinir_mc', 'basicvsr_pp_mc', 'i2sb_mc', 'basicvsr_pp_diffeo_mc_w010', 'basicvsr_pp_diffeo_mc_w050')


def main():
    selection = OUT / 'v2_vali_selection.json'
    labels = ('selected_seed20261119', 'seed20261120', 'seed20261121', 'flow_only',
              'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')
    # The v2 four-domain, K=8 and edge workers use all four GPUs. Do not
    # overlap this job with them just because the card has enough memory.
    while not all((OUT / ('v2_edge_bridge_' + label) / 'endocardial_sharpness_per_bridge_receipt.json').exists()
                  and (OUT / ('v2_profile_' + label + '.csv')).exists() for label in labels):
        time.sleep(30)
    while not selection.exists() or not all((OUT / name / 'model.pt').exists() and
            (OUT / name / 'training_summary.json').exists() for name in BASELINES):
        time.sleep(30)
    selected = json.loads(selection.read_text())['selected']
    dest = OUT / 'regflow_v2_mc_ky4'
    if (dest / 'model.pt').exists() and (dest / 'training_summary.json').exists(): return
    if dest.exists(): raise RuntimeError(f'incomplete output: {dest}')
    while True:
        inventory = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                              '--format=csv,noheader,nounits'], text=True)
        print(inventory, flush=True)
        free = {int(a): int(b) for a, b in (line.split(',') for line in inventory.splitlines())}
        if free[0] > 10000: break
        time.sleep(30)
    env = dict(os.environ, CUDA_VISIBLE_DEVICES='0', OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
    cmd = [PY, '-u', 'scripts/train_regflow_v2.py', '--mc-ky4', '--data-root', 'data/cmrx_multicoil_ky4',
           '--list', 'data/splits/TRAIN.txt', '--backbone', str(OUT / 'basicvsr_pp_mc/model.pt'),
           '--reg-hr', str(OUT / 'reg_hr_mc/reg_hr_frozen.pt'), '--motion-weight', str(selected['weight']),
           '--rho', str(selected['rho']), '--out', str(dest), '--device', 'cuda']
    with (OUT / 'regflow_v2_mc_ky4.log').open('a') as log:
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    print('Multicoil v2 training complete; evaluation and remaining flow models remain.', flush=True)


if __name__ == '__main__':
    main()
