#!/usr/bin/env python3
"""After eight scans finish, evaluate VALI candidates and lock a documented selection."""
import concurrent.futures
import csv
import json
import math
import os
import subprocess
import time
from pathlib import Path
from queue_v2_corrected_sweep import ready

ROOT = Path(__file__).resolve().parents[1]
PYTHON = '/home/shiquantao/miniconda3/envs/stadnet/bin/python'
DATA = '/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr'
REG = 'runs/indep_eval_reg_v3/reg_eval.pt'
BASE = ROOT / 'runs/eval_vali_baseline_basicvsr_pp/summary.json'
DEST = ROOT / 'runs_v6_media'
WEIGHTS = ('0.05', '0.15', '0.30', '0.50')
RHOS = ('0.75', '0.85')
ETAS = ('0.30', '0.35', '0.40', '0.45', '0.60', '0.80', '1.00')


def name(w, r):
    return f'v2_w{w.replace(".", "")}_rho{r.replace(".", "")}_seed20261119'


def worker(gpu, tasks):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
               OPENBLAS_NUM_THREADS='1', REGFLOW_TVL1_WORKERS='8')
    for w, rho, eta in tasks:
        model = DEST / name(w, rho) / 'model.pt'
        tag = name(w, rho) + '_eta' + eta.replace('.', '')
        out = DEST / ('v2_vali_' + tag)
        reval = DEST / ('v2_vali_reval2_' + tag)
        with (DEST / ('v2_vali_' + tag + '.log')).open('a') as log:
            if not (out / 'summary.json').exists():
                if out.exists():
                    raise RuntimeError(f'incomplete existing output: {out}')
                ready(gpu)
                subprocess.run([PYTHON, '-u', 'scripts/eval_cine_suite.py', '--kind', 'v2',
                    '--checkpoint', str(model), '--eta', eta, '--data-root', DATA,
                    '--list', 'data/splits/VALI.txt', '--out', str(out), '--label', tag,
                    '--reg-eval', REG, '--device', 'cuda'], cwd=ROOT, env=env, stdout=log,
                    stderr=subprocess.STDOUT, check=True)
            if not (reval / 'receipt.json').exists():
                if reval.exists():
                    raise RuntimeError(f'incomplete existing output: {reval}')
                ready(gpu)
                subprocess.run([PYTHON, '-u', 'scripts/eval_v6_reval2_ols.py', '--kind', 'v2',
                    '--checkpoint', str(model), '--eta', eta, '--domain', 'vali', '--out', str(reval),
                    '--device', 'cuda'], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)


def main():
    os.chdir(ROOT)
    plan = {'selection_data': 'CMRx VALI only', 'candidates': len(WEIGHTS) * len(RHOS) * len(ETAS),
            'eligibility': 'PSNR >= 31.25 dB, abs_log_E_ratio < BasicVSR++ VALI, abs EF error <= BasicVSR++ VALI',
            'ranking': 'minimum sum of ascending ranks for abs_log_E_ratio, R_eval1, R_eval2, absolute PER and absolute EF errors; ties by weight,rho,eta',
            'note': 'Exploratory plan recorded after earlier v5 results; not prospectively preregistered.'}
    (DEST / 'v2_vali_selection_plan.json').write_text(json.dumps(plan, indent=2) + '\n')
    while True:
        if all((DEST / name(w, r) / 'model.pt').exists() and
               (DEST / name(w, r) / 'training_summary.json').exists() for w in WEIGHTS for r in RHOS):
            break
        time.sleep(30)
    tasks = [(w, r, e) for w in WEIGHTS for r in RHOS for e in ETAS]
    gpus = [int(x) for x in os.environ.get('REGFLOW_VALI_GPUS', '0,1,2,3').split(',')]
    if not gpus or len(set(gpus)) != len(gpus) or any(gpu not in range(4) for gpu in gpus):
        raise ValueError('REGFLOW_VALI_GPUS must list distinct physical GPU indices 0..3')
    pending = []
    for w, r, e in tasks:
        tag = name(w, r) + '_eta' + e.replace('.', '')
        if not ((DEST / ('v2_vali_' + tag) / 'summary.json').exists() and
                (DEST / ('v2_vali_reval2_' + tag) / 'receipt.json').exists()):
            pending.append((w, r, e))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(gpus)) as pool:
        jobs = [pool.submit(worker, gpu, pending[i::len(gpus)]) for i, gpu in enumerate(gpus)]
        for job in jobs:
            job.result()
    baseline = json.loads(BASE.read_text())
    if baseline['n_cines'] != 121 or baseline['n_patients'] != 12:
        raise ValueError('unexpected baseline VALI cohort')
    threshold = 31.25
    rows = []
    for w, r, e in tasks:
        tag = name(w, r) + '_eta' + e.replace('.', '')
        result = json.loads((DEST / ('v2_vali_' + tag) / 'summary.json').read_text())
        rdir = DEST / ('v2_vali_reval2_' + tag)
        receipt = json.loads((rdir / 'receipt.json').read_text())
        if (result['n_cines'], result['n_patients'], receipt['n_cines'], receipt['n_patients_or_clusters']) != (121, 12, 121, 12):
            raise ValueError(f'incorrect VALI cohort: {tag}')
        with (rdir / 'per_patient.csv').open() as f:
            values = [float(row['reval2_dvf_epe_roi']) for row in csv.DictReader(f)]
        row = {'weight': float(w), 'rho': float(r), 'eta': float(e), 'checkpoint': str(DEST / name(w, r) / 'model.pt'),
               'psnr': result['patient_mean']['psnr'], 'abs_log_E_ratio': result['patient_mean']['abs_log_E_ratio'],
               'reval1': result['patient_mean']['reval_dvf_epe_roi'], 'reval2': sum(values) / len(values),
               'abs_per': result['cardiac_volume_mean']['abs_PER_err_pct'],
               'abs_ef': result['cardiac_volume_mean']['abs_ef_curve_err_pp']}
        if not all(math.isfinite(row[k]) for k in ('psnr', 'abs_log_E_ratio', 'reval1', 'reval2', 'abs_per', 'abs_ef')):
            raise ValueError(f'nonfinite selection metric: {tag}')
        rows.append(row)
    eligible = [row for row in rows if row['psnr'] >= threshold and
                row['abs_log_E_ratio'] < baseline['patient_mean']['abs_log_E_ratio'] and
                row['abs_ef'] <= baseline['cardiac_volume_mean']['abs_ef_curve_err_pp']]
    if not eligible:
        raise ValueError('No VALI candidate meets all three gates; selection not made')
    for row in eligible:
        row['rank_sum'] = sum(1 + sum(other[key] < row[key] for other in eligible)
                              for key in ('abs_log_E_ratio', 'reval1', 'reval2', 'abs_per', 'abs_ef'))
    selected = min(eligible, key=lambda row: (row['rank_sum'], row['weight'], row['rho'], row['eta']))
    result = {'plan': plan, 'baseline_psnr': baseline['patient_mean']['psnr'], 'psnr_threshold': threshold,
              'selected': selected, 'candidates': rows}
    (DEST / 'v2_vali_selection.json').write_text(json.dumps(result, indent=2) + '\n')
    print('VALI selection complete; seeds, ablations, and external evaluations remain.', flush=True)


if __name__ == '__main__':
    main()
