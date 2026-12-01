#!/usr/bin/env python3
"""Prepare measured patient-equal exploratory v2 ablation contrasts.

This is a partial exploratory family, not the full gatekeeping specification.
"""
import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'final_media_handoff_v6/stats/v2_ablation_inputs'
LABELS = ('selected_seed20261119', 'flow_only', 'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')
DOMAINS = ('vali', 'test', 'acdc20s', 'test242')
METRICS = ('psnr', 'E_ratio', 'abs_log_E_ratio', 'reval_dvf_epe_roi',
           'reval2_dvf_epe_roi', 'ols_a', 'pearson_r', 'coherent_r2', 'residual_energy_ratio',
           'abs_PER_err_pct', 'abs_ef_curve_err_pp', 'dice_myo', 'abs_lvef_err_vs_gt_pp')


def load(domain, label):
    folder = ROOT / f'runs_v6_media/v2_full_{domain}_{label}'
    source = folder / ('per_patient_metrics.csv' if domain == 'acdc20s' else 'per_cine_metrics.csv')
    frame = pd.read_csv(source)
    cols = [c for c in METRICS if c in frame]
    frame = frame[['patient'] + cols].groupby('patient', as_index=False, sort=True).mean(numeric_only=True)
    volume = folder / 'per_patient_volume_metrics.csv'
    if volume.exists():
        more = pd.read_csv(volume)
        cols = [c for c in METRICS if c in more and c not in frame]
        if cols:
            frame = frame.merge(more[['patient'] + cols], on='patient', validate='one_to_one')
    reg = pd.read_csv(ROOT / f'runs_v6_media/v2_full_reval2_{domain}_{label}/per_patient.csv')
    cols = [c for c in METRICS if c in reg and c not in frame]
    return frame.merge(reg[['patient'] + cols], on='patient', validate='one_to_one')


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    specs = []
    for domain in DOMAINS:
        frames = {label: load(domain, label) for label in LABELS}
        ids = set(frames[LABELS[0]].patient)
        for label, frame in frames.items():
            if set(frame.patient) != ids:
                raise ValueError(f'{domain}/{label}: patient set mismatch')
            frame.to_csv(OUT / f'{domain}_{label}.csv', index=False, float_format='%.17g')
        base = frames[LABELS[0]]
        for label in LABELS[1:]:
            comparison = frames[label]
            for metric in METRICS:
                if metric not in base or metric not in comparison:
                    continue
                if not (np.isfinite(base[metric]).all() and np.isfinite(comparison[metric]).all()):
                    continue
                specs.append(dict(domain=domain, family='exploratory', name=f'selected_vs_{label}:{metric}',
                    left_csv=str(OUT / f'{domain}_{LABELS[0]}.csv'), right_csv=str(OUT / f'{domain}_{label}.csv'),
                    left_metric=metric, right_metric=metric, patient_column='patient'))
    path = ROOT / 'final_media_handoff_v6/stats/v2_ablation_contrast_spec.partial.json'
    path.write_text(json.dumps(specs, indent=2) + '\n')
    print(f'{len(specs)} exploratory contrasts written to {path}; not a complete statistical plan')


if __name__ == '__main__':
    main()
