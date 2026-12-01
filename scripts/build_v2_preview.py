#!/usr/bin/env python3
"""Summarize completed v2 four-domain evaluations without filling missing data."""
import csv
import json
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'runs_v6_media'
LABELS = ('selected_seed20261119', 'seed20261120', 'seed20261121', 'flow_only',
          'iid_noise', 'no_stop_grad', 'open_hh', 'det_residual')
DOMAINS = ('vali', 'test', 'acdc20s', 'test242')


def main():
    while not all((OUT / f'v2_full_{domain}_{label}' / 'summary.json').exists() and
                  (OUT / f'v2_full_reval2_{domain}_{label}' / 'receipt.json').exists()
                  for label in LABELS for domain in DOMAINS):
        time.sleep(30)
    rows = []
    for label in LABELS:
        for domain in DOMAINS:
            summary = json.loads((OUT / f'v2_full_{domain}_{label}' / 'summary.json').read_text())
            rdir = OUT / f'v2_full_reval2_{domain}_{label}'
            receipt = json.loads((rdir / 'receipt.json').read_text())
            if not receipt['complete']: raise ValueError(f'incomplete {rdir}')
            with (rdir / 'per_patient.csv').open() as stream:
                patients = list(csv.DictReader(stream))
            fields = ('reval2_dvf_epe_roi', 'reval2_strain_rad_mae', 'r_E', 'ols_a', 'pearson_r',
                      'coherent_r2', 'uncentered_r2', 'residual_energy_ratio', 'roi_r_E', 'roi_ols_a',
                      'roi_pearson_r', 'roi_coherent_r2', 'roi_uncentered_r2', 'roi_residual_energy_ratio')
            row = {'arm': label, 'domain': domain, 'n_cines': receipt['n_cines'],
                   'n_patients_or_clusters': receipt['n_patients_or_clusters']}
            for key, value in summary.get('patient_mean', {}).items(): row['mean_' + key] = value
            for key, value in summary.get('cardiac_volume_mean', {}).items(): row['volume_' + key] = value
            for key in fields:
                vals = [float(p[key]) for p in patients if key in p and np.isfinite(float(p[key]))]
                if vals: row[key] = float(np.mean(vals))
            rows.append(row)
    columns = sorted({key for row in rows for key in row} - {'arm', 'domain'})
    path = ROOT / 'final_media_handoff_v6/tables/v2_four_domains_preview.csv'
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('x', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=['arm', 'domain'] + columns)
        writer.writeheader(); writer.writerows(rows)
    print(f'Wrote {len(rows)} actual evaluated arm/domain rows to {path}', flush=True)


if __name__ == '__main__': main()
