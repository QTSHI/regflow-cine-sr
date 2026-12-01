#!/usr/bin/env python3
"""Paired patient bootstrap with domain-wise Holm and exploratory BH correction.

Contrasts are supplied explicitly as JSON; this script does not designate hypotheses.
Each contrast specifies domain, family (primary/exploratory), name, left_csv,
right_csv, left_metric, right_metric, and optional patient_column (default patient).
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


def read_values(path, patient_col, metric):
    with Path(path).open(newline='') as stream:
        rows = list(csv.DictReader(stream))
    values = {}
    for row in rows:
        patient = row[patient_col]
        if patient in values: raise ValueError(f'duplicate patient {patient} in {path}')
        value = float(row[metric])
        if not np.isfinite(value): raise ValueError(f'nonfinite {metric}: {path} {patient}')
        values[patient] = value
    return values


def holm(p):
    p = np.asarray(p, dtype=float); order = np.argsort(p); adjusted = np.empty_like(p)
    running = 0.
    for rank, idx in enumerate(order):
        running = max(running, min(1., (len(p)-rank)*p[idx])); adjusted[idx] = running
    return adjusted


def bh(p):
    p = np.asarray(p, dtype=float); order = np.argsort(p); adjusted = np.empty_like(p); running = 1.
    for rank in range(len(p)-1, -1, -1):
        idx = order[rank]; running = min(running, p[idx]*len(p)/(rank+1)); adjusted[idx] = running
    return adjusted


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--contrasts', required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--B', type=int, default=100000)
    p.add_argument('--seed', type=int, default=20261116)
    a = p.parse_args()
    if a.B < 1: p.error('B must be positive')
    contrasts = json.loads(Path(a.contrasts).read_text())
    if not contrasts: raise ValueError('no contrasts')
    domains = {c['domain'] for c in contrasts}
    for domain in domains:
        if sum(c['domain'] == domain and c['family'] == 'primary' for c in contrasts) > 12:
            raise ValueError(f'{domain}: primary family exceeds 12')
    rng = np.random.default_rng(a.seed)
    rows = []
    for spec in contrasts:
        if spec['family'] not in ('primary', 'exploratory'): raise ValueError('unknown family')
        col = spec.get('patient_column', 'patient')
        left = read_values(spec['left_csv'], col, spec['left_metric'])
        right = read_values(spec['right_csv'], col, spec['right_metric'])
        if left.keys() != right.keys(): raise ValueError(f'unpaired clusters: {spec["name"]}')
        ids = sorted(left)
        if len(ids) < 2: raise ValueError(f'not enough paired clusters: {spec["name"]}')
        d = np.array([left[i] - right[i] for i in ids], dtype=np.float64)
        observed = float(d.mean()); boot = np.empty(a.B)
        for start in range(0, a.B, 2048):
            end = min(a.B, start + 2048)
            boot[start:end] = d[rng.integers(len(d), size=(end-start, len(d)))].mean(axis=1)
        extreme = int(np.count_nonzero(np.abs(boot-observed) >= abs(observed)))
        rows.append({'domain': spec['domain'], 'family': spec['family'], 'name': spec['name'],
                     'n_clusters': len(ids), 'mean_difference': observed,
                     'ci_low': float(np.quantile(boot, .025)), 'ci_high': float(np.quantile(boot, .975)),
                     'p_raw': (extreme+1)/(a.B+1), 'p_holm': None, 'q_bh': None,
                     'domain_gate_open': False})
    for domain in domains:
        for family in ('primary', 'exploratory'):
            subset = [r for r in rows if r['domain'] == domain and r['family'] == family]
            if not subset: continue
            hp, qp = holm([r['p_raw'] for r in subset]), bh([r['p_raw'] for r in subset])
            for row, h, q in zip(subset, hp, qp):
                row['p_holm'] = float(h)
                if family == 'exploratory': row['q_bh'] = float(q)
        opened = any(r['domain'] == domain and r['family'] == 'primary' and r['p_holm'] <= .05 for r in rows)
        for row in rows:
            if row['domain'] == domain: row['domain_gate_open'] = opened
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    with (out / 'contrasts.csv').open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    (out / 'metadata.json').write_text(json.dumps({'B': a.B, 'seed': a.seed,
        'p_value': 'two-sided centered paired-bootstrap with plus-one correction',
        'gate': 'domain gate opens if any domain primary Holm-adjusted p <= 0.05; exploratory results remain exploratory',
        'primary_status': 'classification supplied by analyst; not evidence of prospective preregistration'}, indent=2) + '\n')


if __name__ == '__main__': main()
