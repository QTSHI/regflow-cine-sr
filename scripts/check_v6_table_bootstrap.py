#!/usr/bin/env python3
"""Check declared numeric table contrasts against bootstrap mean differences."""
import argparse
import csv
import json
import math
from pathlib import Path


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--stats', required=True, help='bootstrap contrasts.csv')
    p.add_argument('--table-manifest', required=True, help='JSON list of numeric table CSVs')
    p.add_argument('--out', required=True)
    a = p.parse_args()
    with Path(a.stats).open(newline='') as f: stats = list(csv.DictReader(f))
    lookup = {}
    for row in stats:
        key = (row['domain'], row['name'])
        if key in lookup: raise ValueError(f'duplicate contrast: {key}')
        lookup[key] = float(row['mean_difference'])
    table_paths = json.loads(Path(a.table_manifest).read_text())
    if not table_paths: raise ValueError('empty table manifest')
    failures = []; maximum = 0.; count = 0
    for path in table_paths:
        with Path(path).open(newline='') as f: rows = list(csv.DictReader(f))
        if not rows: failures.append(f'empty table: {path}')
        for row in rows:
            key = (row['domain'], row['contrast'])
            if key not in lookup:
                failures.append(f'{path}: missing bootstrap contrast {key}'); continue
            value = float(row['mean_difference']); expected = lookup[key]
            if not math.isfinite(value) or not math.isfinite(expected):
                failures.append(f'{path}: nonfinite contrast {key}'); continue
            difference = abs(value - expected); maximum = max(maximum, difference); count += 1
            if difference >= 1e-13: failures.append(f'{path}: {key} differs by {difference}')
    result = {'failures': len(failures), 'messages': failures, 'max_abs_discrepancy': maximum,
              'n_compared': count, 'scope': 'declared numeric table CSVs; TeX/table coverage must be audited separately'}
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    if failures: raise SystemExit(1)


if __name__ == '__main__': main()
