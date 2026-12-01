#!/usr/bin/env python3
"""Recheck derived multicoil file hashes, split alignment and numerical geometry."""
import hashlib
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / 'data/cmrx_multicoil_ky4'


def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1048576), b''): h.update(block)
    return h.hexdigest()


def main():
    manifest = json.loads((DATA / 'MANIFEST.json').read_text())
    failures = []; seen = set(); patient_sets = {}
    expected = {'TRAIN': (835,83), 'VALI': (121,12), 'TEST': (238,24)}
    for split, counts in expected.items():
        names = [line.strip() for line in (ROOT / f'data/splits/{split}.txt').read_text().splitlines() if line.strip()]
        patients = {name.split('_')[0] for name in names}
        patient_sets[split] = patients
        if (len(names), len(patients)) != counts or len(names) != len(set(names)):
            failures.append(f'{split} unexpected counts or duplicate cines')
        seen.update(names)
    if any(patient_sets[a] & patient_sets[b] for a,b in (('TRAIN','VALI'),('TRAIN','TEST'),('VALI','TEST'))):
        failures.append('patient overlap across splits')
    records = [entry for patient in manifest['patients'] for entry in patient['slices']]
    if len(records) != 1194 or len({r['file'] for r in records}) != 1194 or {r['file'] for r in records} != seen:
        failures.append('manifest/split file mismatch')
    for i, rec in enumerate(records):
        path = DATA / rec['file']
        if not path.is_file() or sha(path) != rec['sha256']:
            failures.append(f'file missing or digest mismatch: {rec["file"]}'); continue
        with np.load(path, allow_pickle=False) as f:
            hr,zf,lr = f['HR'],f['ZF'],f['LR']
            if hr.shape != (12,128,128) or zf.shape != hr.shape or lr.shape != (12,32,128):
                failures.append(f'geometry mismatch: {rec["file"]}')
            elif not (np.isfinite(hr).all() and np.isfinite(zf).all() and np.isfinite(lr).all()):
                failures.append(f'nonfinite data: {rec["file"]}')
            elif not np.array_equal(lr, zf[:, ::4, :]):
                failures.append(f'LR/ZF alignment mismatch: {rec["file"]}')
        if (i+1) % 200 == 0: print(f'verified {i+1}/{len(records)}', flush=True)
    result = {'failures': len(failures), 'messages': failures, 'n_cines': len(records),
              'n_patients': len(manifest['patients']), 'manifest_sha256': sha(DATA / 'MANIFEST.json'),
              'scope': 'derived file hashes, finite values, LR/ZF grid and split membership; source digests not recomputed'}
    out = ROOT / 'final_media_handoff_v6/manifests/multicoil_data_integrity.json'
    out.parent.mkdir(parents=True, exist_ok=True); out.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result), flush=True)
    if failures: raise SystemExit(1)


if __name__ == '__main__': main()
