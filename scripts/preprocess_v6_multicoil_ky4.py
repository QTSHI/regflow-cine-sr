#!/usr/bin/env python3
"""CPU-only, slice-aligned complex multicoil RSS preprocessing for v6."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import os
from pathlib import Path

import h5py
import numpy as np
from scipy import fft

ROOT = Path(__file__).resolve().parents[1]
SOURCE = Path('/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z')
RAW = SOURCE / 'stage2/extract/ChallengeData/MultiCoil/Cine/TrainingSet/FullSample'
CASES = SOURCE / 'stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/CMRX_CASES.json'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def ifft2c(k):
    return fft.fftshift(fft.ifft2(fft.ifftshift(k, axes=(-2, -1)), axes=(-2, -1), norm='ortho', workers=1), axes=(-2, -1))


def crop128(a, cy, cx):
    h, w = a.shape[-2:]
    ph, pw = max(0, 128-h), max(0, 128-w)
    a = np.pad(a, [(0, 0)] * (a.ndim-2) + [(ph//2, ph-ph//2), (pw//2, pw-pw//2)])
    y = max(0, min(a.shape[-2]-128, cy + ph//2 - 64))
    x = max(0, min(a.shape[-1]-128, cx + pw//2 - 64))
    return a[..., y:y+128, x:x+128], (ph, pw, y, x)


def process_case(task):
    case, out, smoke = task
    pid = case['pid']
    path = RAW / pid / 'cine_sax.mat'
    source_hash = sha256(path)
    rows = []
    with h5py.File(path, 'r') as f:
        ds = f['kspace_full']
        t, z_count, coils, ky, kx = ds.shape
        if (t, z_count, ky, kx) != (case['T'], case['Z'], case['ky'], case['kx']) or kx % 4:
            raise ValueError(f'{pid}: geometry mismatch: {ds.shape}')
        low = round(ky / 4)
        lo = ky // 2 - low // 2
        hi = lo + low
        zs = case['slices_written'][:1] if smoke else case['slices_written']
        if not smoke and list(zs) != list(range(z_count)):
            raise ValueError(f'{pid}: incomplete reference slices')
        for z in zs:
            hr = np.empty((t, 128, 128), dtype=np.float32)
            zf = np.empty_like(hr)
            for frame in range(t):
                raw = ds[frame, z]
                k = (raw['real'] + 1j * raw['imag']).astype(np.complex64, copy=False)
                rss = np.sqrt(np.sum(np.abs(ifft2c(k))**2, axis=0))
                k[..., :lo, :] = 0
                k[..., hi:, :] = 0
                rss_zf = np.sqrt(np.sum(np.abs(ifft2c(k))**2, axis=0))
                cy, cx = case['crop_centre_cy_cx']
                hr[frame], info = crop128(rss[:, kx//4:kx//4+kx//2], cy, cx)
                zf[frame], info_zf = crop128(rss_zf[:, kx//4:kx//4+kx//2], cy, cx)
                expected = case['crop']
                if info != (expected['pad_h'], expected['pad_w'], expected['y0'], expected['x0']) or info != info_zf:
                    raise ValueError(f'{pid}: reference crop mismatch')
            lr = zf[:, ::4, :].copy()
            if not all(np.isfinite(a).all() for a in (hr, zf, lr)) or lr.shape != (12, 32, 128):
                raise ValueError(f'{pid} z{z}: invalid output')
            dest = Path(out) / f'{pid}_z{z:02d}.npz'
            if dest.exists():
                raise FileExistsError(dest)
            np.savez(dest, HR=hr, ZF=zf, LR=lr)
            rows.append({'file': dest.name, 'sha256': sha256(dest), 'pid': pid, 'z': z})
    return {'pid': pid, 'source_sha256': source_hash, 'source_shape': [t,z_count,coils,ky,kx],
            'retained_ky': [lo,hi], 'slices': rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--workers', type=int, default=4)
    p.add_argument('--smoke', action='store_true')
    a = p.parse_args()
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise SystemExit("CPU only: set CUDA_VISIBLE_DEVICES='' explicitly")
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=False)
    cases = json.loads(CASES.read_text())['cases']
    if len(cases) != 119 or sum(c['Z'] for c in cases) != 1194:
        raise ValueError('Reference case counts do not match')
    if a.smoke:
        cases = cases[:1]
    tasks = [(case, str(out), a.smoke) for case in cases]
    results = []
    with ProcessPoolExecutor(max_workers=a.workers) as pool:
        for result in pool.map(process_case, tasks):
            results.append(result)
            print(f"{result['pid']}: {len(result['slices'])} cines", flush=True)
    rows = [row for result in results for row in result['slices']]
    if not a.smoke and len(rows) != 1194:
        raise ValueError('Output count mismatch')
    for row in rows:
        if sha256(out / row['file']) != row['sha256']:
            raise ValueError('Output hash mismatch: ' + row['file'])
    manifest = {'status': 'SMOKE' if a.smoke else 'COMPLETE', 'reference_cases_sha256': sha256(CASES),
                'n_patients': len(results), 'n_cines': len(rows),
                'lr_rule': 'phase-axis samples ZF[:, ::4, :], starting at row 0', 'patients': results}
    (out / 'MANIFEST.json').write_text(json.dumps(manifest, indent=2, allow_nan=False) + '\n')
    print(f"Verified {len(results)} patients, {len(rows)} cines", flush=True)


if __name__ == '__main__':
    main()
