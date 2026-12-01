#!/usr/bin/env python3
"""Measure LV endocardial image/softmax normal gradients and patient PER retention."""
from __future__ import annotations

import argparse
import csv
import fcntl
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy import ndimage, stats
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.registry import load_baseline_checkpoint
from eval.metrics_motion import load_cardiac_segmenter
from regflow_sr.cli import normalized_cine
from regflow_sr.data import load_cine, make_lr, read_manifest
from scripts.eval_cine_suite import load_sr_arm
from scripts.run_v4_reval2_and_diagnostics import CMRX_ROOT, SEG_CKPT, get_all_v4_arms, reconstruct_arm


def boundary_sums(hr, sr, lv, probability_hr, probability_sr):
    """Normal-derivative magnitude sums in a +/- 2-pixel HR-mask ring."""
    values = np.zeros(5, dtype=np.float64)
    for h, s, mask, ph, ps in zip(hr, sr, lv, probability_hr, probability_sr):
        if not mask.any() or mask.all():
            continue
        signed = ndimage.distance_transform_edt(~mask) - ndimage.distance_transform_edt(mask)
        ring = np.abs(signed) <= 2.0
        ny, nx = np.gradient(signed)
        norm = np.hypot(ny, nx)
        ring &= norm > 1e-8
        if not ring.any():
            continue
        ny, nx = ny / np.maximum(norm, 1e-8), nx / np.maximum(norm, 1e-8)
        for i, image in enumerate((h, s, ph, ps)):
            gy, gx = np.gradient(image.astype(np.float64))
            values[i] += np.abs(gy * ny + gx * nx)[ring].sum()
        values[4] += ring.sum()
    return values


def probabilities(segmenter, cine, device):
    parts = []
    with torch.no_grad():
        for frames in cine.split(4):
            logits = segmenter(frames.to(device).clamp(0, 1))
            parts.append(logits.softmax(dim=1).cpu())
    return torch.cat(parts)


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path, rows):
    if not rows:
        raise ValueError('empty result')
    with path.open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def ratio(a, b):
    return float(a / b) if b > 1e-12 else float('nan')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--limit-patients', type=int, default=0, help='smoke only; never writes final completion file')
    parser.add_argument('--limit-arms', type=int, default=0, help='smoke only, requires --limit-patients')
    parser.add_argument('--v2-checkpoint')
    parser.add_argument('--eta', type=float, default=1.)
    parser.add_argument('--out', help='fresh output directory for a v2 checkpoint')
    args = parser.parse_args()
    if args.v2_checkpoint and not args.out:
        parser.error('--out is required for v2 output')
    if args.v2_checkpoint and Path(args.out).exists():
        parser.error('v2 output directory already exists')
    if args.limit_arms and not args.limit_patients:
        parser.error('--limit-arms requires --limit-patients')
    lock_stream = None
    if not args.limit_patients and not args.v2_checkpoint:
        lock_path = ROOT / 'runs_v6_media/endocardial_bridge.lock'
        lock_path.parent.mkdir(parents=True, exist_ok=True)
        lock_stream = lock_path.open('a')
        fcntl.flock(lock_stream, fcntl.LOCK_EX)
        receipt_path = ROOT / 'final_media_handoff_v6/diagnostics/endocardial_sharpness_per_bridge_receipt.json'
        summary_path = receipt_path.with_name('endocardial_sharpness_per_bridge.csv')
        if receipt_path.is_file() and summary_path.is_file():
            receipt = json.loads(receipt_path.read_text())
            if receipt.get('complete') and receipt.get('arms') == 23 and receipt.get('n_patient_rows') == 23 * 44:
                print('Verified complete bridge receipt already exists; no duplicate run.', flush=True)
                return
    device = torch.device(args.device)
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)
    acdc = ROOT / 'data/acdc_noleak'
    domains = [('cmrx_test', Path(CMRX_ROOT), ROOT / 'data/splits/TEST.txt', 24, 238),
               ('acdc20s', acdc / 'hr', acdc / 'ACDC_TEST20_STRATIFIED.txt', 20, 193)]
    arms = [('v2', 'v2', args.v2_checkpoint, 1, 1)] if args.v2_checkpoint else get_all_v4_arms()[:23]
    if args.limit_arms:
        arms = arms[:args.limit_arms]
    patients_out = []
    for domain, data_root, manifest, expected_patients, expected_cines in domains:
        grouped = defaultdict(list)
        paths = read_manifest(data_root, manifest)
        for path in paths:
            grouped[path.name.split('_')[0]].append(path)
        if len(paths) != expected_cines or len(grouped) != expected_patients:
            raise ValueError(f'{domain}: unexpected cohort {len(grouped)} patients, {len(paths)} cines')
        if args.limit_patients:
            selected = sorted(grouped)[:args.limit_patients]
            grouped = {pid: grouped[pid] for pid in selected}
        for name, kind, checkpoint, nfe, samples in arms:
            if kind == 'flow':
                loaded = load_sr_arm(checkpoint, None, device)
            elif kind == 'baseline':
                loaded = load_baseline_checkpoint(checkpoint, device)
            elif kind == 'v2':
                from regflow_sr.v2_haar_flow import load_v2_checkpoint
                loaded = load_v2_checkpoint(checkpoint, device)
            else:
                loaded = None
            for pid, cine_paths in sorted(grouped.items()):
                sums = np.zeros(5, dtype=np.float64)
                volume_hr = volume_sr = None
                for path in sorted(cine_paths):
                    hr, _ = normalized_cine(load_cine(path, key='HR', layout='HWT'))
                    lr, _ = make_lr(hr, 4., 'fourier_magnitude')
                    if kind == 'v2':
                        from scripts.eval_cine_suite import reconstruct_v2_cine
                        sr, _ = reconstruct_v2_cine(*loaded, lr, tuple(hr.shape[-2:]),
                                                    seed=20261119, eta=args.eta, device=device)
                    else:
                        sr = reconstruct_arm(kind, loaded, lr, tuple(hr.shape[-2:]), nfe, samples, device).cpu()
                    prob_hr, prob_sr = probabilities(segmenter, hr, device), probabilities(segmenter, sr, device)
                    seg_hr, seg_sr = prob_hr.argmax(1).numpy(), prob_sr.argmax(1).numpy()
                    sums += boundary_sums(hr[:, 0].numpy(), sr[:, 0].numpy(), seg_hr == 3,
                                          prob_hr[:, 3].numpy(), prob_sr[:, 3].numpy())
                    vh = (seg_hr == 3).sum(axis=(1, 2)).astype(np.float64)
                    vs = (seg_sr == 3).sum(axis=(1, 2)).astype(np.float64)
                    if volume_hr is None:
                        volume_hr, volume_sr = vh, vs
                    else:
                        if vh.shape != volume_hr.shape:
                            raise ValueError(f'{pid}: incompatible frame counts across slices')
                        volume_hr += vh
                        volume_sr += vs
                per_hr = -float(np.gradient(volume_hr).min())
                per_sr = -float(np.gradient(volume_sr).min())
                signed_per = 100 * (ratio(per_sr, per_hr) - 1)
                patients_out.append({'domain': domain, 'arm': name, 'patient': pid, 'n_cines': len(cine_paths),
                    'ring_pixels': int(sums[4]), 'gradient_retention': ratio(sums[1], sums[0]),
                    'softmax_normal_gradient_hr': ratio(sums[2], sums[4]),
                    'softmax_normal_gradient_sr': ratio(sums[3], sums[4]),
                    'softmax_gradient_retention': ratio(sums[3], sums[2]),
                    'peak_volume_rate_retention': ratio(per_sr, per_hr), 'sPER_pct': signed_per,
                    'abs_PER_err_pct': abs(signed_per)})
            print(f'{domain} {name}: {len(grouped)} patients', flush=True)
            del loaded
    out = Path(args.out) if args.v2_checkpoint else ROOT / ('runs_v6_media/edge_bridge_smoke' if args.limit_patients else 'final_media_handoff_v6/diagnostics')
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / 'endocardial_sharpness_per_bridge_patients.csv', patients_out)
    summary = []
    metrics = ['gradient_retention', 'softmax_normal_gradient_hr', 'softmax_normal_gradient_sr',
               'softmax_gradient_retention', 'peak_volume_rate_retention', 'sPER_pct', 'abs_PER_err_pct']
    for domain, *_ in domains:
        for name, *_ in arms:
            rows = [r for r in patients_out if r['domain'] == domain and r['arm'] == name]
            row = {'domain': domain, 'arm': name, 'n_patients': len(rows)}
            for key in metrics:
                valid = [r[key] for r in rows if np.isfinite(r[key])]
                row[key] = float(np.mean(valid)) if valid else float('nan')
                row[key + '_n'] = len(valid)
            summary.append(row)
    associations = []
    for domain, *_ in domains:
        rows = [r for r in summary if r['domain'] == domain]
        for feature in ('gradient_retention', 'softmax_gradient_retention'):
            selected = [r for r in rows if np.isfinite(r[feature]) and np.isfinite(r['abs_PER_err_pct'])]
            x, y = [r[feature] for r in selected], [r['abs_PER_err_pct'] for r in selected]
            if len(x) >= 3 and np.ptp(x) > 0 and np.ptp(y) > 0:
                associations.append({'domain': domain, 'feature': feature, 'n_arms': len(x),
                    'spearman_rho': float(stats.spearmanr(x, y).statistic),
                    'pearson_r': float(stats.pearsonr(x, y).statistic),
                    'linear_slope': float(stats.linregress(x, y).slope)})
    if associations:
        write_csv(out / 'endocardial_sharpness_per_bridge_associations.csv', associations)
    write_csv(out / 'endocardial_sharpness_per_bridge.csv', summary)
    receipt = {'complete': not bool(args.limit_patients), 'arms': len(arms), 'n_patient_rows': len(patients_out),
               'segmentation_checkpoint_sha256': sha(SEG_CKPT), 'seed': 20261119,
               'interpretation': 'Associations are descriptive across arm-level means; no causality established.'}
    (out / 'endocardial_sharpness_per_bridge_receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
