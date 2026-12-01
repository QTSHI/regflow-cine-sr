#!/usr/bin/env python3
"""Evaluate a v6 checkpoint with the frozen second registrator and frame-difference OLS."""
import argparse
import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.registry import load_baseline_checkpoint
from baselines.registry import MODEL_PARADIGM, infer_baseline_cine
from regflow_sr.cli import normalized_cine
from regflow_sr.data import load_cine, read_manifest
from eval.metrics_motion import compute_dvf_and_strain_metrics, load_cardiac_segmenter
from scripts.eval_cine_suite import load_sr_arm
from regflow_sr.v2_haar_flow import load_v2_checkpoint
from scripts.run_v4_reval2_and_diagnostics import (SEG_CKPT, REG_EVAL2_CKPT, preload_domains,
    load_reval2, reconstruct_arm, compute_frame_diff_decomposition)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1048576), b''):
            h.update(block)
    return h.hexdigest()


def write(path, rows):
    if not rows:
        raise ValueError('no rows')
    with path.open('x', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--checkpoint')
    p.add_argument('--kind', required=True, choices=('flow', 'baseline', 'v2', 'zf', 'bicubic'))
    p.add_argument('--nfe', type=int, default=1)
    p.add_argument('--domain', choices=('vali', 'test', 'acdc20s', 'test242'), required=True)
    p.add_argument('--out', required=True)
    p.add_argument('--device', default='cuda')
    p.add_argument('--eta', type=float, default=1.)
    p.add_argument('--mc-ky4', action='store_true')
    p.add_argument('--mc-input', choices=('auto', 'lr', 'zf'), default='auto')
    p.add_argument('--reg-eval2', default=REG_EVAL2_CKPT)
    p.add_argument('--limit', type=int, default=0, help='smoke only; partial output marked incomplete')
    args = p.parse_args()
    if args.kind in ('zf', 'bicubic') and not args.mc_ky4:
        p.error('zf and bicubic kinds require --mc-ky4')
    if args.kind not in ('zf', 'bicubic') and not args.checkpoint:
        p.error('--checkpoint is required for learned models')
    device = torch.device(args.device)
    ckpt = Path(args.checkpoint) if args.checkpoint else None
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)
    if args.mc_ky4:
        if args.domain not in ('vali', 'test'):
            p.error('multicoil supports VALI and TEST only')
        root = ROOT / 'data/cmrx_multicoil_ky4'
        paths = read_manifest(root, ROOT / f'data/splits/{args.domain.upper()}.txt')
        if args.limit: paths = paths[:args.limit]
        data = []
        for path in paths:
            hr, factor = normalized_cine(load_cine(path))
            with np.load(path, allow_pickle=False) as archive:
                lr = torch.from_numpy(np.array(archive['LR'] / factor, dtype=np.float32, copy=True))[:, None]
                zf = torch.from_numpy(np.array(archive['ZF'] / factor, dtype=np.float32, copy=True))[:, None]
            with torch.no_grad():
                seg = segmenter(hr.clamp(0, 1).to(device)).argmax(dim=1).cpu().numpy()
            myo, lv = np.any(seg == 2, axis=0), np.any(seg == 3, axis=0)
            roi = myo if myo.sum() >= 30 and lv.sum() >= 20 else None
            center = tuple(float(x.mean()) for x in np.where(lv)) if roi is not None else None
            data.append({'hr': hr, 'lr': lr, 'zf': zf, 'roi': roi, 'center_yx': center,
                         'patient': path.name.split('_')[0], 'name': path.name})
        from scripts.run_v3_revision_extras import DirectUNetRegistration
        reg_ckpt = torch.load(args.reg_eval2, map_location=device, weights_only=True)
        reg = DirectUNetRegistration(base=int(reg_ckpt['base'])).to(device)
        reg.load_state_dict(reg_ckpt['state_dict'], strict=True)
        reg.eval().requires_grad_(False)
    else:
        data = preload_domains(segmenter, device, requested={args.domain}, limit=args.limit)[args.domain]
        reg = load_reval2(device)
    loaded = (None if args.kind in ('zf', 'bicubic') else load_sr_arm(str(ckpt), None, device) if args.kind == 'flow'
              else load_v2_checkpoint(ckpt, device) if args.kind == 'v2'
              else load_baseline_checkpoint(ckpt, device))
    rows = []
    for index, item in enumerate(data):
        if args.kind == 'zf':
            sr = item['zf']
        elif args.kind == 'bicubic':
            sr = torch.nn.functional.interpolate(item['lr'], size=tuple(item['hr'].shape[-2:]),
                                                  mode='bicubic', align_corners=False)
        elif args.kind == 'v2':
            model, config = loaded
            # Match the per-cine seed in eval_cine_suite for paired metrics.
            generator = torch.Generator(device=device).manual_seed(20261119)
            v2_in = item['zf'] if (args.mc_ky4 and getattr(model.backbone, 'zf_unshuffle', False)) else item['lr']
            with torch.no_grad():
                sr = model(v2_in[None].to(device), tuple(item['hr'].shape[-2:]),
                           rho=config['rho'], eta=args.eta, generator=generator)[0].cpu()
        elif args.mc_ky4 and args.kind == 'baseline':
            model, model_name, _, _ = loaded
            use_zf = (
                getattr(model, 'zf_unshuffle', False)
                or (MODEL_PARADIGM[model_name] == 'bridge_window' and args.mc_input != 'lr')
            )
            sr, _ = infer_baseline_cine(model, model_name, item['lr'], tuple(item['hr'].shape[-2:]),
                                        nfe=args.nfe, k_samples=1, seed=20261119, device=device,
                                        zf_t1hw=item['zf'] if use_zf else None)
        else:
            sr = reconstruct_arm(args.kind, loaded, item['lr'], tuple(item['hr'].shape[-2:]), args.nfe, 1, device)
        metrics = compute_frame_diff_decomposition(sr, item['hr'], item['roi'])
        reg_metrics = compute_dvf_and_strain_metrics(sr, item['hr'], reg, roi_mask_hw=item['roi'], center_yx=item['center_yx'])
        rows.append({'domain': args.domain, 'patient': item['patient'], 'cine': item['name'],
                     'roi_available': item['roi'] is not None,
                     'reval2_dvf_epe_roi': reg_metrics['dvf_epe_roi'],
                     'reval2_strain_rad_mae': reg_metrics['strain_rad_mae'], **metrics})
        if (index+1) % 20 == 0:
            print(f'{args.domain}: {index+1}/{len(data)} cines', flush=True)
    grouped = defaultdict(list)
    for row in rows:
        grouped[row['patient']].append(row)
    numeric = [k for k in rows[0] if k not in ('domain', 'patient', 'cine', 'roi_available')]
    patient_rows = []
    for pid, values in sorted(grouped.items()):
        row = {'domain': args.domain, 'patient': pid, 'n_cines': len(values),
               'n_roi_cines': sum(bool(v['roi_available']) for v in values)}
        for key in numeric:
            # Legacy OLS uses full-frame fallback when no ROI; expose the count explicitly.
            finite = [float(v[key]) for v in values if np.isfinite(float(v[key]))]
            row[key] = float(np.mean(finite)) if finite else float('nan')
        patient_rows.append(row)
    write(out / 'per_cine.csv', rows)
    write(out / 'per_patient.csv', patient_rows)
    receipt = {'complete': not bool(args.limit), 'domain': args.domain, 'n_cines': len(rows),
               'n_patients_or_clusters': len(grouped), 'nfe': args.nfe,
               'eta': args.eta if args.kind == 'v2' else None,
               'checkpoint_sha256': digest(ckpt) if ckpt else None, 'reval2_sha256': digest(args.reg_eval2 if args.mc_ky4 else REG_EVAL2_CKPT),
               'roi_missing_cines': sum(not row['roi_available'] for row in rows),
               'roi_policy': 'Matches v4: missing myocardium ROI falls back to full frame; availability recorded.'}
    (out / 'receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')


if __name__ == '__main__':
    main()
