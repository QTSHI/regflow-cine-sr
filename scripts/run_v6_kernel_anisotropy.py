#!/usr/bin/env python3
"""Inspect the frozen renderer covariance bank on CPU; do not infer causality."""
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.eval_cine_suite import load_sr_arm


def main():
    ckpt = ROOT / 'runs/regflow_full_160k/model.pt'
    codec, _, _, _ = load_sr_arm(str(ckpt), None, torch.device('cpu'))
    cov = codec.renderer.kernel_covariances().detach().double().numpy()
    vals, vecs = np.linalg.eigh(cov)
    if cov.ndim != 3 or cov.shape[1:] != (2, 2) or not np.isfinite(vals).all() or not (vals > 0).all():
        raise ValueError('Unexpected or invalid kernel covariance bank')
    rows = []
    for idx in range(len(cov)):
        major = vecs[idx, :, 1]
        rows.append({'kernel': idx, 'covariance': cov[idx].tolist(),
                     'eigenvalues': vals[idx].tolist(),
                     'variance_anisotropy_ratio': float(vals[idx, 1] / vals[idx, 0]),
                     'major_axis_angle_degrees_mod_180': float(np.degrees(np.arctan2(major[1], major[0])) % 180)})
    out = ROOT / 'final_media_handoff_v6/diagnostics/gaussian_kernel_anisotropy.json'
    out.parent.mkdir(parents=True, exist_ok=True)
    result = {'checkpoint': str(ckpt.relative_to(ROOT)), 'kernel_count': int(len(cov)),
              'checkpoint_sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(),
              'coordinate_note': 'Angles refer to covariance matrix axes as returned by the renderer.',
              'interpretation': 'Covariances alone cannot establish the cause of texture or separate renderer effects from Fourier truncation; a controlled image-level comparison is required.',
              'kernels': rows}
    out.write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
    print(out)


if __name__ == '__main__':
    main()
