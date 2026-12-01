#!/usr/bin/env python3
"""Compare Farneback error before and after Gaussian filtering of SR predictions."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.metrics_motion import compute_ext_farneback_metrics, load_cardiac_segmenter
from regflow_sr.cli import normalized_cine, resolve_device
from regflow_sr.data import load_cine, make_lr, read_manifest
from scripts.eval_cine_suite import load_sr_arm, reconstruct_arm_cine


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", required=True)
    parser.add_argument("--list", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--segmenter", default="/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt")
    parser.add_argument("--sigmas", type=float, nargs="+", default=[0.5, 0.8])
    parser.add_argument("--steps", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--seed", type=int, default=20261119)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    if any(sigma < 0 for sigma in args.sigmas):
        parser.error("sigmas must be nonnegative")
    device = resolve_device(args.device)
    codec, cond, vel, mode = load_sr_arm(args.checkpoint, None, device)
    segmenter = load_cardiac_segmenter(args.segmenter, device)
    rows = []
    for path in read_manifest(args.data_root, args.list):
        hr, _ = normalized_cine(load_cine(path, key="HR", layout="HWT"))
        lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        sr, _ = reconstruct_arm_cine(codec, cond, vel, mode, lr, tuple(hr.shape[-2:]),
                                     steps=args.steps, seed=args.seed, batch_size=args.batch_size, device=device)
        with torch.no_grad():
            seg = segmenter(hr.clamp(0, 1).to(device)).argmax(dim=1).cpu().numpy()
        roi = np.any(seg == 2, axis=0)
        if roi.sum() < 30:
            roi = None
        for sigma in (0.0, *args.sigmas):
            filtered = sr if sigma == 0 else torch.from_numpy(gaussian_filter(sr.numpy(), sigma=(0, 0, sigma, sigma)))
            metrics = compute_ext_farneback_metrics(filtered, hr, roi_mask_hw=roi)
            rows.append({"name": path.relative_to(Path(args.data_root).resolve()).as_posix(),
                         "sigma_px": sigma, "ext_dvf_epe_roi": metrics["ext_dvf_epe_roi"]})
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["name", "sigma_px", "ext_dvf_epe_roi"])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
