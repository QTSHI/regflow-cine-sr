#!/usr/bin/env python3
"""Evaluate SR models on leakage-free ACDC cohort against BOTH HR segmenter and expert manual GT."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import scipy.ndimage as ndi
import torch
from torch.nn import functional as F

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from eval.metrics_motion import compute_lv_volume_metrics, evaluate_single_cine, load_cardiac_segmenter
from regflow_sr.cli import normalized_cine, resolve_device
from regflow_sr.data import load_cine, make_lr
from regflow_sr.motion_losses import load_frozen_hr_reg
from regflow_sr.eval_reg_indep import load_independent_registration
from scripts.eval_cine_suite import load_sr_arm, reconstruct_arm_cine, reconstruct_v2_cine


def dice_3d(pred_zyx: np.ndarray, gt_zyx: np.ndarray, cls_id: int) -> float:
    p = pred_zyx == cls_id
    g = gt_zyx == cls_id
    denom = int(p.sum() + g.sum())
    if denom == 0:
        return 100.0
    return float(2.0 * np.logical_and(p, g).sum() / denom * 100.0)


def main() -> None:
    p = argparse.ArgumentParser(description="ACDC dual-reference (HR + manual GT) evaluation")
    p.add_argument("--acdc-dir", default=str(WS_ROOT / "data/acdc_noleak"))
    p.add_argument("--list", default=str(WS_ROOT / "data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt"))
    p.add_argument("--out", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument('--kind', choices=('flow', 'v2'), default='flow')
    p.add_argument('--eta', type=float, default=1.)
    p.add_argument("--bicubic-only", action="store_true")
    p.add_argument("--hr-only", action="store_true")
    p.add_argument("--reg-hr", default=str(WS_ROOT / "runs/diffeo_reg_hr/reg_hr_frozen.pt"))
    p.add_argument("--segmenter", default="/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt")
    p.add_argument("--reg-eval", default=None)
    p.add_argument("--tvl1", action="store_true", help="Compute CPU TV-L1 flow metrics")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261119)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = resolve_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    acdc_dir = Path(args.acdc_dir)
    hr_dir = acdc_dir / "hr"
    gt_dir = acdc_dir / "gt"

    lines = [l.strip() for l in Path(args.list).read_text().splitlines() if l.strip()]
    by_pid: dict[str, list[Path]] = {}
    for rel in lines:
        pid = rel.split("_")[0]
        by_pid.setdefault(pid, []).append(hr_dir / rel)

    reg_hr = load_frozen_hr_reg(args.reg_hr, device) if args.reg_hr and Path(args.reg_hr).is_file() else None
    segmenter = load_cardiac_segmenter(args.segmenter, device)
    reg_eval = load_independent_registration(args.reg_eval, device) if args.reg_eval else None

    codec = cond = vel = mode = None
    if not args.bicubic_only and not args.hr_only:
        if args.kind == 'v2':
            from regflow_sr.v2_haar_flow import load_v2_checkpoint
            v2_model, v2_config = load_v2_checkpoint(args.checkpoint, device)
        else:
            codec, cond, vel, mode = load_sr_arm(args.checkpoint, None, device)

    patient_rows = []
    cine_rows = []
    warmed = False

    for pid in sorted(by_pid):
        gt_npz = np.load(gt_dir / f"{pid}.npz")
        ed_gt = gt_npz["ed_gt"]
        es_gt = gt_npz["es_gt"]
        ed_f = int(gt_npz["ed_frame"])
        es_f = int(gt_npz["es_frame"])
        spacing = tuple(float(x) for x in gt_npz["spacing_xyz"])
        voxel_ml = (spacing[0] * spacing[1] * spacing[2]) / 1000.0

        gt_edv = float((ed_gt == 3).sum() * voxel_ml)
        gt_esv = float((es_gt == 3).sum() * voxel_ml)
        gt_lvef = float((gt_edv - gt_esv) / max(gt_edv, 1e-6) * 100.0)

        slice_paths = sorted(by_pid[pid])
        ed_preds, es_preds = [], []
        vol_sr = None
        vol_hr = None

        for sp in slice_paths:
            hr, _ = normalized_cine(load_cine(sp, key="HR", layout="HWT"))
            lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
            out_size = tuple(hr.shape[-2:])

            if args.hr_only:
                sr = hr.clone()
                dt = 0.0
            elif args.bicubic_only:
                t0 = time.perf_counter()
                sr = F.interpolate(lr, size=out_size, mode="bicubic", align_corners=False)
                dt = time.perf_counter() - t0
            elif args.kind == 'v2':
                if not warmed:
                    reconstruct_v2_cine(v2_model, v2_config, lr, out_size, seed=args.seed, eta=args.eta, device=device)
                    warmed = True
                sr, dt = reconstruct_v2_cine(v2_model, v2_config, lr, out_size, seed=args.seed, eta=args.eta, device=device)
            else:
                if not warmed:
                    reconstruct_arm_cine(codec, cond, vel, mode, lr, out_size, steps=args.steps, seed=args.seed, batch_size=args.batch_size, device=device)
                    warmed = True
                sr, dt = reconstruct_arm_cine(
                    codec, cond, vel, mode, lr, out_size, steps=args.steps, seed=args.seed, batch_size=args.batch_size, device=device
                )

            with torch.no_grad():
                seg_hr = segmenter(hr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
                seg_sr = segmenter(sr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()

            ed_preds.append(seg_sr[ed_f])
            es_preds.append(seg_sr[es_f])

            lv_hr = (seg_hr == 3).sum(axis=(1, 2)).astype(np.float64) * voxel_ml
            lv_sr = (seg_sr == 3).sum(axis=(1, 2)).astype(np.float64) * voxel_ml
            if vol_hr is None:
                vol_hr = lv_hr.copy()
                vol_sr = lv_sr.copy()
            else:
                vol_hr += lv_hr
                vol_sr += lv_sr

            myo_union = np.any(seg_hr == 2, axis=0)
            lv_union = np.any(seg_hr == 3, axis=0)
            roi_mask = myo_union if int(myo_union.sum()) >= 30 else None
            center_yx = None
            if int(lv_union.sum()) >= 20:
                ys, xs = np.where(lv_union)
                center_yx = (float(ys.mean()), float(xs.mean()))

            cm = evaluate_single_cine(sr, hr, reg_hr=reg_hr, reg_eval=reg_eval, roi_mask_hw=roi_mask, center_yx=center_yx,
                                      compute_tvl1=args.tvl1, lv_masks=(seg_sr == 3, seg_hr == 3))
            cm.update({"name": sp.name, "patient": pid, "method": args.label, "seconds": dt})
            cine_rows.append(cm)

        ed_pred_zyx = np.stack(ed_preds, axis=0)
        es_pred_zyx = np.stack(es_preds, axis=0)
        pred_edv = float((ed_pred_zyx == 3).sum() * voxel_ml)
        pred_esv = float((es_pred_zyx == 3).sum() * voxel_ml)
        pred_lvef = float((pred_edv - pred_esv) / max(pred_edv, 1e-6) * 100.0)

        vm = compute_lv_volume_metrics(vol_sr, vol_hr, edv_norm=gt_edv if gt_edv > 0 else None)
        p_cines = [r for r in cine_rows if r["patient"] == pid]
        prow = {
            "patient": pid,
            "method": args.label,
            "dice_lv": 0.5 * (dice_3d(ed_pred_zyx, ed_gt, 3) + dice_3d(es_pred_zyx, es_gt, 3)),
            "dice_myo": 0.5 * (dice_3d(ed_pred_zyx, ed_gt, 2) + dice_3d(es_pred_zyx, es_gt, 2)),
            "lvef_err_vs_gt_pp": pred_lvef - gt_lvef,
            "abs_lvef_err_vs_gt_pp": abs(pred_lvef - gt_lvef),
        }
        prow.update(vm)
        for k in (
            "psnr", "ssim", "td_mae", "E_ratio", "abs_log_E_ratio", "S2_ratio",
            "dvf_epe_roi", "jac_mae_roi", "strain_rad_mae", "strain_circ_mae",
            "ext_dvf_epe", "ext_dvf_epe_roi", "ext_jac_mae_roi", "ext_strain_rad_mae", "ext_strain_circ_mae",
            "tvl1_dvf_epe_roi", "tvl1_strain_rad_mae", "reval_dvf_epe_roi", "reval_strain_rad_mae", "radial_vel_mae", "fac_curve_mae",
        ):
            if k not in p_cines[0]:
                continue
            vals = [r[k] for r in p_cines if k in r and np.isfinite(r[k])]
            prow[k] = float(np.mean(vals)) if vals else float("nan")
        patient_rows.append(prow)

    with (out / "per_cine_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(cine_rows[0].keys()))
        w.writeheader()
        w.writerows(cine_rows)
    with (out / "per_patient_metrics.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
        w.writeheader()
        w.writerows(patient_rows)

    keys = [k for k in patient_rows[0] if k not in ("patient", "method")]
    summary = {
        "label": args.label,
        "n_patients": len(patient_rows),
        "n_cines": len(cine_rows),
        "patient_mean": {k: float(np.nanmean([r[k] for r in patient_rows])) for k in keys},
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
