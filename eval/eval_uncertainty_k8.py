#!/usr/bin/env python3
"""Multi-sample (default K=8) uncertainty and calibration evaluation for RegFlow-SR & I2SB."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from baselines.registry import infer_baseline_cine, load_baseline_checkpoint, parse_model_config
from eval.dyn_metrics_v1_1 import DEFAULT_B, DEFAULT_SEED, cluster_bootstrap, sectors_masks_frozen, spearman
from eval.metrics_motion import compute_lv_volume_metrics, evaluate_single_cine, load_cardiac_segmenter, resolve_case_id
from regflow_sr.cli import normalized_cine, resolve_device
from regflow_sr.data import load_cine, make_lr, read_manifest
from regflow_sr.motion_losses import load_frozen_hr_reg
from scripts.eval_acdc_suite import dice_3d
from scripts.eval_cine_suite import load_sr_arm, reconstruct_arm_cine


def _safe_pearson(a: np.ndarray, b: np.ndarray) -> float:
    a_flat = np.asarray(a, dtype=np.float64).ravel()
    b_flat = np.asarray(b, dtype=np.float64).ravel()
    ok = np.isfinite(a_flat) & np.isfinite(b_flat)
    a_flat, b_flat = a_flat[ok], b_flat[ok]
    if a_flat.size < 3:
        return float("nan")
    sa = float(a_flat.std())
    sb = float(b_flat.std())
    if sa <= 1e-12 or sb <= 1e-12:
        return float("nan")
    return float(np.mean((a_flat - a_flat.mean()) * (b_flat - b_flat.mean())) / (sa * sb))


def _spearman_with_ci(
    x: Sequence[float],
    y: Sequence[float],
    clusters: Sequence[str],
    *,
    B: int = DEFAULT_B,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    xa = np.asarray(x, dtype=np.float64)
    ya = np.asarray(y, dtype=np.float64)
    ca = np.asarray(clusters)
    ok = np.isfinite(xa) & np.isfinite(ya)
    xa, ya, ca = xa[ok], ya[ok], ca[ok]
    if xa.size < 3:
        return {"n": int(xa.size), "spearman_rho": float("nan"), "rho_ci95": {"low": float("nan"), "high": float("nan"), "n_clusters": 0}}
    rho = spearman(xa, ya)
    ci = cluster_bootstrap(lambda idx: spearman(xa[idx], ya[idx]), ca, B=B, seed=seed)
    return {"n": int(xa.size), "spearman_rho": rho, "rho_ci95": ci}


def _nanmean_or_nan(vals: Sequence[float]) -> float:
    fin = [float(v) for v in vals if math.isfinite(float(v))]
    return float(np.mean(fin)) if fin else float("nan")


def _load_model_handle(
    ckpt_path: str,
    device: torch.device,
    *,
    kind: str = "auto",
    model_name: str | None = None,
    model_config: str | None = None,
    online: bool = False,
) -> dict[str, Any]:
    raw = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    stage = raw.get("stage") if isinstance(raw, dict) else None

    if kind == "auto":
        if stage == 'regflow_v2':
            resolved_kind = 'v2'
        elif stage in ("regflow_sr", "flow", "latent_regression"):
            resolved_kind = "regflow"
        else:
            resolved_kind = "baseline"
    else:
        resolved_kind = kind

    if resolved_kind == "regflow":
        codec, cond, vel, mode = load_sr_arm(ckpt_path, None, device)
        return {"kind": "regflow", "codec": codec, "cond": cond, "vel": vel, "mode": mode}

    if resolved_kind == 'v2':
        from regflow_sr.v2_haar_flow import load_v2_checkpoint
        model, config = load_v2_checkpoint(ckpt_path, device)
        return {'kind': 'v2', 'model': model, 'config': config}

    cfg_override = parse_model_config(model_config)
    model, resolved_name, _, metadata = load_baseline_checkpoint(
        ckpt_path,
        device,
        model_name=model_name,
        model_config=cfg_override,
        use_online=online,
    )
    return {"kind": "baseline", "model": model, "model_name": resolved_name, "metadata": metadata}


@torch.no_grad()
def sample_k_reconstructions(
    handle: dict[str, Any],
    lr_t1hw: torch.Tensor,
    out_size: tuple[int, int],
    *,
    k_samples: int = 8,
    steps: int = 1,
    nfe: int = 4,
    sigma_max: float = 0.15,
    batch_size: int = 2,
    seed: int = 20261119,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    """Generate K independent reconstructions [K, T, 1, H, W] on CPU and total elapsed seconds."""
    if k_samples < 1:
        raise ValueError(f"k_samples must be positive, got {k_samples}")
    outs: list[torch.Tensor] = []
    t0 = time.perf_counter()
    for k_idx in range(k_samples):
        sample_seed = int(seed) + k_idx * 10007
        if handle["kind"] == "regflow":
            sr_k, _ = reconstruct_arm_cine(
                handle["codec"],
                handle["cond"],
                handle["vel"],
                handle["mode"],
                lr_t1hw,
                out_size,
                steps=steps,
                seed=sample_seed,
                batch_size=batch_size,
                device=device,
            )
        elif handle['kind'] == 'v2':
            from scripts.eval_cine_suite import reconstruct_v2_cine
            sr_k, _ = reconstruct_v2_cine(handle['model'], handle['config'], lr_t1hw, out_size,
                                           seed=sample_seed, eta=handle['eta'], device=device)
        else:
            sr_k, _ = infer_baseline_cine(
                handle["model"],
                handle["model_name"],
                lr_t1hw,
                out_size,
                batch_size=batch_size,
                nfe=nfe,
                k_samples=1,
                sigma_max=sigma_max,
                seed=sample_seed,
                device=device,
            )
        outs.append(sr_k.cpu())
    dt = time.perf_counter() - t0
    return torch.stack(outs, dim=0), dt


def _cine_uncertainty_metrics(
    sr_samples: torch.Tensor,
    sr_mean: torch.Tensor,
    hr: torch.Tensor,
    roi_mask_hw: np.ndarray | None,
) -> dict[str, float]:
    """Compute pixel uncertainty, temporal-difference uncertainty sigma_TD, and spatial calibration."""
    k_len, t_len, _, h, w = sr_samples.shape
    ddof = 1 if k_len > 1 else 0
    if roi_mask_hw is None:
        _, roi_mask_hw = sectors_masks_frozen(h, w)
    roi = torch.as_tensor(roi_mask_hw, dtype=torch.bool)
    if not bool(roi.any()):
        roi = torch.ones((h, w), dtype=torch.bool)

    if k_len > 1:
        sigma_pix_map = sr_samples.std(dim=0, unbiased=True)  # [T, 1, H, W]
    else:
        sigma_pix_map = torch.zeros_like(sr_mean)
    pix_err_map = (sr_mean - hr).abs()
    roi_4d = roi.view(1, 1, h, w).expand(t_len, 1, h, w)

    sigma_pix_mean = float(sigma_pix_map.mean().item())
    sigma_pix_roi = float(sigma_pix_map[roi_4d].mean().item())
    r_pix = _safe_pearson(sigma_pix_map.numpy(), pix_err_map.numpy())

    if t_len >= 2:
        td_samples = sr_samples[:, 1:] - sr_samples[:, :-1]
        if k_len > 1:
            sigma_td_map = td_samples.std(dim=0, unbiased=True)  # [T-1, 1, H, W]
        else:
            sigma_td_map = torch.zeros((t_len - 1, 1, h, w), dtype=sr_mean.dtype)
        td_err_map = ((sr_mean[1:] - sr_mean[:-1]) - (hr[1:] - hr[:-1])).abs()
        roi_td = roi.view(1, 1, h, w).expand(t_len - 1, 1, h, w)
        sigma_td_mean = float(sigma_td_map.mean().item())
        sigma_td_roi = float(sigma_td_map[roi_td].mean().item())
        r_td = _safe_pearson(sigma_td_map.numpy(), td_err_map.numpy())
    else:
        sigma_td_mean = float("nan")
        sigma_td_roi = float("nan")
        r_td = float("nan")

    return {
        "sigma_pix_mean": sigma_pix_mean,
        "sigma_pix_roi": sigma_pix_roi,
        "sigma_td_mean": sigma_td_mean,
        "sigma_td_roi": sigma_td_roi,
        "r_pix_unc_err": r_pix,
        "r_td_unc_err": r_td,
    }


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("")
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def evaluate_uncertainty(args: argparse.Namespace) -> dict[str, Any]:
    device = resolve_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    domain = args.domain
    if domain == "auto":
        if args.acdc_dir is not None or (Path(args.data_root).parent / "gt").is_dir():
            domain = "acdc"
        else:
            domain = "cmrx"

    handle = _load_model_handle(
        args.checkpoint,
        device,
        kind=args.kind,
        model_name=args.model,
        model_config=args.model_config,
        online=args.online,
    )
    if handle['kind'] == 'v2':
        handle['eta'] = args.eta
    reg_hr = load_frozen_hr_reg(args.reg_hr, device) if args.reg_hr and Path(args.reg_hr).is_file() else None
    segmenter = (
        load_cardiac_segmenter(args.segmenter, device)
        if args.segmenter and Path(args.segmenter).is_file()
        else None
    )

    k_samples = int(args.k_samples)
    ddof = 1 if k_samples > 1 else 0
    cine_rows: list[dict[str, Any]] = []
    warmed = False

    if domain == "acdc":
        if segmenter is None:
            raise FileNotFoundError(f"ACDC uncertainty eval requires a valid segmenter, got {args.segmenter!r}")
        acdc_dir = Path(args.acdc_dir) if args.acdc_dir else Path(args.data_root).parent
        hr_dir = acdc_dir / "hr"
        gt_dir = acdc_dir / "gt"
        lines = [
            l.strip()
            for l in Path(args.list).read_text(encoding="utf-8-sig").splitlines()
            if l.strip() and not l.strip().startswith("#")
        ]
        by_pid: dict[str, list[Path]] = {}
        for rel in lines:
            by_pid.setdefault(rel.split("_")[0], []).append(hr_dir / rel)
        if args.limit > 0:
            limited_pids = sorted(by_pid)[: args.limit]
            by_pid = {pid: by_pid[pid] for pid in limited_pids}

        patient_rows: list[dict[str, Any]] = []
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

            ed_preds_mean, es_preds_mean = [], []
            ed_hr_preds, es_hr_preds = [], []
            ed_preds_k: list[list[np.ndarray]] = [[] for _ in range(k_samples)]
            es_preds_k: list[list[np.ndarray]] = [[] for _ in range(k_samples)]
            vol_hr = None
            vol_sr_mean = None
            vol_sr_k: list[np.ndarray | None] = [None for _ in range(k_samples)]

            for sp in sorted(by_pid[pid]):
                hr, _ = normalized_cine(load_cine(sp, key=args.key, layout=args.layout))
                lr, _ = make_lr(hr, args.scale, args.degradation)
                out_size = tuple(hr.shape[-2:])

                if not warmed:
                    sample_k_reconstructions(
                        handle, lr, out_size, k_samples=1, steps=args.steps, nfe=args.nfe,
                        sigma_max=args.sigma_max, batch_size=args.batch_size, seed=args.seed, device=device,
                    )
                    warmed = True

                sr_samples, dt = sample_k_reconstructions(
                    handle, lr, out_size, k_samples=k_samples, steps=args.steps, nfe=args.nfe,
                    sigma_max=args.sigma_max, batch_size=args.batch_size, seed=args.seed, device=device,
                )
                sr_mean = sr_samples.mean(dim=0)

                with torch.no_grad():
                    seg_hr = segmenter(hr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
                    seg_mean = segmenter(sr_mean.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
                    # Batch all K samples cleanly in slices of T frames
                    seg_ks = [
                        segmenter(sr_samples[k].clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
                        for k in range(k_samples)
                    ]

                ed_hr_preds.append(seg_hr[ed_f])
                es_hr_preds.append(seg_hr[es_f])
                ed_preds_mean.append(seg_mean[ed_f])
                es_preds_mean.append(seg_mean[es_f])

                lv_hr = (seg_hr == 3).sum(axis=(1, 2)).astype(np.float64) * voxel_ml
                lv_mean = (seg_mean == 3).sum(axis=(1, 2)).astype(np.float64) * voxel_ml
                vol_hr = lv_hr.copy() if vol_hr is None else (vol_hr + lv_hr)
                vol_sr_mean = lv_mean.copy() if vol_sr_mean is None else (vol_sr_mean + lv_mean)

                for k in range(k_samples):
                    ed_preds_k[k].append(seg_ks[k][ed_f])
                    es_preds_k[k].append(seg_ks[k][es_f])
                    lv_k = (seg_ks[k] == 3).sum(axis=(1, 2)).astype(np.float64) * voxel_ml
                    vol_sr_k[k] = lv_k.copy() if vol_sr_k[k] is None else (vol_sr_k[k] + lv_k)

                myo_union = np.any(seg_hr == 2, axis=0)
                lv_union = np.any(seg_hr == 3, axis=0)
                roi_mask = myo_union if int(myo_union.sum()) >= 30 else None
                center_yx = None
                if int(lv_union.sum()) >= 20:
                    ys, xs = np.where(lv_union)
                    center_yx = (float(ys.mean()), float(xs.mean()))

                cm = evaluate_single_cine(sr_mean, hr, reg_hr=reg_hr, roi_mask_hw=roi_mask, center_yx=center_yx)
                cm.update(_cine_uncertainty_metrics(sr_samples, sr_mean, hr, roi_mask))
                cm.update({"name": sp.name, "patient": pid, "method": args.label, "seconds": dt})
                cine_rows.append(cm)

            ed_hr_zyx = np.stack(ed_hr_preds, axis=0)
            es_hr_zyx = np.stack(es_hr_preds, axis=0)
            hrseg_edv = float((ed_hr_zyx == 3).sum() * voxel_ml)
            hrseg_esv = float((es_hr_zyx == 3).sum() * voxel_ml)
            hrseg_lvef = float((hrseg_edv - hrseg_esv) / max(hrseg_edv, 1e-6) * 100.0)

            ed_mean_zyx = np.stack(ed_preds_mean, axis=0)
            es_mean_zyx = np.stack(es_preds_mean, axis=0)
            pred_edv = float((ed_mean_zyx == 3).sum() * voxel_ml)
            pred_esv = float((es_mean_zyx == 3).sum() * voxel_ml)
            pred_lvef = float((pred_edv - pred_esv) / max(pred_edv, 1e-6) * 100.0)

            lvef_ks = []
            ef_curve_ks = []
            for k in range(k_samples):
                ed_kz = np.stack(ed_preds_k[k], axis=0)
                es_kz = np.stack(es_preds_k[k], axis=0)
                edv_k = float((ed_kz == 3).sum() * voxel_ml)
                esv_k = float((es_kz == 3).sum() * voxel_ml)
                lvef_ks.append(float((edv_k - esv_k) / max(edv_k, 1e-6) * 100.0))
                vk = vol_sr_k[k]
                assert vk is not None
                ef_curve_ks.append(float((np.max(vk) - np.min(vk)) / max(float(np.max(vk)), 1e-6) * 100.0))

            sigma_lvef_pp = float(np.std(lvef_ks, ddof=ddof))
            sigma_lvef_curve_pp = float(np.std(ef_curve_ks, ddof=ddof))

            vm = compute_lv_volume_metrics(vol_sr_mean, vol_hr, edv_norm=gt_edv if gt_edv > 0 else None)
            p_cines = [r for r in cine_rows if r["patient"] == pid]
            prow: dict[str, Any] = {
                "patient": pid,
                "method": args.label,
                "dice_lv": 0.5 * (dice_3d(ed_mean_zyx, ed_gt, 3) + dice_3d(es_mean_zyx, es_gt, 3)),
                "dice_myo": 0.5 * (dice_3d(ed_mean_zyx, ed_gt, 2) + dice_3d(es_mean_zyx, es_gt, 2)),
                "gt_lvef_pct": gt_lvef,
                "hrseg_lvef_pct": hrseg_lvef,
                "pred_mean_lvef_pct": pred_lvef,
                "lvef_err_vs_gt_pp": pred_lvef - gt_lvef,
                "abs_lvef_err_vs_gt_pp": abs(pred_lvef - gt_lvef),
                "lvef_err_vs_hrseg_pp": pred_lvef - hrseg_lvef,
                "abs_lvef_err_vs_hrseg_pp": abs(pred_lvef - hrseg_lvef),
                "abs_ef_curve_err_pp": abs(float(vm["ef_curve_err_pp"])),
                "sigma_lvef_pp": sigma_lvef_pp,
                "sigma_lvef_curve_pp": sigma_lvef_curve_pp,
            }
            prow.update(vm)
            for mk in (
                "psnr", "ssim", "mae", "td_mae", "E_ratio", "abs_log_E_ratio", "S2_ratio",
                "dvf_epe_roi", "jac_mae_roi", "strain_rad_mae", "strain_circ_mae",
                "ext_dvf_epe", "ext_dvf_epe_roi", "ext_jac_mae_roi", "ext_strain_rad_mae", "ext_strain_circ_mae",
                "sigma_pix_mean", "sigma_pix_roi", "sigma_td_mean", "sigma_td_roi",
                "r_pix_unc_err", "r_td_unc_err",
            ):
                prow[mk] = _nanmean_or_nan([r[mk] for r in p_cines if mk in r])
            patient_rows.append(prow)

        _write_csv(cine_rows, out / "per_cine_metrics.csv")
        _write_csv(patient_rows, out / "per_patient_metrics.csv")

        pkeys = [k for k in patient_rows[0] if k not in ("patient", "method")]
        calibration = {
            "cine_sigma_td_vs_td_mae": _spearman_with_ci(
                [r["sigma_td_mean"] for r in cine_rows],
                [r["td_mae"] for r in cine_rows],
                [r["patient"] for r in cine_rows],
                B=args.B,
                seed=args.seed,
            ),
            "cine_sigma_pix_vs_mae": _spearman_with_ci(
                [r["sigma_pix_mean"] for r in cine_rows],
                [r["mae"] for r in cine_rows],
                [r["patient"] for r in cine_rows],
                B=args.B,
                seed=args.seed,
            ),
            "patient_sigma_lvef_vs_abs_err_gt": _spearman_with_ci(
                [r["sigma_lvef_pp"] for r in patient_rows],
                [r["abs_lvef_err_vs_gt_pp"] for r in patient_rows],
                [r["patient"] for r in patient_rows],
                B=args.B,
                seed=args.seed,
            ),
            "patient_sigma_lvef_vs_abs_err_hrseg": _spearman_with_ci(
                [r["sigma_lvef_pp"] for r in patient_rows],
                [r["abs_lvef_err_vs_hrseg_pp"] for r in patient_rows],
                [r["patient"] for r in patient_rows],
                B=args.B,
                seed=args.seed,
            ),
            "patient_sigma_lvef_curve_vs_abs_ef_curve_err": _spearman_with_ci(
                [r["sigma_lvef_curve_pp"] for r in patient_rows],
                [r["abs_ef_curve_err_pp"] for r in patient_rows],
                [r["patient"] for r in patient_rows],
                B=args.B,
                seed=args.seed,
            ),
        }
        summary: dict[str, Any] = {
            "label": args.label,
            "domain": "acdc",
            "k_samples": k_samples,
            "n_patients": len(patient_rows),
            "n_cines": len(cine_rows),
            "patient_mean": {k: _nanmean_or_nan([r[k] for r in patient_rows]) for k in pkeys},
            "uncertainty_calibration": calibration,
        }
    else:
        root = Path(args.data_root).resolve()
        paths = read_manifest(root, args.list)
        if args.limit > 0:
            paths = paths[: args.limit]

        patient_vol_hr: dict[str, np.ndarray] = {}
        patient_vol_sr_mean: dict[str, np.ndarray] = {}
        patient_vol_sr_k: dict[str, list[np.ndarray]] = {}

        for path in paths:
            hr, _ = normalized_cine(load_cine(path, key=args.key, layout=args.layout))
            lr, _ = make_lr(hr, args.scale, args.degradation)
            out_size = tuple(hr.shape[-2:])

            if not warmed:
                sample_k_reconstructions(
                    handle, lr, out_size, k_samples=1, steps=args.steps, nfe=args.nfe,
                    sigma_max=args.sigma_max, batch_size=args.batch_size, seed=args.seed, device=device,
                )
                warmed = True

            sr_samples, dt = sample_k_reconstructions(
                handle, lr, out_size, k_samples=k_samples, steps=args.steps, nfe=args.nfe,
                sigma_max=args.sigma_max, batch_size=args.batch_size, seed=args.seed, device=device,
            )
            sr_mean = sr_samples.mean(dim=0)

            rel = path.relative_to(root).as_posix()
            pid = resolve_case_id(rel)
            roi_mask = None
            center_yx = None
            if segmenter is not None:
                with torch.no_grad():
                    seg_hr = segmenter(hr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
                    seg_mean = segmenter(sr_mean.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
                    seg_ks = [
                        segmenter(sr_samples[k].clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
                        for k in range(k_samples)
                    ]
                lv_hr = (seg_hr == 3).sum(axis=(1, 2)).astype(np.float64)
                lv_mean = (seg_mean == 3).sum(axis=(1, 2)).astype(np.float64)
                lv_ks = [(sk == 3).sum(axis=(1, 2)).astype(np.float64) for sk in seg_ks]
                if pid not in patient_vol_hr:
                    patient_vol_hr[pid] = lv_hr.copy()
                    patient_vol_sr_mean[pid] = lv_mean.copy()
                    patient_vol_sr_k[pid] = [a.copy() for a in lv_ks]
                elif patient_vol_hr[pid].shape == lv_hr.shape:
                    patient_vol_hr[pid] += lv_hr
                    patient_vol_sr_mean[pid] += lv_mean
                    for k in range(k_samples):
                        patient_vol_sr_k[pid][k] += lv_ks[k]

                myo_union = np.any(seg_hr == 2, axis=0)
                lv_union = np.any(seg_hr == 3, axis=0)
                if int(myo_union.sum()) >= 30 and int(lv_union.sum()) >= 20:
                    roi_mask = myo_union
                    ys, xs = np.where(lv_union)
                    center_yx = (float(ys.mean()), float(xs.mean()))

            metrics = evaluate_single_cine(sr_mean, hr, reg_hr=reg_hr, roi_mask_hw=roi_mask, center_yx=center_yx)
            unc = _cine_uncertainty_metrics(sr_samples, sr_mean, hr, roi_mask)
            row = {"name": rel, "patient": pid, "method": args.label, "seconds": dt}
            row.update(metrics)
            row.update(unc)
            cine_rows.append(row)

        _write_csv(cine_rows, out / "per_cine_metrics.csv")

        patients = sorted({r["patient"] for r in cine_rows})
        num_keys = [k for k in cine_rows[0] if k not in ("name", "patient", "method")]
        patient_mean = {
            k: _nanmean_or_nan([_nanmean_or_nan([r[k] for r in cine_rows if r["patient"] == pid]) for pid in patients])
            for k in num_keys
        }

        calibration = {
            "cine_sigma_td_vs_td_mae": _spearman_with_ci(
                [r["sigma_td_mean"] for r in cine_rows],
                [r["td_mae"] for r in cine_rows],
                [r["patient"] for r in cine_rows],
                B=args.B,
                seed=args.seed,
            ),
            "cine_sigma_pix_vs_mae": _spearman_with_ci(
                [r["sigma_pix_mean"] for r in cine_rows],
                [r["mae"] for r in cine_rows],
                [r["patient"] for r in cine_rows],
                B=args.B,
                seed=args.seed,
            ),
        }
        summary = {
            "label": args.label,
            "domain": "cmrx",
            "k_samples": k_samples,
            "n_cines": len(cine_rows),
            "n_patients": len(patients),
            "patient_mean": patient_mean,
            "uncertainty_calibration": calibration,
        }

        if patient_vol_hr:
            vol_rows: list[dict[str, Any]] = []
            for pid in patients:
                if pid in patient_vol_hr and float(np.max(patient_vol_hr[pid])) > 0.0:
                    vm = compute_lv_volume_metrics(patient_vol_sr_mean[pid], patient_vol_hr[pid])
                    ef_ks = [
                        float((np.max(vk) - np.min(vk)) / max(float(np.max(vk)), 1e-6) * 100.0)
                        for vk in patient_vol_sr_k[pid]
                    ]
                    vm["sigma_lvef_curve_pp"] = float(np.std(ef_ks, ddof=ddof))
                    vm["abs_ef_curve_err_pp"] = abs(float(vm["ef_curve_err_pp"]))
                    vm["patient"] = pid
                    vm["method"] = args.label
                    vol_rows.append(vm)
            if vol_rows:
                _write_csv(vol_rows, out / "per_patient_volume_metrics.csv")
                vkeys = [k for k in vol_rows[0] if k not in ("patient", "method")]
                summary["cardiac_volume_mean"] = {k: _nanmean_or_nan([r[k] for r in vol_rows]) for k in vkeys}
                calibration["patient_sigma_lvef_curve_vs_abs_ef_curve_err"] = _spearman_with_ci(
                    [r["sigma_lvef_curve_pp"] for r in vol_rows],
                    [r["abs_ef_curve_err_pp"] for r in vol_rows],
                    [r["patient"] for r in vol_rows],
                    B=args.B,
                    seed=args.seed,
                )

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    return summary


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Multi-sample K=8 uncertainty & calibration evaluation")
    p.add_argument("--data-root", default="/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr")
    p.add_argument("--acdc-dir", default=None, help="ACDC root containing hr/ and gt/ (sets ACDC mode)")
    p.add_argument("--list", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--domain", default="auto", choices=["auto", "cmrx", "acdc"])
    p.add_argument("--kind", default="auto", choices=["auto", "regflow", "baseline", "v2"])
    p.add_argument('--eta', type=float, default=1.)
    p.add_argument("--model", default=None, help="Baseline model name if raw state_dict checkpoint")
    p.add_argument("--model-config", default=None)
    p.add_argument("--key", default="HR")
    p.add_argument("--layout", choices=["HWT", "THW"], default="HWT")
    p.add_argument("--scale", type=float, default=4.0)
    p.add_argument("--degradation", choices=["bicubic", "fourier_magnitude"], default="fourier_magnitude")
    p.add_argument("--reg-hr", default=str(WS_ROOT / "runs/diffeo_reg_hr/reg_hr_frozen.pt"))
    p.add_argument("--segmenter", default="/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt")
    p.add_argument("--k-samples", type=int, default=8)
    p.add_argument("--steps", type=int, default=1, help="Euler steps for RegFlow/g0_flow/tdcons")
    p.add_argument("--nfe", type=int, default=4, help="Bridge NFE for I2SB baseline")
    p.add_argument("--sigma-max", type=float, default=0.15)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--B", type=int, default=DEFAULT_B)
    p.add_argument("--seed", type=int, default=20261119)
    p.add_argument("--online", action="store_true")
    p.add_argument("--device", default="auto")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    return evaluate_uncertainty(args)


if __name__ == "__main__":
    main()
