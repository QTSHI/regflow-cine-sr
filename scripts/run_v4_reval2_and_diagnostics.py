#!/usr/bin/env python3
"""GPU-parallel runner for v4 full-matrix R_eval2, Frame-Diff OLS decomposition,
Frozen Gaussian Codec ceiling, and aligned LR-only normalization sensitivity.

Usage (3 parallel workers on GPU 1, 2, 3 — NEVER GPU 0):
  CUDA_VISIBLE_DEVICES=1 python -u scripts/run_v4_reval2_and_diagnostics.py --rank 0 --world-size 3
  CUDA_VISIBLE_DEVICES=2 python -u scripts/run_v4_reval2_and_diagnostics.py --rank 1 --world-size 3
  CUDA_VISIBLE_DEVICES=3 python -u scripts/run_v4_reval2_and_diagnostics.py --rank 2 --world-size 3
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path("/mnt/disk1/shiquantao/regflow_cine_sr")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.registry import infer_baseline_cine, load_baseline_checkpoint
from eval.metrics_motion import (
    compute_dvf_and_strain_metrics,
    evaluate_single_cine,
    load_cardiac_segmenter,
    resolve_case_id,
)
from regflow_sr.cli import normalized_cine
from regflow_sr.data import cine_windows, load_cine, make_lr, read_manifest
from regflow_sr.eval_reg_indep import load_independent_registration
from regflow_sr.motion_losses import load_frozen_hr_reg
from scripts.eval_cine_suite import load_sr_arm, reconstruct_arm_cine
from scripts.run_v3_revision_extras import DirectUNetRegistration

CMRX_ROOT = "/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr"
TEST242_ROOT = "/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test"
TEST242_LIST = "/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt"
EXTERNAL = Path("/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs")

SEG_CKPT = "/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt"
REG_HR_CKPT = str(ROOT / "runs/diffeo_reg_hr/reg_hr_frozen.pt")
REG_EVAL1_CKPT = str(ROOT / "runs/indep_eval_reg_v3/reg_eval.pt")
REG_EVAL2_CKPT = str(ROOT / "runs/indep_eval_reg2/reg_eval2.pt")

HANDOFF_V4 = ROOT / "final_revision_handoff_v4"
REVAL2_CACHE = ROOT / "runs/v4_reval2_cache"
FDIFF_CACHE = ROOT / "runs/v4_fdiff_cache"


def get_all_v4_arms() -> list[tuple[str, str, str, int, int]]:
    """All 25 evaluated model arms (20 matched v3 + 3 allpairs + 2 extra seeds)."""
    return [
        ("bicubic", "bicubic", "", 1, 1),
        ("g0_flow_160k", "flow", str(EXTERNAL / "g0_trainflow_160k_seed20261119_20261118T180826Z/F/flow.pt"), 1, 1),
        ("isoreg_160k", "flow", str(EXTERNAL / "isoreg_160k_seed20261119_20261118T191831Z/isoreg/regression.pt"), 1, 1),
        ("tdcons_160k", "flow", str(ROOT / "runs/tdcons_160k/model.pt"), 1, 1),
        ("regflow_warp_only_160k", "flow", str(ROOT / "runs/regflow_warp_only_160k/model.pt"), 1, 1),
        ("regflow_loss_only_160k", "flow", str(ROOT / "runs/regflow_loss_only_160k/model.pt"), 1, 1),
        ("regflow_full_w010_160k", "flow", str(ROOT / "runs/regflow_full_w010_matched_160k/model.pt"), 1, 1),
        ("regflow_full_w025_160k", "flow", str(ROOT / "runs/regflow_full_w025_160k/model.pt"), 1, 1),
        ("regflow_full_160k", "flow", str(ROOT / "runs/regflow_full_160k/model.pt"), 1, 1),
        ("regflow_full_w100_160k", "flow", str(ROOT / "runs/regflow_full_w100_matched_160k/model.pt"), 1, 1),
        ("baseline_basicvsr", "baseline", str(ROOT / "runs/baselines/basicvsr_320kf/model.pt"), 1, 1),
        ("baseline_basicvsr_pp", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt"), 1, 1),
        ("baseline_swinir", "baseline", str(ROOT / "runs/baselines/swinir_320kf/model.pt"), 1, 1),
        ("baseline_mambair", "baseline", str(ROOT / "runs/baselines/mambair_320kf/model.pt"), 1, 1),
        ("baseline_stadnet", "baseline", str(ROOT / "runs/baselines/stadnet_320kf/model.pt"), 1, 1),
        ("baseline_i2sb_nfe1", "baseline", str(ROOT / "runs/baselines/i2sb_320kf/model.pt"), 1, 1),
        ("baseline_i2sb_nfe4", "baseline", str(ROOT / "runs/baselines/i2sb_320kf/model.pt"), 4, 1),
        ("baseline_i2sb_nfe4_k4", "baseline", str(ROOT / "runs/baselines/i2sb_320kf/model.pt"), 4, 4),
        ("basicvsr_pp_diffeo_w025", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_w025_320kf/model.pt"), 1, 1),
        ("basicvsr_pp_diffeo_w05", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_w05_320kf/model.pt"), 1, 1),
        ("basicvsr_pp_diffeo_allpairs_w005", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_allpairs_w005_320kf/model.pt"), 1, 1),
        ("basicvsr_pp_diffeo_allpairs_w010", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_allpairs_w010_320kf/model.pt"), 1, 1),
        ("basicvsr_pp_diffeo_allpairs_w050", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_allpairs_w050_320kf/model.pt"), 1, 1),
        ("regflow_full_seed20261120_160k", "flow", str(ROOT / "runs/regflow_full_seed20261120_160k/model.pt"), 1, 1),
        ("regflow_full_seed20261121_160k", "flow", str(ROOT / "runs/regflow_full_seed20261121_160k/model.pt"), 1, 1),
    ]


def load_reval2(device: torch.device) -> DirectUNetRegistration:
    ckpt = torch.load(REG_EVAL2_CKPT, map_location=device, weights_only=True)
    model = DirectUNetRegistration(base=int(ckpt["base"])).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return model


def preload_domains(segmenter, device: torch.device, requested: set[str] | None = None,
                    limit: int = 0) -> dict[str, list[dict]]:
    """Preload all 4 domains with exact official ROI and center_yx rules."""
    suites: dict[str, list[dict]] = {}

    # 1. CMRx TEST & VALI
    for dom in ("test", "vali"):
        if requested is not None and dom not in requested:
            continue
        root = Path(CMRX_ROOT).resolve()
        paths = read_manifest(CMRX_ROOT, str(ROOT / f"data/splits/{dom.upper()}.txt"))
        if limit:
            paths = paths[:limit]
        items = []
        for p in paths:
            hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
            lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
            rel = p.relative_to(root).as_posix()
            pid = resolve_case_id(rel)
            with torch.no_grad():
                seg = segmenter(hr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
            myo_union = np.any(seg == 2, axis=0)
            lv_union = np.any(seg == 3, axis=0)
            roi_mask = None
            center_yx = None
            if int(myo_union.sum()) >= 30 and int(lv_union.sum()) >= 20:
                roi_mask = myo_union
                ys, xs = np.where(lv_union)
                center_yx = (float(ys.mean()), float(xs.mean()))
            items.append({"name": rel, "patient": pid, "hr": hr, "lr": lr, "roi": roi_mask, "center_yx": center_yx, "seg_hr_lv": seg == 3})
        suites[dom] = items

    # 2. ACDC20s
    acdc_dir = ROOT / "data/acdc_noleak"
    acdc_lines = [l.strip() for l in (acdc_dir / "ACDC_TEST20_STRATIFIED.txt").read_text().splitlines() if l.strip()]
    if requested is not None and 'acdc20s' not in requested:
        acdc_lines = []
    elif limit:
        acdc_lines = acdc_lines[:limit]
    acdc_items = []
    for rel in acdc_lines:
        sp = acdc_dir / "hr" / rel
        hr, _ = normalized_cine(load_cine(sp, key="HR", layout="HWT"))
        lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        pid = rel.split("_")[0]
        with torch.no_grad():
            seg = segmenter(hr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
        myo_union = np.any(seg == 2, axis=0)
        lv_union = np.any(seg == 3, axis=0)
        roi_mask = myo_union if int(myo_union.sum()) >= 30 else None
        center_yx = None
        if int(lv_union.sum()) >= 20:
            ys, xs = np.where(lv_union)
            center_yx = (float(ys.mean()), float(xs.mean()))
        acdc_items.append({"name": sp.name, "patient": pid, "hr": hr, "lr": lr, "roi": roi_mask, "center_yx": center_yx, "seg_hr_lv": seg == 3})
    suites["acdc20s"] = acdc_items

    # 3. TEST242 (no cardiac segmenter)
    t242_root = Path(TEST242_ROOT).resolve()
    t242_paths = [] if requested is not None and 'test242' not in requested else read_manifest(TEST242_ROOT, TEST242_LIST)
    if limit:
        t242_paths = t242_paths[:limit]
    t242_items = []
    for p in t242_paths:
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        rel = p.relative_to(t242_root).as_posix()
        pid = resolve_case_id(rel)
        t242_items.append({"name": rel, "patient": pid, "hr": hr, "lr": lr, "roi": None, "center_yx": None, "seg_hr_lv": None})
    suites["test242"] = t242_items

    return suites


def reconstruct_arm(kind: str, loaded, lr: torch.Tensor, out_size: tuple[int, int], nfe: int, k_samples: int, device: torch.device) -> torch.Tensor:
    if kind == "bicubic":
        return F.interpolate(lr, size=out_size, mode="bicubic", align_corners=False)
    if kind == "flow":
        codec, cond, vel, mode = loaded
        sr, _ = reconstruct_arm_cine(codec, cond, vel, mode, lr, out_size, steps=nfe, seed=20261119, batch_size=2, device=device)
        return sr
    model, model_name, _, _ = loaded
    sr, _ = infer_baseline_cine(model, model_name, lr, out_size, batch_size=2, nfe=nfe, k_samples=k_samples, sigma_max=0.15, seed=20261119, device=device)
    return sr


def compute_frame_diff_decomposition(sr_t1hw: torch.Tensor, hr_t1hw: torch.Tensor, roi_mask: np.ndarray | None) -> dict[str, float]:
    """Pixel-level OLS decomposition: d_hat = a * d_hr + eps."""
    d_sr = (sr_t1hw[1:, 0] - sr_t1hw[:-1, 0]).detach().cpu().numpy().astype(np.float64)
    d_hr = (hr_t1hw[1:, 0] - hr_t1hw[:-1, 0]).detach().cpu().numpy().astype(np.float64)

    def _stats(a: np.ndarray, b: np.ndarray, prefix: str) -> dict[str, float]:
        x = b.ravel()  # HR diff
        y = a.ravel()  # SR diff
        e_hr = float(np.dot(x, x))
        e_sr = float(np.dot(y, y))
        r_e = e_sr / max(e_hr, 1e-12)
        ols_a = float(np.dot(y, x)) / max(e_hr, 1e-12)
        eps = y - ols_a * x
        e_res = float(np.dot(eps, eps))
        res_ratio = e_res / max(e_hr, 1e-12)
        uncentered_r2 = (ols_a * ols_a * e_hr) / max(e_sr, 1e-12) if e_sr > 1e-12 else 0.0
        xc = x - x.mean()
        yc = y - y.mean()
        denom = math.sqrt(float(np.dot(xc, xc)) * float(np.dot(yc, yc)))
        pearson_r = float(np.dot(xc, yc)) / denom if denom > 1e-12 else 0.0
        coherent_r2 = pearson_r * pearson_r
        return {
            f"{prefix}r_E": r_e,
            f"{prefix}ols_a": ols_a,
            f"{prefix}pearson_r": pearson_r,
            f"{prefix}coherent_r2": coherent_r2,
            f"{prefix}uncentered_r2": uncentered_r2,
            f"{prefix}residual_energy_ratio": res_ratio,
        }

    out = _stats(d_sr, d_hr, "")
    if roi_mask is not None and bool(np.any(roi_mask)):
        out.update(_stats(d_sr[:, roi_mask], d_hr[:, roi_mask], "roi_"))
    else:
        out.update(_stats(d_sr, d_hr, "roi_"))
    return out


def write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def run_codec_ceiling(suites: dict[str, list[dict]], reval2: DirectUNetRegistration, device: torch.device) -> None:
    """Evaluate frozen Gaussian Codec HR -> encode_target -> decode -> HR_hat ceiling."""
    print("[Codec Ceiling] Starting on CMRx TEST & ACDC20s...", flush=True)
    reg_hr = load_frozen_hr_reg(REG_HR_CKPT, device)
    reg_eval1 = load_independent_registration(REG_EVAL1_CKPT, device)
    codec, _, _, _ = load_sr_arm(str(ROOT / "runs/regflow_full_160k/model.pt"), None, device)

    all_per_cine = []
    summary_rows = []
    for dom in ("test", "acdc20s"):
        items = suites[dom]
        per_cine = []
        for it in items:
            hr = it["hr"]
            lr = it["lr"]
            out_size = tuple(hr.shape[-2:])
            windows = cine_windows(lr, getattr(codec, "condition_mode", "three-frame"))
            outs = []
            with torch.no_grad():
                for first in range(0, len(hr), 2):
                    hr_b = hr[first : first + 2].to(device)
                    lr_b = lr[first : first + 2].to(device)
                    win_b = windows[first : first + 2].to(device)
                    z_mean, _ = codec.encode_target(hr_b, lr_b)
                    rec_b = codec.decode(z_mean, lr_b, out_size, lr_window=win_b)
                    outs.append(rec_b.cpu())
            sr = torch.cat(outs, dim=0)
            m = evaluate_single_cine(sr, hr, reg_hr=reg_hr, reg_eval=reg_eval1, roi_mask_hw=it["roi"], center_yx=it["center_yx"], compute_ext_flow=True, compute_tvl1=False)
            m2 = compute_dvf_and_strain_metrics(sr, hr, reval2, roi_mask_hw=it["roi"], center_yx=it["center_yx"])
            row = {
                "domain": dom,
                "name": it["name"],
                "patient": it["patient"],
                "psnr": m["psnr"],
                "ssim": m["ssim"],
                "E_ratio": m["E_ratio"],
                "abs_log_E_ratio": m["abs_log_E_ratio"],
                "dvf_epe_roi": m["dvf_epe_roi"],
                "reval_dvf_epe_roi": m["reval_dvf_epe_roi"],
                "reval2_dvf_epe_roi": m2["dvf_epe_roi"],
                "ext_dvf_epe_roi": m["ext_dvf_epe_roi"],
                "strain_rad_mae": m["strain_rad_mae"],
                "reval_strain_rad_mae": m["reval_strain_rad_mae"],
                "reval2_strain_rad_mae": m2["strain_rad_mae"],
            }
            per_cine.append(row)
            all_per_cine.append(row)

        patients = sorted({r["patient"] for r in per_cine})
        num_keys = [k for k in per_cine[0] if k not in ("domain", "name", "patient")]
        srow = {"domain": dom, "n_cines": len(per_cine), "n_patients": len(patients)}
        for k in num_keys:
            pvals = [float(np.mean([r[k] for r in per_cine if r["patient"] == p and np.isfinite(r[k])])) for p in patients]
            srow[k] = float(np.mean(pvals))
        summary_rows.append(srow)
        print(
            f"[Codec Ceiling {dom:7s}] PSNR={srow['psnr']:.3f} | SSIM={srow['ssim']:.4f} | rE={srow['E_ratio']:.4f} | "
            f"RHR={srow['dvf_epe_roi']:.4f} | Reval1={srow['reval_dvf_epe_roi']:.4f} | Reval2={srow['reval2_dvf_epe_roi']:.4f} | FB={srow['ext_dvf_epe_roi']:.4f}",
            flush=True,
        )

    write_csv(HANDOFF_V4 / "diagnostics/codec_ceiling_per_cine.csv", all_per_cine)
    write_csv(HANDOFF_V4 / "diagnostics/codec_ceiling_summary.csv", summary_rows)
    print("[Codec Ceiling] Saved diagnostics/codec_ceiling_summary.csv", flush=True)


def run_aligned_lr_norm_sensitivity(suites: dict[str, list[dict]], reval2: DirectUNetRegistration, device: torch.device) -> None:
    """LR-only inference normalization sensitivity using exact official evaluate_single_cine."""
    print("[LR-Norm v4] Starting on CMRx TEST...", flush=True)
    reg_hr = load_frozen_hr_reg(REG_HR_CKPT, device)
    reg_eval1 = load_independent_registration(REG_EVAL1_CKPT, device)
    items = suites["test"]

    arm_lookup = {a[0]: a for a in get_all_v4_arms()}
    selected_names = [
        "baseline_basicvsr_pp",
        "baseline_stadnet",
        "baseline_i2sb_nfe4",
        "basicvsr_pp_diffeo_w05",
        "basicvsr_pp_diffeo_allpairs_w010",
        "g0_flow_160k",
        "tdcons_160k",
        "regflow_full_160k",
    ]
    out_rows = []
    for name in selected_names:
        _, kind, ckpt, nfe, k_samples = arm_lookup[name]
        loaded = load_sr_arm(ckpt, None, device) if kind == "flow" else load_baseline_checkpoint(ckpt, device)
        for norm_mode in ("oracle_hr_peak", "practical_lr_peak"):
            by_pid: dict[str, list[dict[str, float]]] = {}
            for it in items:
                hr = it["hr"]
                lr = it["lr"]
                out_size = tuple(hr.shape[-2:])
                if norm_mode == "oracle_hr_peak":
                    lr_in = lr
                    scale_back = 1.0
                else:
                    lr_peak = float(lr.abs().max().item())
                    lr_in = lr / lr_peak if lr_peak > 0 else lr
                    scale_back = lr_peak if lr_peak > 0 else 1.0
                sr = reconstruct_arm(kind, loaded, lr_in, out_size, nfe, k_samples, device) * scale_back
                m = evaluate_single_cine(sr, hr, reg_hr=reg_hr, reg_eval=reg_eval1, roi_mask_hw=it["roi"], center_yx=it["center_yx"], compute_ext_flow=True, compute_tvl1=False)
                m2 = compute_dvf_and_strain_metrics(sr, hr, reval2, roi_mask_hw=it["roi"], center_yx=it["center_yx"])
                by_pid.setdefault(it["patient"], []).append({
                    "psnr": m["psnr"],
                    "ssim": m["ssim"],
                    "E_ratio": m["E_ratio"],
                    "abs_log_E_ratio": m["abs_log_E_ratio"],
                    "dvf_epe_roi": m["dvf_epe_roi"],
                    "reval_dvf_epe_roi": m["reval_dvf_epe_roi"],
                    "reval2_dvf_epe_roi": m2["dvf_epe_roi"],
                    "ext_dvf_epe_roi": m["ext_dvf_epe_roi"],
                })
            keys = list(next(iter(by_pid.values()))[0].keys())
            row = {"method": name, "norm_mode": norm_mode, "n_patients": len(by_pid)}
            for k in keys:
                row[k] = float(np.mean([float(np.mean([x[k] for x in v])) for v in by_pid.values()]))
            out_rows.append(row)
            print(
                f"[LR-Norm v4] {name:32s} | {norm_mode:17s} | PSNR={row['psnr']:.4f} | rE={row['E_ratio']:.4f} | "
                f"RHR={row['dvf_epe_roi']:.4f} | Reval1={row['reval_dvf_epe_roi']:.4f} | Reval2={row['reval2_dvf_epe_roi']:.4f} | FB={row['ext_dvf_epe_roi']:.4f}",
                flush=True,
            )

    write_csv(HANDOFF_V4 / "diagnostics/lr_norm_sensitivity_cmrx_test_v4.csv", out_rows)
    print("[LR-Norm v4] Saved diagnostics/lr_norm_sensitivity_cmrx_test_v4.csv", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--rank", type=int, required=True)
    p.add_argument("--world-size", type=int, default=3)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.perf_counter()
    print(f"[Rank {args.rank}/{args.world_size}] Starting on {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'cpu'})", flush=True)

    segmenter = load_cardiac_segmenter(SEG_CKPT, device)
    reval2 = load_reval2(device)
    suites = preload_domains(segmenter, device)
    print(f"[Rank {args.rank}] Preloaded 4 domains in {time.perf_counter()-t0:.1f}s: " + ", ".join(f"{k}={len(v)}" for k, v in suites.items()), flush=True)

    all_arms = get_all_v4_arms()
    my_arms = [a for idx, a in enumerate(all_arms) if idx % args.world_size == args.rank]

    for name, kind, ckpt, nfe, k_samples in my_arms:
        loaded = None
        if kind == "flow":
            loaded = load_sr_arm(ckpt, None, device)
        elif kind == "baseline":
            loaded = load_baseline_checkpoint(ckpt, device)

        for dom in ("test", "acdc20s", "test242", "vali"):
            rc_path = REVAL2_CACHE / dom / f"{name}.csv"
            fd_path = FDIFF_CACHE / dom / f"{name}.csv"
            need_fd = dom in ("test", "acdc20s")
            if rc_path.is_file() and (not need_fd or fd_path.is_file()):
                print(f"[Rank {args.rank}] SKIP cached {dom}/{name}", flush=True)
                continue

            t_arm = time.perf_counter()
            r2_rows = []
            fd_rows = []
            for it in suites[dom]:
                out_size = tuple(it["hr"].shape[-2:])
                sr = reconstruct_arm(kind, loaded, it["lr"], out_size, nfe, k_samples, device)
                m2 = compute_dvf_and_strain_metrics(sr, it["hr"], reval2, roi_mask_hw=it["roi"], center_yx=it["center_yx"])
                r2_rows.append({
                    "name": it["name"],
                    "patient": it["patient"],
                    "method": name,
                    "reval2_dvf_epe_roi": m2["dvf_epe_roi"],
                    "reval2_strain_rad_mae": m2["strain_rad_mae"],
                })
                if need_fd:
                    fd = compute_frame_diff_decomposition(sr, it["hr"], it["roi"])
                    fd_rows.append({"name": it["name"], "patient": it["patient"], "method": name, **fd})

            write_csv(rc_path, r2_rows)
            if need_fd:
                write_csv(fd_path, fd_rows)
            p_epe = np.mean([np.mean([r["reval2_dvf_epe_roi"] for r in r2_rows if r["patient"] == p]) for p in sorted({r["patient"] for r in r2_rows})])
            print(f"[Rank {args.rank}] DONE {dom:7s}/{name:32s} | reval2_EPE={p_epe:.4f} ({time.perf_counter()-t_arm:.1f}s)", flush=True)

    # Extra diagnostics assigned to rank 0 and rank 1
    if args.rank == 0:
        run_codec_ceiling(suites, reval2, device)
    elif args.rank == 1:
        run_aligned_lr_norm_sensitivity(suites, reval2, device)

    print(f"[Rank {args.rank}] ALL ASSIGNED TASKS COMPLETE in {time.perf_counter()-t0:.1f}s!", flush=True)


if __name__ == "__main__":
    main()
