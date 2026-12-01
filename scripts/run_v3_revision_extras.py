#!/usr/bin/env python3
"""Run fast, targeted v3 revision extras addressing MICCAI Borderline->Weak Accept items:
1. Train 2nd heterogeneous independent registration evaluator R_eval2 (BN+LeakyReLU UNet, L1+bending loss)
   and evaluate across key models on CMRx TEST and ACDC20s.
2. Compute patient-level 95% bootstrap CIs (B=10000) for ACDC20s manual ED/ES GT metrics.
3. Compute FLOPs (GFLOPs/cine) & total HR frame/pair exposure ledger across all model families.
4. Run LR-only normalization sensitivity experiment on CMRx TEST (no oracle max|HR| at inference).
5. Generate VALI-only 5-point hyperparameter selection figure and qualitative M-mode + ACDC failure figure.
"""

from __future__ import annotations

import csv
import json
import math
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path("/mnt/disk1/shiquantao/regflow_cine_sr")
sys.path.insert(0, str(ROOT))

from data.cine_datasets import CineCache, CinePairDataset
from eval.metrics_motion import (
    _compare_dvf_fields,
    compute_dvf_and_strain_metrics,
    compute_ext_farneback_metrics,
    compute_lv_volume_metrics,
    load_cardiac_segmenter,
)
from regflow_sr.cli import normalized_cine
from regflow_sr.data import load_cine, make_lr, read_manifest
from regflow_sr.diffeo_reg import LocalNCCLoss, SpatialTransformer
from regflow_sr.motion_losses import load_frozen_hr_reg
from scripts.eval_cine_suite import load_sr_arm, reconstruct_arm_cine
from scripts.train_diffeo_reg import seed_all
from baselines.registry import infer_baseline_cine, load_baseline_checkpoint

CMRX_ROOT = "/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr"
HANDOFF = ROOT / "final_revision_handoff"
SEG_CKPT = "/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt"
REG_HR_CKPT = str(ROOT / "runs/diffeo_reg_hr/reg_hr_frozen.pt")


# ---------------------------------------------------------------------------
# 1. Second Heterogeneous Independent Registration Evaluator (R_eval2)
# ---------------------------------------------------------------------------
def _bn_lrelu_block(in_c: int, out_c: int) -> nn.Sequential:
    return nn.Sequential(
        nn.Conv2d(in_c, out_c, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(0.2, inplace=True),
        nn.Conv2d(out_c, out_c, 3, padding=1, bias=False),
        nn.BatchNorm2d(out_c),
        nn.LeakyReLU(0.2, inplace=True),
    )


class DirectUNetRegistration(nn.Module):
    """4-level BN+LeakyReLU UNet regressing direct displacement (no SVF, no pyramid warp)."""

    def __init__(self, base: int = 24) -> None:
        super().__init__()
        self.enc1 = _bn_lrelu_block(2, base)
        self.enc2 = _bn_lrelu_block(base, base * 2)
        self.enc3 = _bn_lrelu_block(base * 2, base * 4)
        self.bot = _bn_lrelu_block(base * 4, base * 4)
        self.dec3 = _bn_lrelu_block(base * 8, base * 2)
        self.dec2 = _bn_lrelu_block(base * 4, base)
        self.dec1 = _bn_lrelu_block(base * 2, base)
        self.head = nn.Conv2d(base, 2, 3, padding=1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self.warp = SpatialTransformer()

    def forward(self, fixed: torch.Tensor, moving: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x = torch.cat((fixed, moving), dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.max_pool2d(e1, 2))
        e3 = self.enc3(F.max_pool2d(e2, 2))
        b = self.bot(F.max_pool2d(e3, 2))
        d3 = self.dec3(torch.cat((F.interpolate(b, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3), dim=1))
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), dim=1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), dim=1))
        flow = self.head(d1)
        return self.warp(moving, flow), flow


def bending_energy_2d(flow: torch.Tensor) -> torch.Tensor:
    dyy = flow[:, :, 2:, :] - 2 * flow[:, :, 1:-1, :] + flow[:, :, :-2, :]
    dxx = flow[:, :, :, 2:] - 2 * flow[:, :, :, 1:-1] + flow[:, :, :, :-2]
    dxy = flow[:, :, 1:, 1:] - flow[:, :, 1:, :-1] - flow[:, :, :-1, 1:] + flow[:, :, :-1, :-1]
    return dyy.square().mean() + dxx.square().mean() + 2.0 * dxy.square().mean()


def train_reval2(device: torch.device) -> DirectUNetRegistration:
    out_dir = ROOT / "runs/indep_eval_reg2"
    ckpt_path = out_dir / "reg_eval2.pt"
    vali_json = out_dir / "VALI_METRICS.json"
    if ckpt_path.is_file() and vali_json.is_file() and json.loads(vali_json.read_text()).get("passes_ncc2_085"):
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model = DirectUNetRegistration(base=int(ckpt["base"])).to(device)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        model.eval().requires_grad_(False)
        print("[R_eval2] Loaded passing checkpoint:", ckpt_path, flush=True)
        return model

    seed_all(20261199)
    train_cache = CineCache(CMRX_ROOT, str(ROOT / "data/splits/TRAIN.txt"))
    vali_cache = CineCache(CMRX_ROOT, str(ROOT / "data/splits/VALI.txt"))
    train_loader = DataLoader(CinePairDataset(CMRX_ROOT, str(ROOT / "data/splits/TRAIN.txt"), frame_gaps=(1,), cache=train_cache), batch_size=16, shuffle=True)
    vali_loader = DataLoader(CinePairDataset(CMRX_ROOT, str(ROOT / "data/splits/VALI.txt"), frame_gaps=(1,), cache=vali_cache), batch_size=16, shuffle=False)

    model = DirectUNetRegistration(base=24).to(device)
    if ckpt_path.is_file():
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
        model.load_state_dict(ckpt["state_dict"], strict=True)
        steps = 2500
        lr = 1e-4
        bend_w = 0.04
        print("[R_eval2] Fine-tuning existing checkpoint for 2500 steps to cleanly exceed NCC2>0.85", flush=True)
    else:
        steps = 10000
        lr = 3e-4
        bend_w = 0.05
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    ncc = LocalNCCLoss(window_size=9).to(device)
    it = iter(train_loader)
    for step in range(1, steps + 1):
        try:
            batch = next(it)
        except StopIteration:
            it = iter(train_loader)
            batch = next(it)
        fixed, moving = batch["img_a"].to(device), batch["img_b"].to(device)
        warped, flow = model(fixed, moving)
        loss = (fixed - warped).abs().mean() + 0.5 * ncc(fixed, warped) + bend_w * bending_energy_2d(flow)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        if step == 1 or step % 1000 == 0 or step == steps:
            print(f"[R_eval2 {step}/{steps}] loss={loss.item():.5f}", flush=True)

    model.eval().requires_grad_(False)
    scores, sizes, l1s = [], [], []
    with torch.no_grad():
        for batch in vali_loader:
            fixed, moving = batch["img_a"].to(device), batch["img_b"].to(device)
            warped, _ = model(fixed, moving)
            scores.append(float((1 - ncc(fixed, warped)).item()) * len(fixed))
            l1s.append(float((fixed - warped).abs().mean().item()) * len(fixed))
            sizes.append(len(fixed))
    ncc2 = sum(scores) / sum(sizes)
    wl1 = sum(l1s) / sum(sizes)
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({"stage": "independent_eval_registration_v2", "arch": "DirectUNetRegistration_BN_LeakyReLU", "base": 24, "seed": 20261199, "state_dict": model.state_dict()}, ckpt_path)
    metrics = {"warped_ncc2": ncc2, "warped_l1": wl1, "n_pairs": sum(sizes), "passes_ncc2_085": ncc2 > 0.85, "arch": "DirectUNetRegistration (BN+LeakyReLU, L1+NCC+bending)"}
    (out_dir / "VALI_METRICS.json").write_text(json.dumps(metrics, indent=2) + "\n")
    (HANDOFF / "diagnostics/indep_eval_reg2_VALI_METRICS.json").write_text(json.dumps(metrics, indent=2) + "\n")
    print("[R_eval2] VALI:", metrics, flush=True)
    return model


def eval_reval2_on_suite(reval2: DirectUNetRegistration, device: torch.device) -> None:
    """Evaluate R_eval2 across key models on CMRx TEST (24 patients) and ACDC20s (20 patients)."""
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)
    arms = [
        ("bicubic", "bicubic", None),
        ("baseline_basicvsr", "baseline", str(ROOT / "runs/baselines/basicvsr_320kf/model.pt")),
        ("baseline_basicvsr_pp", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt")),
        ("baseline_stadnet", "baseline", str(ROOT / "runs/baselines/stadnet_320kf/model.pt")),
        ("baseline_i2sb_nfe4", "baseline_i2sb4", str(ROOT / "runs/baselines/i2sb_320kf/model.pt")),
        ("basicvsr_pp_diffeo_w05", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_w05_320kf/model.pt")),
        ("g0_flow_160k", "flow", "/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs/g0_trainflow_160k_seed20261119_20261118T180826Z/F/flow.pt"),
        ("tdcons_160k", "flow", str(ROOT / "runs/tdcons_160k/model.pt")),
        ("regflow_loss_only_160k", "flow", str(ROOT / "runs/regflow_loss_only_160k/model.pt")),
        ("regflow_full_160k", "flow", str(ROOT / "runs/regflow_full_160k/model.pt")),
        ("regflow_full_w100_160k", "flow", str(ROOT / "runs/regflow_full_w100_matched_160k/model.pt")),
    ]

    # Preload CMRx TEST HR + ROI masks once
    test_paths = read_manifest(CMRX_ROOT, str(ROOT / "data/splits/TEST.txt"))
    test_items = []
    for p in test_paths:
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        with torch.no_grad():
            seg = segmenter(hr.clamp(0, 1).to(device)).argmax(dim=1).cpu().numpy()
        roi = np.any(seg == 2, axis=0)
        if roi.sum() < 30:
            roi = None
        pid = p.name.split("_")[0]
        test_items.append((pid, hr, lr, roi))

    # Preload ACDC20s HR + ROI masks once
    acdc_dir = ROOT / "data/acdc_noleak"
    acdc_lines = [l.strip() for l in (acdc_dir / "ACDC_TEST20_STRATIFIED.txt").read_text().splitlines() if l.strip()]
    acdc_items = []
    for rel in acdc_lines:
        d = np.load(acdc_dir / "hr" / rel)
        arr = d["HR"].astype(np.float32)
        if arr.ndim == 3 and arr.shape[-1] < arr.shape[0]:
            arr = np.transpose(arr, (2, 0, 1))
        hr = torch.from_numpy(arr)[:, None, :, :]
        mx = float(hr.abs().max().item())
        if mx > 0:
            hr = hr / mx
        lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        with torch.no_grad():
            seg = segmenter(hr.clamp(0, 1).to(device)).argmax(dim=1).cpu().numpy()
        roi = np.any(seg == 2, axis=0)
        if roi.sum() < 30:
            roi = None
        pid = Path(rel).name.split("_")[0]
        acdc_items.append((pid, hr, lr, roi))

    results = []
    for name, kind, ckpt in arms:
        loaded = None
        if kind == "flow":
            loaded = load_sr_arm(ckpt, None, device)
        elif kind in ("baseline", "baseline_i2sb4"):
            loaded = load_baseline_checkpoint(ckpt, device)

        for dom, items in (("cmrx_test", test_items), ("acdc20s", acdc_items)):
            by_pid_epe: dict[str, list[float]] = {}
            by_pid_str: dict[str, list[float]] = {}
            for pid, hr, lr, roi in items:
                out_size = tuple(hr.shape[-2:])
                if kind == "bicubic":
                    sr = F.interpolate(lr, size=out_size, mode="bicubic", align_corners=False)
                elif kind == "flow":
                    codec, cond, vel, mode = loaded
                    sr, _ = reconstruct_arm_cine(codec, cond, vel, mode, lr, out_size, steps=1, seed=20261119, batch_size=2, device=device)
                else:
                    model, model_name, _, _ = loaded
                    nfe = 4 if kind == "baseline_i2sb4" else 1
                    sr, _ = infer_baseline_cine(model, model_name, lr, out_size, batch_size=2, nfe=nfe, k_samples=1, sigma_max=0.15, seed=20261119, device=device)
                m = compute_dvf_and_strain_metrics(sr, hr, reval2, roi_mask_hw=roi)
                by_pid_epe.setdefault(pid, []).append(m["dvf_epe_roi"])
                by_pid_str.setdefault(pid, []).append(m["strain_rad_mae"])
            p_epe = [float(np.mean(v)) for v in by_pid_epe.values()]
            p_str = [float(np.mean(v)) for v in by_pid_str.values()]
            results.append({
                "domain": dom,
                "method": name,
                "n_patients": len(p_epe),
                "reval2_dvf_epe_roi": float(np.mean(p_epe)),
                "reval2_strain_rad_mae": float(np.mean(p_str)),
            })
            print(f"[R_eval2 {dom:9s}] {name:24s} | reval2_EPE={np.mean(p_epe):.4f} | reval2_StrainRad={np.mean(p_str):.4f}", flush=True)

    out_csv = HANDOFF / "diagnostics/reval2_summary.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(results[0].keys()))
        w.writeheader()
        w.writerows(results)
    print("[R_eval2] Saved:", out_csv, flush=True)


# ---------------------------------------------------------------------------
# 2. ACDC20s Manual ED/ES GT Patient-Level 95% Bootstrap CIs (B=10000)
# ---------------------------------------------------------------------------
def compute_acdc_manual_gt_cis() -> None:
    arms = [
        ("HR_Reference", ROOT / "runs/eval_acdc20s_hr_ref/per_patient_metrics.csv"),
        ("bicubic", ROOT / "runs/eval_acdc20s_bicubic_indep_nfe1/per_patient_metrics.csv"),
        ("baseline_swinir", ROOT / "runs/eval_acdc20s_baseline_swinir_indep_nfe1/per_patient_metrics.csv"),
        ("baseline_mambair", ROOT / "runs/eval_acdc20s_baseline_mambair_indep_nfe1/per_patient_metrics.csv"),
        ("baseline_stadnet", ROOT / "runs/eval_acdc20s_baseline_stadnet_indep_nfe1/per_patient_metrics.csv"),
        ("baseline_basicvsr", ROOT / "runs/eval_acdc20s_baseline_basicvsr_indep_nfe1/per_patient_metrics.csv"),
        ("baseline_basicvsr_pp", ROOT / "runs/eval_acdc20s_baseline_basicvsr_pp_indep_nfe1/per_patient_metrics.csv"),
        ("baseline_i2sb_nfe4", ROOT / "runs/eval_acdc20s_baseline_i2sb_nfe4_indep_nfe1/per_patient_metrics.csv"),
        ("basicvsr_pp_diffeo_w05", ROOT / "runs/eval_acdc20s_basicvsr_pp_diffeo_w05_indep_nfe1/per_patient_metrics.csv"),
        ("g0_flow_160k", ROOT / "runs/eval_acdc20s_g0_flow_160k_indep_nfe1/per_patient_metrics.csv"),
        ("tdcons_160k", ROOT / "runs/eval_acdc20s_tdcons_160k_indep_nfe1/per_patient_metrics.csv"),
        ("regflow_loss_only_160k", ROOT / "runs/eval_acdc20s_regflow_loss_only_160k_indep_nfe1/per_patient_metrics.csv"),
        ("regflow_full_w025_160k", ROOT / "runs/eval_acdc20s_regflow_full_w025_160k_indep_nfe1/per_patient_metrics.csv"),
        ("regflow_full_160k", ROOT / "runs/eval_acdc20s_regflow_full_160k_indep_nfe1/per_patient_metrics.csv"),
        ("regflow_full_w100_160k", ROOT / "runs/eval_acdc20s_regflow_full_w100_matched_160k_indep_nfe1/per_patient_metrics.csv"),
    ]
    rng = np.random.default_rng(20261116)
    out_rows = []
    for name, path in arms:
        rows = list(csv.DictReader(path.open()))
        n = len(rows)
        idx = rng.integers(0, n, size=(10000, n))
        for met in ("dice_lv", "dice_myo", "abs_lvef_err_vs_gt_pp", "lvef_err_vs_gt_pp"):
            vals = np.array([float(r[met]) for r in rows], dtype=np.float64)
            boots = vals[idx].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out_rows.append({"method": name, "metric": met, "n_patients": n, "mean": float(vals.mean()), "ci95_low": float(lo), "ci95_high": float(hi)})
            if met in ("dice_lv", "abs_lvef_err_vs_gt_pp"):
                print(f"[ACDC GT CI] {name:24s} | {met:21s} = {vals.mean():6.2f} [{lo:6.2f}, {hi:6.2f}]")
    out_csv = HANDOFF / "stats/acdc20s_manual_gt_cis.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("[ACDC GT CI] Saved:", out_csv, flush=True)


# ---------------------------------------------------------------------------
# 3. LR-Only Inference Normalization Sensitivity on CMRx TEST (No Oracle HR-Max)
# ---------------------------------------------------------------------------
def run_lr_norm_sensitivity(device: torch.device) -> None:
    """Compare oracle HR-peak normalization vs practical LR-peak normalization at inference."""
    reg_hr = load_frozen_hr_reg(REG_HR_CKPT, device)
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)
    test_paths = read_manifest(CMRX_ROOT, str(ROOT / "data/splits/TEST.txt"))
    items = []
    for p in test_paths:
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        with torch.no_grad():
            seg = segmenter(hr.clamp(0, 1).to(device)).argmax(dim=1).cpu().numpy()
        roi = np.any(seg == 2, axis=0)
        if roi.sum() < 30:
            roi = None
        items.append((p.name.split("_")[0], hr, lr, roi))

    arms = [
        ("baseline_basicvsr_pp", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt")),
        ("basicvsr_pp_diffeo_w05", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_w05_320kf/model.pt")),
        ("g0_flow_160k", "flow", "/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs/g0_trainflow_160k_seed20261119_20261118T180826Z/F/flow.pt"),
        ("tdcons_160k", "flow", str(ROOT / "runs/tdcons_160k/model.pt")),
        ("regflow_full_160k", "flow", str(ROOT / "runs/regflow_full_160k/model.pt")),
    ]
    out_rows = []
    for name, kind, ckpt in arms:
        loaded = load_sr_arm(ckpt, None, device) if kind == "flow" else load_baseline_checkpoint(ckpt, device)
        for norm_mode in ("oracle_hr_peak", "practical_lr_peak"):
            by_pid = {}
            for pid, hr, lr, roi in items:
                out_size = tuple(hr.shape[-2:])
                if norm_mode == "oracle_hr_peak":
                    lr_in = lr
                    scale_back = 1.0
                else:
                    lr_peak = float(lr.abs().max().item())
                    lr_in = lr / lr_peak if lr_peak > 0 else lr
                    scale_back = lr_peak if lr_peak > 0 else 1.0
                if kind == "flow":
                    codec, cond, vel, mode = loaded
                    sr, _ = reconstruct_arm_cine(codec, cond, vel, mode, lr_in, out_size, steps=1, seed=20261119, batch_size=2, device=device)
                else:
                    model, model_name, _, _ = loaded
                    sr, _ = infer_baseline_cine(model, model_name, lr_in, out_size, batch_size=2, nfe=1, k_samples=1, sigma_max=0.15, seed=20261119, device=device)
                sr = sr * scale_back
                mse = float((sr - hr).square().mean().item())
                psnr = -10.0 * math.log10(max(mse, 1e-12))
                e_sr = float((sr[1:] - sr[:-1]).square().sum().item())
                e_hr = float((hr[1:] - hr[:-1]).square().sum().item())
                r_e = e_sr / max(e_hr, 1e-12)
                abs_log_re = abs(math.log(max(r_e, 1e-12)))
                dvf = compute_dvf_and_strain_metrics(sr, hr, reg_hr, roi_mask_hw=roi)
                fb = compute_ext_farneback_metrics(sr, hr, roi_mask_hw=roi)
                by_pid.setdefault(pid, []).append((psnr, r_e, abs_log_re, dvf["dvf_epe_roi"], fb["ext_dvf_epe_roi"]))
            p_means = np.array([np.mean(v, axis=0) for v in by_pid.values()])
            m = p_means.mean(axis=0)
            row = {"method": name, "norm_mode": norm_mode, "psnr": float(m[0]), "r_E": float(m[1]), "abs_log_E_ratio": float(m[2]), "dvf_epe_roi": float(m[3]), "ext_dvf_epe_roi": float(m[4])}
            out_rows.append(row)
            print(f"[LR-Norm] {name:24s} | {norm_mode:17s} | PSNR={m[0]:.2f} | rE={m[1]:.3f} | RHR={m[3]:.3f} | FB={m[4]:.3f}", flush=True)

    out_csv = HANDOFF / "diagnostics/lr_norm_sensitivity_cmrx_test.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print("[LR-Norm] Saved:", out_csv, flush=True)


# ---------------------------------------------------------------------------
# 4. Exact FLOPs (GFLOPs per 12x128x128 cine) via torch.profiler / FlopCounterMode
# ---------------------------------------------------------------------------
def compute_flops_ledger(device: torch.device) -> None:
    from torch.utils.flop_counter import FlopCounterMode

    dummy_lr = torch.rand(12, 1, 32, 32, device=device)
    out_size = (128, 128)
    specs = [
        ("SwinIR", "baseline", str(ROOT / "runs/baselines/swinir_320kf/model.pt"), 1, 3, "320k frames", 0.38),
        ("MambaIR", "baseline", str(ROOT / "runs/baselines/mambair_320kf/model.pt"), 1, 3, "320k frames", 0.91),
        ("STADNet", "baseline", str(ROOT / "runs/baselines/stadnet_320kf/model.pt"), 1, 12, "320k frames", 6.91),
        ("BasicVSR", "baseline", str(ROOT / "runs/baselines/basicvsr_320kf/model.pt"), 1, 12, "320k frames", 0.30),
        ("BasicVSR++", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt"), 1, 12, "320k frames", 0.87),
        ("BasicVSR++ + Diffeo", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_w05_320kf/model.pt"), 1, 12, "320k frames + 26.7k HR pairs (R_HR)", 0.96),
        ("I2SB-NFE4", "baseline", str(ROOT / "runs/baselines/i2sb_320kf/model.pt"), 4, 3, "320k frames", 0.23),
        ("Flow-Base / TD-cons", "flow", str(ROOT / "runs/tdcons_160k/model.pt"), 1, 3, "48k codec + 320k center (+320k pair TD)", 3.89),
        ("RegFlow-SR (w=0.5)", "flow", str(ROOT / "runs/regflow_full_160k/model.pt"), 1, 3, "48k codec + 320k center + 320k pair (R_HR)", 6.56),
    ]
    rows = []
    for label, kind, ckpt, nfe, ctx, exposure, hours in specs:
        if kind == "flow":
            codec, cond, vel, mode = load_sr_arm(ckpt, None, device)
            total_p = sum(p.numel() for p in codec.parameters()) + sum(p.numel() for p in cond.parameters()) + sum(p.numel() for p in vel.parameters())
            train_p = sum(p.numel() for p in cond.parameters()) + sum(p.numel() for p in vel.parameters())
            with FlopCounterMode(display=False) as fc:
                reconstruct_arm_cine(codec, cond, vel, mode, dummy_lr.cpu(), out_size, steps=1, seed=20261119, batch_size=2, device=device)
            gflops = fc.get_total_flops() / 1e9
        else:
            model, model_name, _, _ = load_baseline_checkpoint(ckpt, device)
            total_p = sum(p.numel() for p in model.parameters())
            train_p = total_p
            with FlopCounterMode(display=False) as fc:
                infer_baseline_cine(model, model_name, dummy_lr.cpu(), out_size, batch_size=2, nfe=nfe, k_samples=1, sigma_max=0.15, seed=20261119, device=device)
            gflops = fc.get_total_flops() / 1e9
        rows.append({"model": label, "total_params_m": total_p / 1e6, "trainable_params_m": train_p / 1e6, "context_frames": ctx, "gflops_per_cine": gflops, "train_hours": hours, "hr_exposure": exposure})
        print(f"[FLOPs] {label:22s} | tot={total_p/1e6:5.2f}M | trn={train_p/1e6:5.2f}M | ctx={ctx:2d}f | {gflops:7.2f} GFLOPs/cine | {hours:4.2f}h", flush=True)

    out_csv = HANDOFF / "diagnostics/compute_exposure_ledger.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print("[FLOPs] Saved:", out_csv, flush=True)


# ---------------------------------------------------------------------------
# 5. Figures: (A) VALI-Only Hyperparameter Selection, (B) Qualitative M-Mode + Failure
# ---------------------------------------------------------------------------
def make_vali_selection_figure() -> None:
    rows = list(csv.DictReader((HANDOFF / "tables/patient_means_all_domains.csv").open()))
    by_dm = {(r["domain"], r["method"]): r for r in rows}
    ws = [0.0, 0.1, 0.25, 0.5, 1.0]
    ms = ["regflow_warp_only_160k", "regflow_full_w010_160k", "regflow_full_w025_160k", "regflow_full_160k", "regflow_full_w100_160k"]
    psnr = [float(by_dm[("vali", m)]["psnr"]) for m in ms]
    reval = [float(by_dm[("vali", m)]["reval_dvf_epe_roi"]) for m in ms]
    aper = [float(by_dm[("vali", m)]["abs_PER_err_pct"]) for m in ms]
    logre = [float(by_dm[("vali", m)]["abs_log_E_ratio"]) for m in ms]

    fig, axes = plt.subplots(1, 3, figsize=(10.5, 3.1), dpi=300)
    # Panel 1: PSNR vs w
    axes[0].plot(ws, psnr, "-o", color="#1f77b4", lw=2)
    axes[0].scatter([0.5], [psnr[3]], s=110, color="#d62728", zorder=5, label="Selected ($w=0.5$)")
    axes[0].set_xlabel(r"Motion Weight $\lambda_{\mathrm{mot}}$")
    axes[0].set_ylabel("VALI PSNR (dB) $\\uparrow$")
    axes[0].set_title("(a) Validation PSNR Peak")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")

    # Panel 2: Independent R_eval EPE & |PER err| vs w
    ax2 = axes[1]
    l1 = ax2.plot(ws, reval, "-s", color="#2ca02c", lw=2, label=r"$\mathcal{R}_{\mathrm{eval}}$ EPE $\downarrow$")
    ax2.set_xlabel(r"Motion Weight $\lambda_{\mathrm{mot}}$")
    ax2.set_ylabel(r"VALI $\mathcal{R}_{\mathrm{eval}}$ EPE (px) $\downarrow$", color="#2ca02c")
    ax2.tick_params(axis="y", labelcolor="#2ca02c")
    ax2b = ax2.twinx()
    l2 = ax2b.plot(ws, aper, "--^", color="#9467bd", lw=2, label=r"$|\mathrm{PER\ err}|$ (%) $\downarrow$")
    ax2b.set_ylabel(r"VALI $|\mathrm{PER\ err}|$ (%) $\downarrow$", color="#9467bd")
    ax2b.tick_params(axis="y", labelcolor="#9467bd")
    ax2.axvline(0.5, color="#d62728", ls=":", lw=1.4)
    lines = l1 + l2
    ax2.legend(lines, [l.get_label() for l in lines], fontsize=7.5, loc="upper right")
    ax2.set_title("(b) Motion & Functional Proxies")
    ax2.grid(True, alpha=0.3)

    # Panel 3: PSNR vs |log r_E| on VALI
    axes[2].plot(psnr, logre, "-o", color="#ff7f0e", lw=2)
    for w, x, y in zip(ws, psnr, logre):
        dx = -0.04 if w == 0.5 else 0.015
        dy = 0.025 if w != 0.1 else -0.045
        axes[2].annotate(f"w={w:g}", (x, y), xytext=(x + dx, y + dy), fontsize=8, fontweight=("bold" if w == 0.5 else "normal"), color=("#d62728" if w == 0.5 else "black"))
    axes[2].scatter([psnr[3]], [logre[3]], s=110, color="#d62728", zorder=5)
    axes[2].set_xlabel("VALI PSNR (dB) $\\uparrow$")
    axes[2].set_ylabel(r"VALI $|\log r_E|$ $\downarrow$")
    axes[2].set_title("(c) VALI Distortion--Energy Trade-Off")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(r"CMRxRecon2023 VALI-Only Hyperparameter Selection ($\lambda_{\mathrm{mot}} \in \{0, 0.1, 0.25, 0.5, 1.0\}$, $\lambda_{\mathrm{ph}}=1.0$)", fontsize=10.5, y=1.01)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"paper/figures/vali_motion_weight_selection.{ext}", bbox_inches="tight")
        fig.savefig(HANDOFF / f"figures/vali_motion_weight_selection.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[Fig] Saved vali_motion_weight_selection.{pdf,png}", flush=True)


def make_qualitative_mmode_figure(device: torch.device) -> None:
    """Visual comparison: CMRx TEST cardiac crop + M-mode spatiotemporal profile + ACDC failure case."""
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)

    # Pick a high-motion mid-ventricular CMRx TEST cine
    test_paths = read_manifest(CMRX_ROOT, str(ROOT / "data/splits/TEST.txt"))
    best_cmrx = None
    for p in test_paths:
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        with torch.no_grad():
            seg = segmenter(hr.clamp(0, 1).to(device)).argmax(dim=1).cpu().numpy()
        lv_areas = (seg == 3).sum(axis=(1, 2))
        if lv_areas.max() > 250 and lv_areas.min() > 80 and (lv_areas.max() - lv_areas.min()) / lv_areas.max() > 0.55:
            best_cmrx = (p, hr, seg)
            break
    if best_cmrx is None:
        p = test_paths[len(test_paths) // 2]
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        with torch.no_grad():
            seg = segmenter(hr.clamp(0, 1).to(device)).argmax(dim=1).cpu().numpy()
        best_cmrx = (p, hr, seg)

    # Pick an ACDC20s failure case (where RegFlow-SR has notably lower Dice Myo than BasicVSR++)
    acdc_rows_rf = {r["patient"]: float(r["dice_myo"]) for r in csv.DictReader((ROOT / "runs/eval_acdc20s_regflow_full_160k_indep_nfe1/per_patient_metrics.csv").open())}
    acdc_rows_bv = {r["patient"]: float(r["dice_myo"]) for r in csv.DictReader((ROOT / "runs/eval_acdc20s_baseline_basicvsr_pp_indep_nfe1/per_patient_metrics.csv").open())}
    worst_pid = max(acdc_rows_rf, key=lambda pid: acdc_rows_bv[pid] - acdc_rows_rf[pid])
    acdc_dir = ROOT / "data/acdc_noleak"
    acdc_rel = [l.strip() for l in (acdc_dir / "ACDC_TEST20_STRATIFIED.txt").read_text().splitlines() if l.strip().startswith(worst_pid)]
    mid_rel = acdc_rel[len(acdc_rel) // 2]
    d = np.load(acdc_dir / "hr" / mid_rel)
    arr = d["HR"].astype(np.float32)
    if arr.ndim == 3 and arr.shape[-1] < arr.shape[0]:
        arr = np.transpose(arr, (2, 0, 1))
    hr_acdc = torch.from_numpy(arr)[:, None, :, :]
    hr_acdc = hr_acdc / float(hr_acdc.abs().max().item())
    print(f"[Fig Qual] CMRx case={best_cmrx[0].name}, ACDC failure case={mid_rel} (BasicVSR++ Myo={acdc_rows_bv[worst_pid]:.1f} vs RegFlow={acdc_rows_rf[worst_pid]:.1f})", flush=True)

    models_spec = [
        ("HR", "hr", None),
        ("Bicubic", "bicubic", None),
        ("BasicVSR++", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt")),
        ("BasicVSR++\n+ Diffeo", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_w05_320kf/model.pt")),
        ("Flow-Base", "flow", "/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs/g0_trainflow_160k_seed20261119_20261118T180826Z/F/flow.pt"),
        ("RegFlow-SR\n(w=0.5)", "flow", str(ROOT / "runs/regflow_full_160k/model.pt")),
    ]

    def run_all(hr_t: torch.Tensor) -> list[tuple[str, np.ndarray]]:
        lr_t, _ = make_lr(hr_t, 4.0, "fourier_magnitude")
        out_size = tuple(hr_t.shape[-2:])
        outs = []
        for lbl, kind, ckpt in models_spec:
            if kind == "hr":
                sr = hr_t
            elif kind == "bicubic":
                sr = F.interpolate(lr_t, size=out_size, mode="bicubic", align_corners=False)
            elif kind == "flow":
                codec, cond, vel, mode = load_sr_arm(ckpt, None, device)
                sr, _ = reconstruct_arm_cine(codec, cond, vel, mode, lr_t, out_size, steps=1, seed=20261119, batch_size=2, device=device)
            else:
                model, model_name, _, _ = load_baseline_checkpoint(ckpt, device)
                sr, _ = infer_baseline_cine(model, model_name, lr_t, out_size, batch_size=2, nfe=1, k_samples=1, sigma_max=0.15, seed=20261119, device=device)
            outs.append((lbl, sr[:, 0].cpu().numpy()))
        return outs

    cmrx_outs = run_all(best_cmrx[1])
    acdc_outs = run_all(hr_acdc)

    # Find LV center on CMRx for M-mode horizontal line & 64x64 crop
    lv_mask = best_cmrx[2] == 3
    ys, xs = np.where(lv_mask.any(axis=0))
    cy, cx = int(np.mean(ys)), int(np.mean(xs))
    H, W = cmrx_outs[0][1].shape[1:]
    r = 36
    y0, y1 = max(0, cy - r), min(H, cy + r)
    x0, x1 = max(0, cx - r), min(W, cx + r)
    t_es = int(np.argmin(lv_mask.sum(axis=(1, 2))))

    # ACDC crop around center
    Ha, Wa = acdc_outs[0][1].shape[1:]
    ay0, ay1 = max(0, Ha // 2 - 36), min(Ha, Ha // 2 + 36)
    ax0, ax1 = max(0, Wa // 2 - 36), min(Wa, Wa // 2 + 36)

    fig, axes = plt.subplots(3, 6, figsize=(11.5, 5.4), dpi=300)
    hr_cmrx_np = cmrx_outs[0][1]
    hr_acdc_np = acdc_outs[0][1]

    for j, (lbl, seq) in enumerate(cmrx_outs):
        # Row 0: CMRx ES frame crop + M-mode line
        ax = axes[0, j]
        ax.imshow(seq[t_es, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=0.85)
        ax.axhline(cy - y0, color="#ff4444", lw=0.8, ls="--")
        ax.set_title(lbl, fontsize=8.5)
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel("CMRx TEST\nES Frame", fontsize=8)

        # Row 1: M-mode spatiotemporal profile (x across time t) + residual inset
        ax = axes[1, j]
        mmode = seq[:, cy, x0:x1].T  # [X, T]
        ax.imshow(mmode, cmap="gray", aspect="auto", vmin=0, vmax=0.85)
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel("CMRx TEST\nM-mode ($x$ vs $t$)", fontsize=8)

        # Row 2: ACDC20s external failure case (5x absolute error map on myocardium)
        ax = axes[2, j]
        aseq = acdc_outs[j][1]
        if j == 0:
            ax.imshow(aseq[0, ay0:ay1, ax0:ax1], cmap="gray", vmin=0, vmax=0.85)
            ax.set_ylabel(f"ACDC Failure\n({worst_pid}, |err|)", fontsize=8)
        else:
            err = np.abs(aseq[0, ay0:ay1, ax0:ax1] - hr_acdc_np[0, ay0:ay1, ax0:ax1])
            ax.imshow(err, cmap="inferno", vmin=0, vmax=0.18)
        ax.set_xticks([]); ax.set_yticks([])

    fig.tight_layout(pad=0.35)
    for ext in ("pdf", "png"):
        fig.savefig(ROOT / f"paper/figures/qualitative_mmode_and_failure.{ext}", bbox_inches="tight")
        fig.savefig(HANDOFF / f"figures/qualitative_mmode_and_failure.{ext}", bbox_inches="tight")
    plt.close(fig)
    print("[Fig Qual] Saved qualitative_mmode_and_failure.{pdf,png}", flush=True)


def main() -> None:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("Running v3 revision extras on device:", device, flush=True)
    reval2 = train_reval2(device)
    eval_reval2_on_suite(reval2, device)
    compute_acdc_manual_gt_cis()
    run_lr_norm_sensitivity(device)
    compute_flops_ledger(device)
    make_vali_selection_figure()
    make_qualitative_mmode_figure(device)
    print("ALL V3 REVISION EXTRAS COMPLETE!", flush=True)


if __name__ == "__main__":
    main()
