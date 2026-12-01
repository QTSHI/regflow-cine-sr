#!/usr/bin/env python3
"""v8 Zero-Retraining Forensic Add-Ons:
1. Exact matched baseline/Diffeo spectral audit (SwinIR w=0/0.50, I2SB w=0/0.50) merged with v7 17-arm spectra -> 21 arms.
2. Complete B=100,000 paired patient bootstrap for 2D Attention-UNet (CMRx TEST & ACDC20s).
3. Quantitative spatial spike anatomy of v2_unfrozen_lowlr_w050 (border vs interior vs clamped PSNR).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.registry import infer_baseline_cine, load_baseline_checkpoint
from regflow_sr.cli import normalized_cine
from regflow_sr.data import load_cine, make_lr, read_manifest
from regflow_sr.v2_haar_flow import haar_dwt, load_v2_checkpoint

CMRX = Path("/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr")
OUT = ROOT / "runs_v8_media"


def paired_bootstrap_100k(a: np.ndarray, b: np.ndarray, B: int = 100000, seed: int = 20261116) -> dict:
    diff = np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64)
    n = len(diff)
    rng = np.random.default_rng(seed)
    boot = np.empty(B, dtype=np.float64)
    for s in range(0, B, 4096):
        e = min(B, s + 4096)
        boot[s:e] = diff[rng.integers(n, size=(e - s, n))].mean(axis=1)
    mean_d = float(diff.mean())
    lo, hi = float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))
    p_centered = float((1 + np.sum(np.abs(boot - mean_d) >= abs(mean_d))) / (B + 1))
    p_pct = float(2.0 * min((1 + np.sum(boot <= 0.0)) / (B + 1), (1 + np.sum(boot >= 0.0)) / (B + 1)))
    return {
        "n_patients": n, "left_mean": float(np.mean(a)), "right_mean": float(np.mean(b)),
        "mean_difference": mean_d, "ci_low": lo, "ci_high": hi,
        "p_raw": p_centered, "p_percentile_inv": min(1.0, p_pct),
    }


@torch.no_grad()
def run_matched_spectra_and_spike_audit(device: torch.device) -> None:
    spec_dir = OUT / "spectral_audit_v8"
    spec_dir.mkdir(parents=True, exist_ok=True)
    paths = read_manifest(CMRX, ROOT / "data/splits/TEST.txt")

    h, w = 128, 128
    win = torch.outer(torch.hann_window(h, device=device), torch.hann_window(w, device=device))
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    corners = torch.zeros((h, w), dtype=torch.bool, device=device)
    for cy, cx in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
        corners |= ((yy - cy) ** 2 + (xx - cx) ** 2) <= 10 ** 2
    non_dc = ~(((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= 3 ** 2)
    border_mask = (yy < 8) | (yy >= h - 8) | (xx < 8) | (xx >= w - 8)

    bvsr, _, _, _ = load_baseline_checkpoint(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt", device)
    new_specs = [
        ("SwinIR", "swinir", ROOT / "runs/baselines/swinir_320kf/model.pt", 1),
        ("SwinIR_Diffeo_w050", "swinir", ROOT / "runs_v6_media/swinir_diffeo_w050_320kf/model.pt", 1),
        ("I2SB_NFE4", "i2sb", ROOT / "runs/baselines/i2sb_320kf/model.pt", 4),
        ("I2SB_Diffeo_w050", "i2sb", ROOT / "runs_v6_media/i2sb_diffeo_w050_320kf/model.pt", 4),
    ]
    loaded = [(lbl, mname, load_baseline_checkpoint(p, device)[0], nfe) for lbl, mname, p, nfe in new_specs]
    lowlr_m, lowlr_cfg = load_v2_checkpoint(ROOT / "runs_v7_media/v2_unfrozen_lowlr_w050/model.pt", device)

    per_patient: dict[tuple[str, str], list[dict]] = {}
    spike_pat: dict[str, list[dict]] = {}

    for idx, path in enumerate(paths):
        pid = path.name.split("_")[0]
        hr, _ = normalized_cine(load_cine(path, key="HR", layout="HWT"))
        lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        hr_g = hr.to(device)
        det_g = bvsr(lr.to(device), (h, w))

        for lbl, mname, mod, nfe in loaded:
            sr, _ = infer_baseline_cine(mod, mname, lr, (h, w), nfe=nfe, seed=20261119, device=device)
            sr = sr.to(device)
            c_img, _ = haar_dwt(sr)
            e_img = c_img.square().mean(dim=(0, 2, 3)).cpu().numpy()
            c_res, _ = haar_dwt(sr - det_g)
            e_res = c_res.square().mean(dim=(0, 2, 3)).cpu().numpy()
            c_td, _ = haar_dwt(sr[1:] - sr[:-1])
            e_td = c_td.square().mean(dim=(0, 2, 3)).cpu().numpy()
            centered = (sr[:, 0] - sr[:, 0].mean(dim=(-2, -1), keepdim=True)) * win[None]
            pwr = torch.fft.fftshift(torch.fft.fft2(centered), dim=(-2, -1)).abs().square()
            nyq_frac = float((pwr[:, corners].sum() / pwr[:, non_dc].sum().clamp_min(1e-12)).item())
            hf_sum = float(e_img[1] + e_img[2] + e_img[3]) + 1e-12
            per_patient.setdefault((lbl, pid), []).append({
                "fft_nyquist_corner_frac": nyq_frac,
                "img_LL": float(e_img[0]), "img_LH": float(e_img[1]), "img_HL": float(e_img[2]), "img_HH": float(e_img[3]),
                "res_LL": float(e_res[0]), "res_LH": float(e_res[1]), "res_HL": float(e_res[2]), "res_HH": float(e_res[3]),
                "td_LL": float(e_td[0]), "td_LH": float(e_td[1]), "td_HL": float(e_td[2]), "td_HH": float(e_td[3]),
                "img_HH_frac_of_HF": float(e_img[3] / hf_sum),
            })

        # Unfrozen lowLR spike anatomy
        gen = torch.Generator(device=device).manual_seed(20261119)
        sr_lo = lowlr_m(lr[None].to(device), (h, w), rho=lowlr_cfg["rho"], eta=0.45, generator=gen)[0]
        err2 = (sr_lo - hr_g).square()
        clamped = sr_lo.clamp(0.0, 1.0)
        c_err2 = (clamped - hr_g).square()
        out01 = (sr_lo < -0.05) | (sr_lo > 1.05)
        extr = sr_lo.abs() > 2.0
        border_mse_share = float((err2[:, 0, border_mask].sum() / err2[:, 0].sum().clamp_min(1e-12)).item())
        spike_pat.setdefault(pid, []).append({
            "psnr_unclamped": float(-10.0 * np.log10(max(err2.mean().item(), 1e-12))),
            "psnr_clamped01": float(-10.0 * np.log10(max(c_err2.mean().item(), 1e-12))),
            "psnr_interior_unclamped": float(-10.0 * np.log10(max(err2[:, 0, ~border_mask].mean().item(), 1e-12))),
            "psnr_interior_clamped01": float(-10.0 * np.log10(max(c_err2[:, 0, ~border_mask].mean().item(), 1e-12))),
            "frac_outside_01_pct": float(out01.float().mean().item() * 100.0),
            "frac_abs_gt_2_pct": float(extr.float().mean().item() * 100.0),
            "border_8px_mse_share_pct": border_mse_share * 100.0,
            "min_val": float(sr_lo.min().item()),
            "max_val": float(sr_lo.max().item()),
        })
        if (idx + 1) % 60 == 0:
            print(f"v8 spectral+spike: {idx+1}/{len(paths)} cines", flush=True)

    # Merge new 4 arms with existing 17-arm v7 spectral audit in logical display order
    v7_sum = pd.read_csv(ROOT / "runs_v7_media/spectral_audit_v7_full/spectral_summary.csv")
    v7_pat = pd.read_csv(ROOT / "runs_v7_media/spectral_audit_v7_full/spectral_per_patient.csv")
    keys = [c for c in v7_sum.columns if c not in ("arm", "n_patients")]
    new_sum_rows, new_pat_rows = [], []
    for lbl, _, _, _ in new_specs:
        pids = sorted({pid for (a, pid) in per_patient if a == lbl})
        p_rows = []
        for pid in pids:
            vals = per_patient[(lbl, pid)]
            prow = {"arm": lbl, "patient": pid, **{k: float(np.mean([v[k] for v in vals])) for k in keys}}
            p_rows.append(prow)
            new_pat_rows.append(prow)
        new_sum_rows.append({"arm": lbl, "n_patients": len(pids), **{k: float(np.mean([r[k] for r in p_rows])) for k in keys}})

    all_sum = pd.concat([v7_sum, pd.DataFrame(new_sum_rows)], ignore_index=True)
    order = [
        "HR_Reference",
        "SwinIR", "SwinIR_Diffeo_w050",
        "BasicVSR++", "BasicVSR++_Diffeo_w050",
        "I2SB_NFE4", "I2SB_Diffeo_w010", "I2SB_Diffeo_w050",
        "v2_sel_eta045", "v2_sel_eta100",
        "v2_det_eta045", "v2_det_eta100",
        "v2_flow_only_eta045",
        "v2_open_hh_eta045",
        "v2_stress_w200_closed_hh", "v2_stress_w200_open_hh",
        "v2_stress_w500_closed_hh", "v2_stress_w500_open_hh",
        "v2_unfrozen_w000", "v2_unfrozen_lowlr_w050", "v2_no_stop_grad_eta045",
    ]
    all_sum["__ord"] = all_sum["arm"].map({a: i for i, a in enumerate(order)})
    all_sum = all_sum.sort_values("__ord").drop(columns="__ord").reset_index(drop=True)
    all_sum.to_csv(spec_dir / "spectral_summary.csv", index=False)
    pd.concat([v7_pat, pd.DataFrame(new_pat_rows)], ignore_index=True).to_csv(spec_dir / "spectral_per_patient.csv", index=False)
    print("\n=== 21-Arm Spectral Summary (Key Columns) ===")
    print(all_sum[["arm", "fft_nyquist_corner_frac", "img_LH", "img_HL", "img_HH", "res_LL", "res_HH"]].to_string(index=False))

    # Summarize unfrozen lowLR spike audit across 24 patients
    s_keys = list(next(iter(spike_pat.values()))[0].keys())
    pat_means = [{k: float(np.mean([r[k] for r in rows])) for k in s_keys} for rows in spike_pat.values()]
    spike_summary = {k: float(np.mean([p[k] for p in pat_means])) for k in s_keys}
    spike_summary["n_patients"] = len(spike_pat)
    (OUT / "unfrozen_lowlr_spike_audit.json").write_text(json.dumps(spike_summary, indent=2) + "\n")
    print("\n=== Unfrozen Low-LR Spike Audit (CMRx TEST, n=24) ===")
    print(json.dumps(spike_summary, indent=2))


def run_attnunet_paired_bootstrap() -> None:
    rows = []
    specs = [
        ("cmrx_test", "attnunet_cmrx_test_patients.csv", ["signed_PER_err_pct", "abs_PER_err_pct", "abs_ef_curve_err_pp"]),
        ("acdc20s", "attnunet_acdc20s_patients.csv", ["dice_lv", "dice_myo", "abs_lvef_err_vs_gt_pp", "abs_PER_err_pct", "abs_ef_curve_err_pp"]),
    ]
    pairs = [
        ("v2_selected_seed20261119", "v2_flow_only"),
        ("v2_selected_seed20261119", "baseline_basicvsr_pp"),
        ("v2_selected_seed20261119", "regflow_full_160k"),
        ("v2_selected_seed20261119", "baseline_i2sb_nfe4"),
        ("basicvsr_pp_diffeo_allpairs_w050", "baseline_basicvsr_pp"),
    ]
    for dom, fn, cols in specs:
        df = pd.read_csv(ROOT / "runs_v7_media/second_segmenter_attnunet" / fn)
        for l, r in pairs:
            dl = df[df["arm"] == l].sort_values("patient")
            dr = df[df["arm"] == r].sort_values("patient")
            assert list(dl["patient"]) == list(dr["patient"])
            for col in cols:
                res = paired_bootstrap_100k(dl[col].to_numpy(), dr[col].to_numpy())
                rows.append({"domain": dom, "left_arm": l, "right_arm": r, "metric": col, **res})
    out_df = pd.DataFrame(rows)
    pvals = out_df["p_raw"].to_numpy(dtype=float)
    n = len(pvals)
    order = np.argsort(pvals)
    ranked = pvals[order]
    q = np.clip(np.minimum.accumulate((ranked * n / np.arange(1, n + 1))[::-1])[::-1], 0.0, 1.0)
    q_out = np.empty_like(q)
    q_out[order] = q
    out_df["q_BH"] = q_out
    out_csv = OUT / "attnunet_paired_contrasts_v8.csv"
    out_df.to_csv(out_csv, index=False, float_format="%.17g")
    print(f"\nSaved {len(rows)} Attention-UNet B=100,000 paired contrasts (with q_BH) -> {out_csv}")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    run_matched_spectra_and_spike_audit(device)
    run_attnunet_paired_bootstrap()


if __name__ == "__main__":
    main()
