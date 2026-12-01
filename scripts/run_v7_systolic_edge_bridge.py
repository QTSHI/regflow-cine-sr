#!/usr/bin/env python3
"""Dual-domain (CMRx TEST & ACDC20s) endocardial normal-gradient vs |PER err| audit:
- Both full-cycle AND HR-defined systolic-window (t in [t_ED, t_ES]) gradients
- Arm-level AND patient-paired within-subject correlations with bootstrap 95% CIs
- Transparent subset sensitivity: orig23, orig22 (no Bicubic), non-cheating learned, all v7 arms."""
from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import ndimage, stats
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.registry import load_baseline_checkpoint
from eval.metrics_motion import load_cardiac_segmenter
from regflow_sr.cli import normalized_cine
from regflow_sr.data import load_cine, make_lr, read_manifest
from regflow_sr.v2_haar_flow import load_v2_checkpoint
from scripts.eval_cine_suite import load_sr_arm, reconstruct_v2_cine
from scripts.run_v4_reval2_and_diagnostics import CMRX_ROOT, SEG_CKPT, get_all_v4_arms, reconstruct_arm


def boundary_sums_window(hr, sr, lv, prob_hr, prob_sr, frame_indices):
    values = np.zeros(5, dtype=np.float64)
    for t in frame_indices:
        mask = lv[t]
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
        for i, image in enumerate((hr[t], sr[t], prob_hr[t], prob_sr[t])):
            gy, gx = np.gradient(image.astype(np.float64))
            values[i] += np.abs(gy * ny + gx * nx)[ring].sum()
        values[4] += ring.sum()
    return values


def probabilities(segmenter, cine, device):
    parts = []
    with torch.no_grad():
        for frames in cine.split(4):
            parts.append(segmenter(frames.to(device).clamp(0, 1)).softmax(dim=1).cpu())
    return torch.cat(parts)


def ratio(a, b):
    return float(a / b) if b > 1e-12 else float("nan")


def systolic_indices(volume_hr: np.ndarray) -> list[int]:
    """HR-defined systolic contraction window from t_ED (max V) to t_ES (min V) cyclically."""
    t_len = len(volume_hr)
    t_ed = int(np.argmax(volume_hr))
    t_es = int(np.argmin(volume_hr))
    if t_ed == t_es:
        return list(range(t_len))
    idxs = [t_ed]
    cur = t_ed
    for _ in range(t_len):
        cur = (cur + 1) % t_len
        idxs.append(cur)
        if cur == t_es:
            break
    return idxs


def boot_corr_ci(x: np.ndarray, y: np.ndarray, B: int = 10000, seed: int = 20261116) -> dict:
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if len(x) < 4 or np.ptp(x) == 0 or np.ptp(y) == 0:
        return {"n": int(len(x)), "r": float("nan"), "r_lo": float("nan"), "r_hi": float("nan"), "p_r": float("nan"),
                "rho": float("nan"), "rho_lo": float("nan"), "rho_hi": float("nan"), "p_rho": float("nan")}
    r_obs, p_r = stats.pearsonr(x, y)
    rho_obs, p_rho = stats.spearmanr(x, y)
    rng = np.random.default_rng(seed)
    rs, rhos = [], []
    n = len(x)
    for _ in range(B):
        idx = rng.integers(n, size=n)
        xb, yb = x[idx], y[idx]
        if np.ptp(xb) > 0 and np.ptp(yb) > 0:
            rs.append(float(stats.pearsonr(xb, yb).statistic))
            rhos.append(float(stats.spearmanr(xb, yb).statistic))
    return {
        "n": int(n),
        "r": float(r_obs), "r_lo": float(np.quantile(rs, 0.025)), "r_hi": float(np.quantile(rs, 0.975)), "p_r": float(p_r),
        "rho": float(rho_obs), "rho_lo": float(np.quantile(rhos, 0.025)), "rho_hi": float(np.quantile(rhos, 0.975)), "p_rho": float(p_rho),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--out", default=str(ROOT / "runs_v7_media/systolic_edge_bridge"))
    args = p.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)
    acdc = ROOT / "data/acdc_noleak"

    domains = [
        ("cmrx_test", Path(CMRX_ROOT), ROOT / "data/splits/TEST.txt"),
        ("acdc20s", acdc / "hr", acdc / "ACDC_TEST20_STRATIFIED.txt"),
    ]

    # 23 original arms + key v2 arms (including matched-eta det_045 & det_100)
    arms = [(name, kind, ckpt, nfe, samples, 1.0, "orig23") for (name, kind, ckpt, nfe, samples) in get_all_v4_arms()[:23]]
    v2_extra = [
        ("v2_selected_seed20261119", "v2", str(ROOT / "runs_v6_media/v2_w050_rho085_seed20261119/model.pt"), 1, 1, 0.45, "v2"),
        ("v2_seed20261120", "v2", str(ROOT / "runs_v6_media/v2_selected_seed20261120/model.pt"), 1, 1, 0.45, "v2"),
        ("v2_seed20261121", "v2", str(ROOT / "runs_v6_media/v2_selected_seed20261121/model.pt"), 1, 1, 0.45, "v2"),
        ("v2_flow_only", "v2", str(ROOT / "runs_v6_media/v2_selected_flow_only/model.pt"), 1, 1, 0.45, "v2"),
        ("v2_iid_noise", "v2", str(ROOT / "runs_v6_media/v2_selected_iid_noise/model.pt"), 1, 1, 0.45, "v2"),
        ("v2_open_hh", "v2", str(ROOT / "runs_v6_media/v2_selected_open_hh/model.pt"), 1, 1, 0.45, "v2"),
        ("v2_det_eta045", "v2", str(ROOT / "runs_v6_media/v2_selected_det_residual/model.pt"), 1, 1, 0.45, "v2"),
        ("v2_det_eta100", "v2", str(ROOT / "runs_v6_media/v2_selected_det_residual/model.pt"), 1, 1, 1.00, "v2"),
        ("v2_no_stop_grad", "v2", str(ROOT / "runs_v6_media/v2_selected_no_stop_grad/model.pt"), 1, 1, 0.45, "v2"),
    ]
    arms.extend(v2_extra)

    # Pre-cache HR cines, HR segmentations, and HR-defined systolic windows per patient
    domain_cache = {}
    for dom, droot, manifest in domains:
        grouped = defaultdict(list)
        for path in read_manifest(droot, manifest):
            grouped[path.name.split("_")[0]].append(path)
        p_cache = {}
        for pid, paths in sorted(grouped.items()):
            slices = []
            vol_hr = None
            for sp in sorted(paths):
                hr, _ = normalized_cine(load_cine(sp, key="HR", layout="HWT"))
                lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
                prob_hr = probabilities(segmenter, hr, device)
                seg_hr = prob_hr.argmax(1).numpy()
                vh = (seg_hr == 3).sum(axis=(1, 2)).astype(np.float64)
                vol_hr = vh.copy() if vol_hr is None else (vol_hr + vh)
                slices.append((hr, lr, prob_hr, seg_hr))
            sys_idx = systolic_indices(vol_hr)
            p_cache[pid] = {"slices": slices, "vol_hr": vol_hr, "sys_idx": sys_idx}
        domain_cache[dom] = p_cache
        print(f"Pre-cached {dom}: {len(p_cache)} patients", flush=True)

    patient_rows = []
    for name, kind, ckpt, nfe, samples, eta, cohort_tag in arms:
        if kind == "flow":
            loaded = load_sr_arm(ckpt, None, device)
        elif kind == "baseline":
            loaded = load_baseline_checkpoint(ckpt, device)
        elif kind == "v2":
            loaded = load_v2_checkpoint(ckpt, device)
        else:
            loaded = None

        for dom, p_cache in domain_cache.items():
            for pid, pinfo in sorted(p_cache.items()):
                sums_all = np.zeros(5, dtype=np.float64)
                sums_sys = np.zeros(5, dtype=np.float64)
                vol_sr = None
                sys_idx = pinfo["sys_idx"]
                for hr, lr, prob_hr, seg_hr in pinfo["slices"]:
                    out_size = tuple(hr.shape[-2:])
                    if kind == "v2":
                        sr, _ = reconstruct_v2_cine(*loaded, lr, out_size, seed=20261119, eta=eta, device=device)
                    else:
                        sr = reconstruct_arm(kind, loaded, lr, out_size, nfe, samples, device).cpu()
                    prob_sr = probabilities(segmenter, sr, device)
                    seg_sr = prob_sr.argmax(1).numpy()
                    all_idx = list(range(hr.shape[0]))
                    sums_all += boundary_sums_window(hr[:, 0].numpy(), sr[:, 0].numpy(), seg_hr == 3,
                                                     prob_hr[:, 3].numpy(), prob_sr[:, 3].numpy(), all_idx)
                    sums_sys += boundary_sums_window(hr[:, 0].numpy(), sr[:, 0].numpy(), seg_hr == 3,
                                                     prob_hr[:, 3].numpy(), prob_sr[:, 3].numpy(), sys_idx)
                    vs = (seg_sr == 3).sum(axis=(1, 2)).astype(np.float64)
                    vol_sr = vs.copy() if vol_sr is None else (vol_sr + vs)

                vol_hr = pinfo["vol_hr"]
                per_hr = -float(np.gradient(vol_hr).min())
                per_sr = -float(np.gradient(vol_sr).min())
                signed_per = 100.0 * (ratio(per_sr, per_hr) - 1.0)
                patient_rows.append({
                    "domain": dom, "arm": name, "cohort_tag": cohort_tag, "patient": pid,
                    "n_sys_frames": len(sys_idx), "n_all_frames": len(vol_hr),
                    "grad_ret_all": ratio(sums_all[1], sums_all[0]),
                    "softmax_grad_ret_all": ratio(sums_all[3], sums_all[2]),
                    "grad_ret_sys": ratio(sums_sys[1], sums_sys[0]),
                    "softmax_grad_ret_sys": ratio(sums_sys[3], sums_sys[2]),
                    "peak_volume_rate_retention": ratio(per_sr, per_hr),
                    "sPER_pct": signed_per, "abs_PER_err_pct": abs(signed_per),
                })
        print(f"Edge bridge done: {name}", flush=True)
        del loaded

    pdf = pd.DataFrame(patient_rows)
    pdf.to_csv(out / "systolic_edge_bridge_patients.csv", index=False, float_format="%.8f")

    # Arm-level summary
    mcols = ["grad_ret_all", "softmax_grad_ret_all", "grad_ret_sys", "softmax_grad_ret_sys",
             "peak_volume_rate_retention", "sPER_pct", "abs_PER_err_pct"]
    arm_df = pdf.groupby(["domain", "arm", "cohort_tag"], as_index=False)[mcols].mean(numeric_only=True)
    arm_df.to_csv(out / "systolic_edge_bridge_arms.csv", index=False, float_format="%.8f")

    # Subset correlation audit (both arm-level and patient-paired within-subject)
    cheating = {"basicvsr_pp_diffeo_w025", "basicvsr_pp_diffeo_w05", "basicvsr_pp_diffeo_allpairs_w005",
                "basicvsr_pp_diffeo_allpairs_w010", "basicvsr_pp_diffeo_allpairs_w050", "v2_no_stop_grad"}
    subsets = {
        "orig23_all": lambda df: df["cohort_tag"] == "orig23",
        "orig22_no_bicubic": lambda df: (df["cohort_tag"] == "orig23") & (df["arm"] != "bicubic"),
        "orig17_noncheating_learned": lambda df: (df["cohort_tag"] == "orig23") & (df["arm"] != "bicubic") & (~df["arm"].isin(cheating)),
        "all_v7_arms": lambda df: pd.Series(True, index=df.index),
        "v7_noncheating_learned": lambda df: (df["arm"] != "bicubic") & (~df["arm"].isin(cheating)),
    }

    assoc_rows = []
    for dom in ("cmrx_test", "acdc20s"):
        sub_arm_dom = arm_df[arm_df["domain"] == dom]
        sub_pat_dom = pdf[pdf["domain"] == dom]
        for sname, mask_fn in subsets.items():
            sa = sub_arm_dom[mask_fn(sub_arm_dom)]
            sp = sub_pat_dom[mask_fn(sub_pat_dom)]
            for feat in ("grad_ret_all", "grad_ret_sys", "softmax_grad_ret_all", "softmax_grad_ret_sys"):
                c = boot_corr_ci(sa[feat].to_numpy(float), sa["abs_PER_err_pct"].to_numpy(float))
                # Within-patient correlations across arms
                p_rhos, p_rs = [], []
                for _, g in sp.groupby("patient"):
                    gx, gy = g[feat].to_numpy(float), g["abs_PER_err_pct"].to_numpy(float)
                    if np.ptp(gx) > 0 and np.ptp(gy) > 0:
                        p_rhos.append(float(stats.spearmanr(gx, gy).statistic))
                        p_rs.append(float(stats.pearsonr(gx, gy).statistic))
                p_rhos_a = np.asarray(p_rhos, dtype=float)
                # Bootstrap CI of mean within-patient rho across patients
                rng = np.random.default_rng(20261116)
                b_m = [float(p_rhos_a[rng.integers(len(p_rhos_a), size=len(p_rhos_a))].mean()) for _ in range(10000)]
                assoc_rows.append({
                    "domain": dom, "subset": sname, "feature": feat,
                    "n_arms": c["n"],
                    "arm_pearson_r": c["r"], "arm_r_ci_lo": c["r_lo"], "arm_r_ci_hi": c["r_hi"], "arm_p_r": c["p_r"],
                    "arm_spearman_rho": c["rho"], "arm_rho_ci_lo": c["rho_lo"], "arm_rho_ci_hi": c["rho_hi"], "arm_p_rho": c["p_rho"],
                    "within_pat_mean_r": float(np.mean(p_rs)),
                    "within_pat_mean_rho": float(p_rhos_a.mean()),
                    "within_pat_median_rho": float(np.median(p_rhos_a)),
                    "within_pat_rho_ci_lo": float(np.quantile(b_m, 0.025)),
                    "within_pat_rho_ci_hi": float(np.quantile(b_m, 0.975)),
                    "n_patients": len(p_rhos_a),
                })
    adf = pd.DataFrame(assoc_rows)
    adf.to_csv(out / "systolic_edge_bridge_associations.csv", index=False, float_format="%.6f")
    (out / "receipt.json").write_text(json.dumps({"complete": True, "n_arms": len(arms), "n_patient_rows": len(pdf)}, indent=2) + "\n")
    print(f"Saved systolic & patient-paired edge bridge audit -> {out}", flush=True)


if __name__ == "__main__":
    main()
