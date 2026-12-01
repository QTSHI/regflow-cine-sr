#!/usr/bin/env python3
"""Backfill missing CMRx TEST K=8 uncertainty calibration for v2 models and run
ACDC20s 5-pathology subtype + Bland-Altman + outlier slice forensic audit."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

PY = "/home/shiquantao/miniconda3/envs/stadnet/bin/python"
CMRX = "/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr"
OUT = ROOT / "runs_v7_media"
UNIFIED_V6 = ROOT / "final_media_handoff_v6/stats/per_patient_unified/acdc20s"


def backfill_cmrx_k8(gpu: int) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1")
    jobs = [
        ("selected_seed20261119", ROOT / "runs_v6_media/v2_w050_rho085_seed20261119/model.pt"),
        ("seed20261120", ROOT / "runs_v6_media/v2_selected_seed20261120/model.pt"),
        ("seed20261121", ROOT / "runs_v6_media/v2_selected_seed20261121/model.pt"),
        ("flow_only", ROOT / "runs_v6_media/v2_selected_flow_only/model.pt"),
        ("iid_noise", ROOT / "runs_v6_media/v2_selected_iid_noise/model.pt"),
    ]
    for label, ckpt in jobs:
        dest = OUT / f"v2_k8_cmrx_test_{label}"
        if (dest / "summary.json").is_file():
            continue
        cmd = [
            PY, "-u", "eval/eval_uncertainty_k8.py",
            "--domain", "cmrx", "--kind", "v2", "--checkpoint", str(ckpt),
            "--eta", "0.45", "--data-root", CMRX, "--list", "data/splits/TEST.txt",
            "--k-samples", "8", "--B", "100000", "--seed", "20261119",
            "--out", str(dest), "--label", label, "--device", "cuda",
        ]
        print(f"[GPU {gpu}] CMRx TEST K=8 -> {label}", flush=True)
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)


def run_acdc_lvef_pathology_audit() -> None:
    out_dir = OUT / "acdc20s_lvef_pathology_audit"
    out_dir.mkdir(parents=True, exist_ok=True)
    am = json.loads((ROOT / "data/acdc_noleak/MANIFEST.json").read_text())
    grp_map = {p["pid"]: p["group"] for p in am["patients"]}

    arms = [
        ("hr_ref", "HR Reference", ROOT / "runs/acdc20s_hr_ref/per_patient_metrics.csv"),
        ("bicubic", "Bicubic", UNIFIED_V6 / "bicubic.csv"),
        ("baseline_stadnet", "STADNet", UNIFIED_V6 / "baseline_stadnet.csv"),
        ("baseline_basicvsr", "BasicVSR", UNIFIED_V6 / "baseline_basicvsr.csv"),
        ("baseline_basicvsr_pp", "BasicVSR++", UNIFIED_V6 / "baseline_basicvsr_pp.csv"),
        ("baseline_i2sb_nfe4", "I2SB-NFE4", UNIFIED_V6 / "baseline_i2sb_nfe4.csv"),
        ("regflow_full_160k", "Latent-RegFlow", UNIFIED_V6 / "regflow_full_160k.csv"),
        ("v2_selected_seed20261119", "Wavelet-RegFlow (1-sample)", UNIFIED_V6 / "v2_selected_seed20261119.csv"),
        ("v2_three_seed_avg", "Wavelet-RegFlow (3-seed avg)", UNIFIED_V6 / "v2_three_seed_avg.csv"),
        ("v2_flow_only", "Wavelet-RegFlow (w/o L_mot)", UNIFIED_V6 / "v2_flow_only.csv"),
        ("v2_k8_post_mean", "Wavelet-RegFlow (K=8 mean)", ROOT / "runs_v6_media/v2_k8_acdc20s_selected_seed20261119/per_patient_metrics.csv"),
    ]
    # Locate HR reference patient CSV cleanly if path differs
    if not arms[0][2].is_file():
        v4_master = pd.read_csv(ROOT / "final_revision_handoff_v4/tables/patient_means_all_domains_v4.csv")
        hr_row = v4_master[(v4_master["domain"] == "acdc20s") & (v4_master["method"] == "hr_ref")]
        if len(hr_row):
            arms[0] = ("hr_ref", "HR Reference", Path(str(hr_row.iloc[0]["source"])) / "per_patient_metrics.csv")

    dfs = {}
    for key, label, path in arms:
        if path.is_file():
            df = pd.read_csv(path).set_index("patient")
            df["group"] = [grp_map[p] for p in df.index]
            dfs[key] = (label, df)

    # 1. Per-patient combined ledger (including GT LVEF from gt/*.npz)
    pids = sorted(dfs["v2_selected_seed20261119"][1].index)
    gt_info = {}
    for pid in pids:
        g = np.load(ROOT / f"data/acdc_noleak/gt/{pid}.npz")
        sp = tuple(float(x) for x in g["spacing_xyz"])
        vox_ml = (sp[0] * sp[1] * sp[2]) / 1000.0
        edv = float((g["ed_gt"] == 3).sum() * vox_ml)
        esv = float((g["es_gt"] == 3).sum() * vox_ml)
        gt_lvef = float((edv - esv) / max(edv, 1e-6) * 100.0)
        gt_info[pid] = {"group": grp_map[pid], "gt_edv_ml": edv, "gt_esv_ml": esv, "gt_lvef_pct": gt_lvef,
                        "dx_mm": sp[0], "dy_mm": sp[1], "dz_mm": sp[2], "n_slices": int(g["ed_gt"].shape[0])}

    patient_rows = []
    for pid in pids:
        row = {"patient": pid, **gt_info[pid]}
        for key, (label, df) in dfs.items():
            if pid in df.index:
                row[f"{key}_signed_err"] = float(df.loc[pid, "lvef_err_vs_gt_pp"])
                row[f"{key}_abs_err"] = float(df.loc[pid, "abs_lvef_err_vs_gt_pp"])
                row[f"{key}_dice_myo"] = float(df.loc[pid, "dice_myo"])
                row[f"{key}_dice_lv"] = float(df.loc[pid, "dice_lv"])
        patient_rows.append(row)
    p_df = pd.DataFrame(patient_rows)
    p_df.to_csv(out_dir / "acdc20s_patient_lvef_breakdown.csv", index=False, float_format="%.6f")

    # 2. 5-Pathology group summary + Bland-Altman statistics
    grp_rows = []
    ba_rows = []
    for key, (label, df) in dfs.items():
        signed = df.loc[pids, "lvef_err_vs_gt_pp"].to_numpy(dtype=np.float64)
        abs_e = df.loc[pids, "abs_lvef_err_vs_gt_pp"].to_numpy(dtype=np.float64)
        bias = float(np.mean(signed))
        sd = float(np.std(signed, ddof=1))
        ba_rows.append({
            "arm": key, "label": label, "n": len(pids),
            "mae_pp": float(np.mean(abs_e)),
            "median_ae_pp": float(np.median(abs_e)),
            "bias_pp": bias, "sd_pp": sd,
            "loa_low_pp": bias - 1.96 * sd, "loa_high_pp": bias + 1.96 * sd,
            "max_abs_err_pp": float(np.max(abs_e)),
            "worst_patient": pids[int(np.argmax(abs_e))],
        })
        for grp in ("DCM", "HCM", "MINF", "NOR", "RV"):
            sub_p = [p for p in pids if grp_map[p] == grp]
            grp_rows.append({
                "arm": key, "label": label, "group": grp, "n": len(sub_p),
                "abs_lvef_err_mean": float(df.loc[sub_p, "abs_lvef_err_vs_gt_pp"].mean()),
                "signed_lvef_err_mean": float(df.loc[sub_p, "lvef_err_vs_gt_pp"].mean()),
                "dice_myo_mean": float(df.loc[sub_p, "dice_myo"].mean()),
                "abs_PER_err_mean": float(df.loc[sub_p, "abs_PER_err_pct"].mean()) if "abs_PER_err_pct" in df.columns else float("nan"),
            })
    pd.DataFrame(grp_rows).to_csv(out_dir / "acdc20s_pathology_subtype_summary.csv", index=False, float_format="%.6f")
    pd.DataFrame(ba_rows).to_csv(out_dir / "acdc20s_bland_altman_summary.csv", index=False, float_format="%.6f")

    # 3. Paired bootstrap (B=100,000) for Wavelet-RegFlow vs comparators on abs_lvef_err_vs_gt_pp
    rng = np.random.default_rng(20261116)
    B = 100000
    paired_rows = []
    v2_vals = dfs["v2_selected_seed20261119"][1].loc[pids, "abs_lvef_err_vs_gt_pp"].to_numpy(dtype=np.float64)
    v2_k8 = dfs["v2_k8_post_mean"][1].loc[pids, "abs_lvef_err_vs_gt_pp"].to_numpy(dtype=np.float64)
    for lhs_name, lhs_vals in (("v2_1sample", v2_vals), ("v2_k8_mean", v2_k8)):
        for key, (label, df) in dfs.items():
            rhs = df.loc[pids, "abs_lvef_err_vs_gt_pp"].to_numpy(dtype=np.float64)
            d = lhs_vals - rhs
            obs = float(d.mean())
            boot = np.empty(B)
            for s in range(0, B, 4096):
                e = min(B, s + 4096)
                boot[s:e] = d[rng.integers(len(d), size=(e - s, len(d)))].mean(axis=1)
            ext = int(np.count_nonzero(np.abs(boot - obs) >= abs(obs)))
            paired_rows.append({
                "lhs": lhs_name, "rhs": key, "rhs_label": label,
                "lhs_mean": float(lhs_vals.mean()), "rhs_mean": float(rhs.mean()),
                "paired_diff": obs, "ci_low": float(np.quantile(boot, 0.025)),
                "ci_high": float(np.quantile(boot, 0.975)), "p_raw": (ext + 1) / (B + 1),
                "n_worse": int((d > 0).sum()), "n_better": int((d < 0).sum()),
            })
    pd.DataFrame(paired_rows).to_csv(out_dir / "acdc20s_lvef_paired_bootstrap.csv", index=False, float_format="%.6f")
    print(f"Saved ACDC20s pathology + Bland-Altman audit -> {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=1)
    p.add_argument("--skip-k8", action="store_true")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    run_acdc_lvef_pathology_audit()
    if not args.skip_k8:
        backfill_cmrx_k8(args.gpu)


if __name__ == "__main__":
    main()
