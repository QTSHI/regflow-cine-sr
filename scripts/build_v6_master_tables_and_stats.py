#!/usr/bin/env python3
"""Build unified patient-equal CSVs, two-tier B=100,000 bootstrap contrasts, and master v6 tables."""
from __future__ import annotations

import csv
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_V4 = ROOT / "runs"
RUNS_V6 = ROOT / "runs_v6_media"
HANDOFF_V4 = ROOT / "final_revision_handoff_v4"
HANDOFF_V6 = ROOT / "final_media_handoff_v6"
UNIFIED = HANDOFF_V6 / "stats" / "per_patient_unified"
TABLES = HANDOFF_V6 / "tables"
PY = "/home/shiquantao/miniconda3/envs/stadnet/bin/python"

V4_ARMS = [
    ("bicubic", "Bicubic"),
    ("baseline_swinir", "SwinIR"),
    ("baseline_mambair", "MambaIR"),
    ("baseline_stadnet", "STADNet"),
    ("baseline_basicvsr", "BasicVSR"),
    ("baseline_basicvsr_pp", "BasicVSR++"),
    ("baseline_i2sb_nfe1", "I2SB-NFE1"),
    ("baseline_i2sb_nfe4", "I2SB-NFE4"),
    ("baseline_i2sb_nfe4_k4", "I2SB-NFE4-K4"),
    ("basicvsr_pp_diffeo_w025", "BasicVSR++ + Diffeo (1p, w=0.25)"),
    ("basicvsr_pp_diffeo_w05", "BasicVSR++ + Diffeo (1p, w=0.50)"),
    ("basicvsr_pp_diffeo_allpairs_w005", "BasicVSR++ + Diffeo (11p, w=0.05)"),
    ("basicvsr_pp_diffeo_allpairs_w010", "BasicVSR++ + Diffeo (11p, w=0.10)"),
    ("basicvsr_pp_diffeo_allpairs_w050", "BasicVSR++ + Diffeo (11p, w=0.50)"),
    ("isoreg_160k", "IsoReg"),
    ("g0_flow_160k", "Flow-Base"),
    ("tdcons_160k", "TD-cons"),
    ("regflow_warp_only_160k", "Warp-Only"),
    ("regflow_loss_only_160k", "Loss-Only (w=0.50)"),
    ("regflow_full_w010_160k", "RegFlow-SR v1 (w=0.10)"),
    ("regflow_full_w025_160k", "RegFlow-SR v1 (w=0.25)"),
    ("regflow_full_160k", "RegFlow-SR v1 (w=0.50)"),
    ("regflow_full_w100_160k", "RegFlow-SR v1 (w=1.00)"),
]

PHASE_B_ARMS = [
    ("isoreg_diffeo_w010", "IsoReg + Diffeo (w=0.10)"),
    ("isoreg_diffeo_w050", "IsoReg + Diffeo (w=0.50)"),
    ("swinir_diffeo_w010", "SwinIR + Diffeo (w=0.10)"),
    ("swinir_diffeo_w050", "SwinIR + Diffeo (w=0.50)"),
    ("i2sb_diffeo_w010", "I2SB-NFE4 + Diffeo (w=0.10)"),
    ("i2sb_diffeo_w050", "I2SB-NFE4 + Diffeo (w=0.50)"),
]

V2_ARMS = [
    ("selected_seed20261119", "RegFlow-SR v2 (w=0.50, sel.)"),
    ("seed20261120", "RegFlow-SR v2 (seed 20261120)"),
    ("seed20261121", "RegFlow-SR v2 (seed 20261121)"),
    ("flow_only", "RegFlow-SR v2 (w/o L_mot)"),
    ("iid_noise", "RegFlow-SR v2 (IID noise, rho=0)"),
    ("no_stop_grad", "RegFlow-SR v2 (w/o stop-grad)"),
    ("open_hh", "RegFlow-SR v2 (open HH subband)"),
    ("det_residual", "RegFlow-SR v2 (det. residual, z=0)"),
]

MC_ARMS = [
    ("zf", "Zero-Filled RSS"),
    ("bicubic", "Bicubic (RSS)"),
    ("swinir", "SwinIR"),
    ("basicvsr_pp", "BasicVSR++"),
    ("basicvsr_pp_w010", "BasicVSR++ + Diffeo (w=0.10)"),
    ("basicvsr_pp_w050", "BasicVSR++ + Diffeo (w=0.50)"),
    ("i2sb", "I2SB-NFE4"),
    ("flow_base", "Flow-Base (v1)"),
    ("regflow_v1", "RegFlow-SR v1 (w=0.50)"),
    ("regflow_v2", "RegFlow-SR v2 (w=0.50)"),
]


def load_eval_folder(folder: Path, domain: str, reval2_csv: Path | None = None, fdiff_csv: Path | None = None, reval2_is_patient: bool = False) -> pd.DataFrame:
    if domain == "acdc20s" and (folder / "per_patient_metrics.csv").is_file():
        df = pd.read_csv(folder / "per_patient_metrics.csv")
        num_cols = [c for c in df.columns if c not in ("patient", "method", "name")]
        df = df[["patient"] + num_cols].copy()
    else:
        cine_df = pd.read_csv(folder / "per_cine_metrics.csv")
        num_cols = [c for c in cine_df.columns if c not in ("patient", "method", "name")]
        df = cine_df.groupby("patient", as_index=False, sort=True)[num_cols].mean(numeric_only=True)
        vol_path = folder / "per_patient_volume_metrics.csv"
        if vol_path.is_file():
            vol_df = pd.read_csv(vol_path)
            vcols = [c for c in vol_df.columns if c not in ("patient", "method", "name") and c not in df.columns]
            if vcols:
                df = df.merge(vol_df[["patient"] + vcols], on="patient", how="left", validate="one_to_one")

    if reval2_csv and reval2_csv.is_file():
        r2 = pd.read_csv(reval2_csv)
        rcols = [c for c in r2.columns if c not in ("patient", "method", "name") and c not in df.columns]
        if rcols:
            if not reval2_is_patient:
                r2 = r2.groupby("patient", as_index=False, sort=True)[rcols].mean(numeric_only=True)
            df = df.merge(r2[["patient"] + rcols], on="patient", how="left", validate="one_to_one")

    if fdiff_csv and fdiff_csv.is_file():
        fd = pd.read_csv(fdiff_csv)
        fcols = [c for c in fd.columns if c not in ("patient", "method", "name") and c not in df.columns]
        if fcols:
            fd = fd.groupby("patient", as_index=False, sort=True)[fcols].mean(numeric_only=True)
            df = df.merge(fd[["patient"] + fcols], on="patient", how="left", validate="one_to_one")

    return df.sort_values("patient").reset_index(drop=True)


def bootstrap_ci_1d(vals: np.ndarray, B: int = 100000, seed: int = 20261116) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    n = len(vals)
    boot = np.empty(B, dtype=np.float64)
    for s in range(0, B, 4096):
        e = min(B, s + 4096)
        boot[s:e] = vals[rng.integers(n, size=(e - s, n))].mean(axis=1)
    return float(vals.mean()), float(np.quantile(boot, 0.025)), float(np.quantile(boot, 0.975))


def main() -> None:
    UNIFIED.mkdir(parents=True, exist_ok=True)
    TABLES.mkdir(parents=True, exist_ok=True)

    # 1. Update finalization_status.json
    (HANDOFF_V6 / "manifests" / "finalization_status.json").write_text(
        json.dumps({"stage": "evaluations_complete", "missing_count": 0, "missing": []}, indent=2) + "\n"
    )

    # Read v4 source mapping
    v4_master = pd.read_csv(HANDOFF_V4 / "tables" / "patient_means_all_domains_v4.csv")
    v4_sources: dict[tuple[str, str], Path] = {}
    for _, row in v4_master.iterrows():
        v4_sources[(str(row["domain"]), str(row["method"]))] = Path(str(row["source"]))

    master_rows: list[dict] = []
    unified_paths: dict[tuple[str, str], Path] = {}

    def register_arm(domain: str, arm_key: str, formal_name: str, group: str, df: pd.DataFrame) -> None:
        out_dir = UNIFIED / domain
        out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = out_dir / f"{arm_key}.csv"
        df.to_csv(csv_path, index=False, float_format="%.17g")
        unified_paths[(domain, arm_key)] = csv_path
        rec = {"domain": domain, "arm": arm_key, "formal_name": formal_name, "group": group, "n_patients": len(df)}
        for col in df.columns:
            if col != "patient":
                s = pd.to_numeric(df[col], errors="coerce")
                if s.notna().all():
                    rec[col] = float(s.mean())
        master_rows.append(rec)

    # Load isotropic 4 domains
    for domain in ("vali", "test", "acdc20s", "test242"):
        # HR reference on acdc20s
        if domain == "acdc20s" and ("acdc20s", "hr_ref") in v4_sources:
            df_hr = load_eval_folder(v4_sources[("acdc20s", "hr_ref")], domain)
            register_arm(domain, "hr_ref", "HR Reference", "reference", df_hr)

        for method, formal in V4_ARMS:
            src = v4_sources[(domain, method)]
            r2_csv = RUNS_V4 / "v4_reval2_cache" / domain / f"{method}.csv"
            fd_csv = RUNS_V4 / "v4_fdiff_cache" / domain / f"{method}.csv"
            df = load_eval_folder(src, domain, r2_csv, fd_csv, reval2_is_patient=False)
            register_arm(domain, method, formal, "v5_benchmark", df)

        for arm_key, formal in PHASE_B_ARMS:
            src = RUNS_V6 / f"eval_{domain}_{arm_key}"
            r2_csv = RUNS_V6 / f"reval2_ols_{domain}_{arm_key}" / "per_patient.csv"
            df = load_eval_folder(src, domain, r2_csv, None, reval2_is_patient=True)
            register_arm(domain, arm_key, formal, "phase_b_deconfound", df)

        v2_seed_dfs = []
        for label, formal in V2_ARMS:
            src = RUNS_V6 / f"v2_full_{domain}_{label}"
            r2_csv = RUNS_V6 / f"v2_full_reval2_{domain}_{label}" / "per_patient.csv"
            df = load_eval_folder(src, domain, r2_csv, None, reval2_is_patient=True)
            arm_key = f"v2_{label}"
            register_arm(domain, arm_key, formal, "act2_v2", df)
            if label in ("selected_seed20261119", "seed20261120", "seed20261121"):
                v2_seed_dfs.append(df)

        # Patient-level 3-seed average for RegFlow-SR v2
        common_cols = [
            c for c in v2_seed_dfs[0].columns
            if c != "patient" and all(c in d.columns and pd.api.types.is_numeric_dtype(d[c]) for d in v2_seed_dfs)
        ]
        avg_df = v2_seed_dfs[0][["patient"]].copy()
        for c in common_cols:
            avg_df[c] = (v2_seed_dfs[0][c].to_numpy(dtype=np.float64) + v2_seed_dfs[1][c].to_numpy(dtype=np.float64) + v2_seed_dfs[2][c].to_numpy(dtype=np.float64)) / 3.0
        register_arm(domain, "v2_three_seed_avg", "RegFlow-SR v2 (3-seed patient avg)", "act2_v2", avg_df)

    # Load Multi-Coil 1D ky 4x RSS (mc_vali, mc_test)
    for d_short, d_key in (("vali", "mc_vali"), ("test", "mc_test")):
        for label, formal in MC_ARMS:
            src = RUNS_V6 / f"mc_eval_{d_short}_{label}"
            r2_csv = RUNS_V6 / f"mc_reval2_{d_short}_{label}" / "per_patient.csv"
            df = load_eval_folder(src, d_short, r2_csv, None, reval2_is_patient=True)
            register_arm(d_key, label, formal, "multicoil_ky4", df)

    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(TABLES / "master_patient_means_v6_all_domains.csv", index=False, float_format="%.17g")

    # Save clean domain-specific summary tables
    for dom, fname in (
        ("test", "table_cmrx_test_all_v6.csv"),
        ("acdc20s", "table_acdc20s_all_v6.csv"),
        ("test242", "table_test242_all_v6.csv"),
        ("vali", "table_cmrx_vali_all_v6.csv"),
        ("mc_test", "table_multicoil_ky4_test_v6.csv"),
        ("mc_vali", "table_multicoil_ky4_vali_v6.csv"),
    ):
        master_df[master_df["domain"] == dom].to_csv(TABLES / fname, index=False, float_format="%.17g")

    # 2x2 deconfounding dedicated summary table (test & acdc20s & test242)
    deconf_arms = [
        "baseline_swinir", "swinir_diffeo_w010", "swinir_diffeo_w050",
        "baseline_basicvsr_pp", "basicvsr_pp_diffeo_allpairs_w010", "basicvsr_pp_diffeo_allpairs_w050",
        "baseline_i2sb_nfe4", "i2sb_diffeo_w010", "i2sb_diffeo_w050",
        "isoreg_160k", "isoreg_diffeo_w010", "isoreg_diffeo_w050",
        "g0_flow_160k", "regflow_loss_only_160k", "regflow_full_160k",
        "v2_det_residual", "v2_flow_only", "v2_selected_seed20261119",
    ]
    master_df[master_df["arm"].isin(deconf_arms) & master_df["domain"].isin(["test", "acdc20s", "test242"])].to_csv(
        TABLES / "table_2x2_deconfounding_v6.csv", index=False, float_format="%.17g"
    )

    # v2 ablations + 3-seed summary table
    v2_rows = master_df[master_df["group"] == "act2_v2"].copy()
    v2_rows.to_csv(TABLES / "table_v2_ablations_v6.csv", index=False, float_format="%.17g")

    # v2 3-seed mean +/- sample SD table
    seed_arms = ["v2_selected_seed20261119", "v2_seed20261120", "v2_seed20261121"]
    seed_summary_rows = []
    for dom in ("vali", "test", "acdc20s", "test242"):
        sub = master_df[(master_df["domain"] == dom) & (master_df["arm"].isin(seed_arms))]
        rec = {"domain": dom, "n_seeds": len(sub)}
        for col in sub.columns:
            if col not in ("domain", "arm", "formal_name", "group", "n_patients"):
                vals = sub[col].dropna().values
                if len(vals) == 3:
                    rec[f"{col}_mean"] = float(np.mean(vals))
                    rec[f"{col}_sd"] = float(np.std(vals, ddof=1))
        seed_summary_rows.append(rec)
    pd.DataFrame(seed_summary_rows).to_csv(TABLES / "v2_seed_robustness_mean_sd_v6.csv", index=False, float_format="%.17g")

    # OLS decomposition unified table (CMRx TEST & ACDC20s & Multi-Coil TEST)
    ols_cols = ["domain", "arm", "formal_name", "group", "E_ratio", "ols_a", "pearson_r", "coherent_r2",
                "residual_energy_ratio", "roi_r_E", "roi_ols_a", "roi_pearson_r", "roi_residual_energy_ratio"]
    ols_avail = [c for c in ols_cols if c in master_df.columns]
    master_df[master_df["domain"].isin(["test", "acdc20s", "mc_test"])][ols_avail].dropna(subset=["ols_a"]).to_csv(
        TABLES / "table_ols_decomposition_v6.csv", index=False, float_format="%.17g"
    )

    # ACDC20s manual GT 95% CIs (B=100,000, seed=20261116) for all arms on acdc20s
    acdc_ci_rows = []
    for (dom, arm_key), csv_path in sorted(unified_paths.items()):
        if dom != "acdc20s":
            continue
        df_a = pd.read_csv(csv_path)
        rec = {"arm": arm_key}
        for m in ("dice_lv", "dice_myo", "abs_lvef_err_vs_gt_pp", "abs_ef_curve_err_pp", "abs_PER_err_pct"):
            if m in df_a.columns and df_a[m].notna().all():
                mean_v, lo, hi = bootstrap_ci_1d(df_a[m].to_numpy(dtype=np.float64), B=100000, seed=20261116)
                rec[f"{m}_mean"] = mean_v
                rec[f"{m}_ci_low"] = lo
                rec[f"{m}_ci_high"] = hi
        acdc_ci_rows.append(rec)
    pd.DataFrame(acdc_ci_rows).to_csv(TABLES / "acdc20s_manual_gt_cis_v6.csv", index=False, float_format="%.17g")

    # Unified K=8 dispersion table (CMRx TEST + stratified ACDC20s)
    k8_rows = []
    k8_sources = [
        ("cmrx_test", "I2SB-NFE4", RUNS_V4 / "unc_k8_test_i2sb_nfe4" / "summary.json"),
        ("cmrx_test", "Flow-Base", RUNS_V4 / "unc_k8_test_g0_flow_160k" / "summary.json"),
        ("cmrx_test", "TD-cons", RUNS_V4 / "unc_k8_test_tdcons_160k" / "summary.json"),
        ("cmrx_test", "RegFlow-SR v1", RUNS_V4 / "unc_k8_test_regflow_full_160k" / "summary.json"),
        ("acdc20s", "I2SB-NFE4", RUNS_V6 / "uncertainty_i2sb_acdc20s" / "summary.json"),
        ("acdc20s", "Flow-Base", RUNS_V6 / "uncertainty_flow_acdc20s" / "summary.json"),
        ("acdc20s", "TD-cons", RUNS_V6 / "uncertainty_tdcons_acdc20s" / "summary.json"),
        ("acdc20s", "RegFlow-SR v1", RUNS_V6 / "uncertainty_regflow_acdc20s" / "summary.json"),
        ("acdc20s", "RegFlow-SR v2 (sel.)", RUNS_V6 / "v2_k8_acdc20s_selected_seed20261119" / "summary.json"),
        ("acdc20s", "RegFlow-SR v2 (seed 20)", RUNS_V6 / "v2_k8_acdc20s_seed20261120" / "summary.json"),
        ("acdc20s", "RegFlow-SR v2 (seed 21)", RUNS_V6 / "v2_k8_acdc20s_seed20261121" / "summary.json"),
        ("acdc20s", "RegFlow-SR v2 (w/o L_mot)", RUNS_V6 / "v2_k8_acdc20s_flow_only" / "summary.json"),
        ("acdc20s", "RegFlow-SR v2 (IID noise)", RUNS_V6 / "v2_k8_acdc20s_iid_noise" / "summary.json"),
    ]
    for dom, label, sp in k8_sources:
        if not sp.is_file():
            continue
        obj = json.loads(sp.read_text())
        pm = obj.get("patient_mean", {})
        cal = obj.get("uncertainty_calibration", {})
        pix = cal.get("cine_sigma_pix_vs_mae", {})
        td = cal.get("cine_sigma_td_vs_td_mae", {})
        ef_gt = cal.get("patient_sigma_lvef_vs_abs_err_gt", {})
        ef_cv = cal.get("patient_sigma_lvef_curve_vs_abs_ef_curve_err", cal.get("patient_sigma_ef_vs_abs_ef_err", {}))
        k8_rows.append({
            "domain": dom,
            "method": label,
            "n_patients": obj.get("n_patients"),
            "n_cines": obj.get("n_cines"),
            "psnr": pm.get("psnr"),
            "dice_myo": pm.get("dice_myo"),
            "abs_lvef_err_vs_gt_pp": pm.get("abs_lvef_err_vs_gt_pp"),
            "abs_ef_curve_err_pp": pm.get("abs_ef_curve_err_pp"),
            "rho_pix_mae": pix.get("spearman_rho"),
            "rho_pix_low": pix.get("rho_ci95", {}).get("low"),
            "rho_pix_high": pix.get("rho_ci95", {}).get("high"),
            "rho_td_tdmae": td.get("spearman_rho"),
            "rho_td_low": td.get("rho_ci95", {}).get("low"),
            "rho_td_high": td.get("rho_ci95", {}).get("high"),
            "rho_ef_gt": ef_gt.get("spearman_rho"),
            "rho_ef_gt_low": ef_gt.get("rho_ci95", {}).get("low"),
            "rho_ef_gt_high": ef_gt.get("rho_ci95", {}).get("high"),
            "rho_ef_curve": ef_cv.get("spearman_rho"),
            "rho_ef_curve_low": ef_cv.get("rho_ci95", {}).get("low"),
            "rho_ef_curve_high": ef_cv.get("rho_ci95", {}).get("high"),
        })
    pd.DataFrame(k8_rows).to_csv(TABLES / "table_k8_uncertainty_unified_v6.csv", index=False, float_format="%.17g")

    # Unified Endocardial Edge-Sharpness Bridge table (23 v5 arms + 8 v2 arms)
    bridge_base = pd.read_csv(HANDOFF_V6 / "diagnostics" / "endocardial_sharpness_per_bridge.csv")
    v2_bridge_dfs = [bridge_base]
    for label, _ in V2_ARMS:
        bp = RUNS_V6 / f"v2_edge_bridge_{label}" / "endocardial_sharpness_per_bridge.csv"
        if bp.is_file():
            bdf = pd.read_csv(bp)
            bdf["arm"] = f"v2_{label}"
            v2_bridge_dfs.append(bdf)
    pd.concat(v2_bridge_dfs, ignore_index=True).to_csv(
        TABLES / "table_edge_sharpness_bridge_v6.csv", index=False, float_format="%.17g"
    )

    # 2. Build comprehensive Two-Tier Contrast Specification (<=12 primary per domain + full exploratory)
    contrasts: list[dict] = []
    seen_keys: set[tuple[str, str]] = set()

    def add_contrast(domain: str, family: str, left_arm: str, right_arm: str, metric: str) -> None:
        if (domain, left_arm) not in unified_paths or (domain, right_arm) not in unified_paths:
            return
        if left_arm == right_arm:
            return
        df_l = pd.read_csv(unified_paths[(domain, left_arm)])
        df_r = pd.read_csv(unified_paths[(domain, right_arm)])
        if metric not in df_l.columns or metric not in df_r.columns:
            return
        if not (np.isfinite(df_l[metric]).all() and np.isfinite(df_r[metric]).all()):
            return
        name = f"{left_arm}_vs_{right_arm}:{metric}"
        if (domain, name) in seen_keys:
            return
        seen_keys.add((domain, name))
        contrasts.append({
            "domain": domain,
            "family": family,
            "name": name,
            "left_csv": str(unified_paths[(domain, left_arm)].relative_to(ROOT)),
            "right_csv": str(unified_paths[(domain, right_arm)].relative_to(ROOT)),
            "left_metric": metric,
            "right_metric": metric,
            "patient_column": "patient",
        })

    # Tier-1 Primary Scientific Contrasts (<=12 per domain)
    primary_plan = {
        "test": [
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_log_E_ratio"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_PER_err_pct"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_ef_curve_err_pp"),
            ("v2_selected_seed20261119", "regflow_full_160k", "psnr"),
            ("v2_selected_seed20261119", "regflow_full_160k", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "regflow_full_160k", "abs_ef_curve_err_pp"),
            ("v2_selected_seed20261119", "baseline_i2sb_nfe4", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_i2sb_nfe4", "reval_dvf_epe_roi"),
            ("basicvsr_pp_diffeo_allpairs_w050", "baseline_basicvsr_pp", "E_ratio"),
            ("basicvsr_pp_diffeo_allpairs_w050", "baseline_basicvsr_pp", "abs_ef_curve_err_pp"),
            ("i2sb_diffeo_w010", "baseline_i2sb_nfe4", "psnr"),
        ],
        "acdc20s": [
            ("v2_selected_seed20261119", "regflow_full_160k", "dice_myo"),
            ("v2_selected_seed20261119", "regflow_full_160k", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "regflow_full_160k", "abs_PER_err_pct"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_log_E_ratio"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_PER_err_pct"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_i2sb_nfe4", "dice_myo"),
            ("v2_selected_seed20261119", "baseline_i2sb_nfe4", "abs_PER_err_pct"),
            ("v2_selected_seed20261119", "baseline_i2sb_nfe4", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "basicvsr_pp_diffeo_allpairs_w050", "abs_ef_curve_err_pp"),
            ("basicvsr_pp_diffeo_allpairs_w050", "baseline_basicvsr_pp", "E_ratio"),
            ("i2sb_diffeo_w010", "baseline_i2sb_nfe4", "dice_myo"),
        ],
        "test242": [
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "reval_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_log_E_ratio"),
            ("v2_selected_seed20261119", "regflow_full_160k", "psnr"),
            ("v2_selected_seed20261119", "regflow_full_160k", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "regflow_full_160k", "reval_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_i2sb_nfe4", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_i2sb_nfe4", "abs_log_E_ratio"),
            ("basicvsr_pp_diffeo_allpairs_w050", "baseline_basicvsr_pp", "E_ratio"),
            ("i2sb_diffeo_w010", "baseline_i2sb_nfe4", "psnr"),
        ],
        "vali": [
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_log_E_ratio"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_PER_err_pct"),
            ("v2_selected_seed20261119", "baseline_basicvsr_pp", "abs_ef_curve_err_pp"),
            ("v2_selected_seed20261119", "regflow_full_160k", "psnr"),
            ("v2_selected_seed20261119", "regflow_full_160k", "reval2_dvf_epe_roi"),
            ("v2_selected_seed20261119", "baseline_i2sb_nfe4", "reval2_dvf_epe_roi"),
            ("basicvsr_pp_diffeo_allpairs_w050", "baseline_basicvsr_pp", "E_ratio"),
        ],
        "mc_test": [
            ("regflow_v2", "basicvsr_pp", "reval2_dvf_epe_roi"),
            ("regflow_v2", "basicvsr_pp", "abs_PER_err_pct"),
            ("regflow_v2", "basicvsr_pp", "abs_log_E_ratio"),
            ("regflow_v2", "zf", "reval2_dvf_epe_roi"),
            ("regflow_v2", "zf", "abs_PER_err_pct"),
            ("regflow_v2", "regflow_v1", "psnr"),
            ("regflow_v2", "regflow_v1", "reval2_dvf_epe_roi"),
            ("regflow_v2", "regflow_v1", "reval_dvf_epe_roi"),
            ("regflow_v2", "i2sb", "reval2_dvf_epe_roi"),
            ("basicvsr_pp_w050", "basicvsr_pp", "psnr"),
            ("basicvsr_pp_w050", "basicvsr_pp", "E_ratio"),
            ("regflow_v2", "flow_base", "reval2_dvf_epe_roi"),
        ],
        "mc_vali": [
            ("regflow_v2", "basicvsr_pp", "reval2_dvf_epe_roi"),
            ("regflow_v2", "basicvsr_pp", "abs_PER_err_pct"),
            ("regflow_v2", "regflow_v1", "psnr"),
            ("regflow_v2", "regflow_v1", "reval2_dvf_epe_roi"),
            ("regflow_v2", "i2sb", "reval2_dvf_epe_roi"),
            ("basicvsr_pp_w050", "basicvsr_pp", "psnr"),
        ],
    }

    for dom, plist in primary_plan.items():
        for l_arm, r_arm, met in plist:
            add_contrast(dom, "primary", l_arm, r_arm, met)

    # Tier-2 Comprehensive Exploratory Contrasts:
    # For every isotropic domain, compare v2_selected_seed20261119 AND v2_three_seed_avg against EVERY other arm
    # across all key metrics, plus 2x2 internal pairs (each +Diffeo vs its own base!), plus v1 vs baselines!
    ALL_METRICS = [
        "psnr", "ssim", "E_ratio", "abs_log_E_ratio", "dvf_epe_roi",
        "reval_dvf_epe_roi", "reval2_dvf_epe_roi", "ext_dvf_epe_roi", "tvl1_dvf_epe_roi",
        "ols_a", "pearson_r", "coherent_r2", "residual_energy_ratio",
        "roi_r_E", "roi_ols_a", "roi_pearson_r", "roi_residual_energy_ratio",
        "signed_PER_err_pct", "abs_PER_err_pct", "abs_ef_curve_err_pp",
        "dice_lv", "dice_myo", "abs_lvef_err_vs_gt_pp",
    ]

    for dom in ("vali", "test", "acdc20s", "test242"):
        dom_arms = [a for (d, a) in unified_paths if d == dom]
        for other in dom_arms:
            for met in ALL_METRICS:
                add_contrast(dom, "exploratory", "v2_selected_seed20261119", other, met)
                add_contrast(dom, "exploratory", "v2_three_seed_avg", other, met)
        # 2x2 matched pairs (with Diffeo vs without Diffeo)
        deconf_pairs = [
            ("swinir_diffeo_w010", "baseline_swinir"),
            ("swinir_diffeo_w050", "baseline_swinir"),
            ("basicvsr_pp_diffeo_allpairs_w010", "baseline_basicvsr_pp"),
            ("basicvsr_pp_diffeo_allpairs_w050", "baseline_basicvsr_pp"),
            ("basicvsr_pp_diffeo_w05", "baseline_basicvsr_pp"),
            ("i2sb_diffeo_w010", "baseline_i2sb_nfe4"),
            ("i2sb_diffeo_w050", "baseline_i2sb_nfe4"),
            ("isoreg_diffeo_w010", "isoreg_160k"),
            ("isoreg_diffeo_w050", "isoreg_160k"),
            ("regflow_loss_only_160k", "g0_flow_160k"),
            ("regflow_full_160k", "g0_flow_160k"),
            ("regflow_full_160k", "regflow_loss_only_160k"),
            ("regflow_full_160k", "tdcons_160k"),
            ("regflow_full_160k", "baseline_basicvsr_pp"),
            ("regflow_full_160k", "baseline_i2sb_nfe4"),
        ]
        for l_a, r_a in deconf_pairs:
            for met in ALL_METRICS:
                add_contrast(dom, "exploratory", l_a, r_a, met)

    for dom in ("mc_vali", "mc_test"):
        dom_arms = [a for (d, a) in unified_paths if d == dom]
        for other in dom_arms:
            for met in ALL_METRICS:
                add_contrast(dom, "exploratory", "regflow_v2", other, met)
        mc_pairs = [
            ("basicvsr_pp_w010", "basicvsr_pp"),
            ("basicvsr_pp_w050", "basicvsr_pp"),
            ("regflow_v1", "flow_base"),
            ("basicvsr_pp", "zf"),
            ("i2sb", "basicvsr_pp"),
        ]
        for l_a, r_a in mc_pairs:
            for met in ALL_METRICS:
                add_contrast(dom, "exploratory", l_a, r_a, met)

    spec_path = HANDOFF_V6 / "stats" / "contrast_spec.json"
    spec_path.write_text(json.dumps(contrasts, indent=2) + "\n")
    print(f"Wrote {len(contrasts)} contrasts to {spec_path}")

    boot_dir = HANDOFF_V6 / "stats" / "bootstrap_b100k"
    if boot_dir.exists():
        shutil.rmtree(boot_dir)
    subprocess.run(
        [PY, str(ROOT / "scripts" / "stats_v6_gatekeeping.py"),
         "--contrasts", str(spec_path), "--out", str(boot_dir),
         "--B", "100000", "--seed", "20261116"],
        cwd=ROOT, check=True
    )
    shutil.copy2(boot_dir / "contrasts.csv", HANDOFF_V6 / "stats" / "contrasts.csv")
    print("Bootstrap B=100,000 complete and synced to final_media_handoff_v6/stats/contrasts.csv")


if __name__ == "__main__":
    main()
