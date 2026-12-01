#!/usr/bin/env python3
"""Build v7 unified patient-equal CSVs, B=100,000 two-tier bootstrap contrasts, and master tables.

Preserves frozen v4/v5/v6 handoff directories strictly read-only and writes all outputs
to final_media_handoff_v7/.
"""
from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RUNS_V4 = ROOT / "runs"
RUNS_V6 = ROOT / "runs_v6_media"
RUNS_V7 = ROOT / "runs_v7_media"
HANDOFF_V4 = ROOT / "final_revision_handoff_v4"
HANDOFF_V7 = ROOT / "final_media_handoff_v7"
UNIFIED = HANDOFF_V7 / "stats" / "per_patient_unified"
TABLES = HANDOFF_V7 / "tables"
DIAG = HANDOFF_V7 / "diagnostics"
PY = "/home/shiquantao/miniconda3/envs/stadnet/bin/python"

# Clean academic naming (zero internal v1/v2/v5/Phase-B jargon in formal_name)
V4_ARMS = [
    ("bicubic", "Bicubic"),
    ("baseline_swinir", "SwinIR (3f)"),
    ("baseline_mambair", "MambaIR (3f)"),
    ("baseline_stadnet", "STADNet (12f)"),
    ("baseline_basicvsr", "BasicVSR (12f)"),
    ("baseline_basicvsr_pp", "BasicVSR++ (12f)"),
    ("baseline_i2sb_nfe1", "I2SB-NFE1 (3f)"),
    ("baseline_i2sb_nfe4", "I2SB-NFE4 (3f)"),
    ("baseline_i2sb_nfe4_k4", "I2SB-NFE4-K4 (3f)"),
    ("basicvsr_pp_diffeo_w025", "BasicVSR++ + Diffeo (1p, w=0.25)"),
    ("basicvsr_pp_diffeo_w05", "BasicVSR++ + Diffeo (1p, w=0.50)"),
    ("basicvsr_pp_diffeo_allpairs_w005", "BasicVSR++ + Diffeo (11p, w=0.05)"),
    ("basicvsr_pp_diffeo_allpairs_w010", "BasicVSR++ + Diffeo (11p, w=0.10)"),
    ("basicvsr_pp_diffeo_allpairs_w050", "BasicVSR++ + Diffeo (11p, w=0.50)"),
    ("isoreg_160k", "IsoReg (Frozen Codec)"),
    ("g0_flow_160k", "Flow-Base (Frozen Codec)"),
    ("tdcons_160k", "TD-cons (Frozen Codec)"),
    ("regflow_warp_only_160k", "Warp-Only (Latent)"),
    ("regflow_loss_only_160k", "Loss-Only (Latent, w=0.50)"),
    ("regflow_full_w010_160k", "Latent-RegFlow (w=0.10)"),
    ("regflow_full_w025_160k", "Latent-RegFlow (w=0.25)"),
    ("regflow_full_160k", "Latent-RegFlow (w=0.50)"),
    ("regflow_full_w100_160k", "Latent-RegFlow (w=1.00)"),
]

DECONF_ARMS = [
    ("isoreg_diffeo_w010", "IsoReg + Diffeo (w=0.10)"),
    ("isoreg_diffeo_w050", "IsoReg + Diffeo (w=0.50)"),
    ("swinir_diffeo_w010", "SwinIR + Diffeo (w=0.10)"),
    ("swinir_diffeo_w050", "SwinIR + Diffeo (w=0.50)"),
    ("i2sb_diffeo_w010", "I2SB-NFE4 + Diffeo (w=0.10)"),
    ("i2sb_diffeo_w050", "I2SB-NFE4 + Diffeo (w=0.50)"),
]

V6_WAVELET_ARMS = [
    ("selected_seed20261119", "Wavelet-RegFlow (w=0.50, eta=0.45)"),
    ("seed20261120", "Wavelet-RegFlow (seed 20261120)"),
    ("seed20261121", "Wavelet-RegFlow (seed 20261121)"),
    ("flow_only", "Wavelet-RegFlow (w/o L_mot)"),
    ("iid_noise", "Wavelet-RegFlow (IID rho=0)"),
    ("no_stop_grad", "Wavelet-RegFlow (Unfrozen, w=0.50)"),
    ("open_hh", "Wavelet-RegFlow (Open HH, w=0.50)"),
    ("det_residual", "Wavelet-RegFlow (Det. z=0, eta=1.00)"),
]

V7_NEW_ISO_ARMS = [
    ("v2_sel_eta100", "Wavelet-RegFlow (w=0.50, eta=1.00)"),
    ("v2_det_eta045", "Wavelet-RegFlow (Det. z=0, eta=0.45)"),
    ("v2_stress_w200_closed_hh", "Wavelet-RegFlow (HH=0, w=2.00)"),
    ("v2_stress_w200_open_hh", "Wavelet-RegFlow (Open HH, w=2.00)"),
    ("v2_stress_w500_closed_hh", "Wavelet-RegFlow (HH=0, w=5.00)"),
    ("v2_stress_w500_open_hh", "Wavelet-RegFlow (Open HH, w=5.00)"),
    ("v2_unfrozen_w000", "Wavelet-RegFlow (Unfrozen, w=0)"),
    ("v2_unfrozen_lowlr_w050", "Wavelet-RegFlow (Unfrozen low-LR, w=0.50)"),
]

MC_V6_ARMS = [
    ("zf", "Zero-Filled 1D ky RSS"),
    ("bicubic", "Bicubic (32x128 LR)"),
    ("swinir", "SwinIR (32x128 LR)"),
    ("basicvsr_pp", "BasicVSR++ (32x128 LR)"),
    ("basicvsr_pp_w010", "BasicVSR++ + Diffeo (LR, w=0.10)"),
    ("basicvsr_pp_w050", "BasicVSR++ + Diffeo (LR, w=0.50)"),
    ("i2sb", "I2SB-NFE4 (128x128 ZF)"),
    ("flow_base", "Flow-Base (32x128 LR)"),
    ("regflow_v1", "Latent-RegFlow (32x128 LR)"),
    ("regflow_v2", "Wavelet-RegFlow (LR, legacy decim. DC)"),
]

MC_V7_ARMS = [
    ("i2sb_lr", "I2SB-NFE4 (32x128 LR)"),
    ("regflow_v2_lpdc", "Wavelet-RegFlow (32x128 LR, 1D ky LP DC)"),
    ("basicvsr_pp_zf", "BasicVSR++ (128x128 ZF)"),
    ("basicvsr_pp_diffeo_zf_w050", "BasicVSR++ + Diffeo (ZF, w=0.50)"),
    ("regflow_v2_zf_lpdc", "Wavelet-RegFlow (128x128 ZF, 1D ky LP DC)"),
]


def load_eval_folder(folder: Path, domain: str, reval2_csv: Path | None = None,
                     fdiff_csv: Path | None = None, reval2_is_patient: bool = False) -> pd.DataFrame:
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
    DIAG.mkdir(parents=True, exist_ok=True)
    (HANDOFF_V7 / "manifests").mkdir(parents=True, exist_ok=True)

    v4_master = pd.read_csv(HANDOFF_V4 / "tables" / "patient_means_all_domains_v4.csv")
    v4_sources: dict[tuple[str, str], Path] = {
        (str(row["domain"]), str(row["method"])): Path(str(row["source"]))
        for _, row in v4_master.iterrows()
    }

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

    # 1. Isotropic 4 domains
    for domain in ("vali", "test", "acdc20s", "test242"):
        if domain == "acdc20s" and ("acdc20s", "hr_ref") in v4_sources:
            df_hr = load_eval_folder(v4_sources[("acdc20s", "hr_ref")], domain)
            register_arm(domain, "hr_ref", "HR Reference", "reference", df_hr)

        for method, formal in V4_ARMS:
            src = v4_sources[(domain, method)]
            r2_csv = RUNS_V4 / "v4_reval2_cache" / domain / f"{method}.csv"
            fd_csv = RUNS_V4 / "v4_fdiff_cache" / domain / f"{method}.csv"
            df = load_eval_folder(src, domain, r2_csv, fd_csv, reval2_is_patient=False)
            register_arm(domain, method, formal, "benchmark", df)

        for arm_key, formal in DECONF_ARMS:
            src = RUNS_V6 / f"eval_{domain}_{arm_key}"
            r2_csv = RUNS_V6 / f"reval2_ols_{domain}_{arm_key}" / "per_patient.csv"
            df = load_eval_folder(src, domain, r2_csv, None, reval2_is_patient=True)
            register_arm(domain, arm_key, formal, "deconfound", df)

        v2_seed_dfs = []
        for label, formal in V6_WAVELET_ARMS:
            src = RUNS_V6 / f"v2_full_{domain}_{label}"
            r2_csv = RUNS_V6 / f"v2_full_reval2_{domain}_{label}" / "per_patient.csv"
            df = load_eval_folder(src, domain, r2_csv, None, reval2_is_patient=True)
            arm_key = f"v2_{label}"
            register_arm(domain, arm_key, formal, "wavelet_regflow", df)
            if label in ("selected_seed20261119", "seed20261120", "seed20261121"):
                v2_seed_dfs.append(df)

        # Patient-level 3-seed average
        common_cols = [
            c for c in v2_seed_dfs[0].columns
            if c != "patient" and all(c in d.columns and pd.api.types.is_numeric_dtype(d[c]) for d in v2_seed_dfs)
        ]
        avg_df = v2_seed_dfs[0][["patient"]].copy()
        for c in common_cols:
            avg_df[c] = sum(d[c].to_numpy(dtype=np.float64) for d in v2_seed_dfs) / 3.0
        register_arm(domain, "v2_three_seed_avg", "Wavelet-RegFlow (3-seed patient avg)", "wavelet_regflow", avg_df)

        # New v7 matched-eta & same-backbone causal controls
        for label, formal in V7_NEW_ISO_ARMS:
            src = RUNS_V7 / f"v7_eval_{domain}_{label}"
            r2_csv = RUNS_V7 / f"v7_reval2_{domain}_{label}" / "per_patient.csv"
            if (src / "summary.json").is_file() and r2_csv.is_file():
                df = load_eval_folder(src, domain, r2_csv, None, reval2_is_patient=True)
                register_arm(domain, label, formal, "v7_causal", df)
            else:
                raise FileNotFoundError(f"Missing required v7 eval: {src} or {r2_csv}")

    # 2. Multi-Coil 1D ky 4x RSS (mc_vali, mc_test)
    for d_short, d_key in (("vali", "mc_vali"), ("test", "mc_test")):
        for label, formal in MC_V6_ARMS:
            src = RUNS_V6 / f"mc_eval_{d_short}_{label}"
            r2_csv = RUNS_V6 / f"mc_reval2_{d_short}_{label}" / "per_patient.csv"
            df = load_eval_folder(src, d_short, r2_csv, None, reval2_is_patient=True)
            register_arm(d_key, label, formal, "multicoil_ky4_v6", df)
        for label, formal in MC_V7_ARMS:
            src = RUNS_V7 / f"mc_eval_{d_short}_{label}"
            r2_csv = RUNS_V7 / f"mc_reval2_{d_short}_{label}" / "per_patient.csv"
            if not ((src / "summary.json").is_file() and r2_csv.is_file()):
                raise FileNotFoundError(f"Missing required v7 mc eval: {src} or {r2_csv}")
            df = load_eval_folder(src, d_short, r2_csv, None, reval2_is_patient=True)
            register_arm(d_key, label, formal, "multicoil_ky4_v7", df)

    master_df = pd.DataFrame(master_rows)
    master_df.to_csv(TABLES / "master_patient_means_v7_all_domains.csv", index=False, float_format="%.17g")

    for dom, fname in (
        ("test", "table_cmrx_test_all_v7.csv"),
        ("acdc20s", "table_acdc20s_all_v7.csv"),
        ("test242", "table_test242_all_v7.csv"),
        ("vali", "table_cmrx_vali_all_v7.csv"),
        ("mc_test", "table_multicoil_ky4_test_v7.csv"),
        ("mc_vali", "table_multicoil_ky4_vali_v7.csv"),
    ):
        master_df[master_df["domain"] == dom].to_csv(TABLES / fname, index=False, float_format="%.17g")

    # 3-seed mean +/- SD summary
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
    pd.DataFrame(seed_summary_rows).to_csv(TABLES / "wavelet_seed_robustness_mean_sd_v7.csv", index=False, float_format="%.17g")

    # ACDC20s manual GT 95% CIs (B=100,000)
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
    pd.DataFrame(acdc_ci_rows).to_csv(TABLES / "acdc20s_manual_gt_cis_v7.csv", index=False, float_format="%.17g")

    # Unified K=8 dispersion table (CMRx TEST + ACDC20s — NOW COMPLETE WITH WAVELET-REGFLOW ON CMRx TEST!)
    k8_rows = []
    k8_sources = [
        ("cmrx_test", "I2SB-NFE4", RUNS_V4 / "unc_k8_test_i2sb_nfe4" / "summary.json"),
        ("cmrx_test", "Flow-Base", RUNS_V4 / "unc_k8_test_g0_flow_160k" / "summary.json"),
        ("cmrx_test", "TD-cons", RUNS_V4 / "unc_k8_test_tdcons_160k" / "summary.json"),
        ("cmrx_test", "Latent-RegFlow", RUNS_V4 / "unc_k8_test_regflow_full_160k" / "summary.json"),
        ("cmrx_test", "Wavelet-RegFlow (sel.)", RUNS_V7 / "v2_k8_cmrx_test_selected_seed20261119" / "summary.json"),
        ("cmrx_test", "Wavelet-RegFlow (seed 20)", RUNS_V7 / "v2_k8_cmrx_test_seed20261120" / "summary.json"),
        ("cmrx_test", "Wavelet-RegFlow (seed 21)", RUNS_V7 / "v2_k8_cmrx_test_seed20261121" / "summary.json"),
        ("cmrx_test", "Wavelet-RegFlow (w/o L_mot)", RUNS_V7 / "v2_k8_cmrx_test_flow_only" / "summary.json"),
        ("cmrx_test", "Wavelet-RegFlow (IID rho=0)", RUNS_V7 / "v2_k8_cmrx_test_iid_noise" / "summary.json"),
        ("acdc20s", "I2SB-NFE4", RUNS_V6 / "uncertainty_i2sb_acdc20s" / "summary.json"),
        ("acdc20s", "Flow-Base", RUNS_V6 / "uncertainty_flow_acdc20s" / "summary.json"),
        ("acdc20s", "TD-cons", RUNS_V6 / "uncertainty_tdcons_acdc20s" / "summary.json"),
        ("acdc20s", "Latent-RegFlow", RUNS_V6 / "uncertainty_regflow_acdc20s" / "summary.json"),
        ("acdc20s", "Wavelet-RegFlow (sel.)", RUNS_V6 / "v2_k8_acdc20s_selected_seed20261119" / "summary.json"),
        ("acdc20s", "Wavelet-RegFlow (seed 20)", RUNS_V6 / "v2_k8_acdc20s_seed20261120" / "summary.json"),
        ("acdc20s", "Wavelet-RegFlow (seed 21)", RUNS_V6 / "v2_k8_acdc20s_seed20261121" / "summary.json"),
        ("acdc20s", "Wavelet-RegFlow (w/o L_mot)", RUNS_V6 / "v2_k8_acdc20s_flow_only" / "summary.json"),
        ("acdc20s", "Wavelet-RegFlow (IID rho=0)", RUNS_V6 / "v2_k8_acdc20s_iid_noise" / "summary.json"),
    ]
    for dom, label, sp in k8_sources:
        if not sp.is_file():
            raise FileNotFoundError(f"Missing K=8 summary: {sp}")
        obj = json.loads(sp.read_text())
        pm = obj.get("patient_mean", {})
        cal = obj.get("uncertainty_calibration", {})
        pix = cal.get("cine_sigma_pix_vs_mae", {})
        td = cal.get("cine_sigma_td_vs_td_mae", {})
        ef_gt = cal.get("patient_sigma_lvef_vs_abs_err_gt", {})
        ef_cv = cal.get("patient_sigma_lvef_curve_vs_abs_ef_curve_err", cal.get("patient_sigma_ef_vs_abs_ef_err", {}))
        k8_rows.append({
            "domain": dom, "method": label,
            "n_patients": obj.get("n_patients"), "n_cines": obj.get("n_cines"),
            "psnr": pm.get("psnr"), "dice_myo": pm.get("dice_myo"),
            "abs_lvef_err_vs_gt_pp": pm.get("abs_lvef_err_vs_gt_pp"),
            "abs_ef_curve_err_pp": pm.get("abs_ef_curve_err_pp"),
            "rho_pix_mae": pix.get("spearman_rho"), "rho_pix_low": pix.get("rho_ci95", {}).get("low"), "rho_pix_high": pix.get("rho_ci95", {}).get("high"),
            "rho_td_tdmae": td.get("spearman_rho"), "rho_td_low": td.get("rho_ci95", {}).get("low"), "rho_td_high": td.get("rho_ci95", {}).get("high"),
            "rho_ef_gt": ef_gt.get("spearman_rho"), "rho_ef_gt_low": ef_gt.get("rho_ci95", {}).get("low"), "rho_ef_gt_high": ef_gt.get("rho_ci95", {}).get("high"),
            "rho_ef_curve": ef_cv.get("spearman_rho"), "rho_ef_curve_low": ef_cv.get("rho_ci95", {}).get("low"), "rho_ef_curve_high": ef_cv.get("rho_ci95", {}).get("high"),
        })
    pd.DataFrame(k8_rows).to_csv(TABLES / "table_k8_uncertainty_unified_v7.csv", index=False, float_format="%.17g")

    # Copy all v7 diagnostic bundles into final_media_handoff_v7/diagnostics/
    for sub_name in ("systolic_edge_bridge", "acdc20s_lvef_pathology_audit", "second_segmenter_attnunet", "spectral_audit_v7_full"):
        src_d = RUNS_V7 / sub_name
        if src_d.is_dir():
            dst_d = DIAG / sub_name
            if dst_d.exists():
                shutil.rmtree(dst_d)
            shutil.copytree(src_d, dst_d, ignore=shutil.ignore_patterns("*.pt"))

    # 3. Build Two-Tier Contrast Specification (<=12 primary per domain + comprehensive exploratory)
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
            "domain": domain, "family": family, "name": name,
            "left_csv": str(unified_paths[(domain, left_arm)].relative_to(ROOT)),
            "right_csv": str(unified_paths[(domain, right_arm)].relative_to(ROOT)),
            "left_metric": metric, "right_metric": metric, "patient_column": "patient",
        })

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
        # Protocol 2 Multi-Coil primary family: strictly fair ZF-matched AND LR-matched comparisons!
        "mc_test": [
            ("regflow_v2_zf_lpdc", "basicvsr_pp_zf", "reval2_dvf_epe_roi"),
            ("regflow_v2_zf_lpdc", "basicvsr_pp_zf", "abs_PER_err_pct"),
            ("regflow_v2_zf_lpdc", "basicvsr_pp_zf", "abs_log_E_ratio"),
            ("regflow_v2_zf_lpdc", "i2sb", "reval2_dvf_epe_roi"),
            ("regflow_v2_zf_lpdc", "i2sb", "abs_PER_err_pct"),
            ("regflow_v2_zf_lpdc", "i2sb", "residual_energy_ratio"),
            ("regflow_v2_zf_lpdc", "zf", "psnr"),
            ("regflow_v2_zf_lpdc", "zf", "reval2_dvf_epe_roi"),
            ("basicvsr_pp_diffeo_zf_w050", "basicvsr_pp_zf", "psnr"),
            ("basicvsr_pp_diffeo_zf_w050", "basicvsr_pp_zf", "E_ratio"),
            ("regflow_v2_lpdc", "basicvsr_pp", "reval2_dvf_epe_roi"),
            ("regflow_v2_lpdc", "i2sb_lr", "reval2_dvf_epe_roi"),
        ],
        "mc_vali": [
            ("regflow_v2_zf_lpdc", "basicvsr_pp_zf", "reval2_dvf_epe_roi"),
            ("regflow_v2_zf_lpdc", "basicvsr_pp_zf", "abs_PER_err_pct"),
            ("regflow_v2_zf_lpdc", "i2sb", "reval2_dvf_epe_roi"),
            ("regflow_v2_zf_lpdc", "zf", "psnr"),
            ("basicvsr_pp_diffeo_zf_w050", "basicvsr_pp_zf", "psnr"),
            ("regflow_v2_lpdc", "basicvsr_pp", "reval2_dvf_epe_roi"),
        ],
    }

    for dom, plist in primary_plan.items():
        for l_arm, r_arm, met in plist:
            add_contrast(dom, "primary", l_arm, r_arm, met)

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
        extra_pairs = [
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
            ("regflow_full_160k", "baseline_basicvsr_pp"),
            # Matched-eta & causal stress pairs
            ("v2_selected_seed20261119", "v2_det_eta045"),
            ("v2_sel_eta100", "v2_det_residual"),
            ("v2_sel_eta100", "v2_selected_seed20261119"),
            ("v2_det_eta045", "v2_det_residual"),
            ("v2_stress_w200_closed_hh", "v2_stress_w200_open_hh"),
            ("v2_stress_w500_closed_hh", "v2_stress_w500_open_hh"),
            ("v2_unfrozen_w000", "v2_no_stop_grad"),
            ("v2_unfrozen_lowlr_w050", "v2_no_stop_grad"),
            ("v2_unfrozen_lowlr_w050", "v2_selected_seed20261119"),
        ]
        for l_a, r_a in extra_pairs:
            for met in ALL_METRICS:
                add_contrast(dom, "exploratory", l_a, r_a, met)

    for dom in ("mc_vali", "mc_test"):
        dom_arms = [a for (d, a) in unified_paths if d == dom]
        for other in dom_arms:
            for met in ALL_METRICS:
                add_contrast(dom, "exploratory", "regflow_v2_zf_lpdc", other, met)
                add_contrast(dom, "exploratory", "regflow_v2_lpdc", other, met)
        mc_pairs = [
            ("basicvsr_pp_w010", "basicvsr_pp"),
            ("basicvsr_pp_w050", "basicvsr_pp"),
            ("basicvsr_pp_diffeo_zf_w050", "basicvsr_pp_zf"),
            ("basicvsr_pp_zf", "i2sb"),
            ("basicvsr_pp_zf", "zf"),
            ("i2sb", "i2sb_lr"),
            ("regflow_v2_lpdc", "regflow_v2"),
            ("regflow_v1", "flow_base"),
        ]
        for l_a, r_a in mc_pairs:
            for met in ALL_METRICS:
                add_contrast(dom, "exploratory", l_a, r_a, met)

    spec_path = HANDOFF_V7 / "stats" / "contrast_spec.json"
    spec_path.write_text(json.dumps(contrasts, indent=2) + "\n")
    print(f"Wrote {len(contrasts)} contrasts to {spec_path}", flush=True)

    boot_dir = HANDOFF_V7 / "stats" / "bootstrap_b100k"
    if boot_dir.exists():
        shutil.rmtree(boot_dir)
    subprocess.run(
        [PY, str(ROOT / "scripts" / "stats_v6_gatekeeping.py"),
         "--contrasts", str(spec_path), "--out", str(boot_dir),
         "--B", "100000", "--seed", "20261116"],
        cwd=ROOT, check=True,
    )
    shutil.copy2(boot_dir / "contrasts.csv", HANDOFF_V7 / "stats" / "contrasts.csv")
    shutil.copy2(boot_dir / "metadata.json", HANDOFF_V7 / "stats" / "metadata.json")
    print("Bootstrap B=100,000 complete -> final_media_handoff_v7/stats/contrasts.csv", flush=True)


if __name__ == "__main__":
    main()
