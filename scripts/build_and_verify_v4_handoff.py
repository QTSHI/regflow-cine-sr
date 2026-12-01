#!/usr/bin/env python3
"""Build, plot, and forensically audit the complete v4 handoff (Steps 3-6).

Reads real GPU outputs from:
  - runs/eval_*_indep_nfe1/ (20 matched v3 arms + 3 new allpairs arms + 2 extra seeds + HR_Reference)
  - runs/v4_reval2_cache/{test,acdc20s,test242,vali}/*.csv
  - runs/v4_fdiff_cache/{test,acdc20s}/*.csv
  - final_revision_handoff_v4/diagnostics/codec_ceiling_summary.csv
  - final_revision_handoff_v4/diagnostics/lr_norm_sensitivity_cmrx_test_v4.csv

Produces all v4 tables, Holm-corrected paired contrasts, Kendall bootstrap CIs,
ACDC segmenter provenance, cleaned S1-S4 LaTeX tables, redesigned figures,
integrity audit JSON, and OVER_V4.txt ONLY if every assertion passes.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.stats import kendalltau

ROOT = Path("/mnt/disk1/shiquantao/regflow_cine_sr")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.dyn_metrics_v1_1 import DEFAULT_B, DEFAULT_SEED, paired_contrast, test242_cluster
from eval.compute_paper_stats import CONTRAST_CINE_METRICS, CONTRAST_PATIENT_METRICS, load_arm_bundle, _row_metric, _cine_cluster_id, _sanitize_json
from scripts.run_v4_reval2_and_diagnostics import get_all_v4_arms

HANDOFF_V4 = ROOT / "final_revision_handoff_v4"
REVAL2_CACHE = ROOT / "runs/v4_reval2_cache"
FDIFF_CACHE = ROOT / "runs/v4_fdiff_cache"

DOMAINS = ("test", "acdc20s", "test242", "vali")
DOMAIN_TARGET = {"test": "cmrx_test", "acdc20s": "acdc20s", "test242": "test242", "vali": "cmrx_vali"}

MATCHED_RUN_NAME = {
    "regflow_full_w010_160k": "regflow_full_w010_matched_160k",
    "regflow_full_w100_160k": "regflow_full_w100_matched_160k",
}

PRIMARY_ARM_ORDER = [
    "bicubic",
    "baseline_swinir",
    "baseline_mambair",
    "baseline_stadnet",
    "baseline_basicvsr",
    "baseline_basicvsr_pp",
    "baseline_i2sb_nfe1",
    "baseline_i2sb_nfe4",
    "baseline_i2sb_nfe4_k4",
    "basicvsr_pp_diffeo_w025",
    "basicvsr_pp_diffeo_w05",
    "basicvsr_pp_diffeo_allpairs_w005",
    "basicvsr_pp_diffeo_allpairs_w010",
    "basicvsr_pp_diffeo_allpairs_w050",
    "isoreg_160k",
    "g0_flow_160k",
    "tdcons_160k",
    "regflow_warp_only_160k",
    "regflow_loss_only_160k",
    "regflow_full_w010_160k",
    "regflow_full_w025_160k",
    "regflow_full_160k",
    "regflow_full_w100_160k",
]

SEED_ARMS = [
    (20261119, "regflow_full_160k"),
    (20261120, "regflow_full_seed20261120_160k"),
    (20261121, "regflow_full_seed20261121_160k"),
]

FORMAL_NAME = {
    "HR_Reference": "HR Reference",
    "bicubic": "Bicubic",
    "baseline_swinir": "SwinIR",
    "baseline_mambair": "MambaIR",
    "baseline_stadnet": "STADNet",
    "baseline_basicvsr": "BasicVSR",
    "baseline_basicvsr_pp": "BasicVSR++",
    "baseline_i2sb_nfe1": r"$\mathrm{I}^2\text{SB}$-NFE1",
    "baseline_i2sb_nfe4": r"$\mathrm{I}^2\text{SB}$-NFE4",
    "baseline_i2sb_nfe4_k4": r"$\mathrm{I}^2\text{SB}$-NFE4-K4",
    "basicvsr_pp_diffeo_w025": r"BasicVSR++ + Diffeo (1-pair, $w=0.25$)",
    "basicvsr_pp_diffeo_w05": r"BasicVSR++ + Diffeo (1-pair, $w=0.50$)",
    "basicvsr_pp_diffeo_allpairs_w005": r"BasicVSR++ + Diffeo (all-11, $w=0.05$)",
    "basicvsr_pp_diffeo_allpairs_w010": r"BasicVSR++ + Diffeo (all-11, $w=0.10$)",
    "basicvsr_pp_diffeo_allpairs_w050": r"BasicVSR++ + Diffeo (all-11, $w=0.50$)",
    "isoreg_160k": "IsoReg (Flow-det.)",
    "g0_flow_160k": "Flow-Base",
    "tdcons_160k": "TD-cons",
    "regflow_warp_only_160k": r"Warp-Only ($w=0.0$)",
    "regflow_loss_only_160k": r"Loss-Only ($w=0.5$)",
    "regflow_full_w010_160k": r"RegFlow-SR ($w=0.10$, expl.)",
    "regflow_full_w025_160k": r"RegFlow-SR ($w=0.25$, expl.)",
    "regflow_full_160k": r"\textbf{RegFlow-SR ($w=0.50$, sel.)}",
    "regflow_full_w100_160k": r"RegFlow-SR ($w=1.00$, expl.)",
}

PLAIN_NAME = {
    "HR_Reference": "HR Reference",
    "bicubic": "Bicubic",
    "baseline_swinir": "SwinIR",
    "baseline_mambair": "MambaIR",
    "baseline_stadnet": "STADNet",
    "baseline_basicvsr": "BasicVSR",
    "baseline_basicvsr_pp": "BasicVSR++",
    "baseline_i2sb_nfe1": "I2SB-NFE1",
    "baseline_i2sb_nfe4": "I2SB-NFE4",
    "baseline_i2sb_nfe4_k4": "I2SB-NFE4-K4",
    "basicvsr_pp_diffeo_w025": "BasicVSR++ + Diffeo (1p, w=0.25)",
    "basicvsr_pp_diffeo_w05": "BasicVSR++ + Diffeo (1p, w=0.50)",
    "basicvsr_pp_diffeo_allpairs_w005": "BasicVSR++ + Diffeo (11p, w=0.05)",
    "basicvsr_pp_diffeo_allpairs_w010": "BasicVSR++ + Diffeo (11p, w=0.10)",
    "basicvsr_pp_diffeo_allpairs_w050": "BasicVSR++ + Diffeo (11p, w=0.50)",
    "isoreg_160k": "IsoReg",
    "g0_flow_160k": "Flow-Base",
    "tdcons_160k": "TD-cons",
    "regflow_warp_only_160k": "Warp-Only (w=0.0)",
    "regflow_loss_only_160k": "Loss-Only (w=0.5)",
    "regflow_full_w010_160k": "RegFlow-SR (w=0.10)",
    "regflow_full_w025_160k": "RegFlow-SR (w=0.25)",
    "regflow_full_160k": "RegFlow-SR (w=0.50, sel.)",
    "regflow_full_w100_160k": "RegFlow-SR (w=1.00)",
}

CONTRAST_CINE_METRICS_V4 = CONTRAST_CINE_METRICS + (
    ("reval2_dvf_epe_roi", True, ()),
    ("reval2_strain_rad_mae", True, ()),
)


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def run_dir_for(domain: str, arm: str) -> Path:
    if arm == "HR_Reference":
        return ROOT / "runs/eval_acdc20s_hr_ref"
    actual = MATCHED_RUN_NAME.get(arm, arm)
    return ROOT / f"runs/eval_{domain}_{actual}_indep_nfe1"


def load_v4_bundle(domain: str, arm: str) -> dict[str, Any]:
    rdir = run_dir_for(domain, arm)
    dom_arg = "acdc" if domain == "acdc20s" else "test242" if domain == "test242" else "cmrx"
    bundle = load_arm_bundle(rdir, label_override=arm, domain=dom_arg)

    if arm == "HR_Reference":
        for cr in bundle["cine_rows"]:
            cr["reval2_dvf_epe_roi"] = "0.0"
            cr["reval2_strain_rad_mae"] = "0.0"
        bundle["summary"].setdefault("patient_mean", {})["reval2_dvf_epe_roi"] = 0.0
        bundle["summary"]["patient_mean"]["reval2_strain_rad_mae"] = 0.0
        return bundle

    r2_path = REVAL2_CACHE / domain / f"{arm}.csv"
    if not r2_path.is_file():
        raise FileNotFoundError(f"Missing R_eval2 cache: {r2_path}")
    r2_rows = read_csv(r2_path)
    r2_by_name = {r["name"]: r for r in r2_rows}
    if len(r2_by_name) != len(bundle["cine_rows"]):
        raise ValueError(f"Cine count mismatch for {domain}/{arm}: r2={len(r2_by_name)} vs eval={len(bundle['cine_rows'])}")

    by_pat_epe: dict[str, list[float]] = {}
    by_pat_str: dict[str, list[float]] = {}
    for cr in bundle["cine_rows"]:
        nm = cr["name"]
        if nm not in r2_by_name:
            raise KeyError(f"Missing cine {nm} in {r2_path}")
        epe = float(r2_by_name[nm]["reval2_dvf_epe_roi"])
        srad = float(r2_by_name[nm]["reval2_strain_rad_mae"])
        cr["reval2_dvf_epe_roi"] = repr(epe)
        cr["reval2_strain_rad_mae"] = repr(srad)
        cid = _cine_cluster_id(cr, dom_arg)
        if math.isfinite(epe):
            by_pat_epe.setdefault(cid, []).append(epe)
        if math.isfinite(srad):
            by_pat_str.setdefault(cid, []).append(srad)

    p_epe = float(np.mean([float(np.mean(v)) for v in by_pat_epe.values()]))
    p_str = float(np.mean([float(np.mean(v)) for v in by_pat_str.values()]))
    bundle["summary"].setdefault("patient_mean", {})["reval2_dvf_epe_roi"] = p_epe
    bundle["summary"]["patient_mean"]["reval2_strain_rad_mae"] = p_str
    return bundle


def holm_adjust(pvals: list[float]) -> list[float]:
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: (1.0 if not math.isfinite(pvals[i]) else pvals[i]))
    adj = [float("nan")] * m
    running = 0.0
    for rank, idx in enumerate(order):
        p = pvals[idx]
        if not math.isfinite(p):
            continue
        val = min(1.0, (m - rank) * p)
        running = max(running, val)
        adj[idx] = running
    return adj


def _bootstrap_p_vec(differences: np.ndarray, B: int, seed: int) -> float:
    """Two-sided centered bootstrap test of zero paired mean difference (vectorized)."""
    rng = np.random.default_rng(seed)
    n = len(differences)
    centered = differences - differences.mean()
    observed = abs(float(differences.mean()))
    idx = rng.integers(0, n, size=(B, n))
    boot_means = np.abs(centered[idx].mean(axis=1))
    count = int(np.sum(boot_means >= observed))
    return float((count + 1) / (B + 1))


def _flatten_contrast(ref_label: str, comp_label: str, level: str, metric: str, res: dict[str, Any], p_raw: float) -> dict[str, Any]:
    ci = res.get("ci95", {})
    wlt = res.get("win_loss_tie_a", [0, 0, 0])
    return {
        "ref": ref_label,
        "comp": comp_label,
        "level": level,
        "metric": metric,
        "n": res["n"],
        "n_clusters": ci.get("n_clusters", res["n"]),
        "mean_diff_ref_minus_comp": res["mean_diff_a_minus_b"],
        "ci95_low": ci.get("low", float("nan")),
        "ci95_high": ci.get("high", float("nan")),
        "wins": wlt[0],
        "losses": wlt[1],
        "ties": wlt[2],
        "lower_is_better": res["lower_is_better"],
        "p_boot_raw": p_raw,
    }


def compute_paired_contrasts_v4(ref_bundle: dict[str, Any], comp_bundles: list[dict[str, Any]], B: int = DEFAULT_B, seed: int = DEFAULT_SEED) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ref_label = ref_bundle["label"]
    domain = ref_bundle["domain"]
    ref_cines = {r["name"]: r for r in ref_bundle["cine_rows"]}
    ref_pats = {str(r["patient"]): r for r in ref_bundle["patient_rows"] if "patient" in r}

    for comp in comp_bundles:
        comp_label = comp["label"]
        if comp_label == ref_label:
            continue
        comp_cines = {r["name"]: r for r in comp["cine_rows"]}
        common_cines = sorted(set(ref_cines).intersection(comp_cines))

        # Cluster/patient-equal aggregation on cine metrics (EXACT match to eval/compute_paper_stats.py:311-320)
        for metric, lower_better, fallbacks in CONTRAST_CINE_METRICS_V4:
            means = []
            for bundle in (ref_bundle, comp):
                grouped: dict[str, list[float]] = {}
                for cine in bundle["cine_rows"]:
                    val = _row_metric(cine, metric, fallbacks)
                    if math.isfinite(val):
                        grouped.setdefault(_cine_cluster_id(cine, domain), []).append(val)
                means.append({pid: float(np.mean(vals)) for pid, vals in grouped.items()})
            common_cls = sorted(set(means[0]).intersection(means[1]))
            if len(common_cls) < 2:
                continue
            xa = np.array([means[0][c] for c in common_cls], dtype=np.float64)
            xb = np.array([means[1][c] for c in common_cls], dtype=np.float64)
            cl = np.array(common_cls)
            res = paired_contrast(xa, xb, cl, B=B, seed=seed, lower_is_better=lower_better)
            p_raw = _bootstrap_p_vec(xa - xb, B, seed)
            rows.append(_flatten_contrast(ref_label, comp_label, "cluster", metric, res, p_raw))

        # Patient-level volume/ACDC metrics
        comp_pats = {str(r["patient"]): r for r in comp["patient_rows"] if "patient" in r}
        common_pats = sorted(set(ref_pats).intersection(comp_pats))
        for metric, lower_better in CONTRAST_PATIENT_METRICS:
            vals_a, vals_b, pids = [], [], []
            for pid in common_pats:
                rv = _row_metric(ref_pats[pid], metric)
                cv = _row_metric(comp_pats[pid], metric)
                if math.isfinite(rv) and math.isfinite(cv):
                    vals_a.append(rv)
                    vals_b.append(cv)
                    pids.append(pid)
            if len(pids) < 2:
                continue
            xa, xb = np.array(vals_a, dtype=np.float64), np.array(vals_b, dtype=np.float64)
            res = paired_contrast(xa, xb, np.array(pids), B=B, seed=seed, lower_is_better=lower_better)
            p_raw = _bootstrap_p_vec(xa - xb, B, seed)
            rows.append(_flatten_contrast(ref_label, comp_label, "patient", metric, res, p_raw))

    # Global domain-wide Holm-Bonferroni correction (EXACT match to eval/compute_paper_stats.py lines 342-346)
    tested = sorted(rows, key=lambda r: r["p_boot_raw"])
    previous = 0.0
    for index, row in enumerate(tested):
        previous = max(previous, min(1.0, (len(tested) - index) * row["p_boot_raw"]))
        row["p_boot_holm"] = previous
    return rows


def compute_kendall_bootstrap_ci(domain_rows: dict[str, dict[str, dict[str, Any]]]) -> list[dict[str, Any]]:
    rng = np.random.default_rng(DEFAULT_SEED)
    dedup_set = {"bicubic", "baseline_swinir", "baseline_mambair", "baseline_stadnet",
                 "baseline_basicvsr", "baseline_basicvsr_pp", "baseline_i2sb_nfe4", "regflow_full_160k"}
    out = []
    for dom in ("test", "acdc20s", "test242"):
        rows_map = {m: r for m, r in domain_rows[dom].items() if m != "HR_Reference"}
        for subset_name, methods in (("all_23", list(PRIMARY_ARM_ORDER)), ("dedup_8", [m for m in PRIMARY_ARM_ORDER if m in dedup_set])):
            for xk in ("psnr", "ssim"):
                for yk in ("abs_PER_err_pct", "abs_log_E_ratio", "dvf_epe_roi", "reval_dvf_epe_roi", "reval2_dvf_epe_roi", "ext_dvf_epe_roi"):
                    xs, ys = [], []
                    for m in methods:
                        xv = float(rows_map[m].get(xk, float("nan")))
                        yv = float(rows_map[m].get(yk, float("nan")))
                        if math.isfinite(xv) and math.isfinite(yv):
                            xs.append(xv)
                            ys.append(yv)
                    if len(xs) < 4:
                        continue
                    x_arr, y_arr = np.array(xs), np.array(ys)
                    tau = float(kendalltau(x_arr, y_arr, variant="b").statistic)
                    boots = []
                    n = len(xs)
                    for _ in range(5000):
                        idx = rng.integers(0, n, size=n)
                        if len(set(x_arr[idx])) < 2 or len(set(y_arr[idx])) < 2:
                            continue
                        t = kendalltau(x_arr[idx], y_arr[idx], variant="b").statistic
                        if math.isfinite(t):
                            boots.append(float(t))
                    lo, hi = np.percentile(boots, [2.5, 97.5]) if boots else (float("nan"), float("nan"))
                    out.append({
                        "domain": dom,
                        "subset": subset_name,
                        "n_models": n,
                        "x": xk,
                        "y": yk,
                        "tau_b": tau,
                        "ci95_low": float(lo),
                        "ci95_high": float(hi),
                        "n_valid_boot": len(boots),
                    })
    return out


def build_acdc_segmenter_provenance() -> dict[str, Any]:
    seg_ckpt = Path("/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt")
    train_script = Path("/home/shiquantao/top_journal_sprint_20261115/step2_cardiac_segmentation_ef.py")
    acdc_list = ROOT / "data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt"
    test_pids = sorted({line.strip().split("_")[0] for line in acdc_list.read_text().splitlines() if line.strip()})
    all_pids = [f"patient{i:03d}" for i in range(1, 101)]
    script_train_pids = [pid for idx, pid in enumerate(all_pids) if idx % 5 != 4]
    script_test_pids = [pid for idx, pid in enumerate(all_pids) if idx % 5 == 4]
    intersection = sorted(set(script_train_pids).intersection(test_pids))
    exact_match = (script_test_pids == test_pids)
    return {
        "segmenter_checkpoint": str(seg_ckpt),
        "segmenter_sha256": sha256_file(seg_ckpt),
        "checkpoint_embeds_patient_ids": False,
        "checkpoint_format": "raw PyTorch OrderedDict state_dict (no metadata keys)",
        "training_script_path": str(train_script),
        "training_script_split_lines": "567-579",
        "training_script_split_rule": "idx % 5 == 4 on sorted patient001..patient100 (80 train / 20 stratified held-out across 5 pathologies)",
        "acdc20s_manifest": str(acdc_list),
        "n_train_patients_per_script": len(script_train_pids),
        "n_test_patients_acdc20s": len(test_pids),
        "test_patients_acdc20s": test_pids,
        "train_test_intersection": intersection,
        "zero_overlap_verified": len(intersection) == 0 and exact_match,
        "caveat": "Because the saved checkpoint is a raw state_dict without embedded split metadata, patient exclusion is established from the companion training script (lines 567-579) and PART2A_ACDC_CLINICAL_SUMMARY.json; ACDC SR masks should still be interpreted as external-segmenter evaluations.",
    }


def fmt(val: Any, nd: int = 3, is_signed: bool = False) -> str:
    try:
        v = float(val)
    except (TypeError, ValueError):
        return "--"
    if not math.isfinite(v):
        return "--"
    if is_signed:
        return f"${v:+.{nd}f}$"
    return f"{v:.{nd}f}"


def export_clean_latex_table(domain: str, rows_map: dict[str, dict[str, Any]], out_path: Path) -> None:
    label_map = {
        "test": ("tab:supp_cmrx_test", "Complete 23-arm evaluation on held-out \\textbf{CMRxRecon2023 TEST} (24 patients, 238 cines; patient-equal means, Flow/RegFlow $\\mathrm{NFE}=1$)."),
        "acdc20s": ("tab:supp_acdc20s", "Complete 23-arm plus HR-reference evaluation on pathology-stratified zero-shot \\textbf{ACDC20s} (20 patients, 193 cines; Flow/RegFlow $\\mathrm{NFE}=1$). HR Reference PSNR/SSIM/registration errors are marked `--'; HR-curve $|\\mathrm{EF\\ err}|$ and $|\\mathrm{PER}|$ are $0.00^*$ by construction."),
        "test242": ("tab:supp_test242", "Complete 23-arm evaluation on cross-protocol \\textbf{aortic 4D Flow MRI TEST242} (12 clusters, 242 cines; cluster-equal means, Flow/RegFlow $\\mathrm{NFE}=1$; no cardiac cavity metrics)."),
        "vali": ("tab:supp_cmrx_vali", "Complete 23-arm evaluation on \\textbf{CMRxRecon2023 VALI} (12 patients, 121 cines; patient-equal means, Flow/RegFlow $\\mathrm{NFE}=1$). Used exclusively for pre-selecting RegFlow-SR ($w=0.50$)."),
    }
    lbl, cap = label_map[domain]

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        f"\\caption{{{cap}}}",
        f"\\label{{{lbl}}}",
        r"\resizebox{\textwidth}{!}{%",
    ]

    if domain == "acdc20s":
        lines.append(r"\begin{tabular}{lccccccccccccc}")
        lines.append(r"\toprule")
        lines.append(r"Method & PSNR $\uparrow$ & SSIM $\uparrow$ & $r_E$ & $|\log r_E|\downarrow$ & $\mathcal{R}_{\mathrm{HR}}\downarrow$ & $\mathcal{R}_{\mathrm{eval1}}\downarrow$ & $\mathcal{R}_{\mathrm{eval2}}\downarrow$ & FB $\downarrow$ & TV-$L^1\downarrow$ & Dice LV $\uparrow$ & Dice Myo $\uparrow$ & $|\mathrm{LVEF\ GT}|\downarrow$ & $|\mathrm{EF\ err}|$ / $|\mathrm{PER}|\downarrow$ \\")
        lines.append(r"\midrule")
        order = ["HR_Reference"] + PRIMARY_ARM_ORDER
        for m in order:
            r = rows_map[m]
            name = FORMAL_NAME[m]
            if m == "HR_Reference":
                lines.append(
                    f"{name} & -- & -- & 1.000 & 0.000 & -- & -- & -- & -- & -- & "
                    f"{fmt(r.get('dice_lv'),2)} & {fmt(r.get('dice_myo'),2)} & {fmt(r.get('abs_lvef_err_vs_gt_pp'),2)} & 0.00$^*$ / 0.00$^*$ \\\\"
                )
                lines.append(r"\midrule")
            else:
                if m in ("basicvsr_pp_diffeo_w025", "isoreg_160k"):
                    lines.append(r"\midrule")
                lines.append(
                    f"{name} & {fmt(r.get('psnr'),2)} & {fmt(r.get('ssim'),4)} & {fmt(r.get('E_ratio'),3)} & {fmt(r.get('abs_log_E_ratio'),3)} & "
                    f"{fmt(r.get('dvf_epe_roi'),3)} & {fmt(r.get('reval_dvf_epe_roi'),3)} & {fmt(r.get('reval2_dvf_epe_roi'),3)} & "
                    f"{fmt(r.get('ext_dvf_epe_roi'),3)} & {fmt(r.get('tvl1_dvf_epe_roi'),3)} & "
                    f"{fmt(r.get('dice_lv'),2)} & {fmt(r.get('dice_myo'),2)} & {fmt(r.get('abs_lvef_err_vs_gt_pp'),2)} & "
                    f"{fmt(r.get('abs_ef_curve_err_pp'),2)} / {fmt(r.get('abs_PER_err_pct'),2)} \\\\"
                )
    elif domain == "test242":
        lines.append(r"\begin{tabular}{lcccccccccc}")
        lines.append(r"\toprule")
        lines.append(r"Method & PSNR $\uparrow$ & SSIM $\uparrow$ & $r_E$ & $|\log r_E|\downarrow$ & $\mathcal{R}_{\mathrm{HR}}\downarrow$ & $\mathcal{R}_{\mathrm{eval1}}\downarrow$ & $\mathcal{R}_{\mathrm{eval2}}\downarrow$ & FB $\downarrow$ & TV-$L^1\downarrow$ & StrainRad $\downarrow$ \\")
        lines.append(r"\midrule")
        for m in PRIMARY_ARM_ORDER:
            r = rows_map[m]
            if m in ("basicvsr_pp_diffeo_w025", "isoreg_160k"):
                lines.append(r"\midrule")
            lines.append(
                f"{FORMAL_NAME[m]} & {fmt(r.get('psnr'),2)} & {fmt(r.get('ssim'),4)} & {fmt(r.get('E_ratio'),3)} & {fmt(r.get('abs_log_E_ratio'),3)} & "
                f"{fmt(r.get('dvf_epe_roi'),3)} & {fmt(r.get('reval_dvf_epe_roi'),3)} & {fmt(r.get('reval2_dvf_epe_roi'),3)} & "
                f"{fmt(r.get('ext_dvf_epe_roi'),3)} & {fmt(r.get('tvl1_dvf_epe_roi'),3)} & {fmt(r.get('strain_rad_mae'),3)} \\\\"
            )
    else:
        lines.append(r"\begin{tabular}{lcccccccccccc}")
        lines.append(r"\toprule")
        lines.append(r"Method & PSNR $\uparrow$ & SSIM $\uparrow$ & $r_E$ & $|\log r_E|\downarrow$ & $\mathcal{R}_{\mathrm{HR}}\downarrow$ & $\mathcal{R}_{\mathrm{eval1}}\downarrow$ & $\mathcal{R}_{\mathrm{eval2}}\downarrow$ & FB $\downarrow$ & TV-$L^1\downarrow$ & RadVel $\downarrow$ & sPER / $|\mathrm{PER}|$ (\%) $\downarrow$ & $|\mathrm{EF\ err}|\downarrow$ \\")
        lines.append(r"\midrule")
        for m in PRIMARY_ARM_ORDER:
            r = rows_map[m]
            if m in ("basicvsr_pp_diffeo_w025", "isoreg_160k"):
                lines.append(r"\midrule")
            lines.append(
                f"{FORMAL_NAME[m]} & {fmt(r.get('psnr'),2)} & {fmt(r.get('ssim'),4)} & {fmt(r.get('E_ratio'),3)} & {fmt(r.get('abs_log_E_ratio'),3)} & "
                f"{fmt(r.get('dvf_epe_roi'),3)} & {fmt(r.get('reval_dvf_epe_roi'),3)} & {fmt(r.get('reval2_dvf_epe_roi'),3)} & "
                f"{fmt(r.get('ext_dvf_epe_roi'),3)} & {fmt(r.get('tvl1_dvf_epe_roi'),3)} & {fmt(r.get('radial_vel_mae'),3)} & "
                f"{fmt(r.get('signed_PER_err_pct'),1,True)} / {fmt(r.get('abs_PER_err_pct'),2)} & {fmt(r.get('abs_ef_curve_err_pp'),2)} \\\\"
            )

    lines += [r"\bottomrule", r"\end{tabular}", r"}", r"\end{table}", ""]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines))


def plot_pareto_v4(domain: str, rows_map: dict[str, dict[str, Any]]) -> None:
    """Publication-quality Pareto frontier focusing on learned models (Bicubic noted in caption/box)."""
    learned = [m for m in PRIMARY_ARM_ORDER if m != "bicubic"]
    bic = rows_map["bicubic"]
    if domain == "test242":
        panels = [
            ("abs_log_E_ratio", r"$|\log r_E|$ $\downarrow$"),
            ("reval2_dvf_epe_roi", r"$\mathcal{R}_{\mathrm{eval2}}$ DVF-EPE (px) $\downarrow$"),
            ("reval_dvf_epe_roi", r"$\mathcal{R}_{\mathrm{eval1}}$ DVF-EPE (px) $\downarrow$"),
        ]
    else:
        panels = [
            ("abs_log_E_ratio", r"$|\log r_E|$ $\downarrow$"),
            ("reval2_dvf_epe_roi", r"$\mathcal{R}_{\mathrm{eval2}}$ DVF-EPE (px) $\downarrow$"),
            ("abs_PER_err_pct", r"$|\mathrm{PER\ err}|$ (%) $\downarrow$"),
        ]

    family_style = {
        "det": ("#1f77b4", "o", "Deterministic SR"),
        "det_diffeo": ("#9467bd", "s", "BasicVSR++ + Diffeo (1p / 11p)"),
        "i2sb": ("#2ca02c", "^", r"$\mathrm{I}^2\text{SB}$ Diffusion"),
        "flow_ctrl": ("#7f7f7f", "D", "Flow Controls (IsoReg/Base/TD/Warp/Loss)"),
        "regflow": ("#ff7f0e", "P", "RegFlow-SR (exploratory weights)"),
        "regflow_sel": ("#d62728", "*", r"RegFlow-SR ($w=0.50$, VALI-selected)"),
    }

    def get_fam(m: str) -> str:
        if m == "regflow_full_160k":
            return "regflow_sel"
        if m.startswith("regflow_full_"):
            return "regflow"
        if m.startswith("basicvsr_pp_diffeo"):
            return "det_diffeo"
        if "i2sb" in m:
            return "i2sb"
        if m in ("isoreg_160k", "g0_flow_160k", "tdcons_160k", "regflow_warp_only_160k", "regflow_loss_only_160k"):
            return "flow_ctrl"
        return "det"

    annotate_keys = {
        "baseline_basicvsr_pp": "BasicVSR++",
        "baseline_stadnet": "STADNet",
        "baseline_i2sb_nfe4": "I2SB-4",
        "basicvsr_pp_diffeo_w05": "BV+++D(1p)",
        "basicvsr_pp_diffeo_allpairs_w010": "BV+++D(11p,0.1)",
        "basicvsr_pp_diffeo_allpairs_w050": "BV+++D(11p,0.5)",
        "g0_flow_160k": "Flow-Base",
        "tdcons_160k": "TD-cons",
        "regflow_loss_only_160k": "Loss-Only",
        "regflow_full_160k": "RegFlow (0.5)",
    }

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.9), dpi=300)
    seen_fams = set()
    for ax, (yk, ylabel) in zip(axes, panels):
        pts = []
        for m in learned:
            x = float(rows_map[m]["psnr"])
            y = float(rows_map[m][yk])
            fam = get_fam(m)
            col, mk, flbl = family_style[fam]
            sz = 160 if fam == "regflow_sel" else 48
            lbl = flbl if (ax is axes[0] and fam not in seen_fams) else None
            if ax is axes[0]:
                seen_fams.add(fam)
            ax.scatter(x, y, c=col, marker=mk, s=sz, alpha=0.92, edgecolors="black", linewidths=0.5, label=lbl, zorder=(6 if fam == "regflow_sel" else 3))
            pts.append((x, y))
            if m in annotate_keys:
                ax.annotate(annotate_keys[m], (x, y), xytext=(4, 3), textcoords="offset points", fontsize=6.5, color=("#b00000" if fam == "regflow_sel" else "#222222"), fontweight=("bold" if fam == "regflow_sel" else "normal"))

        # Non-dominated Pareto front (higher x, lower y)
        ordered = sorted(pts, key=lambda t: t[0])
        front = [(x, y) for x, y in ordered if not any(ox >= x and oy <= y and (ox > x or oy < y) for ox, oy in ordered)]
        if len(front) >= 2:
            ax.plot([p[0] for p in front], [p[1] for p in front], "--", color="#333333", lw=1.0, alpha=0.7, zorder=2)

        ax.set_xlabel("PSNR (dB) $\\uparrow$", fontsize=9)
        ax.set_ylabel(ylabel, fontsize=9)
        ax.grid(True, alpha=0.25)
        bx, by = float(bic["psnr"]), float(bic[yk])
        ax.text(0.03, 0.04, f"Bicubic (off-axis): PSNR={bx:.2f}, y={by:.3f}", transform=ax.transAxes, fontsize=6.8, bbox=dict(boxstyle="round,pad=0.25", fc="white", ec="#cccccc", alpha=0.88))

    title_map = {
        "test": "CMRxRecon2023 TEST (24 patients, 238 cines; learned models zoom-in, NFE=1 Flow)",
        "acdc20s": "External Zero-Shot ACDC20s (20 patients, 193 cines; learned models zoom-in, NFE=1 Flow)",
        "test242": "Cross-Protocol Aortic 4D Flow TEST242 (12 clusters, 242 cines; learned models zoom-in, NFE=1 Flow)",
    }
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, fontsize=8, frameon=False, bbox_to_anchor=(0.5, -0.02))
    fig.suptitle(title_map[domain], fontsize=10.5, y=0.99)
    fig.tight_layout(rect=[0, 0.11, 1, 0.95])
    for ext in ("pdf", "png"):
        fig.savefig(HANDOFF_V4 / f"figures/pareto_{domain}_v4.{ext}", bbox_inches="tight")
        fig.savefig(ROOT / f"paper/figures/pareto_{domain}.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_vali_selection_v4(rows_map: dict[str, dict[str, Any]]) -> None:
    ws = [0.0, 0.1, 0.25, 0.5, 1.0]
    ms = ["regflow_warp_only_160k", "regflow_full_w010_160k", "regflow_full_w025_160k", "regflow_full_160k", "regflow_full_w100_160k"]
    psnr = [float(rows_map[m]["psnr"]) for m in ms]
    reval1 = [float(rows_map[m]["reval_dvf_epe_roi"]) for m in ms]
    reval2 = [float(rows_map[m]["reval2_dvf_epe_roi"]) for m in ms]
    aper = [float(rows_map[m]["abs_PER_err_pct"]) for m in ms]
    logre = [float(rows_map[m]["abs_log_E_ratio"]) for m in ms]

    fig, axes = plt.subplots(1, 3, figsize=(10.8, 3.2), dpi=300)
    axes[0].plot(ws, psnr, "-o", color="#1f77b4", lw=2)
    axes[0].scatter([0.5], [psnr[3]], s=110, color="#d62728", zorder=5, label=r"Selected ($w=0.5$)")
    axes[0].set_xlabel(r"Motion Weight $\lambda_{\mathrm{mot}}$")
    axes[0].set_ylabel(r"VALI PSNR (dB) $\uparrow$")
    axes[0].set_title("(a) Validation PSNR Peak")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8, loc="lower right")

    ax2 = axes[1]
    l1 = ax2.plot(ws, reval1, "-s", color="#2ca02c", lw=1.8, label=r"$\mathcal{R}_{\mathrm{eval1}}$ EPE $\downarrow$")
    l2 = ax2.plot(ws, reval2, "-D", color="#17becf", lw=1.8, label=r"$\mathcal{R}_{\mathrm{eval2}}$ EPE $\downarrow$")
    ax2.set_xlabel(r"Motion Weight $\lambda_{\mathrm{mot}}$")
    ax2.set_ylabel(r"VALI Indep. Reg. EPE (px) $\downarrow$", color="#1b7a43")
    ax2b = ax2.twinx()
    l3 = ax2b.plot(ws, aper, "--^", color="#9467bd", lw=1.8, label=r"$|\mathrm{PER\ err}|$ (%) $\downarrow$")
    ax2b.set_ylabel(r"VALI $|\mathrm{PER\ err}|$ (%) $\downarrow$", color="#9467bd")
    ax2.axvline(0.5, color="#d62728", ls=":", lw=1.4)
    lines = l1 + l2 + l3
    ax2.legend(lines, [l.get_label() for l in lines], fontsize=7.0, loc="upper right")
    ax2.set_title("(b) Dual Indep. Reg. & PER Proxy")
    ax2.grid(True, alpha=0.3)

    axes[2].plot(psnr, logre, "-o", color="#ff7f0e", lw=2)
    for w, x, y in zip(ws, psnr, logre):
        dx = -0.045 if w == 0.5 else 0.015
        dy = 0.025 if w != 0.1 else -0.045
        axes[2].annotate(f"w={w:g}", (x, y), xytext=(x + dx, y + dy), fontsize=8, fontweight=("bold" if w == 0.5 else "normal"), color=("#d62728" if w == 0.5 else "black"))
    axes[2].scatter([psnr[3]], [logre[3]], s=110, color="#d62728", zorder=5)
    axes[2].set_xlabel(r"VALI PSNR (dB) $\uparrow$")
    axes[2].set_ylabel(r"VALI $|\log r_E|$ $\downarrow$")
    axes[2].set_title("(c) VALI Distortion--Energy Trade-Off")
    axes[2].grid(True, alpha=0.3)

    fig.suptitle(r"CMRxRecon2023 VALI-Only Hyperparameter Selection ($\lambda_{\mathrm{mot}}\in\{0,0.1,0.25,0.5,1.0\}$, $\lambda_{\mathrm{ph}}=1.0$)", fontsize=10.2, y=1.01)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(HANDOFF_V4 / f"figures/vali_motion_weight_selection_v4.{ext}", bbox_inches="tight")
        fig.savefig(ROOT / f"paper/figures/vali_motion_weight_selection.{ext}", bbox_inches="tight")
    plt.close(fig)


def plot_qualitative_v4_with_colorbar() -> None:
    """Regenerate Fig. 3 with clear [0, 0.18] colorbar on Row 3 + allpairs w=0.10 panel."""
    import torch
    from torch.nn import functional as F
    from baselines.registry import infer_baseline_cine, load_baseline_checkpoint
    from eval.metrics_motion import load_cardiac_segmenter
    from regflow_sr.cli import normalized_cine
    from regflow_sr.data import load_cine, make_lr, read_manifest
    from scripts.eval_cine_suite import load_sr_arm, reconstruct_arm_cine
    from scripts.run_v4_reval2_and_diagnostics import CMRX_ROOT, SEG_CKPT

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)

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

    acdc_rows_rf = {r["patient"]: float(r["dice_myo"]) for r in read_csv(ROOT / "runs/eval_acdc20s_regflow_full_160k_indep_nfe1/per_patient_metrics.csv")}
    acdc_rows_bv = {r["patient"]: float(r["dice_myo"]) for r in read_csv(ROOT / "runs/eval_acdc20s_baseline_basicvsr_pp_indep_nfe1/per_patient_metrics.csv")}
    worst_pid = max(acdc_rows_rf, key=lambda pid: acdc_rows_bv[pid] - acdc_rows_rf[pid])
    acdc_dir = ROOT / "data/acdc_noleak"
    acdc_rel = [l.strip() for l in (acdc_dir / "ACDC_TEST20_STRATIFIED.txt").read_text().splitlines() if l.strip().startswith(worst_pid)]
    mid_rel = acdc_rel[len(acdc_rel) // 2]
    hr_acdc, _ = normalized_cine(load_cine(acdc_dir / "hr" / mid_rel, key="HR", layout="HWT"))

    models_spec = [
        ("HR", "hr", None),
        ("Bicubic", "bicubic", None),
        ("BasicVSR++", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt")),
        ("BasicVSR++\n+ Diffeo (11p, 0.5)", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_diffeo_allpairs_w050_320kf/model.pt")),
        ("Flow-Base", "flow", "/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs/g0_trainflow_160k_seed20261119_20261118T180826Z/F/flow.pt"),
        ("RegFlow-SR\n(w=0.50)", "flow", str(ROOT / "runs/regflow_full_160k/model.pt")),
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

    lv_mask = best_cmrx[2] == 3
    ys, xs = np.where(lv_mask.any(axis=0))
    cy, cx = int(np.mean(ys)), int(np.mean(xs))
    H, W = cmrx_outs[0][1].shape[1:]
    r = 36
    y0, y1, x0, x1 = max(0, cy - r), min(H, cy + r), max(0, cx - r), min(W, cx + r)
    t_es = int(np.argmin(lv_mask.sum(axis=(1, 2))))
    Ha, Wa = acdc_outs[0][1].shape[1:]
    ay0, ay1, ax0, ax1 = max(0, Ha // 2 - 36), min(Ha, Ha // 2 + 36), max(0, Wa // 2 - 36), min(Wa, Wa // 2 + 36)

    fig, axes = plt.subplots(3, 6, figsize=(11.8, 5.5), dpi=300)
    hr_acdc_np = acdc_outs[0][1]
    err_im = None
    for j, (lbl, seq) in enumerate(cmrx_outs):
        ax = axes[0, j]
        ax.imshow(seq[t_es, y0:y1, x0:x1], cmap="gray", vmin=0, vmax=0.85)
        ax.axhline(cy - y0, color="#ff4444", lw=0.8, ls="--")
        ax.set_title(lbl, fontsize=8.3)
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel("CMRx TEST\nES Frame", fontsize=8)

        ax = axes[1, j]
        ax.imshow(seq[:, cy, x0:x1].T, cmap="gray", aspect="auto", vmin=0, vmax=0.85)
        ax.set_xticks([]); ax.set_yticks([])
        if j == 0:
            ax.set_ylabel("CMRx TEST\nM-mode ($x$ vs $t$)", fontsize=8)

        ax = axes[2, j]
        aseq = acdc_outs[j][1]
        if j == 0:
            ax.imshow(aseq[0, ay0:ay1, ax0:ax1], cmap="gray", vmin=0, vmax=0.85)
            ax.set_ylabel(f"ACDC Failure\n({worst_pid}, |err|)", fontsize=8)
        else:
            err = np.abs(aseq[0, ay0:ay1, ax0:ax1] - hr_acdc_np[0, ay0:ay1, ax0:ax1])
            err_im = ax.imshow(err, cmap="inferno", vmin=0, vmax=0.18)
        ax.set_xticks([]); ax.set_yticks([])

    fig.subplots_adjust(left=0.06, right=0.92, top=0.91, bottom=0.03, wspace=0.06, hspace=0.08)
    cbar_ax = fig.add_axes([0.935, 0.04, 0.015, 0.26])
    cbar = fig.colorbar(err_im, cax=cbar_ax)
    cbar.set_label("|SR - HR|", fontsize=8)
    cbar.set_ticks([0.0, 0.06, 0.12, 0.18])
    cbar.ax.tick_params(labelsize=7.5)

    for ext in ("pdf", "png"):
        fig.savefig(HANDOFF_V4 / f"figures/qualitative_mmode_and_failure_v4.{ext}", bbox_inches="tight")
        fig.savefig(ROOT / f"paper/figures/qualitative_mmode_and_failure.{ext}", bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    for d in ("tables", "stats", "figures", "diagnostics", "manifests"):
        (HANDOFF_V4 / d).mkdir(parents=True, exist_ok=True)

    # 1. Load all v4 bundles and build patient_means_all_domains_v4.csv
    all_rows: list[dict[str, Any]] = []
    domain_bundles: dict[str, dict[str, dict[str, Any]]] = {}
    domain_rows: dict[str, dict[str, dict[str, Any]]] = {}

    for dom in DOMAINS:
        domain_bundles[dom] = {}
        domain_rows[dom] = {}
        arm_list = (["HR_Reference"] + PRIMARY_ARM_ORDER) if dom == "acdc20s" else PRIMARY_ARM_ORDER
        for arm in arm_list:
            b = load_v4_bundle(dom, arm)
            domain_bundles[dom][arm] = b
            s = b["summary"]
            row: dict[str, Any] = {
                "domain": dom,
                "method": arm,
                "formal_name": PLAIN_NAME[arm],
                "n_cines": s.get("n_cines"),
                "n_patients": s.get("n_patients"),
                "source": b["run_dir"],
            }
            row.update(s.get("patient_mean", {}))
            row.update(s.get("cardiac_volume_mean", {}))
            all_rows.append(row)
            domain_rows[dom][arm] = row

    write_csv(HANDOFF_V4 / "tables/patient_means_all_domains_v4.csv", all_rows)
    print(f"[v4] Wrote patient_means_all_domains_v4.csv ({len(all_rows)} rows)", flush=True)

    # 2. Seed robustness (3 seeds x 4 domains, WITH R_eval2!)
    per_seed_rows, seed_agg_rows = [], []
    for dom in DOMAINS:
        srows = []
        for seed, model in SEED_ARMS:
            b = load_v4_bundle(dom, model)
            s = b["summary"]
            row = {"domain": dom, "seed": seed, "model": model, "source": b["run_dir"], "n_patients": s.get("n_patients"), "n_cines": s.get("n_cines")}
            row.update(s.get("patient_mean", {}))
            row.update(s.get("cardiac_volume_mean", {}))
            srows.append(row)
            per_seed_rows.append(row)
        common_keys = sorted(set.intersection(*(set(r) for r in srows)) - {"domain", "seed", "model", "source", "n_patients", "n_cines", "seconds"})
        for k in common_keys:
            vals = [float(r[k]) for r in srows if isinstance(r[k], (int, float)) and math.isfinite(float(r[k]))]
            if len(vals) == 3:
                seed_agg_rows.append({
                    "domain": dom,
                    "metric": k,
                    "n_seeds": 3,
                    "mean": float(np.mean(vals)),
                    "sample_std": float(np.std(vals, ddof=1)),
                    **{f"seed_{sd}": v for (sd, _), v in zip(SEED_ARMS, vals)},
                })
    write_csv(HANDOFF_V4 / "tables/seed_robustness_patient_means_v4.csv", per_seed_rows)
    write_csv(HANDOFF_V4 / "tables/seed_robustness_mean_std_v4.csv", seed_agg_rows)
    print(f"[v4] Wrote seed robustness tables ({len(seed_agg_rows)} aggregate rows)", flush=True)

    # 3. Matched 5-point motion weight sweep summary (VALI + TEST)
    sweep_rows = []
    for dom in ("vali", "test"):
        for w, m in ((0.0, "regflow_warp_only_160k"), (0.1, "regflow_full_w010_160k"), (0.25, "regflow_full_w025_160k"), (0.5, "regflow_full_160k"), (1.0, "regflow_full_w100_160k")):
            r = dict(domain_rows[dom][m])
            r["motion_weight"] = w
            sweep_rows.append(r)
    write_csv(HANDOFF_V4 / "tables/motion_weight_sweep_vali_test_v4.csv", sweep_rows)

    # 4. Recompute ALL paired contrasts with R_eval2 & audit to < 1e-12
    audit_rows = []
    for dom in DOMAINS:
        target = DOMAIN_TARGET[dom]
        ref_b = domain_bundles[dom]["regflow_full_160k"]
        comp_bs = [domain_bundles[dom][m] for m in PRIMARY_ARM_ORDER if m != "regflow_full_160k"]
        contrasts = compute_paired_contrasts_v4(ref_b, comp_bs, B=DEFAULT_B, seed=DEFAULT_SEED)
        write_csv(HANDOFF_V4 / f"stats/paper_stats_{target}_v4_paired_contrasts.csv", contrasts)
        (HANDOFF_V4 / f"stats/paper_stats_{target}_v4.json").write_text(json.dumps(_sanitize_json({"domain": dom, "ref": "regflow_full_160k", "paired_contrasts": contrasts}), indent=2) + "\n")

        for c in contrasts:
            ref_r = domain_rows[dom][c["ref"]]
            comp_r = domain_rows[dom][c["comp"]]
            lv = float(ref_r.get(c["metric"], float("nan")))
            rv = float(comp_r.get(c["metric"], float("nan")))
            md = float(c["mean_diff_ref_minus_comp"])
            if math.isfinite(lv) and math.isfinite(rv) and math.isfinite(md):
                audit_rows.append({
                    "domain": dom,
                    "ref": c["ref"],
                    "comp": c["comp"],
                    "metric": c["metric"],
                    "table_diff": lv - rv,
                    "contrast_diff": md,
                    "abs_difference": abs((lv - rv) - md),
                })
        print(f"[v4] Computed {len(contrasts)} paired contrasts for {dom}", flush=True)
    write_csv(HANDOFF_V4 / "tables/table_contrast_audit_v4.csv", audit_rows)

    # 5. ACDC20s Manual ED/ES GT 95% Bootstrap CIs for ALL 23 arms + HR_Reference
    rng = np.random.default_rng(DEFAULT_SEED)
    gt_ci_rows = []
    for arm in ["HR_Reference"] + PRIMARY_ARM_ORDER:
        p_csv = run_dir_for("acdc20s", arm) / "per_patient_metrics.csv"
        prows = read_csv(p_csv)
        n = len(prows)
        idx = rng.integers(0, n, size=(DEFAULT_B, n))
        for met in ("dice_lv", "dice_myo", "abs_lvef_err_vs_gt_pp", "lvef_err_vs_gt_pp"):
            vals = np.array([float(r[met]) for r in prows], dtype=np.float64)
            boots = vals[idx].mean(axis=1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            gt_ci_rows.append({"method": arm, "formal_name": PLAIN_NAME[arm], "metric": met, "n_patients": n, "mean": float(vals.mean()), "ci95_low": float(lo), "ci95_high": float(hi)})
    write_csv(HANDOFF_V4 / "stats/acdc20s_manual_gt_cis_v4.csv", gt_ci_rows)

    # 6. Aggregate Frame-Diff OLS Decomposition (CMRx TEST & ACDC20s)
    fdiff_summary = []
    fdiff_per_cine_max_r2_err = 0.0
    fdiff_per_cine_max_energy_err = 0.0
    for dom in ("test", "acdc20s"):
        for arm in PRIMARY_ARM_ORDER:
            p = FDIFF_CACHE / dom / f"{arm}.csv"
            crows = read_csv(p)
            for cr in crows:
                pr = float(cr["pearson_r"])
                r2 = float(cr["coherent_r2"])
                re = float(cr["r_E"])
                oa = float(cr["ols_a"])
                res = float(cr["residual_energy_ratio"])
                fdiff_per_cine_max_r2_err = max(fdiff_per_cine_max_r2_err, abs(r2 - pr * pr))
                fdiff_per_cine_max_energy_err = max(fdiff_per_cine_max_energy_err, abs(re - (oa * oa + res)))
            patients = sorted({r["patient"] for r in crows})
            num_keys = [k for k in crows[0] if k not in ("name", "patient", "method")]
            srow: dict[str, Any] = {"domain": dom, "method": arm, "formal_name": PLAIN_NAME[arm], "n_cines": len(crows), "n_patients": len(patients)}
            for k in num_keys:
                srow[k] = float(np.mean([float(np.mean([float(r[k]) for r in crows if r["patient"] == pid])) for pid in patients]))
            fdiff_summary.append(srow)
    write_csv(HANDOFF_V4 / "diagnostics/frame_diff_decomposition.csv", fdiff_summary)
    print(f"[v4] Wrote frame_diff_decomposition.csv (max per-cine |R2-r^2|={fdiff_per_cine_max_r2_err:.2e}, |rE-(a^2+res)|={fdiff_per_cine_max_energy_err:.2e})", flush=True)

    # 7. Kendall tau_b 95% bootstrap CIs & ACDC segmenter provenance
    kendall_rows = compute_kendall_bootstrap_ci(domain_rows)
    write_csv(HANDOFF_V4 / "stats/kendall_descriptive_ci_v4.csv", kendall_rows)
    prov = build_acdc_segmenter_provenance()
    (HANDOFF_V4 / "manifests/acdc_segmenter_provenance.json").write_text(json.dumps(prov, indent=2) + "\n")

    # 8. Cleaned formal-name S1-S4 LaTeX tables
    for dom in DOMAINS:
        target = DOMAIN_TARGET[dom]
        out_tex = HANDOFF_V4 / f"tables/table_{target}_full_v4.tex"
        export_clean_latex_table(dom, domain_rows[dom], out_tex)
        (ROOT / f"paper/tables/table_{target}_full.tex").write_text(out_tex.read_text())

    # 9. Redesigned publication figures (Pareto S1-S3, VALI selection, Qualitative Fig. 3 + colorbar)
    for dom in ("test", "acdc20s", "test242"):
        plot_pareto_v4(dom, domain_rows[dom])
    plot_vali_selection_v4(domain_rows["vali"])
    plot_qualitative_v4_with_colorbar()
    print("[v4] Generated all cleaned tables and figures!", flush=True)

    # 10. Checkpoint SHA-256 hashes (all key models + R_eval1 + R_eval2 + 3 new allpairs)
    hashes: dict[str, str] = {}
    extra_ckpts = [
        ("reg_hr_frozen", ROOT / "runs/diffeo_reg_hr/reg_hr_frozen.pt"),
        ("reg_eval1", ROOT / "runs/indep_eval_reg_v3/reg_eval.pt"),
        ("reg_eval2", ROOT / "runs/indep_eval_reg2/reg_eval2.pt"),
        ("acdc_resunet128", Path("/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt")),
    ]
    for k, p in extra_ckpts:
        hashes[k] = sha256_file(p)
    for name, kind, ckpt, _, _ in get_all_v4_arms():
        if kind != "bicubic" and ckpt:
            hashes[name] = sha256_file(Path(ckpt))
    (HANDOFF_V4 / "manifests/checkpoint_hashes_v4.json").write_text(json.dumps(hashes, indent=2) + "\n")

    # 11. FORENSIC INTEGRITY GATE (ALL ASSERTIONS MUST PASS BEFORE OVER_V4.txt)
    checks: dict[str, bool] = {}
    failures: list[dict[str, str]] = []

    def chk(name: str, ok: bool, detail: str = "") -> None:
        checks[name] = bool(ok)
        if not ok:
            failures.append({"check": name, "detail": detail})

    old_w05_hash = "20a7c2dad4dc98335b62d4ff3884d4e1e9a1d05a2fcc6702d71f9a50d1cbb5e2"
    new_hashes = []
    for tag in ("005", "010", "050"):
        d = ROOT / f"runs/baselines/basicvsr_pp_diffeo_allpairs_w{tag}_320kf"
        lp, sm, ck = d / "loss.csv", d / "training_summary.json", d / "model.pt"
        chk(f"allpairs_{tag}_files", lp.is_file() and sm.is_file() and ck.is_file())
        lrows = read_csv(lp)
        chk(f"allpairs_{tag}_13334_finite_rows", len(lrows) == 13334 and all(math.isfinite(float(r["loss"])) for r in lrows), str(len(lrows)))
        sdata = json.loads(sm.read_text())
        chk(f"allpairs_{tag}_summary_time", sdata.get("steps") == 13334 and float(sdata.get("seconds", 0)) > 1200, str(sdata))
        h = hashes[f"basicvsr_pp_diffeo_allpairs_w{tag}"]
        new_hashes.append(h)
        chk(f"allpairs_{tag}_not_old_hash", h != old_w05_hash, h)
    chk("allpairs_3_distinct_hashes", len(set(new_hashes)) == 3)
    ap_psnrs = [float(domain_rows["test"][f"basicvsr_pp_diffeo_allpairs_w{t}"]["psnr"]) for t in ("005", "010", "050")]
    chk("allpairs_distinct_metrics", len({round(x, 6) for x in ap_psnrs}) == 3, str(ap_psnrs))

    chk("patient_reval2_all_finite", all(
        math.isfinite(float(r.get("reval2_dvf_epe_roi", "nan"))) and math.isfinite(float(r.get("reval2_strain_rad_mae", "nan")))
        for r in all_rows
    ), f"n_rows={len(all_rows)}")
    chk("seeds_reval2_all_finite", all(
        math.isfinite(float(r.get("reval2_dvf_epe_roi", "nan"))) and math.isfinite(float(r.get("reval2_strain_rad_mae", "nan")))
        for r in per_seed_rows
    ))

    cc_rows = read_csv(HANDOFF_V4 / "diagnostics/codec_ceiling_summary.csv")
    chk("codec_ceiling_nonzero_epe", len(cc_rows) == 2 and all(
        float(r["dvf_epe_roi"]) > 0 and float(r["reval_dvf_epe_roi"]) > 0 and float(r["reval2_dvf_epe_roi"]) > 0 and float(r["ext_dvf_epe_roi"]) > 0
        for r in cc_rows
    ))

    chk("fdiff_per_cine_math_exact", fdiff_per_cine_max_r2_err < 1e-10 and fdiff_per_cine_max_energy_err < 1e-8,
        f"r2_err={fdiff_per_cine_max_r2_err:.2e}, e_err={fdiff_per_cine_max_energy_err:.2e}")
    chk("fdiff_not_copied_rE", all(abs(float(r["ols_a"]) - float(r["r_E"])) > 1e-3 for r in fdiff_summary))

    lrn_rows = read_csv(HANDOFF_V4 / "diagnostics/lr_norm_sensitivity_cmrx_test_v4.csv")
    max_oracle_psnr_diff = 0.0
    for r in lrn_rows:
        if r["norm_mode"] == "oracle_hr_peak":
            ref_psnr = float(domain_rows["test"][r["method"]]["psnr"])
            max_oracle_psnr_diff = max(max_oracle_psnr_diff, abs(float(r["psnr"]) - ref_psnr))
    chk("lr_norm_oracle_matches_table2", len(lrn_rows) == 16 and max_oracle_psnr_diff < 1e-4, f"max_diff={max_oracle_psnr_diff:.6f}")

    max_audit_diff = max((float(r["abs_difference"]) for r in audit_rows), default=0.0)
    chk("table_contrast_audit_lt_1e12", len(audit_rows) > 1500 and max_audit_diff < 1e-12, f"n={len(audit_rows)}, max={max_audit_diff:.2e}")
    chk("acdc_provenance_zero_overlap", bool(prov["zero_overlap_verified"]))

    integrity = {
        "checked_at": datetime.datetime.now().astimezone().isoformat(),
        "all_passed": len(failures) == 0,
        "checks": checks,
        "failures": failures,
        "summary_metrics": {
            "n_patient_mean_rows": len(all_rows),
            "n_audited_table_contrast_pairs": len(audit_rows),
            "table_contrast_max_abs_diff": max_audit_diff,
            "lr_norm_oracle_max_psnr_diff_db": max_oracle_psnr_diff,
            "fdiff_per_cine_max_r2_err": fdiff_per_cine_max_r2_err,
            "fdiff_per_cine_max_energy_err": fdiff_per_cine_max_energy_err,
        },
    }
    (HANDOFF_V4 / "manifests/v4_integrity_check.json").write_text(json.dumps(integrity, indent=2) + "\n")
    (HANDOFF_V4 / "manifests/failures_v4.json").write_text(json.dumps({"failures": failures}, indent=2) + "\n")

    snapshot = {
        "created_at": integrity["checked_at"],
        "version": "v4",
        "n_primary_arms": len(PRIMARY_ARM_ORDER),
        "arms": PRIMARY_ARM_ORDER,
        "domains": list(DOMAINS),
        "flow_nfe": 1,
        "bootstrap_replicates": DEFAULT_B,
        "seed_robustness": [s for s, _ in SEED_ARMS],
        "table_contrast_max_abs_diff": max_audit_diff,
        "integrity_all_passed": integrity["all_passed"],
    }
    (HANDOFF_V4 / "manifests/snapshot_v4.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    (HANDOFF_V4 / "WORKSPACE_MANIFEST.json").write_text(json.dumps({
        "created_at": integrity["checked_at"],
        "version": "v4",
        "checkpoint_hashes": hashes,
        "acdc_segmenter_provenance": prov,
    }, indent=2) + "\n")

    readme = [
        "# Final Revision Handoff v4 (`final_revision_handoff_v4/`)",
        "",
        f"生成与自检时间：{integrity['checked_at']}",
        f"全量机器自检结果：`{'PASS (0 failures)' if integrity['all_passed'] else 'FAIL'}`",
        "",
        "## 核心交付清单",
        "- 3 组全 11 帧对（293,348 HR 帧对）`BasicVSR++ + Diffeo (allpairs, w=0.05/0.10/0.50)` 真实 13,334 steps 训练与四域全评测",
        "- 全矩阵 23 臂 + 3 种子 × 4 域 `R_eval2`（`reg_eval2.pt`）逐患者推理与 `B=10,000` Holm 校正配对统计",
        "- 冻结 Gaussian Codec 重建上限诊断（`diagnostics/codec_ceiling_summary.csv`）",
        "- 帧差像素级 OLS 相干/非相干分解（`diagnostics/frame_diff_decomposition.csv`）",
        f"- 严格逐帧 PSNR 口径对齐的 LR-only 归一化敏感性（`diagnostics/lr_norm_sensitivity_cmrx_test_v4.csv`，与主表误差 `{max_oracle_psnr_diff:.2e} dB`）",
        "- 描述性 Kendall $\\tau_b$ 95% bootstrap CI（`stats/kendall_descriptive_ci_v4.csv`）与 ACDC 分割器零泄漏溯源（`manifests/acdc_segmenter_provenance.json`）",
        "- 清洗后的正式出版名 S1–S4 LaTeX 表、聚焦学习模型区间的 Pareto 图（Fig. S1–S3）、双独立注册器 VALI 选参图及带 `[0, 0.18]` colorbar 的定性 M-mode 图",
        f"- 表内均值与配对差值最大误差：`{max_audit_diff:.2e}`（共 `{len(audit_rows)}` 组配对审计）",
    ]
    (HANDOFF_V4 / "README.md").write_text("\n".join(readme) + "\n")

    if failures:
        print("INTEGRITY CHECK FAILED:", json.dumps(failures, indent=2), flush=True)
        sys.exit(1)

    (HANDOFF_V4 / "OVER_V4.txt").write_text("OVER")
    print("ALL V4 INTEGRITY CHECKS PASSED (0 failures)! Wrote OVER_V4.txt.", flush=True)


if __name__ == "__main__":
    main()
