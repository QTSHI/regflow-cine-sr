#!/usr/bin/env python3
"""Summarize and compare multiple eval_cine_suite summary.json outputs."""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from eval.plot_pareto_front import extract_metric, load_summaries


DEFAULT_KEYS = [
    ("psnr", "PSNR↑"),
    ("ssim", "SSIM↑"),
    ("td_mae", "tdMAE↓"),
    ("E_ratio", "r_E(→1)"),
    ("abs_log_E_ratio", "|log r_E|↓"),
    ("S2_ratio", "S2(→1)"),
    ("amp_ret_c64", "AmpRet(→1)"),
    ("dvf_epe_roi", "DVF-EPE↓"),
    ("jac_mae_roi", "Jac-MAE↓"),
    ("strain_rad_mae", "StrainRad↓"),
    ("strain_circ_mae", "StrainCirc↓"),
]

EXT_FLOW_KEYS = [
    ("ext_dvf_epe_roi", "extDVF↓"),
    ("ext_jac_mae_roi", "extJac↓"),
    ("ext_strain_rad_mae", "extStrR↓"),
    ("ext_strain_circ_mae", "extStrC↓"),
]

CARDIAC_KEYS = [
    ("abs_PER_err_pct", "|PER err|%↓"),
    ("PER_err_pct", "PER err%"),
    ("dt_ES_frames", "dt_ES↓"),
    ("abs_ef_curve_err_pp", "|EF err|(pp)↓"),
    ("vol_jerk_pct_sr", "VolJerk%"),
]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("summaries", nargs="+", help="Paths to summary.json files")
    args = p.parse_args()

    loaded = load_summaries(args.summaries)

    has_ext = any(math.isfinite(extract_metric(d, k)) for d in loaded for k, _ in EXT_FLOW_KEYS)
    has_cardiac = any("cardiac_volume_mean" in d for d in loaded)

    hdr = ["Method", "N"] + [title for _, title in DEFAULT_KEYS]
    if has_ext:
        hdr += [title for _, title in EXT_FLOW_KEYS]
    if has_cardiac:
        hdr += [title for _, title in CARDIAC_KEYS]

    print("| " + " | ".join(hdr) + " |")
    print("| " + " | ".join(["---"] * len(hdr)) + " |")
    for d in loaded:
        pm = d.get("patient_mean", {})
        cm = d.get("cardiac_volume_mean", {})
        row = [d["label"], str(d["n_cines"])]
        for k, _ in DEFAULT_KEYS:
            v = pm.get(k, float("nan"))
            row.append(f"{v:.4f}" if isinstance(v, (int, float)) else str(v))
        if has_ext:
            for k, _ in EXT_FLOW_KEYS:
                v = pm.get(k, float("nan"))
                row.append(f"{v:.4f}" if isinstance(v, (int, float)) else str(v))
        if has_cardiac:
            for k, _ in CARDIAC_KEYS:
                v = cm.get(k, float("nan"))
                row.append(f"{v:.3f}" if isinstance(v, (int, float)) else str(v))
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
