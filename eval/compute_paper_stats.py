#!/usr/bin/env python3
"""Compute within-arm correlations, cross-model Kendall tau-b, and paired cluster-bootstrap contrasts."""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Any, Sequence

import numpy as np
from scipy.stats import kendalltau

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from eval.dyn_metrics_v1_1 import (
    DEFAULT_B,
    DEFAULT_SEED,
    TEST242_CLUSTER_RE,
    correlate,
    paired_contrast,
    test242_cluster,
)
from eval.export_latex_tables import DEFAULT_EXCLUDE_RANK
from eval.plot_pareto_front import extract_metric

WITHIN_STATIC_KEYS: tuple[str, ...] = ("psnr", "ssim")
WITHIN_DYN_CINE_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("abs_log_E_ratio", ()),
    ("dvf_epe_roi", ("dvf_epe",)),
    ("strain_rad_mae", ()),
)
WITHIN_DYN_PATIENT_KEYS: tuple[str, ...] = ("abs_PER_err_pct",)

KENDALL_X_KEYS: tuple[str, ...] = ("psnr", "ssim")
KENDALL_Y_KEYS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("abs_PER_err_pct", ()),
    ("abs_log_E_ratio", ()),
    ("dt_ES_frames", ()),
    ("dvf_epe_roi", ("dvf_epe",)),
    ("strain_rad_mae", ()),
)

CONTRAST_CINE_METRICS: tuple[tuple[str, bool, tuple[str, ...]], ...] = (
    ("psnr", False, ()),
    ("ssim", False, ()),
    ("td_mae", True, ()),
    ("abs_log_E_ratio", True, ()),
    ("dvf_epe_roi", True, ("dvf_epe",)),
    ("strain_rad_mae", True, ()),
    ("strain_circ_mae", True, ()),
    ("ext_dvf_epe_roi", True, ("ext_dvf_epe",)),
    ("ext_jac_mae_roi", True, ()),
    ("ext_strain_rad_mae", True, ()),
    ("ext_strain_circ_mae", True, ()),
    ("reval_dvf_epe_roi", True, ()),
    ("reval_strain_rad_mae", True, ()),
    ("tvl1_dvf_epe_roi", True, ()),
    ("tvl1_strain_rad_mae", True, ()),
    ("radial_vel_mae", True, ()),
    ("fac_curve_mae", True, ()),
)

CONTRAST_PATIENT_METRICS: tuple[tuple[str, bool], ...] = (
    ("abs_PER_err_pct", True),
    ("dt_ES_frames", True),
    ("abs_ef_curve_err_pp", True),
    ("dice_lv", False),
    ("dice_myo", False),
    ("abs_lvef_err_vs_gt_pp", True),
)


def _sanitize_json(obj: Any) -> Any:
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, (np.floating, np.integer)):
        val = obj.item()
        return _sanitize_json(val)
    if isinstance(obj, dict):
        return {str(k): _sanitize_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_sanitize_json(v) for v in obj]
    return obj


def _to_float(val: Any) -> float:
    try:
        v = float(val)
        return v if math.isfinite(v) else float("nan")
    except (TypeError, ValueError):
        return float("nan")


def _read_csv_rows(path: Path) -> list[dict[str, str]]:
    if not path.is_file():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def _resolve_run_dir(path_str: str | Path) -> Path:
    p = Path(path_str)
    if p.is_file() and p.name == "summary.json":
        return p.parent
    if p.is_dir():
        return p
    raise FileNotFoundError(f"Expected run directory or summary.json, got {path_str}")


def _detect_domain(cine_rows: list[dict[str, str]], has_patient_metrics: bool, domain: str) -> str:
    if domain != "auto":
        return domain
    if has_patient_metrics:
        return "acdc"
    if cine_rows and any(TEST242_CLUSTER_RE.search(r.get("name", "")) for r in cine_rows):
        return "test242"
    return "cmrx"


def _cine_cluster_id(row: dict[str, str], domain: str) -> str:
    if domain == "test242":
        return test242_cluster(row.get("name", row.get("patient", "")))
    return row.get("patient") or test242_cluster(row.get("name", ""))


def load_arm_bundle(path_str: str | Path, label_override: str | None = None, domain: str = "auto") -> dict[str, Any]:
    run_dir = _resolve_run_dir(path_str)
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.is_file() else {}
    label = label_override or str(summary.get("label") or run_dir.name)
    summary["label"] = label

    cine_rows = _read_csv_rows(run_dir / "per_cine_metrics.csv")
    vol_rows = _read_csv_rows(run_dir / "per_patient_volume_metrics.csv")
    acdc_pat_rows = _read_csv_rows(run_dir / "per_patient_metrics.csv")

    resolved_domain = _detect_domain(cine_rows, bool(acdc_pat_rows), domain)

    # Normalize patient-level rows (ACDC per_patient_metrics or CMRx per_patient_volume_metrics + aggregated cine static)
    pat_rows: list[dict[str, Any]] = []
    if acdc_pat_rows:
        for r in acdc_pat_rows:
            d: dict[str, Any] = dict(r)
            if "ef_curve_err_pp" in d and "abs_ef_curve_err_pp" not in d:
                d["abs_ef_curve_err_pp"] = abs(_to_float(d["ef_curve_err_pp"]))
            pat_rows.append(d)
    elif vol_rows:
        cine_by_pat: dict[str, list[dict[str, str]]] = {}
        for r in cine_rows:
            cine_by_pat.setdefault(r.get("patient", ""), []).append(r)
        for r in vol_rows:
            pid = r.get("patient", "")
            d = dict(r)
            if "ef_curve_err_pp" in d and "abs_ef_curve_err_pp" not in d:
                d["abs_ef_curve_err_pp"] = abs(_to_float(d["ef_curve_err_pp"]))
            for sk in WITHIN_STATIC_KEYS:
                vals = [_to_float(cr.get(sk)) for cr in cine_by_pat.get(pid, [])]
                fin = [v for v in vals if math.isfinite(v)]
                d[sk] = float(np.mean(fin)) if fin else float("nan")
            pat_rows.append(d)

    return {
        "label": label,
        "run_dir": str(run_dir),
        "domain": resolved_domain,
        "summary": summary,
        "cine_rows": cine_rows,
        "patient_rows": pat_rows,
    }


def _row_metric(row: dict[str, Any], key: str, fallbacks: Sequence[str] = ()) -> float:
    for cand in (key, *fallbacks):
        if cand in row:
            v = _to_float(row[cand])
            if math.isfinite(v):
                return v
    return float("nan")


def compute_within_arm_stats(
    bundle: dict[str, Any],
    *,
    B: int = DEFAULT_B,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    label = bundle["label"]
    domain = bundle["domain"]
    cine_rows = bundle["cine_rows"]
    pat_rows = bundle["patient_rows"]
    results: list[dict[str, Any]] = []

    if cine_rows:
        clusters = np.array([_cine_cluster_id(r, domain) for r in cine_rows])
        for xk in WITHIN_STATIC_KEYS:
            x = np.array([_row_metric(r, xk) for r in cine_rows], dtype=np.float64)
            for yk, y_fb in WITHIN_DYN_CINE_KEYS:
                y = np.array([_row_metric(r, yk, y_fb) for r in cine_rows], dtype=np.float64)
                ok = np.isfinite(x) & np.isfinite(y)
                if int(ok.sum()) < 3:
                    continue
                res = correlate(
                    x[ok], y[ok], clusters[ok], B=B, seed=seed, higher_x_better=True, higher_y_worse=True
                )
                results.append({"arm": label, "level": "cine", "x": xk, "y": yk, **res})

    if pat_rows:
        p_clusters = np.array([str(r.get("patient", idx)) for idx, r in enumerate(pat_rows)])
        for xk in WITHIN_STATIC_KEYS:
            x = np.array([_row_metric(r, xk) for r in pat_rows], dtype=np.float64)
            for yk in WITHIN_DYN_PATIENT_KEYS:
                y = np.array([_row_metric(r, yk) for r in pat_rows], dtype=np.float64)
                ok = np.isfinite(x) & np.isfinite(y)
                if int(ok.sum()) < 3:
                    continue
                res = correlate(
                    x[ok], y[ok], p_clusters[ok], B=B, seed=seed, higher_x_better=True, higher_y_worse=True
                )
                results.append({"arm": label, "level": "patient", "x": xk, "y": yk, **res})

    return results


def compute_cross_model_kendall(
    bundles: Sequence[dict[str, Any]],
    *,
    exclude_rank: Sequence[str] | None = None,
    dedup_families: bool = False,
) -> list[dict[str, Any]]:
    excluded = set(DEFAULT_EXCLUDE_RANK)
    if exclude_rank:
        excluded.update(x.strip().lower() for x in exclude_rank)
    eligible = [b for b in bundles if b["label"].strip().lower() not in excluded and b["summary"]]
    if dedup_families:
        from eval.plot_pareto_front import canonical_display_label
        representatives = {"Bicubic", "SwinIR", "MambaIR", "STADNet", "BasicVSR", "BasicVSR++", "I2SB-NFE4", "RegFlow-SR"}
        selected = {}
        for bundle in eligible:
            name = canonical_display_label(bundle["label"])
            if name in representatives and name not in selected:
                selected[name] = bundle
        eligible = list(selected.values())

    rows: list[dict[str, Any]] = []
    for xk in KENDALL_X_KEYS:
        for yk, y_fb in KENDALL_Y_KEYS:
            xs, ys, labels = [], [], []
            for b in eligible:
                xv = extract_metric(b["summary"], xk)
                yv = extract_metric(b["summary"], yk, y_fb)
                if math.isfinite(xv) and math.isfinite(yv):
                    xs.append(xv)
                    ys.append(yv)
                    labels.append(b["label"])
            if len(xs) < 2:
                continue
            res = kendalltau(np.array(xs, dtype=np.float64), np.array(ys, dtype=np.float64), variant="b")
            rows.append(
                {
                    "x": xk,
                    "y": yk,
                    "n_models": len(xs),
                    "tau_b": float(res.statistic),
                    "p_value": float(res.pvalue),
                    "models": labels,
                    "x_values": xs,
                    "y_values": ys,
                }
            )
    return rows


def compute_paired_contrasts(
    ref_bundle: dict[str, Any],
    comp_bundles: Sequence[dict[str, Any]],
    *,
    B: int = DEFAULT_B,
    seed: int = DEFAULT_SEED,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ref_label = ref_bundle["label"]
    domain = ref_bundle["domain"]

    ref_cines = {r["name"]: r for r in ref_bundle["cine_rows"] if "name" in r}
    ref_pats = {str(r["patient"]): r for r in ref_bundle["patient_rows"] if "patient" in r}

    for comp in comp_bundles:
        comp_label = comp["label"]
        if comp_label == ref_label and comp["run_dir"] == ref_bundle["run_dir"]:
            continue

        # Cine-level paired contrasts
        comp_cines = {r["name"]: r for r in comp["cine_rows"] if "name" in r}
        common_cines = sorted(set(ref_cines).intersection(comp_cines))
        if common_cines:
            clusters = np.array([_cine_cluster_id(ref_cines[name], domain) for name in common_cines])
            for mk, lower_better, fb in CONTRAST_CINE_METRICS:
                va = np.array([_row_metric(ref_cines[name], mk, fb) for name in common_cines], dtype=np.float64)
                vb = np.array([_row_metric(comp_cines[name], mk, fb) for name in common_cines], dtype=np.float64)
                ok = np.isfinite(va) & np.isfinite(vb)
                if int(ok.sum()) < 2:
                    continue
                res = paired_contrast(va[ok], vb[ok], clusters[ok], B=B, seed=seed, lower_is_better=lower_better)
                rows.append({"ref": ref_label, "comp": comp_label, "level": "cine", "metric": mk, **res})
                means = []
                for bundle in (ref_bundle, comp):
                    grouped: dict[str, list[float]] = {}
                    for cine in bundle["cine_rows"]:
                        value = _row_metric(cine, mk, fb)
                        if math.isfinite(value):
                            grouped.setdefault(_cine_cluster_id(cine, domain), []).append(value)
                    means.append({pid: float(np.mean(values)) for pid, values in grouped.items()})
                cluster_ids = np.array(sorted(set(means[0]).intersection(means[1])))
                cluster_a = np.array([means[0][pid] for pid in cluster_ids])
                cluster_b = np.array([means[1][pid] for pid in cluster_ids])
                if len(cluster_ids) >= 2:
                    res = paired_contrast(cluster_a, cluster_b, cluster_ids, B=B, seed=seed, lower_is_better=lower_better)
                    rows.append({"ref": ref_label, "comp": comp_label, "level": "cluster", "metric": mk, **res,
                                 "p_boot_raw": _bootstrap_p(cluster_a - cluster_b, B, seed)})

        # Patient-level paired contrasts
        comp_pats = {str(r["patient"]): r for r in comp["patient_rows"] if "patient" in r}
        common_pats = sorted(set(ref_pats).intersection(comp_pats))
        if common_pats:
            p_clusters = np.array(common_pats)
            for mk, lower_better in CONTRAST_PATIENT_METRICS:
                va = np.array([_row_metric(ref_pats[pid], mk) for pid in common_pats], dtype=np.float64)
                vb = np.array([_row_metric(comp_pats[pid], mk) for pid in common_pats], dtype=np.float64)
                ok = np.isfinite(va) & np.isfinite(vb)
                if int(ok.sum()) < 2:
                    continue
                res = paired_contrast(va[ok], vb[ok], p_clusters[ok], B=B, seed=seed, lower_is_better=lower_better)
                rows.append({"ref": ref_label, "comp": comp_label, "level": "patient", "metric": mk, **res,
                             "p_boot_raw": _bootstrap_p(va[ok] - vb[ok], B, seed)})

    tested = sorted((r for r in rows if "p_boot_raw" in r), key=lambda r: r["p_boot_raw"])
    previous = 0.0
    for index, row in enumerate(tested):
        previous = max(previous, min(1.0, (len(tested) - index) * row["p_boot_raw"]))
        row["p_boot_holm"] = previous
    return rows


def _bootstrap_p(differences: np.ndarray, B: int, seed: int) -> float:
    """Two-sided centered bootstrap test of a zero paired mean difference."""
    rng = np.random.default_rng(seed)
    centered = differences - differences.mean()
    observed = abs(float(differences.mean()))
    count = sum(abs(float(rng.choice(centered, size=len(centered), replace=True).mean())) >= observed for _ in range(B))
    return (count + 1) / (B + 1)


def _select_ref_bundle(bundles: Sequence[dict[str, Any]], ref_arg: str | None) -> dict[str, Any] | None:
    if not bundles:
        return None
    if ref_arg:
        low = ref_arg.strip().lower()
        for b in bundles:
            if b["label"].strip().lower() == low or Path(b["run_dir"]).name.lower() == low:
                return b
        for b in bundles:
            if low in b["label"].lower() or low in b["run_dir"].lower():
                return b
        raise ValueError(f"Reference arm {ref_arg!r} not found among {[b['label'] for b in bundles]}")
    for b in bundles:
        if "regflow" in b["label"].lower() and "full" in b["label"].lower():
            return b
    for b in bundles:
        if "regflow" in b["label"].lower():
            return b
    return bundles[0]


def _write_csv(rows: Sequence[dict[str, Any]], path: Path) -> None:
    if not rows:
        path.write_text("")
        return
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)


def compute_and_export_stats(
    runs: Sequence[str | Path],
    *,
    labels: Sequence[str] | None = None,
    ref: str | None = None,
    domain: str = "auto",
    B: int = DEFAULT_B,
    seed: int = DEFAULT_SEED,
    out_dir: str | Path = "paper_tables",
    prefix: str = "paper_stats",
    exclude_rank: Sequence[str] | None = None,
    dedup_families: bool = False,
) -> dict[str, Any]:
    if labels is not None and len(labels) != len(runs):
        raise ValueError(f"--labels count ({len(labels)}) must match runs count ({len(runs)})")

    bundles = [
        load_arm_bundle(r, label_override=(labels[i] if labels is not None else None), domain=domain)
        for i, r in enumerate(runs)
    ]
    within_rows: list[dict[str, Any]] = []
    for b in bundles:
        within_rows.extend(compute_within_arm_stats(b, B=B, seed=seed))

    kendall_rows = compute_cross_model_kendall(bundles, exclude_rank=exclude_rank)
    kendall_dedup = compute_cross_model_kendall(bundles, exclude_rank=exclude_rank, dedup_families=True) if dedup_families else []

    ref_bundle = _select_ref_bundle(bundles, ref)
    contrast_rows = (
        compute_paired_contrasts(ref_bundle, bundles, B=B, seed=seed)
        if ref_bundle is not None and len(bundles) >= 2
        else []
    )

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    payload = _sanitize_json(
        {
            "B": int(B),
            "seed": int(seed),
            "domain": bundles[0]["domain"] if bundles else domain,
            "reference_arm": ref_bundle["label"] if ref_bundle else None,
            "arms": [b["label"] for b in bundles],
            "within_arm_correlations": within_rows,
            "cross_model_kendall": kendall_rows,
            "cross_model_kendall_dedup_families": kendall_dedup,
            "holm_family": "all cluster and patient contrasts in this run",
            "paired_contrasts": contrast_rows,
        }
    )
    json_path = out / f"{prefix}.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n")

    within_flat = [
        {
            "arm": r["arm"],
            "level": r["level"],
            "x": r["x"],
            "y": r["y"],
            "n": r["n"],
            "n_clusters": r["rho_ci95"]["n_clusters"],
            "spearman_rho": r["spearman_rho"],
            "rho_ci95_low": r["rho_ci95"]["low"],
            "rho_ci95_high": r["rho_ci95"]["high"],
            "mismatch_joint": r["mismatch_joint"],
            "mismatch_joint_ci95_low": r["mismatch_joint_ci95"]["low"],
            "mismatch_joint_ci95_high": r["mismatch_joint_ci95"]["high"],
            "mismatch_conditional": r["mismatch_conditional"],
            "mismatch_cond_ci95_low": r["mismatch_conditional_ci95"]["low"],
            "mismatch_cond_ci95_high": r["mismatch_conditional_ci95"]["high"],
        }
        for r in within_rows
    ]
    kendall_flat = [
        {
            "x": r["x"],
            "y": r["y"],
            "n_models": r["n_models"],
            "tau_b": r["tau_b"],
            "p_value": r["p_value"],
        }
        for r in kendall_rows
    ]
    contrast_flat = [
        {
            "ref": r["ref"],
            "comp": r["comp"],
            "level": r["level"],
            "metric": r["metric"],
            "n": r["n"],
            "n_clusters": r["ci95"]["n_clusters"],
            "mean_diff_ref_minus_comp": r["mean_diff_a_minus_b"],
            "ci95_low": r["ci95"]["low"],
            "ci95_high": r["ci95"]["high"],
            "wins": r["win_loss_tie_a"][0],
            "losses": r["win_loss_tie_a"][1],
            "ties": r["win_loss_tie_a"][2],
            "lower_is_better": r["lower_is_better"],
            "p_boot_raw": r.get("p_boot_raw"),
            "p_boot_holm": r.get("p_boot_holm"),
        }
        for r in contrast_rows
    ]

    _write_csv(within_flat, out / f"{prefix}_within_arm.csv")
    _write_csv(kendall_flat, out / f"{prefix}_kendall.csv")
    if dedup_families:
        _write_csv(kendall_dedup, out / f"{prefix}_kendall_dedup.csv")
    _write_csv(contrast_flat, out / f"{prefix}_paired_contrasts.csv")

    return payload


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Compute statistical analyses for RegFlow-SR paper tables")
    p.add_argument("runs", nargs="+", help="Evaluation run directories (or summary.json paths)")
    p.add_argument("--labels", nargs="+", default=None, help="Optional labels overriding summary.json labels")
    p.add_argument("--ref", default=None, help="Reference arm label/dir for paired contrasts (default: regflow_full)")
    p.add_argument("--domain", default="auto", choices=["auto", "cmrx", "acdc", "test242"])
    p.add_argument("--B", type=int, default=DEFAULT_B)
    p.add_argument("--seed", type=int, default=DEFAULT_SEED)
    p.add_argument("--out-dir", default="paper_tables")
    p.add_argument("--prefix", default="paper_stats")
    p.add_argument("--exclude-rank", nargs="*", default=None, help="Labels excluded from cross-model Kendall tau-b")
    p.add_argument("--dedup-families", action="store_true", help="Also report one prespecified representative per model family")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    res = compute_and_export_stats(
        args.runs,
        labels=args.labels,
        ref=args.ref,
        domain=args.domain,
        B=args.B,
        seed=args.seed,
        out_dir=args.out_dir,
        prefix=args.prefix,
        exclude_rank=args.exclude_rank,
        dedup_families=args.dedup_families,
    )
    print(json.dumps(res, indent=2))
    return res


if __name__ == "__main__":
    main()
