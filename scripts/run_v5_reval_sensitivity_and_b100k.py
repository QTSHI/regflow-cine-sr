#!/usr/bin/env python3
"""Fast parallel v5 closure script (zero retraining):
  --mode diag --rank {0,1,2} --world-size 3   (GPU 1/2/3 + multi-thread OpenCV TV-L1/Farneback)
  --mode merge                                (merges rank CSVs -> evaluator_perturbation_sensitivity_v5.csv)
  --mode b100k                                (vectorized B=100,000 paired bootstrap across all 4 domains)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path("/mnt/disk1/shiquantao/regflow_cine_sr")
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from eval.compute_paper_stats import CONTRAST_PATIENT_METRICS, _cine_cluster_id, _row_metric, _sanitize_json
from eval.metrics_motion import (
    _compare_dvf_fields,
    _tvl1_pair_seq,
    compute_dvf_and_strain_metrics,
    compute_ext_farneback_metrics,
    load_cardiac_segmenter,
    resolve_case_id,
)
from regflow_sr.cli import normalized_cine
from regflow_sr.data import load_cine, read_manifest
from regflow_sr.eval_reg_indep import load_independent_registration
from regflow_sr.motion_losses import load_frozen_hr_reg
from scripts.build_and_verify_v4_handoff import (
    CONTRAST_CINE_METRICS_V4,
    DOMAIN_TARGET,
    DOMAINS,
    HANDOFF_V4,
    PRIMARY_ARM_ORDER,
    load_v4_bundle,
    write_csv,
)
from scripts.run_v4_reval2_and_diagnostics import (
    CMRX_ROOT,
    REG_EVAL1_CKPT,
    REG_HR_CKPT,
    SEG_CKPT,
    load_reval2,
)

B_HIGH = 100_000
SEED = 20261116

PERTURBATIONS = [
    ("spatial_blur_s0.5", "blur", 0.5),
    ("spatial_blur_s1.0", "blur", 1.0),
    ("temporal_damp_a0.75", "damp", 0.75),
    ("temporal_damp_a0.55", "damp", 0.55),
    ("iid_flicker_s0.015", "noise", 0.015),
    ("iid_flicker_s0.030", "noise", 0.030),
    ("checkerboard_0.015", "grid", 0.015),
    ("checkerboard_0.030", "grid", 0.030),
]


def gaussian_blur_2d(x_t1hw: torch.Tensor, sigma: float) -> torch.Tensor:
    radius = max(1, int(math.ceil(3.0 * sigma)))
    coords = torch.arange(-radius, radius + 1, dtype=x_t1hw.dtype, device=x_t1hw.device)
    k1d = torch.exp(-0.5 * (coords / sigma) ** 2)
    k1d = k1d / k1d.sum()
    k2d = (k1d[:, None] * k1d[None, :]).view(1, 1, 2 * radius + 1, 2 * radius + 1)
    padded = F.pad(x_t1hw, (radius, radius, radius, radius), mode="reflect")
    return F.conv2d(padded, k2d)


def make_perturbed(hr: torch.Tensor, kind: str, param: float, seed: int) -> torch.Tensor:
    if kind == "blur":
        return gaussian_blur_2d(hr, param)
    if kind == "damp":
        mean_f = hr.mean(dim=0, keepdim=True)
        return mean_f + param * (hr - mean_f)
    if kind == "noise":
        gen = torch.Generator().manual_seed(seed)
        return (hr + param * torch.randn(hr.shape, generator=gen, dtype=hr.dtype)).clamp(0.0, 1.0)
    if kind == "grid":
        _, _, h, w = hr.shape
        yy, xx = torch.meshgrid(torch.arange(h), torch.arange(w), indexing="ij")
        cb = (((yy + xx) % 2) * 2 - 1).to(hr.dtype).view(1, 1, h, w)
        return (hr + param * cb).clamp(0.0, 1.0)
    raise ValueError(kind)


def run_diag_worker(rank: int, world_size: int, device: torch.device) -> None:
    t0 = time.perf_counter()
    print(f"[Diag R{rank}] Loading CMRx TEST + neural evaluators on {device}...", flush=True)
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)
    reg_hr = load_frozen_hr_reg(REG_HR_CKPT, device)
    reg_eval1 = load_independent_registration(REG_EVAL1_CKPT, device)
    reg_eval2 = load_reval2(device)

    root = Path(CMRX_ROOT).resolve()
    paths = read_manifest(CMRX_ROOT, str(ROOT / "data/splits/TEST.txt"))
    items = []
    for idx, p in enumerate(paths):
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        rel = p.relative_to(root).as_posix()
        pid = resolve_case_id(rel)
        with torch.no_grad():
            seg = segmenter(hr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
        myo_union = np.any(seg == 2, axis=0)
        lv_union = np.any(seg == 3, axis=0)
        roi = myo_union if (int(myo_union.sum()) >= 30 and int(lv_union.sum()) >= 20) else None
        center_yx = None
        if roi is not None:
            ys, xs = np.where(lv_union)
            center_yx = (float(ys.mean()), float(xs.mean()))
        items.append((idx, pid, hr, roi, center_yx))

    # Precompute HR TV-L1 in parallel threads (OpenCV releases GIL!)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        tv_hrs = list(pool.map(lambda it: _tvl1_pair_seq(it[2][:, 0].numpy().astype(np.float32)), items))
    print(f"[Diag R{rank}] Preloaded {len(items)} cines + HR TV-L1 in {time.perf_counter()-t0:.1f}s", flush=True)

    my_perts = [p for i, p in enumerate(PERTURBATIONS) if i % world_size == rank]
    out_rows = []
    for pname, kind, param in my_perts:
        tp = time.perf_counter()
        perts = [make_perturbed(it[2], kind, param, 20261119 + it[0]) for it in items]

        # Fast parallel CPU Farneback + TV-L1
        def _cpu_flow(args):
            pert, hr, roi, center_yx, tv_h = args
            m_fb = compute_ext_farneback_metrics(pert, hr, roi_mask_hw=roi, center_yx=center_yx)
            tv_p = _tvl1_pair_seq(pert[:, 0].numpy().astype(np.float32))
            m_tv = _compare_dvf_fields(tv_p, tv_h, roi_mask_hw=roi, center_yx=center_yx)
            return m_fb["ext_dvf_epe_roi"], m_tv["dvf_epe_roi"]

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
            cpu_res = list(pool.map(_cpu_flow, [(perts[i], items[i][2], items[i][3], items[i][4], tv_hrs[i]) for i in range(len(items))]))

        by_pid: dict[str, list[dict[str, float]]] = {}
        for i, (_, pid, hr, roi, center_yx) in enumerate(items):
            pert = perts[i]
            m_hr = compute_dvf_and_strain_metrics(pert, hr, reg_hr, roi_mask_hw=roi, center_yx=center_yx)
            m_r1 = compute_dvf_and_strain_metrics(pert, hr, reg_eval1, roi_mask_hw=roi, center_yx=center_yx)
            m_r2 = compute_dvf_and_strain_metrics(pert, hr, reg_eval2, roi_mask_hw=roi, center_yx=center_yx)
            e_sr = float((pert[1:] - pert[:-1]).square().sum().item())
            e_hr = float((hr[1:] - hr[:-1]).square().sum().item())
            mse_f = (pert - hr).square().mean(dim=(1, 2, 3)).clamp(min=1e-12)
            psnr = float((-10.0 * torch.log10(mse_f)).mean().item())
            by_pid.setdefault(pid, []).append({
                "psnr": psnr,
                "r_E": e_sr / max(e_hr, 1e-12),
                "R_HR_epe": m_hr["dvf_epe_roi"],
                "R_eval1_epe": m_r1["dvf_epe_roi"],
                "R_eval2_epe": m_r2["dvf_epe_roi"],
                "FB_epe": cpu_res[i][0],
                "TVL1_epe": cpu_res[i][1],
            })

        keys = list(next(iter(by_pid.values()))[0].keys())
        row: dict[str, Any] = {"perturbation": pname, "kind": kind, "param": param, "n_patients": len(by_pid)}
        for k in keys:
            row[k] = float(np.mean([float(np.mean([x[k] for x in v])) for v in by_pid.values()]))
        row["ratio_R2_over_R1"] = row["R_eval2_epe"] / max(row["R_eval1_epe"], 1e-12)
        out_rows.append(row)
        print(
            f"[Diag R{rank}] {pname:20s} | PSNR={row['psnr']:5.2f} rE={row['r_E']:.3f} | "
            f"RHR={row['R_HR_epe']:.4f} R1={row['R_eval1_epe']:.4f} R2={row['R_eval2_epe']:.4f} (R2/R1={row['ratio_R2_over_R1']:.2f}x) | "
            f"FB={row['FB_epe']:.4f} TVL1={row['TVL1_epe']:.4f} ({time.perf_counter()-tp:.1f}s)",
            flush=True,
        )

    write_csv(HANDOFF_V4 / f"diagnostics/_diag_rank{rank}.csv", out_rows)


def merge_diag() -> None:
    rows = []
    for r in range(3):
        p = HANDOFF_V4 / f"diagnostics/_diag_rank{r}.csv"
        rows.extend(list(csv.DictReader(p.open())))
        p.unlink()
    order = {p[0]: i for i, p in enumerate(PERTURBATIONS)}
    rows.sort(key=lambda x: order[x["perturbation"]])
    out_csv = HANDOFF_V4 / "diagnostics/evaluator_perturbation_sensitivity_v5.csv"
    write_csv(out_csv, rows)
    print(f"[Diag] Merged {len(rows)} rows -> {out_csv}", flush=True)


def vectorized_paired_bootstrap(xa: np.ndarray, xb: np.ndarray, B: int, seed: int, lower_is_better: bool) -> dict[str, Any]:
    d = np.asarray(xa, dtype=np.float64) - np.asarray(xb, dtype=np.float64)
    n = len(d)
    mean_d = float(d.mean())
    centered = d - mean_d
    observed = abs(mean_d)

    rng_ci = np.random.default_rng(seed)
    rng_p = np.random.default_rng(seed + 1)
    chunk = 25_000
    boot_means = np.empty(B, dtype=np.float64)
    ge_count = 0
    for start in range(0, B, chunk):
        m = min(chunk, B - start)
        idx = rng_ci.integers(0, n, size=(m, n))
        boot_means[start : start + m] = d[idx].mean(axis=1)
        idx_p = rng_p.integers(0, n, size=(m, n))
        ge_count += int(np.sum(np.abs(centered[idx_p].mean(axis=1)) >= observed))

    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    p_raw = float((ge_count + 1) / (B + 1))
    wins = int(np.sum(d < 0)) if lower_is_better else int(np.sum(d > 0))
    losses = int(np.sum(d > 0)) if lower_is_better else int(np.sum(d < 0))
    ties = int(np.sum(d == 0))
    return {
        "n": n,
        "n_clusters": n,
        "mean_diff_ref_minus_comp": mean_d,
        "ci95_low": float(lo),
        "ci95_high": float(hi),
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "lower_is_better": lower_is_better,
        "p_boot_raw": p_raw,
        "B": B,
    }


def recompute_b100k_stats() -> None:
    print(f"[Stats B={B_HIGH:,}] Starting across all 4 domains...", flush=True)
    t0 = time.perf_counter()
    pmeans_rows = list(csv.DictReader((HANDOFF_V4 / "tables/patient_means_all_domains_v4.csv").open()))
    domain_rows = {dom: {r["method"]: r for r in pmeans_rows if r["domain"] == dom} for dom in DOMAINS}

    audit_rows = []
    for dom in DOMAINS:
        target = DOMAIN_TARGET[dom]
        bundles = {arm: load_v4_bundle(dom, arm) for arm in PRIMARY_ARM_ORDER}
        ref_b = bundles["regflow_full_160k"]
        ref_pats = {str(r["patient"]): r for r in ref_b["patient_rows"] if "patient" in r}
        rows = []

        for comp_arm in PRIMARY_ARM_ORDER:
            if comp_arm == "regflow_full_160k":
                continue
            comp_b = bundles[comp_arm]

            for metric, lower_better, fallbacks in CONTRAST_CINE_METRICS_V4:
                means = []
                for bundle in (ref_b, comp_b):
                    grouped: dict[str, list[float]] = {}
                    for cine in bundle["cine_rows"]:
                        val = _row_metric(cine, metric, fallbacks)
                        if math.isfinite(val):
                            grouped.setdefault(_cine_cluster_id(cine, ref_b["domain"]), []).append(val)
                    means.append({pid: float(np.mean(vals)) for pid, vals in grouped.items()})
                common_cls = sorted(set(means[0]).intersection(means[1]))
                if len(common_cls) < 2:
                    continue
                xa = np.array([means[0][c] for c in common_cls], dtype=np.float64)
                xb = np.array([means[1][c] for c in common_cls], dtype=np.float64)
                res = vectorized_paired_bootstrap(xa, xb, B_HIGH, SEED, lower_better)
                rows.append({"ref": "regflow_full_160k", "comp": comp_arm, "level": "cluster", "metric": metric, **res})

            comp_pats = {str(r["patient"]): r for r in comp_b["patient_rows"] if "patient" in r}
            common_pats = sorted(set(ref_pats).intersection(comp_pats))
            for metric, lower_better in CONTRAST_PATIENT_METRICS:
                va, vb = [], []
                for pid in common_pats:
                    rv = _row_metric(ref_pats[pid], metric)
                    cv = _row_metric(comp_pats[pid], metric)
                    if math.isfinite(rv) and math.isfinite(cv):
                        va.append(rv)
                        vb.append(cv)
                if len(va) < 2:
                    continue
                res = vectorized_paired_bootstrap(np.array(va), np.array(vb), B_HIGH, SEED, lower_better)
                rows.append({"ref": "regflow_full_160k", "comp": comp_arm, "level": "patient", "metric": metric, **res})

        tested = sorted(rows, key=lambda r: r["p_boot_raw"])
        prev = 0.0
        M = len(tested)
        for idx, r in enumerate(tested):
            prev = max(prev, min(1.0, (M - idx) * r["p_boot_raw"]))
            r["p_boot_holm"] = prev
            r["n_holm_family"] = M

        write_csv(HANDOFF_V4 / f"stats/paper_stats_{target}_v5_b100k_paired_contrasts.csv", rows)
        (HANDOFF_V4 / f"stats/paper_stats_{target}_v5_b100k.json").write_text(
            json.dumps(_sanitize_json({"domain": dom, "ref": "regflow_full_160k", "B": B_HIGH, "n_holm_family": M, "paired_contrasts": rows}), indent=2) + "\n"
        )

        for c in rows:
            lv = float(domain_rows[dom][c["ref"]].get(c["metric"], float("nan")))
            rv = float(domain_rows[dom][c["comp"]].get(c["metric"], float("nan")))
            md = float(c["mean_diff_ref_minus_comp"])
            if math.isfinite(lv) and math.isfinite(rv) and math.isfinite(md):
                audit_rows.append({
                    "domain": dom,
                    "ref": c["ref"],
                    "comp": c["comp"],
                    "metric": c["metric"],
                    "abs_difference": abs((lv - rv) - md),
                })
        print(f"[Stats B={B_HIGH:,}] DONE {dom:7s}: M={M} contrasts", flush=True)

    max_diff = max(r["abs_difference"] for r in audit_rows)
    write_csv(HANDOFF_V4 / "tables/table_contrast_audit_v5_b100k.csv", audit_rows)
    assert max_diff < 1e-12, f"Audit failed: max_diff={max_diff}"
    print(f"[Stats B={B_HIGH:,}] ALL 4 DOMAINS DONE in {time.perf_counter()-t0:.1f}s | audited={len(audit_rows)} pairs | max_diff={max_diff:.2e}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--mode", choices=["diag", "merge", "b100k"], required=True)
    p.add_argument("--rank", type=int, default=0)
    p.add_argument("--world-size", type=int, default=3)
    args = p.parse_args()
    if args.mode == "diag":
        run_diag_worker(args.rank, args.world_size, torch.device("cuda" if torch.cuda.is_available() else "cpu"))
    elif args.mode == "merge":
        merge_diag()
    else:
        recompute_b100k_stats()


if __name__ == "__main__":
    main()
