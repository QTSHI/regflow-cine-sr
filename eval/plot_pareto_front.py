#!/usr/bin/env python3
"""Generate publication-ready Pareto frontier PNG/PDF figures from eval summary.json files."""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


@dataclass(frozen=True)
class ParetoSpec:
    slug: str
    x_key: str
    y_key: str
    x_label: str
    y_label: str
    title: str
    x_fallbacks: tuple[str, ...] = ()
    y_fallbacks: tuple[str, ...] = ()
    minimize_x: bool = True
    maximize_y: bool = True


PARETO_SPECS: tuple[ParetoSpec, ...] = (
    ParetoSpec(
        slug="psnr_vs_abs_per_err",
        x_key="abs_PER_err_pct",
        y_key="psnr",
        x_label=r"$|\mathrm{PER\ err}|$ (%) $\downarrow$",
        y_label=r"PSNR (dB) $\uparrow$",
        title=r"PSNR vs. $|\mathrm{PER\ err}|$",
    ),
    ParetoSpec(
        slug="psnr_vs_abs_log_rE",
        x_key="abs_log_E_ratio",
        y_key="psnr",
        x_label=r"$|\log r_E| \downarrow$",
        y_label=r"PSNR (dB) $\uparrow$",
        title=r"PSNR vs. $|\log r_E|$",
    ),
    ParetoSpec(
        slug="psnr_vs_dvf_epe",
        x_key="dvf_epe_roi",
        y_key="psnr",
        x_label=r"DVF-EPE (px) $\downarrow$",
        y_label=r"PSNR (dB) $\uparrow$",
        title="PSNR vs. DVF-EPE",
        x_fallbacks=("dvf_epe",),
    ),
)

_FALLBACK_COLORS = [
    "#0072B2",
    "#009E73",
    "#E69F00",
    "#CC79A7",
    "#56B4E9",
    "#D55E00",
    "#8C564B",
    "#332288",
    "#44AA99",
    "#AA4499",
]
_FALLBACK_MARKERS = ["o", "^", "s", "D", "v", "P", "X", "p", "<", ">"]


def canonical_display_label(raw_label: str) -> str:
    """Map raw run/checkpoint labels to concise publication names."""
    s = raw_label.strip()
    low = s.lower()
    if low == "bicubic":
        return "Bicubic"
    if "isoreg" in low:
        return "IsoReg"
    if "g0_flow" in low or "flow_base" in low:
        return "Flow-Base"
    if "tdcons" in low:
        return "TD-cons (2k)" if "_2k" in low else "TD-cons"
    if "warp_only" in low:
        return "Warp-Only"
    if "loss_only" in low:
        return "Loss-Only"
    if "regflow" in low:
        if "_2k" in low:
            return "RegFlow-SR (2k)"
        if "_40k" in low:
            return "RegFlow-SR (40k)"
        if "_80k" in low:
            return "RegFlow-SR (80k)"
        if "_120k" in low:
            return "RegFlow-SR (120k)"
        if "w025" in low:
            return "RegFlow-SR (w0.25)"
        return "RegFlow-SR"
    if "basicvsr++" in low or "basicvsr_pp" in low:
        return "BasicVSR++"
    if "basicvsr" in low:
        return "BasicVSR"
    if "mambair" in low:
        return "MambaIR"
    if "swinir" in low:
        return "SwinIR"
    if "stadnet" in low or "stad_fair" in low:
        return "STADNet"
    if "i2sb" in low:
        if "k4" in low:
            return "I2SB-NFE4-K4"
        if "nfe4" in low:
            return "I2SB-NFE4"
        if "nfe1" in low:
            return "I2SB-NFE1"
        return "I2SB"
    return re.sub(r"_320kf$|_160k$", "", s)


def resolve_abs_ef_fallback(summary: dict[str, Any], source_path: Path | None = None) -> float:
    """Return patient-level mean |EF err| (pp), falling back to CSV |ef_curve_err_pp| if needed."""
    direct = extract_metric(summary, "abs_ef_curve_err_pp")
    if math.isfinite(direct):
        return direct
    if source_path is not None:
        for csv_name in ("per_patient_volume_metrics.csv", "per_patient_metrics.csv"):
            csv_path = source_path.parent / csv_name
            if csv_path.is_file():
                with csv_path.open(newline="") as f:
                    vals = []
                    for row in csv.DictReader(f):
                        raw = row.get("ef_curve_err_pp")
                        try:
                            v = abs(float(raw)) if raw is not None else float("nan")
                        except (TypeError, ValueError):
                            v = float("nan")
                        if math.isfinite(v):
                            vals.append(v)
                    if vals:
                        return float(np.mean(vals))
    return float("nan")


def extract_metric(
    summary: dict[str, Any],
    key: str,
    fallback_keys: Sequence[str] = (),
) -> float:
    """Lookup a scalar finite metric across patient_mean, cardiac_volume_mean, and top-level."""
    containers = (
        summary.get("patient_mean") or {},
        summary.get("cardiac_volume_mean") or {},
        summary,
    )
    for candidate in (key, *fallback_keys):
        for bag in containers:
            if isinstance(bag, dict) and candidate in bag:
                val = bag[candidate]
                if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
                    return float(val)
    return float("nan")


def load_summaries(
    paths: Sequence[str | Path],
    labels: Sequence[str] | None = None,
    *,
    short_labels: bool = False,
) -> list[dict[str, Any]]:
    """Load multiple summary.json files, resolve display labels, and backfill abs_ef_curve_err_pp."""
    if labels is not None and len(labels) != len(paths):
        raise ValueError(f"--labels count ({len(labels)}) must match summary paths ({len(paths)})")
    loaded: list[dict[str, Any]] = []
    for idx, raw_path in enumerate(paths):
        p = Path(raw_path)
        data = json.loads(p.read_text())
        raw_lbl = str(data.get("label") or p.parent.name)
        label = labels[idx] if labels is not None else (canonical_display_label(raw_lbl) if short_labels else raw_lbl)
        entry = dict(data)
        entry["label"] = label
        entry["_raw_label"] = raw_lbl
        entry["_source_path"] = str(p)
        abs_ef = resolve_abs_ef_fallback(entry, p)
        if math.isfinite(abs_ef):
            if isinstance(entry.get("cardiac_volume_mean"), dict) and "abs_ef_curve_err_pp" not in entry["cardiac_volume_mean"]:
                entry["cardiac_volume_mean"] = {**entry["cardiac_volume_mean"], "abs_ef_curve_err_pp": abs_ef}
            elif isinstance(entry.get("patient_mean"), dict) and "ef_curve_err_pp" in entry["patient_mean"] and "abs_ef_curve_err_pp" not in entry["patient_mean"]:
                entry["patient_mean"] = {**entry["patient_mean"], "abs_ef_curve_err_pp": abs_ef}
        loaded.append(entry)
    return loaded


def compute_pareto_frontier(
    points: Sequence[tuple[float, float, int]],
    *,
    minimize_x: bool = True,
    maximize_y: bool = True,
) -> list[int]:
    """Return original indices of non-dominated points ordered along the Pareto frontier."""
    finite_pts = [(float(x), float(y), int(idx)) for x, y, idx in points if math.isfinite(x) and math.isfinite(y)]
    if not finite_pts:
        return []

    pareto: list[tuple[float, float, int]] = []
    for x_i, y_i, idx_i in finite_pts:
        dominated = False
        for x_j, y_j, idx_j in finite_pts:
            if idx_i == idx_j:
                continue
            better_or_eq_x = (x_j <= x_i) if minimize_x else (x_j >= x_i)
            better_or_eq_y = (y_j >= y_i) if maximize_y else (y_j <= y_i)
            strict_x = (x_j < x_i) if minimize_x else (x_j > x_i)
            strict_y = (y_j > y_i) if maximize_y else (y_j < y_i)
            if better_or_eq_x and better_or_eq_y and (strict_x or strict_y):
                dominated = True
                break
        if not dominated:
            pareto.append((x_i, y_i, idx_i))

    pareto.sort(key=lambda item: (item[0] if minimize_x else -item[0], -item[1] if maximize_y else item[1], item[2]))
    return [item[2] for item in pareto]


def _method_style(label: str, idx: int) -> dict[str, Any]:
    low = label.lower()
    if "regflow" in low and "photo" in low:
        return {"color": "#E11D48", "marker": "P", "size": 120, "zorder": 6}
    if "regflow" in low or "regflow-sr" in low:
        return {"color": "#C0392B", "marker": "*", "size": 175, "zorder": 6}
    if "warp" in low:
        return {"color": "#E67E22", "marker": "D", "size": 90, "zorder": 5}
    if "loss_only" in low or "loss-only" in low:
        return {"color": "#D55E00", "marker": "h", "size": 100, "zorder": 5}
    if "bicubic" in low:
        return {"color": "#7F8C8D", "marker": "s", "size": 75, "zorder": 3}
    if "isoreg" in low:
        return {"color": "#0072B2", "marker": "o", "size": 85, "zorder": 4}
    if "g0_flow" in low or "flow_base" in low or "flow-base" in low:
        return {"color": "#009E73", "marker": "^", "size": 90, "zorder": 4}
    if "tdcons" in low or "td-cons" in low:
        return {"color": "#CC79A7", "marker": "p", "size": 95, "zorder": 4}
    if "basicvsr++" in low or "basicvsr_pp" in low:
        return {"color": "#8E44AD", "marker": "P", "size": 95, "zorder": 4}
    if "basicvsr" in low:
        return {"color": "#2980B9", "marker": "v", "size": 85, "zorder": 4}
    if "mambair" in low:
        return {"color": "#16A085", "marker": "X", "size": 95, "zorder": 4}
    if "swinir" in low:
        return {"color": "#D35400", "marker": "<", "size": 85, "zorder": 4}
    if "stadnet" in low or "stad_fair" in low:
        return {"color": "#B7950B", "marker": "H", "size": 95, "zorder": 4}
    if "i2sb" in low and "k4" in low:
        return {"color": "#9B59B6", "marker": "h", "size": 95, "zorder": 4}
    if "i2sb" in low and "nfe4" in low:
        return {"color": "#7D3C98", "marker": "d", "size": 90, "zorder": 4}
    if "i2sb" in low:
        return {"color": "#5B2C6F", "marker": ">", "size": 85, "zorder": 4}
    return {
        "color": _FALLBACK_COLORS[idx % len(_FALLBACK_COLORS)],
        "marker": _FALLBACK_MARKERS[idx % len(_FALLBACK_MARKERS)],
        "size": 85,
        "zorder": 4,
    }


def _ccw(ax: float, ay: float, bx: float, by: float, cx: float, cy: float) -> float:
    return (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)


def _segments_intersect(
    p1: tuple[float, float], p2: tuple[float, float], q1: tuple[float, float], q2: tuple[float, float]
) -> bool:
    """Return True if two 2D line segments properly intersect."""
    if max(p1[0], p2[0]) < min(q1[0], q2[0]) or max(q1[0], q2[0]) < min(p1[0], p2[0]):
        return False
    if max(p1[1], p2[1]) < min(q1[1], q2[1]) or max(q1[1], q2[1]) < min(p1[1], p2[1]):
        return False
    d1 = _ccw(p1[0], p1[1], p2[0], p2[1], q1[0], q1[1])
    d2 = _ccw(p1[0], p1[1], p2[0], p2[1], q2[0], q2[1])
    d3 = _ccw(q1[0], q1[1], q2[0], q2[1], p1[0], p1[1])
    d4 = _ccw(q1[0], q1[1], q2[0], q2[1], p2[0], p2[1])
    return (d1 * d2 < -1e-10) and (d3 * d4 < -1e-10)


def _segment_intersects_box(
    p1: tuple[float, float],
    p2: tuple[float, float],
    cx: float,
    cy: float,
    hw: float,
    hh: float,
) -> bool:
    """Return True if segment p1->p2 intersects axis-aligned box [cx-hw, cx+hw] x [cy-hh, cy+hh]."""
    dx = p2[0] - p1[0]
    dy = p2[1] - p1[1]
    t0, t1 = 0.0, 1.0
    for p, q in (
        (-dx, p1[0] - (cx - hw)),
        (dx, (cx + hw) - p1[0]),
        (-dy, p1[1] - (cy - hh)),
        (dy, (cy + hh) - p1[1]),
    ):
        if abs(p) <= 1e-12:
            if q < 0.0:
                return False
        else:
            r = q / p
            if p < 0.0:
                if r > t1:
                    return False
                if r > t0:
                    t0 = r
            else:
                if r < t0:
                    return False
                if r < t1:
                    t1 = r
    return t0 <= t1


def _build_label_candidates(
    px: float,
    py: float,
    cx: float,
    cy: float,
    hw: float,
    hh: float,
) -> list[tuple[float, float]]:
    """Build deterministic bounded candidate label centers around point (px, py)."""
    out_ang = math.atan2(py - cy, px - cx) if (abs(px - cx) > 1e-4 or abs(py - cy) > 1e-4) else 0.785
    cands: list[tuple[float, float]] = []
    seen: set[tuple[int, int]] = set()
    x_lo, x_hi = hw + 0.015, 0.985 - hw
    y_lo, y_hi = hh + 0.025, 0.955 - hh
    radii = ((0.095, 0.085), (0.145, 0.130), (0.205, 0.185), (0.280, 0.245), (0.360, 0.310))
    for rx, ry in radii:
        for k in range(24):
            ang = out_ang + (2.0 * math.pi * k) / 24.0
            tx = min(max(px + rx * math.cos(ang), x_lo), x_hi)
            ty = min(max(py + ry * math.sin(ang), y_lo), y_hi)
            key = (int(round(tx * 200)), int(round(ty * 200)))
            if key not in seen:
                seen.add(key)
                cands.append((tx, ty))
    # Fallback grid escapes in case local neighborhood around clusters is saturated
    for gx in np.linspace(x_lo, max(x_lo, x_hi), 5):
        for gy in np.linspace(y_lo, max(y_lo, y_hi), 5):
            tx, ty = float(gx), float(gy)
            key = (int(round(tx * 200)), int(round(ty * 200)))
            if key not in seen:
                seen.add(key)
                cands.append((tx, ty))
    return cands


def _label_candidate_cost(
    i: int,
    cand: tuple[float, float],
    active_indices: Sequence[int],
    pos: np.ndarray,
    pts_norm: np.ndarray,
    half_w: np.ndarray,
    half_h: float,
    out_dirs: Sequence[tuple[float, float]],
    frontier_segs: Sequence[tuple[tuple[float, float], tuple[float, float]]],
) -> float:
    """Evaluate total geometric & collision cost for placing label i at cand."""
    tx, ty = cand
    px, py = float(pts_norm[i, 0]), float(pts_norm[i, 1])
    cost = 0.0

    # 1. Marker clearance against every scatter point
    r_mx = float(half_w[i]) + 0.036
    r_my = half_h + 0.042
    for j in range(len(pts_norm)):
        dx = abs(tx - float(pts_norm[j, 0]))
        dy = abs(ty - float(pts_norm[j, 1]))
        if dx < r_mx and dy < r_my:
            ov = ((r_mx - dx) / r_mx) * ((r_my - dy) / r_my)
            cost += 2000.0 * (ov + 0.25)

    # 2. Avoid bottom-left "Optimal: Top-Left..." badge
    if tx - half_w[i] < 0.45 and ty - half_h < 0.125:
        cost += 2000.0

    p_i = (px, py)
    # 3. Other labels: box overlap, leader-leader crossings, and leader-through-box collisions
    for j in active_indices:
        if j == i:
            continue
        jx, jy = float(pos[j, 0]), float(pos[j, 1])
        req_x = float(half_w[i] + half_w[j]) + 0.022
        req_y = 2.0 * half_h + 0.018
        dx = abs(tx - jx)
        dy = abs(ty - jy)
        if dx < req_x and dy < req_y:
            ov = ((req_x - dx) / req_x) * ((req_y - dy) / req_y)
            cost += 2000.0 * (ov + 0.25)

        p_j = (float(pts_norm[j, 0]), float(pts_norm[j, 1]))
        t_j = (jx, jy)
        if _segments_intersect(p_i, cand, p_j, t_j):
            cost += 1200.0
        if _segment_intersects_box(p_i, cand, jx, jy, float(half_w[j]) + 0.010, half_h + 0.008):
            cost += 1400.0
        if _segment_intersects_box(p_j, t_j, tx, ty, float(half_w[i]) + 0.010, half_h + 0.008):
            cost += 1400.0

    # 4. Keep labels off dashed Pareto frontier segments when clean space is available
    for s0, s1 in frontier_segs:
        if _segment_intersects_box(s0, s1, tx, ty, float(half_w[i]) + 0.006, half_h + 0.006):
            cost += 150.0

    # 5. Soft leader compactness & outward fan preference
    vx, vy = tx - px, ty - py
    dist = math.hypot(vx, vy)
    if dist < 0.075:
        cost += 400.0 * (0.075 - dist + 0.1)
    cost += 14.0 * dist
    if dist > 1e-6:
        ox, oy = out_dirs[i]
        cos_a = (vx * ox + vy * oy) / dist
        cost += 2.5 * (1.0 - cos_a)
    return cost


def _place_annotations(
    ax: plt.Axes,
    coords: Sequence[tuple[float, float]],
    labels: Sequence[str],
    pareto_set: set[int],
    is_regflow: Sequence[bool],
    frontier_coords: Sequence[tuple[float, float]] = (),
) -> None:
    """Place centered labels via conflict-free candidate search, coordinate descent, and 2-opt uncrossing."""
    if not coords:
        return
    xlim = ax.get_xlim()
    ylim = ax.get_ylim()
    x_span = max(xlim[1] - xlim[0], 1e-9)
    y_span = max(ylim[1] - ylim[0], 1e-9)

    n = len(coords)
    fsize = 7.4 if n > 6 else 8.2
    half_w = np.array([max(0.052, 0.0086 * len(lbl) * (fsize / 7.5)) for lbl in labels], dtype=np.float64)
    half_w = np.minimum(half_w, 0.20)
    half_h = 0.032

    pts_norm = np.array([((x - xlim[0]) / x_span, (y - ylim[0]) / y_span) for x, y in coords], dtype=np.float64)
    frontier_norm = [((x - xlim[0]) / x_span, (y - ylim[0]) / y_span) for x, y in frontier_coords]
    frontier_segs = [(frontier_norm[k], frontier_norm[k + 1]) for k in range(max(0, len(frontier_norm) - 1))]

    top_pts = pts_norm[pts_norm[:, 1] >= np.median(pts_norm[:, 1])] if n > 2 else pts_norm
    cx, cy = float(np.median(top_pts[:, 0])), float(np.median(top_pts[:, 1]))

    out_dirs: list[tuple[float, float]] = []
    candidates: list[list[tuple[float, float]]] = []
    density = np.zeros(n, dtype=np.float64)
    for i in range(n):
        dx = float(pts_norm[i, 0]) - cx
        dy = float(pts_norm[i, 1]) - cy
        norm_d = math.hypot(dx, dy)
        out_dirs.append((dx / norm_d, dy / norm_d) if norm_d > 1e-5 else (0.707, 0.707))
        candidates.append(_build_label_candidates(float(pts_norm[i, 0]), float(pts_norm[i, 1]), cx, cy, float(half_w[i]), half_h))
        for j in range(n):
            if i != j:
                density[i] += 1.0 / (math.hypot(float(pts_norm[i, 0] - pts_norm[j, 0]), float(pts_norm[i, 1] - pts_norm[j, 1])) + 0.04)

    order = sorted(range(n), key=lambda idx: (-float(density[idx]), idx))
    pos = pts_norm.copy()
    placed: list[int] = []
    for i in order:
        best_c = min(
            candidates[i],
            key=lambda c: _label_candidate_cost(i, c, placed, pos, pts_norm, half_w, half_h, out_dirs, frontier_segs),
        )
        pos[i, 0], pos[i, 1] = best_c
        placed.append(i)

    all_idx = list(range(n))
    for _ in range(4):
        changed = False
        for i in order:
            cur = (float(pos[i, 0]), float(pos[i, 1]))
            cur_cost = _label_candidate_cost(i, cur, all_idx, pos, pts_norm, half_w, half_h, out_dirs, frontier_segs)
            best_c = min(
                candidates[i],
                key=lambda c: _label_candidate_cost(i, c, all_idx, pos, pts_norm, half_w, half_h, out_dirs, frontier_segs),
            )
            best_cost = _label_candidate_cost(i, best_c, all_idx, pos, pts_norm, half_w, half_h, out_dirs, frontier_segs)
            if best_cost + 1e-6 < cur_cost:
                pos[i, 0], pos[i, 1] = best_c
                changed = True
        if not changed:
            break

    # Final 2-opt untangling pass in case two labels still cross each other's leader
    for _ in range(10):
        swapped = False
        for i in range(n):
            for j in range(i + 1, n):
                p_i = (float(pts_norm[i, 0]), float(pts_norm[i, 1]))
                t_i = (float(pos[i, 0]), float(pos[i, 1]))
                p_j = (float(pts_norm[j, 0]), float(pts_norm[j, 1]))
                t_j = (float(pos[j, 0]), float(pos[j, 1]))
                if _segments_intersect(p_i, t_i, p_j, t_j):
                    alt_i = (float(np.clip(t_j[0], half_w[i] + 0.015, 0.985 - half_w[i])), t_j[1])
                    alt_j = (float(np.clip(t_i[0], half_w[j] + 0.015, 0.985 - half_w[j])), t_i[1])
                    before = (
                        _label_candidate_cost(i, t_i, all_idx, pos, pts_norm, half_w, half_h, out_dirs, frontier_segs)
                        + _label_candidate_cost(j, t_j, all_idx, pos, pts_norm, half_w, half_h, out_dirs, frontier_segs)
                    )
                    pos[i, 0], pos[i, 1] = alt_i
                    pos[j, 0], pos[j, 1] = alt_j
                    after = (
                        _label_candidate_cost(i, alt_i, all_idx, pos, pts_norm, half_w, half_h, out_dirs, frontier_segs)
                        + _label_candidate_cost(j, alt_j, all_idx, pos, pts_norm, half_w, half_h, out_dirs, frontier_segs)
                    )
                    if after + 1e-6 < before:
                        swapped = True
                    else:
                        pos[i, 0], pos[i, 1] = t_i
                        pos[j, 0], pos[j, 1] = t_j
        if not swapped:
            break

    for i, lbl in enumerate(labels):
        tx = xlim[0] + pos[i, 0] * x_span
        ty = ylim[0] + pos[i, 1] * y_span
        px, py = coords[i]
        weight = "bold" if (i in pareto_set or is_regflow[i]) else "normal"
        ax.annotate(
            lbl,
            xy=(px, py),
            xytext=(tx, ty),
            fontsize=fsize,
            fontweight=weight,
            ha="center",
            va="center",
            color="#111111",
            arrowprops={"arrowstyle": "-", "color": "#888888", "lw": 0.65, "shrinkA": 2, "shrinkB": 4},
            zorder=7,
        )


def _draw_pareto_axis(
    ax: plt.Axes,
    summaries: Sequence[dict[str, Any]],
    spec: ParetoSpec,
    *,
    show_legend: bool = True,
    show_ylabel: bool = True,
) -> dict[str, Any]:
    """Render one Pareto scatter + frontier subplot onto an existing matplotlib Axes."""
    points_raw: list[tuple[float, float, int]] = []
    valid_entries: list[tuple[int, float, float, str, dict[str, Any]]] = []

    for idx, entry in enumerate(summaries):
        x = extract_metric(entry, spec.x_key, spec.x_fallbacks)
        y = extract_metric(entry, spec.y_key, spec.y_fallbacks)
        if math.isfinite(x) and math.isfinite(y):
            points_raw.append((x, y, idx))
            valid_entries.append((idx, x, y, entry["label"], _method_style(entry["label"], idx)))

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(True, linestyle="--", alpha=0.28, linewidth=0.7, zorder=0)

    if not valid_entries:
        ax.text(
            0.5,
            0.5,
            f"No finite data for\n{spec.x_key} vs {spec.y_key}",
            transform=ax.transAxes,
            ha="center",
            va="center",
            fontsize=9.5,
            color="#666666",
        )
        ax.set_xlabel(spec.x_label)
        if show_ylabel:
            ax.set_ylabel(spec.y_label)
        ax.set_title(spec.title, pad=8)
        return {"pareto_indices": [], "pareto_labels": [], "n_valid": 0}

    pareto_idx = compute_pareto_frontier(points_raw, minimize_x=spec.minimize_x, maximize_y=spec.maximize_y)
    pareto_set = set(pareto_idx)

    # Plot scatter points
    by_orig_idx = {idx: (x, y, lbl, st) for idx, x, y, lbl, st in valid_entries}
    for idx, x, y, lbl, st in valid_entries:
        edge = "#111111" if idx in pareto_set else "#FFFFFF"
        lw = 1.4 if idx in pareto_set else 0.8
        ax.scatter(
            x,
            y,
            s=st["size"],
            c=st["color"],
            marker=st["marker"],
            edgecolors=edge,
            linewidths=lw,
            label=lbl,
            zorder=st["zorder"],
        )

    # Plot Pareto frontier polyline
    if len(pareto_idx) >= 2:
        fx = [by_orig_idx[i][0] for i in pareto_idx]
        fy = [by_orig_idx[i][1] for i in pareto_idx]
        ax.plot(
            fx,
            fy,
            linestyle="--",
            linewidth=1.6,
            color="#1F2937",
            alpha=0.82,
            label="Pareto frontier",
            zorder=2,
        )

    # Comfortable axis margins
    xs = [item[1] for item in valid_entries]
    ys = [item[2] for item in valid_entries]
    x_min, x_max = min(xs), max(xs)
    y_min, y_max = min(ys), max(ys)
    x_pad = max((x_max - x_min) * 0.18, max(abs(x_max) * 0.08, 0.03))
    y_pad_low = max((y_max - y_min) * 0.14, 0.45)
    y_pad_high = max((y_max - y_min) * 0.30, 1.5)
    ax.set_xlim(max(0.0, x_min - x_pad) if x_min >= 0.0 else (x_min - x_pad), x_max + x_pad)
    ax.set_ylim(y_min - y_pad_low, y_max + y_pad_high)

    coords = [(item[1], item[2]) for item in valid_entries]
    lbls = [item[3] for item in valid_entries]
    is_reg = ["regflow" in item[3].lower() for item in valid_entries]
    pareto_valid_pos = {k for k, item in enumerate(valid_entries) if item[0] in pareto_set}
    frontier_coords = [(by_orig_idx[i][0], by_orig_idx[i][1]) for i in pareto_idx] if len(pareto_idx) >= 2 else []
    _place_annotations(ax, coords, lbls, pareto_valid_pos, is_reg, frontier_coords=frontier_coords)

    ax.set_xlabel(spec.x_label)
    if show_ylabel:
        ax.set_ylabel(spec.y_label)
    ax.set_title(spec.title, pad=8, fontweight="bold")

    # Subtle optimal-corner indicator placed in empty bottom-left so top-left Pareto region stays open
    ax.text(
        0.025,
        0.04,
        "Optimal: Top-Left (↑ PSNR, ↓ Error)",
        transform=ax.transAxes,
        ha="left",
        va="bottom",
        fontsize=7.6,
        color="#4B5563",
        bbox={"boxstyle": "round,pad=0.2", "facecolor": "#F9FAFB", "edgecolor": "#E5E7EB", "alpha": 0.90},
        zorder=8,
    )

    if show_legend:
        ax.legend(loc="lower left", frameon=True, framealpha=0.9, edgecolor="#E5E7EB", fontsize=7.8, markerscale=0.8)

    return {
        "pareto_indices": pareto_idx,
        "pareto_labels": [by_orig_idx[i][2] for i in pareto_idx],
        "n_valid": len(valid_entries),
    }


def generate_pareto_plots(
    summary_paths: Sequence[str | Path],
    out_dir: str | Path = "paper_tables",
    *,
    labels: Sequence[str] | None = None,
    short_labels: bool = True,
    prefix: str = "pareto",
    formats: Sequence[str] = ("png", "pdf"),
    dpi: int = 300,
    combined: bool = True,
    title_suffix: str = "",
) -> dict[str, Any]:
    """Generate the three Pareto frontier figures (and optional 1x3 combined figure)."""
    summaries = load_summaries(summary_paths, labels=labels, short_labels=short_labels)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "axes.labelsize": 10.5,
            "axes.titlesize": 11.0,
            "xtick.labelsize": 9.0,
            "ytick.labelsize": 9.0,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    generated_files: list[str] = []
    frontier_summary: dict[str, Any] = {}

    for spec in PARETO_SPECS:
        fig, ax = plt.subplots(figsize=(5.5, 4.4), layout="constrained")
        effective_spec = (
            ParetoSpec(
                slug=spec.slug,
                x_key=spec.x_key,
                y_key=spec.y_key,
                x_label=spec.x_label,
                y_label=spec.y_label,
                title=f"{spec.title}{title_suffix}",
                x_fallbacks=spec.x_fallbacks,
                y_fallbacks=spec.y_fallbacks,
                minimize_x=spec.minimize_x,
                maximize_y=spec.maximize_y,
            )
            if title_suffix
            else spec
        )
        info = _draw_pareto_axis(ax, summaries, effective_spec, show_legend=False, show_ylabel=True)
        handles, leg_labels = ax.get_legend_handles_labels()
        if handles:
            ncol = min(len(handles), 3)
            fig.legend(
                handles,
                leg_labels,
                loc="outside lower center",
                ncol=ncol,
                frameon=True,
                edgecolor="#E5E7EB",
                fontsize=8.0,
                markerscale=0.85,
            )
        frontier_summary[spec.slug] = info
        stem = f"{prefix}_{spec.slug}" if prefix else spec.slug
        for fmt in formats:
            target = out / f"{stem}.{fmt}"
            fig.savefig(target, dpi=dpi)
            generated_files.append(str(target))
        plt.close(fig)

    if combined:
        fig, axes = plt.subplots(1, len(PARETO_SPECS), figsize=(14.4, 4.5), layout="constrained")
        legend_handles: dict[str, Any] = {}
        for col_idx, (ax, spec) in enumerate(zip(axes, PARETO_SPECS)):
            _draw_pareto_axis(
                ax,
                summaries,
                spec,
                show_legend=False,
                show_ylabel=(col_idx == 0),
            )
            h_list, l_list = ax.get_legend_handles_labels()
            for h, l in zip(h_list, l_list):
                if l not in legend_handles:
                    legend_handles[l] = h
        if legend_handles:
            fig.legend(
                list(legend_handles.values()),
                list(legend_handles.keys()),
                loc="outside lower center",
                ncol=min(len(legend_handles), 6),
                frameon=True,
                edgecolor="#E5E7EB",
                fontsize=8.5,
                markerscale=0.9,
            )
        if title_suffix:
            fig.suptitle(title_suffix.strip(" ()-"), fontsize=12.0, fontweight="bold")
        comb_stem = f"{prefix}_frontier_combined" if prefix else "frontier_combined"
        for fmt in formats:
            target = out / f"{comb_stem}.{fmt}"
            fig.savefig(target, dpi=dpi)
            generated_files.append(str(target))
        plt.close(fig)

    return {"files": generated_files, "frontiers": frontier_summary, "n_models": len(summaries)}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Plot PSNR vs dynamic/motion Pareto frontiers from summary.json files")
    p.add_argument("summaries", nargs="+", help="Paths to summary.json files")
    p.add_argument("--out-dir", default="paper_tables", help="Output directory for PNG/PDF figures")
    p.add_argument("--labels", nargs="+", default=None, help="Optional display labels matching summary paths")
    p.add_argument("--prefix", default="pareto", help="Filename prefix for saved figures")
    p.add_argument("--formats", nargs="+", default=["png", "pdf"], choices=["png", "pdf", "svg"])
    p.add_argument("--dpi", type=int, default=300)
    p.add_argument("--no-combined", action="store_true", help="Skip generating the 3-panel combined figure")
    p.add_argument("--raw-labels", action="store_true", help="Keep raw summary.json labels instead of short publication names")
    p.add_argument("--title-suffix", default="", help="Optional suffix appended to figure titles (e.g. ' (CMRx VALI)')")
    return p


def main(argv: Sequence[str] | None = None) -> dict[str, Any]:
    args = build_parser().parse_args(argv)
    result = generate_pareto_plots(
        args.summaries,
        out_dir=args.out_dir,
        labels=args.labels,
        short_labels=not args.raw_labels,
        prefix=args.prefix,
        formats=args.formats,
        dpi=args.dpi,
        combined=not args.no_combined,
        title_suffix=args.title_suffix,
    )
    print(json.dumps(result, indent=2))
    return result


if __name__ == "__main__":
    main()
