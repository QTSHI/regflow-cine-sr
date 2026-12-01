#!/usr/bin/env python3
# DRAFT — 待总都督 GO，不得开跑
# ADDENDUM — 不改 v1 原文 (v1_1 = new file implementing ADDENDUM_01_v1.md; dyn_metrics.py v1 untouched)
# (selftest on synthetic toy data only is allowed; NO real data until 总都督 GO)
"""dyn_metrics_v1_1.py — cross-paradigm dynamic-reliability metrics (Dir3 x MagCineFM merged line).

Implements METRIC_SPEC_v1.md (same directory). Pure numpy; scipy is OPTIONAL (not required).
No torch, no GPU. Every formula below is cited by its spec id (M1..M9, S1..S3).

Conventions
  cine arrays: float, shape (T, H, W) (a singleton channel axis (T,1,H,W) is squeezed), intensities in
               the flowgs normalised range (HR = normalized_cine(...), SR clamped to [0,1] by the caller
               only if the producing pipeline does so — this file never clamps silently except PSNR helper
               flag `clip`).
  volume curves: 1-D float arrays V[t] in mL, t = 0..T-1 over ONE cardiac cycle (non-cyclic by default).
  Frame index differences are reported in frames and in % of cycle (100*d/T). Seconds only if dt given.

CLI (sub-commands)
  --selftest                         synthetic toy data only (CPU); prints PASS/FAIL per check.
  image   --npz-dir D [--lr-npz-dir L] --out per_cine.csv
          reads flowgs-format files  cine_###_scale_4.npz  with keys  sr (T,H,W|T,1,H,W), hr, name
          (format identified from run_test242_tdcons_eval.py / make_fig2_mmode.py; per-case outputs are
          NOT read by this file's author — only the writer code was read).
  pair    --sr a.npy --hr b.npy                      one cine, prints JSON.
  volume  --vol-csv V.csv --out per_case.csv         V.csv columns: case_id,method,t,V_ml[,edv_norm_ml]
                                                     method 'HR' (segmenter on HR) is the reference.
  correlate --csv merged.csv --x psnr --y err_col --cluster cluster_col [--group method]
            [--B 10000 --seed 20261116 --higher-x-better 1 --higher-y-worse 1] --out res.json
  contrast  --csv per_case.csv --metric col --a ARM_A --b ARM_B --case case_id --cluster cluster_col
            [--B 10000 --seed 20261116] --out res.json
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import re
import sys
from collections import defaultdict

import numpy as np

SPEC_VERSION = "METRIC_SPEC_v1+ADDENDUM_01"
DEFAULT_B = 10000
DEFAULT_SEED = 20261116
EPS = 1e-12

# --------------------------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------------------------

def as_thw(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim == 4 and x.shape[1] == 1:
        x = x[:, 0]
    if x.ndim != 3:
        raise ValueError(f"expected (T,H,W) or (T,1,H,W), got {x.shape}")
    return x


def cyc_dist(a: int, b: int, T: int) -> int:
    d = abs(int(a) - int(b)) % T
    return int(min(d, T - d))


def safe_ratio(num, den):
    if den is None or not np.isfinite(den) or abs(den) <= EPS:
        return float("nan")
    return float(num) / float(den)


def central_mask(H, W, size=64):
    m = np.zeros((H, W), dtype=bool)
    y0 = max(0, H // 2 - size // 2); x0 = max(0, W // 2 - size // 2)
    m[y0:y0 + size, x0:x0 + size] = True
    return m


def sectors_masks_frozen(h, w):
    """ADDENDUM_01 A1: numpy port of the FROZEN B12KT scorer geometry
    score_blind.py::sectors (Lab .../_grok_bot_codex_runs/dir3_nogt_retro_20261107/score_blind.py,
    sha dc999cbd..., lines 23-31; prereg_CALIB_B12KT_FROZEN.json d9a63afb... 'roi_scoring').
    Origin: image centre ((h-1)/2,(w-1)/2); radius normalised per axis (dy/h, dx/w); annulus 0.08<=r<=0.40
    (inclusive); angle = atan2(dy, dx) mod 2pi (0 = +column direction, increasing toward +row);
    sector = floor(angle*8/(2pi)) clamped to 7. Returns (list of 8 masks, annulus)."""
    y = (np.arange(h, dtype=np.float64) - (h - 1) / 2) / h
    x = (np.arange(w, dtype=np.float64) - (w - 1) / 2) / w
    yy, xx = np.meshgrid(y, x, indexing="ij")
    r = np.sqrt(yy * yy + xx * xx)
    angle = np.remainder(np.arctan2(yy, xx), 2 * math.pi)
    sidx = np.minimum(np.floor(angle * (8 / (2 * math.pi))).astype(np.int64), 7)
    ann = (r >= .08) & (r <= .40)
    return [ann & (sidx == i) for i in range(8)], ann


def sectors_masks(h, w, r0=0.08, r1=0.40, n=8):
    """v1 / STAND-04 geometry, kept ONLY for the selftest equivalence check (ADDENDUM_01 A1: same partition,
    sector labels rotated by 4). NOT used for scoring in v1_1. Fixed-geometry 8-sector annulus. VERBATIM logic of run_STAND_all.py::sectors_masks
    (box sha 0b3ba3d1..., STAND-04). Equality with the frozen B12KT scoring geometry is 待核 (spec S1)."""
    yy, xx = np.mgrid[0:h, 0:w]
    cy = (h - 1) / 2.0
    cx = (w - 1) / 2.0
    ry = np.sqrt(((yy - cy) / h) ** 2 + ((xx - cx) / w) ** 2)
    ang = np.arctan2(yy - cy, xx - cx)
    ang = (ang + np.pi) / (2 * np.pi)
    annulus = (ry >= r0) & (ry <= r1)
    masks = []
    for s in range(n):
        a0, a1 = s / n, (s + 1) / n
        masks.append(annulus & (ang >= a0) & (ang < a1))
    return masks, annulus


# --------------------------------------------------------------------------------------------
# image-domain metrics (TEST242 / MMCMR / ACDC images)
# --------------------------------------------------------------------------------------------

def diff_energy(x, cyclic=False):
    """M1 numerator/denominator: E(x) = sum_{t=0}^{T-2} sum_px (x[t+1]-x[t])^2 (non-cyclic, == TDCONS audit A2
    definition, TDCONS_AUDIT_PREREG.json sha 8674bf54...). cyclic=True adds the (x[0]-x[T-1]) term."""
    x = as_thw(x)
    d = np.diff(x, axis=0)
    e = float(np.sum(d * d))
    if cyclic:
        w = x[0] - x[-1]
        e += float(np.sum(w * w))
    return e


def energy_ratio(sr, hr, mask=None, cyclic=False):
    """M1: r_E = E(SR)/E(HR); target 1.0. Optional spatial mask (H,W)."""
    sr = as_thw(sr); hr = as_thw(hr)
    if mask is not None:
        sr = sr[:, mask][:, :, None]; hr = hr[:, mask][:, :, None]
    return safe_ratio(diff_energy(sr, cyclic), diff_energy(hr, cyclic))


def second_diff_energy(x):
    """M5-img: S2(x) = sum_{t=1}^{T-2} sum_px (x[t+1]-2x[t]+x[t-1])^2 (non-cyclic)."""
    x = as_thw(x)
    if x.shape[0] < 3:
        return float("nan")
    d2 = x[2:] - 2.0 * x[1:-1] + x[:-2]
    return float(np.sum(d2 * d2))


def roi_curve(x, mask=None):
    x = as_thw(x)
    if mask is None:
        return x.reshape(x.shape[0], -1).mean(axis=1)
    return x[:, mask].mean(axis=1)


def amplitude(c):
    c = np.asarray(c, dtype=np.float64)
    return float(np.max(c) - np.min(c))


def psnr_per_cine(sr, hr, peak=1.0, clip=False):
    """Convenience only (frame-mean PSNR, peak 1). For the correlation analysis the OFFICIAL flowgs PSNR
    (cine_metrics.csv / receipts) is used (spec M9), not this helper."""
    sr = as_thw(sr); hr = as_thw(hr)
    if clip:
        sr = np.clip(sr, 0, 1)
    mse = np.mean((sr - hr) ** 2, axis=(1, 2))
    with np.errstate(divide="ignore"):
        p = 10.0 * np.log10(peak ** 2 / np.maximum(mse, 1e-20))
    return float(np.mean(p))


def score_B(x_seq, ref_seq, masks, cyclic=True, denom_floor=1e-6):
    """M6 (Dir3 Score B family). Per sector s:
        e_t = mean_s(X[t+1]-X[t]) - mean_s(R[t+1]-R[t]);  B_s = rms_t(e) / rms_t(mean_s(R[t+1]-R[t]))
    B = mean over valid sectors (denominator <= denom_floor -> sector UNKNOWN).
    Dir3 original (B_LR): X = D(SR) (frozen degradation of the reconstruction), R = L (the LR input) — no GT.
    New GT-referenced variant (B_HR): X = SR, R = HR. Cyclic includes the wrap step T-1 -> 0 (Dir3 primary)."""
    x = as_thw(x_seq); r = as_thw(ref_seq)
    if x.shape != r.shape:
        raise ValueError(f"shape mismatch {x.shape} vs {r.shape}")
    vals, unknown = [], 0
    sector_out = []
    for si, m in enumerate(masks):
        if not np.any(m):
            unknown += 1; sector_out.append({"sector": si, "B": None, "unknown_reason": "empty_sector"})
            continue
        cx = x[:, m].mean(axis=1); cr = r[:, m].mean(axis=1)
        if cyclic:
            dx = np.roll(cx, -1) - cx; dr = np.roll(cr, -1) - cr
        else:
            dx = np.diff(cx); dr = np.diff(cr)
        den = math.sqrt(float(np.mean(dr * dr)))
        if not np.isfinite(den) or den <= denom_floor:
            unknown += 1; sector_out.append({"sector": si, "B": None, "unknown_reason": "denominator_le_1e-6"})
            continue
        e = dx - dr
        vals.append(math.sqrt(float(np.mean(e * e))) / den)
        sector_out.append({"sector": si, "B": vals[-1], "unknown_reason": None})
    B = float(np.mean(vals)) if vals else float("nan")
    return {"B": B, "n_valid_sectors": len(vals), "n_unknown_sectors": unknown,
            "sector_B": [float(v) for v in vals], "sectors": sector_out}


def image_metrics(sr, hr, lr_up=None, d_of_sr=None, central=64):
    """All image-domain metrics for one cine. Returns dict. Units in METRIC_SPEC_v1 §3."""
    sr = as_thw(sr); hr = as_thw(hr)
    T, H, W = hr.shape
    cm = central_mask(H, W, central)
    masks, annulus = sectors_masks_frozen(H, W)
    out = {"T": T, "H": H, "W": W, "geometry": "frozen_B12KT_score_blind_sectors"}
    # ADDENDUM_01 A2: duplicate-aware energy (TEST242/VALI linspace resampling duplicates source frames
    # when Nt_src < 15; 99/242 TEST242 and 116/235 VALI cines). A pair is 'HR-static' if its HR diff energy == 0.
    dh = np.diff(hr, axis=0); ds = np.diff(sr, axis=0)
    eh = np.sum(dh * dh, axis=(1, 2)); es_ = np.sum(ds * ds, axis=(1, 2))
    static = eh <= 0.0
    out["n_hr_static_pairs"] = int(np.sum(static))
    out["E_ratio_nodup"] = safe_ratio(float(np.sum(es_[~static])), float(np.sum(eh[~static]))) if np.any(~static) else float("nan")
    out["E_sr_on_hr_static_pairs_frac"] = safe_ratio(float(np.sum(es_[static])), float(np.sum(es_))) if np.any(static) else 0.0
    # M1 inter-frame difference energy ratio (full, central, annulus), non-cyclic primary
    out["E_ratio"] = energy_ratio(sr, hr)
    out["E_ratio_cyclic"] = energy_ratio(sr, hr, cyclic=True)
    out["E_ratio_c64"] = energy_ratio(sr, hr, mask=cm)
    out["E_ratio_annulus"] = energy_ratio(sr, hr, mask=annulus)
    out["abs_log_E_ratio"] = abs(math.log(out["E_ratio"])) if out["E_ratio"] > 0 else float("nan")
    # M2 contraction amplitude retention (TDCONS A2 contraction proxy, full + central64), plus per-sector
    for tag, m in (("full", None), ("c64", cm)):
        a_sr = amplitude(roi_curve(sr, m)); a_hr = amplitude(roi_curve(hr, m))
        out[f"amp_ret_{tag}"] = safe_ratio(a_sr, a_hr)
        out[f"amp_bias_{tag}"] = a_sr - a_hr
    sec = []
    for m in masks:
        sec.append(safe_ratio(amplitude(roi_curve(sr, m)), amplitude(roi_curve(hr, m))))
    sec = np.array(sec, dtype=np.float64)
    out["amp_ret_sector_median"] = float(np.nanmedian(sec)) if np.isfinite(sec).any() else float("nan")
    out["amp_ret_sector_min"] = float(np.nanmin(sec)) if np.isfinite(sec).any() else float("nan")
    # ADDENDUM_01 A2: image-domain timing proxies WITHOUT cardiac-phase semantics (TEST242 = aortic 4D-flow
    # magnitude; frame-0/ED unresolved). Trough/peak phase of the central-ROI mean-intensity curve.
    c_sr = roi_curve(sr, cm); c_hr = roi_curve(hr, cm)
    out["dt_trough_proxy_frames"] = cyc_dist(int(np.argmin(c_sr)), int(np.argmin(c_hr)), T)
    out["dt_peak_proxy_frames"] = cyc_dist(int(np.argmax(c_sr)), int(np.argmax(c_hr)), T)
    out["dt_trough_proxy_pct_cycle"] = 100.0 * out["dt_trough_proxy_frames"] / T
    out["dt_peak_proxy_pct_cycle"] = 100.0 * out["dt_peak_proxy_frames"] / T
    g_sr = np.gradient(c_sr); g_hr = np.gradient(c_hr)
    out["max_neg_slope_proxy_err_pct"] = 100.0 * safe_ratio(-g_sr.min() - (-g_hr.min()), -g_hr.min())
    out["max_pos_slope_proxy_err_pct"] = 100.0 * safe_ratio(g_sr.max() - g_hr.max(), g_hr.max())
    # M5-img second-difference (acceleration) energy ratio
    out["S2_ratio"] = safe_ratio(second_diff_energy(sr), second_diff_energy(hr))
    # M6 Score B family
    bh = score_B(sr, hr, masks, cyclic=True)
    out["B_HR_cyclic"] = bh["B"]; out["B_HR_n_valid"] = bh["n_valid_sectors"]
    if d_of_sr is not None and lr_up is not None:
        # ADDENDUM_01 A1: B_LR on the LR grid with LR-grid sectors (frozen scorer: lr_masks=sectors(lh,lw));
        # d_of_sr and lr_up must BOTH be LR-size arrays (name kept for v1 signature compatibility).
        dl = as_thw(d_of_sr); ll = as_thw(lr_up)
        lmasks, _ = sectors_masks_frozen(ll.shape[1], ll.shape[2])
        bl = score_B(dl, ll, lmasks, cyclic=True)
        out["B_LR_cyclic"] = bl["B"]; out["B_LR_n_valid"] = bl["n_valid_sectors"]
    else:
        out["B_LR_cyclic"] = float("nan"); out["B_LR_n_valid"] = 0
    out["psnr_helper"] = psnr_per_cine(sr, hr)
    return out


# --------------------------------------------------------------------------------------------
# volume-curve metrics (ACDC 20 via acdc_resunet128.pt; MMCMR/TEST242 only if a segmenter receipt exists)
# --------------------------------------------------------------------------------------------

def vol_jerk_pct_step2(V, edv_norm):
    """M5a — Step2/U2-compatible (step2_cardiac_segmentation_ef.py sha 7ea16214..., lines 427-432):
        vol_jerk_pct = mean_{t=1}^{T-2} |V[t+1] - 2V[t] + V[t-1]| / EDV_norm * 100
    with EDV_norm = MANUAL-GT LV EDV (mL) of that patient. NOTE: this is an absolute property of the curve
    (HR_Reference row = 2.709 in Step2), not an error vs HR, and a 2nd difference (acceleration), not jerk."""
    V = np.asarray(V, dtype=np.float64)
    if V.size < 3:
        return 0.0
    d2 = np.abs(V[2:] - 2.0 * V[1:-1] + V[:-2])
    return float(np.mean(d2) / max(float(edv_norm), 1e-6) * 100.0)


def volume_metrics(V_sr, V_hr, edv_norm=None, dt_s=None, ed_manual=None, es_manual=None):
    """M2v/M3/M4/M5 on LV volume curves. V_hr = segmenter on HR (reference curve).
    edv_norm: manual GT EDV if available (Step2 compatibility); else max(V_hr)."""
    vs = np.asarray(V_sr, dtype=np.float64); vh = np.asarray(V_hr, dtype=np.float64)
    if vs.shape != vh.shape or vs.ndim != 1:
        raise ValueError("volume curves must be same-length 1-D")
    T = vs.size
    en = float(edv_norm) if edv_norm is not None and np.isfinite(edv_norm) else float(np.max(vh))
    out = {"T": T, "edv_norm_ml": en, "edv_norm_source": "manual_gt" if edv_norm is not None else "max_V_HR"}
    ed_s, ed_h = int(np.argmax(vs)), int(np.argmax(vh)); es_s, es_h = int(np.argmin(vs)), int(np.argmin(vh))
    # M2v stroke-volume (contraction amplitude) retention and curve EF
    sv_s, sv_h = vs[ed_s] - vs[es_s], vh[ed_h] - vh[es_h]
    out["sv_ret"] = safe_ratio(sv_s, sv_h)
    ef_s = 100.0 * safe_ratio(sv_s, vs[ed_s]); ef_h = 100.0 * safe_ratio(sv_h, vh[ed_h])
    out["ef_curve_sr_pct"] = ef_s; out["ef_curve_hr_pct"] = ef_h; out["ef_curve_err_pp"] = ef_s - ef_h
    # M3 timing (cyclic frame distance)
    out["dt_ES_frames"] = cyc_dist(es_s, es_h, T); out["dt_ED_frames"] = cyc_dist(ed_s, ed_h, T)
    out["dt_ES_pct_cycle"] = 100.0 * out["dt_ES_frames"] / T
    out["dt_ED_pct_cycle"] = 100.0 * out["dt_ED_frames"] / T
    # ADDENDUM_01 A3: ACDC pixdim[4]=1.0 placeholder -> no ms; dt_s only if a verified real dt is supplied.
    if dt_s:
        out["dt_ES_ms_UNVERIFIED_DT"] = 1000.0 * out["dt_ES_frames"] * dt_s
    if ed_manual is not None and es_manual is not None:  # 0-based (Info.cfg ED/ES minus 1)
        out["dt_ES_sr_vs_manual_frames"] = cyc_dist(es_s, es_manual, T); out["dt_ES_hrseg_vs_manual_frames"] = cyc_dist(es_h, es_manual, T)
        out["dt_ED_sr_vs_manual_frames"] = cyc_dist(ed_s, ed_manual, T); out["dt_ED_hrseg_vs_manual_frames"] = cyc_dist(ed_h, ed_manual, T)
    # M4 peak ejection / filling rate (np.gradient: central inner, one-sided edges), mL/frame
    gs, gh = np.gradient(vs), np.gradient(vh)
    per_s, per_h = -float(gs.min()), -float(gh.min())
    def pfr(g, es):
        seg = g[es + 1:]
        return float(seg.max()) if seg.size else float("nan")
    pfr_s, pfr_h = pfr(gs, es_s), pfr(gh, es_h)
    out["PER_sr_edv_per_frame"] = per_s / en; out["PER_hr_edv_per_frame"] = per_h / en
    out["PFR_sr_edv_per_frame"] = pfr_s / en; out["PFR_hr_edv_per_frame"] = pfr_h / en
    out["PER_err_pct"] = 100.0 * safe_ratio(per_s - per_h, per_h)
    out["PFR_err_pct"] = 100.0 * safe_ratio(pfr_s - pfr_h, pfr_h)
    if dt_s:
        out["PER_sr_ml_per_s"] = per_s / dt_s; out["PFR_sr_ml_per_s"] = pfr_s / dt_s
    # M5 smoothness
    j_s, j_h = vol_jerk_pct_step2(vs, en), vol_jerk_pct_step2(vh, en)
    out["vol_jerk_pct_sr"] = j_s; out["vol_jerk_pct_hr"] = j_h
    out["jerk_ratio"] = safe_ratio(j_s, j_h)
    if T >= 3:
        d2s = vs[2:] - 2 * vs[1:-1] + vs[:-2]; d2h = vh[2:] - 2 * vh[1:-1] + vh[:-2]
        out["jerk_err_pct"] = float(np.mean(np.abs(d2s - d2h)) / max(en, 1e-6) * 100.0)
    else:
        out["jerk_err_pct"] = float("nan")
    if T >= 4:
        d3s = np.diff(vs, 3); d3h = np.diff(vh, 3)
        out["jerk3_ratio"] = safe_ratio(float(np.mean(np.abs(d3s))), float(np.mean(np.abs(d3h))))
    else:
        out["jerk3_ratio"] = float("nan")
    out["curve_mae_pct"] = float(np.mean(np.abs(vs - vh)) / max(en, 1e-6) * 100.0)
    return out


# --------------------------------------------------------------------------------------------
# statistics: Spearman, cluster bootstrap, mismatch, paired contrasts (spec S2/S3/M9)
# --------------------------------------------------------------------------------------------

def rankdata_avg(a):
    a = np.asarray(a, dtype=np.float64)
    order = np.argsort(a, kind="mergesort")
    ranks = np.empty(a.size, dtype=np.float64)
    sa = a[order]
    i = 0
    while i < a.size:
        j = i
        while j + 1 < a.size and sa[j + 1] == sa[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0
        i = j + 1
    return ranks


def spearman(x, y):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y)
    x, y = x[ok], y[ok]
    if x.size < 3:
        return float("nan")
    rx, ry = rankdata_avg(x), rankdata_avg(y)
    sx, sy = rx.std(), ry.std()
    if sx == 0 or sy == 0:
        return float("nan")
    return float(np.mean((rx - rx.mean()) * (ry - ry.mean())) / (sx * sy))


def tertile_mismatch(x, y, higher_x_better=True, higher_y_worse=True):
    """M9b mismatch: share of cases in the BEST conventional tertile AND the WORST event tertile.
    Returns (joint_rate [null 1/9 under independence], conditional_rate = joint / P(best-x) [null 1/3])."""
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    ok = np.isfinite(x) & np.isfinite(y); x, y = x[ok], y[ok]
    if x.size < 3:
        return float("nan"), float("nan")
    xs = x if higher_x_better else -x
    ys = y if higher_y_worse else -y
    qx = np.quantile(xs, 2.0 / 3.0); qy = np.quantile(ys, 2.0 / 3.0)
    best_x = xs >= qx; worst_y = ys >= qy
    joint = float(np.mean(best_x & worst_y))
    cond = float(np.sum(best_x & worst_y) / max(np.sum(best_x), 1))
    return joint, cond


def cluster_bootstrap(stat_fn, clusters, B=DEFAULT_B, seed=DEFAULT_SEED):
    """Resample CLUSTERS with replacement (all rows of a drawn cluster enter, duplicates kept).
    stat_fn(idx_array) -> float. Percentile 95% CI. numpy.random.default_rng(seed)."""
    clusters = np.asarray(clusters)
    uniq = np.unique(clusters)
    members = {c: np.flatnonzero(clusters == c) for c in uniq}
    rng = np.random.default_rng(seed)
    vals = np.empty(B, dtype=np.float64)
    for b in range(B):
        draw = rng.integers(0, uniq.size, uniq.size)
        idx = np.concatenate([members[uniq[k]] for k in draw])
        vals[b] = stat_fn(idx)
    fin = vals[np.isfinite(vals)]
    if fin.size == 0:
        return {"low": float("nan"), "high": float("nan"), "n_finite": 0, "B": B, "seed": seed,
                "n_clusters": int(uniq.size)}
    return {"low": float(np.percentile(fin, 2.5)), "high": float(np.percentile(fin, 97.5)),
            "n_finite": int(fin.size), "B": B, "seed": seed, "n_clusters": int(uniq.size)}


def correlate(x, y, clusters, B=DEFAULT_B, seed=DEFAULT_SEED, higher_x_better=True, higher_y_worse=True):
    x = np.asarray(x, dtype=np.float64); y = np.asarray(y, dtype=np.float64)
    rho = spearman(x, y)
    j, c = tertile_mismatch(x, y, higher_x_better, higher_y_worse)
    ci_rho = cluster_bootstrap(lambda i: spearman(x[i], y[i]), clusters, B, seed)
    ci_j = cluster_bootstrap(lambda i: tertile_mismatch(x[i], y[i], higher_x_better, higher_y_worse)[0], clusters, B, seed)
    ci_c = cluster_bootstrap(lambda i: tertile_mismatch(x[i], y[i], higher_x_better, higher_y_worse)[1], clusters, B, seed)
    return {"n": int(np.sum(np.isfinite(x) & np.isfinite(y))), "spearman_rho": rho, "rho_ci95": ci_rho,
            "mismatch_joint": j, "mismatch_joint_null": 1.0 / 9.0, "mismatch_joint_ci95": ci_j,
            "mismatch_conditional": c, "mismatch_conditional_null": 1.0 / 3.0, "mismatch_conditional_ci95": ci_c}


def paired_contrast(a, b, clusters, B=DEFAULT_B, seed=DEFAULT_SEED, lower_is_better=True):
    """S3: mean(a-b) over paired cases with cluster-bootstrap CI; win/loss/tie for arm a."""
    a = np.asarray(a, dtype=np.float64); b = np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    a, b, cl = a[ok], b[ok], np.asarray(clusters)[ok]
    d = a - b
    ci = cluster_bootstrap(lambda i: float(np.mean(d[i])), cl, B, seed)
    win = int(np.sum(d < 0)) if lower_is_better else int(np.sum(d > 0))
    loss = int(np.sum(d > 0)) if lower_is_better else int(np.sum(d < 0))
    return {"n": int(d.size), "mean_diff_a_minus_b": float(np.mean(d)) if d.size else float("nan"),
            "ci95": ci, "win_loss_tie_a": [win, loss, int(np.sum(d == 0))], "lower_is_better": lower_is_better}


TEST242_CLUSTER_RE = re.compile(r"(Center\d+)_.*_(P\d+)_s\d+")


def test242_cluster(name: str) -> str:
    """Patient unit = Center + P number (same regex as TDCONS audit A3 / TEST242 paired summary)."""
    m = TEST242_CLUSTER_RE.search(name)
    return f"{m.group(1)}_{m.group(2)}" if m else name


# --------------------------------------------------------------------------------------------
# CLI
# --------------------------------------------------------------------------------------------

def _write_csv(rows, path):
    keys = []
    for r in rows:
        for k in r:
            if k not in keys:
                keys.append(k)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)


def cmd_image(a):
    files = sorted(glob.glob(os.path.join(a.npz_dir, "cine_*_scale_4.npz")))
    if not files:
        raise SystemExit("no cine_*_scale_4.npz files")
    rows = []
    for fp in files:
        z = np.load(fp, allow_pickle=False)
        name = str(z["name"]) if "name" in z.files else os.path.basename(fp)
        r = image_metrics(z["sr"], z["hr"])
        r.update({"file": os.path.basename(fp), "name": name, "cluster": test242_cluster(name)})
        rows.append(r)
    _write_csv(rows, a.out)
    print(json.dumps({"n": len(rows), "out": a.out, "spec": SPEC_VERSION}))


def cmd_pair(a):
    print(json.dumps(image_metrics(np.load(a.sr), np.load(a.hr)), indent=1))


def cmd_volume(a):
    curves = defaultdict(dict); edv = {}
    with open(a.vol_csv) as f:
        for r in csv.DictReader(f):
            curves[(r["case_id"], r["method"])][int(r["t"])] = float(r["V_ml"])
            if r.get("edv_norm_ml"):
                edv[r["case_id"]] = float(r["edv_norm_ml"])
    def arr(d):
        return np.array([d[t] for t in sorted(d)], dtype=np.float64)
    rows = []
    for (cid, m), d in sorted(curves.items()):
        if m == "HR":
            continue
        if (cid, "HR") not in curves:
            continue
        r = volume_metrics(arr(d), arr(curves[(cid, "HR")]), edv.get(cid), a.dt_s)
        r.update({"case_id": cid, "method": m}); rows.append(r)
    _write_csv(rows, a.out)
    print(json.dumps({"n": len(rows), "out": a.out, "spec": SPEC_VERSION}))


def _load_cols(path):
    with open(path) as f:
        return list(csv.DictReader(f))


def cmd_correlate(a):
    rows = _load_cols(a.csv)
    groups = defaultdict(list)
    for r in rows:
        groups[r.get(a.group, "ALL") if a.group else "ALL"].append(r)
    res = {"spec": SPEC_VERSION, "x": a.x, "y": a.y, "B": a.B, "seed": a.seed, "groups": {}}
    for g, rs in groups.items():
        x = np.array([float(r[a.x]) for r in rs]); y = np.array([float(r[a.y]) for r in rs])
        cl = np.array([r[a.cluster] for r in rs])
        res["groups"][g] = correlate(x, y, cl, a.B, a.seed, bool(a.higher_x_better), bool(a.higher_y_worse))
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps({"out": a.out, "groups": list(res["groups"])}))


def cmd_contrast(a):
    rows = _load_cols(a.csv)
    va, vb, cl = {}, {}, {}
    for r in rows:
        if r["method"] == a.a: va[r[a.case]] = float(r[a.metric]); cl[r[a.case]] = r[a.cluster]
        if r["method"] == a.b: vb[r[a.case]] = float(r[a.metric])
    keys = sorted(set(va) & set(vb))
    res = paired_contrast([va[k] for k in keys], [vb[k] for k in keys], [cl[k] for k in keys], a.B, a.seed,
                          bool(a.lower_is_better))
    res.update({"a": a.a, "b": a.b, "metric": a.metric, "spec": SPEC_VERSION})
    json.dump(res, open(a.out, "w"), indent=1); print(json.dumps(res)[:400])


# --------------------------------------------------------------------------------------------
# synthetic self-test (toy data only)
# --------------------------------------------------------------------------------------------

def _toy_cine(T=16, H=64, W=64, r_ed=14.0, r_es=8.0, shift=0, seed=0, noise=0.0):
    """Bright disk (blood-pool proxy) in a dark ring; radius follows an asymmetric cycle with ES at T*0.375."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:H, 0:W]
    rr = np.sqrt((yy - (H - 1) / 2) ** 2 + (xx - (W - 1) / 2) ** 2)
    es = int(round(0.375 * T))
    rad = np.empty(T)
    for t in range(T):
        if t <= es:
            ph = t / es; rad[t] = r_ed - (r_ed - r_es) * (0.5 - 0.5 * math.cos(math.pi * ph))
        else:
            ph = (t - es) / (T - es); rad[t] = r_es + (r_ed - r_es) * (0.5 - 0.5 * math.cos(math.pi * ph))
    rad = np.roll(rad, shift)
    x = np.zeros((T, H, W))
    for t in range(T):
        x[t] = 0.15 + 0.75 * (rr <= rad[t]) + 0.25 * ((rr > rad[t] + 3) & (rr <= rad[t] + 9))
    if noise > 0:
        x = x + noise * rng.standard_normal(x.shape)
    return x, rad


def _temporal_smooth(x, w=(0.25, 0.5, 0.25)):
    return w[0] * np.roll(x, 1, axis=0) + w[1] * x + w[2] * np.roll(x, -1, axis=0)


def selftest():
    checks = []
    def chk(name, cond, val):
        checks.append({"check": name, "pass": bool(cond), "value": val})
    hr, rad = _toy_cine()
    T = hr.shape[0]
    m = image_metrics(hr.copy(), hr)
    chk("identity E_ratio==1", abs(m["E_ratio"] - 1) < 1e-12, m["E_ratio"])
    chk("identity amp_ret_c64==1", abs(m["amp_ret_c64"] - 1) < 1e-12, m["amp_ret_c64"])
    chk("identity dt_trough_proxy==0", m["dt_trough_proxy_frames"] == 0, m["dt_trough_proxy_frames"])
    chk("identity B_HR==0", abs(m["B_HR_cyclic"]) < 1e-12, m["B_HR_cyclic"])
    sm = _temporal_smooth(_temporal_smooth(hr))
    ms = image_metrics(sm, hr)
    chk("smoothing -> E_ratio<1", ms["E_ratio"] < 1, ms["E_ratio"])
    chk("smoothing -> amp_ret_c64<1", ms["amp_ret_c64"] < 1, ms["amp_ret_c64"])
    chk("smoothing -> B_HR>0", ms["B_HR_cyclic"] > 0, ms["B_HR_cyclic"])
    sh, _ = _toy_cine(shift=2)
    mh = image_metrics(sh, hr)
    chk("shift 2 frames -> dt_trough_proxy==2", mh["dt_trough_proxy_frames"] == 2, mh["dt_trough_proxy_frames"])
    chk("shift 2 frames -> dt_peak_proxy==2", mh["dt_peak_proxy_frames"] == 2, mh["dt_peak_proxy_frames"])
    rng = np.random.default_rng(1)
    fl = hr + 0.03 * rng.standard_normal(hr.shape)
    mf = image_metrics(fl, hr)
    chk("flicker noise -> E_ratio>1", mf["E_ratio"] > 1, mf["E_ratio"])
    chk("flicker noise -> S2_ratio>1", mf["S2_ratio"] > 1, mf["S2_ratio"])
    # B_LR path (toy D = 2x2 block average then nearest upsample; L = D(HR))
    def D(x):  # toy degradation to the LR grid (no upsampling; ADDENDUM_01 A1)
        t, h, w = x.shape
        return x.reshape(t, h // 2, 2, w // 2, 2).mean(axis=(2, 4))
    mb = image_metrics(sm, hr, lr_up=D(hr), d_of_sr=D(sm))
    mb0 = image_metrics(hr, hr, lr_up=D(hr), d_of_sr=D(hr))
    chk("B_LR identity==0 and smoothing>0", abs(mb0["B_LR_cyclic"]) < 1e-12 and mb["B_LR_cyclic"] > 0,
        [mb0["B_LR_cyclic"], mb["B_LR_cyclic"]])
    # volume curves
    Vh = 4.0 / 3.0 * math.pi * (rad ** 3) / 100.0  # toy mL-like scale
    vm = volume_metrics(Vh.copy(), Vh, edv_norm=float(Vh.max()))
    chk("vol identity: sv_ret==1, dt=0, PER/PFR err=0, jerk_ratio==1",
        abs(vm["sv_ret"] - 1) < 1e-12 and vm["dt_ES_frames"] == 0 and abs(vm["PER_err_pct"]) < 1e-9
        and abs(vm["PFR_err_pct"]) < 1e-9 and abs(vm["jerk_ratio"] - 1) < 1e-12,
        [vm["sv_ret"], vm["dt_ES_frames"], vm["PER_err_pct"], vm["PFR_err_pct"], vm["jerk_ratio"]])
    Vs = np.convolve(np.r_[Vh[-1], Vh, Vh[0]], [0.25, 0.5, 0.25], mode="valid")
    vs = volume_metrics(Vs, Vh, edv_norm=float(Vh.max()))
    chk("vol smoothing: sv_ret<1, PER_err<0", vs["sv_ret"] < 1 and vs["PER_err_pct"] < 0,
        [vs["sv_ret"], vs["PER_err_pct"]])
    vsh = volume_metrics(np.roll(Vh, 3), Vh, edv_norm=float(Vh.max()))
    chk("vol shift 3: dt_ES==3, dt_ED==3", vsh["dt_ES_frames"] == 3 and vsh["dt_ED_frames"] == 3,
        [vsh["dt_ES_frames"], vsh["dt_ED_frames"]])
    Vn = Vh + np.random.default_rng(2).normal(0, 0.02 * Vh.max(), Vh.shape)
    vn = volume_metrics(Vn, Vh, edv_norm=float(Vh.max()))
    chk("vol jitter: jerk_ratio>1, jerk_err>0", vn["jerk_ratio"] > 1 and vn["jerk_err_pct"] > 0,
        [vn["jerk_ratio"], vn["jerk_err_pct"]])
    # Step2 formula cross-check against an explicit re-implementation of lines 427-432
    d2v = np.abs(Vn[2:] - 2.0 * Vn[1:-1] + Vn[:-2]); ref = float(np.mean(d2v) / max(float(Vh.max()), 1e-6) * 100.0)
    chk("vol_jerk_pct == Step2 lines 427-432", abs(vol_jerk_pct_step2(Vn, Vh.max()) - ref) < 1e-12, ref)
    # statistics
    rng = np.random.default_rng(3)
    n = 120; cl = np.repeat(np.arange(12), 10)
    x = rng.normal(size=n)
    chk("spearman monotone==1", abs(spearman(x, np.exp(x)) - 1) < 1e-12, spearman(x, np.exp(x)))
    chk("spearman ties ok", abs(spearman([1, 2, 2, 3], [1, 2, 2, 3]) - 1) < 1e-12, spearman([1, 2, 2, 3], [1, 2, 2, 3]))
    try:
        from scipy.stats import spearmanr  # optional cross-check
        yv = rng.normal(size=n); chk("spearman == scipy", abs(spearman(x, yv) - spearmanr(x, yv)[0]) < 1e-10, "scipy")
    except Exception:
        checks.append({"check": "spearman == scipy", "pass": True, "value": "SKIPPED (scipy not installed)"})
    # coverage of the cluster-bootstrap Spearman CI under independence (100 replicates x B=200;
    # 12 clusters x 10 rows, mirroring TEST242's 12 patient units). A single draw is NOT a valid check
    # (v0 of this selftest used one draw and failed by chance: rho=-0.133, CI [-0.228,-0.019]).
    cov_rng = np.random.default_rng(11); hits = 0; nrep = 100
    for rep in range(nrep):
        xi = cov_rng.normal(size=n); yi = cov_rng.normal(size=n)
        ci = cluster_bootstrap(lambda i: spearman(xi[i], yi[i]), cl, 200, 1000 + rep)
        hits += int(ci["low"] <= 0.0 <= ci["high"])
    chk("independent: rho-CI coverage of 0 >= 0.85 (nominal 0.95; few clusters)", hits / nrep >= 0.85, hits / nrep)
    y_mis = -x + 0.1 * rng.normal(size=n)  # high PSNR <-> low error: anti-mismatch
    r_mis = correlate(x, x + 0.1 * rng.normal(size=n), cl, B=500, seed=DEFAULT_SEED)
    chk("x~y (high conv. score with high error): mismatch_conditional > 0.8", r_mis["mismatch_conditional"] > 0.8,
        r_mis["mismatch_conditional"])
    r_anti = correlate(x, y_mis, cl, B=500, seed=DEFAULT_SEED)
    chk("anti: mismatch_joint == 0", r_anti["mismatch_joint"] == 0.0, r_anti["mismatch_joint"])
    pc = paired_contrast(x + 0.5, x, cl, B=1000, seed=DEFAULT_SEED)
    chk("paired +0.5 shift: mean=0.5, CI tight", abs(pc["mean_diff_a_minus_b"] - 0.5) < 1e-12
        and abs(pc["ci95"]["low"] - 0.5) < 1e-9, [pc["mean_diff_a_minus_b"], pc["ci95"]["low"], pc["ci95"]["high"]])
    a1 = cluster_bootstrap(lambda i: float(np.mean(x[i])), cl, 300, 7)
    a2 = cluster_bootstrap(lambda i: float(np.mean(x[i])), cl, 300, 7)
    chk("bootstrap deterministic under seed", a1 == a2, [a1["low"], a1["high"]])
    chk("cluster regex", test242_cluster("Center008_GE_30T_Premier_P010_s30.mat") == "Center008_P010",
        test242_cluster("Center008_GE_30T_Premier_P010_s30.mat"))
    # ---- ADDENDUM_01 checks ----
    def frozen_ref(h, w):  # literal re-port of score_blind.py lines 23-31 (torch ops -> numpy, float64)
        y = (np.arange(h, dtype=np.float64) - (h - 1) / 2) / h; x_ = (np.arange(w, dtype=np.float64) - (w - 1) / 2) / w
        yy, xx = np.meshgrid(y, x_, indexing="ij"); r = np.sqrt(np.square(yy) + np.square(xx))
        ang = np.remainder(np.arctan2(yy, xx), 2 * math.pi); s_ = np.minimum(np.floor(ang * (8 / (2 * math.pi))), 7)
        ann = (r >= .08) & (r <= .40); return [ann & (s_ == i) for i in range(8)]
    geo = {}
    for (h, w) in [(128, 128), (32, 32), (64, 64), (31, 33), (12, 160)]:
        fz, _ = sectors_masks_frozen(h, w); ref = frozen_ref(h, w); st, st_ann = sectors_masks(h, w)
        same_frozen = all(np.array_equal(a, b) for a, b in zip(fz, ref))
        rot4 = all(np.array_equal(st[(i + 4) % 8], fz[i]) for i in range(8))
        same_ann = np.array_equal(np.logical_or.reduce(fz), st_ann)
        n_diff = int(sum(np.sum(st[(i + 4) % 8] ^ fz[i]) for i in range(8)))
        geo[f"{h}x{w}"] = {"port_equal": same_frozen, "stand_rot4_equal": rot4, "annulus_equal": same_ann, "n_pixel_label_diff": n_diff}
    chk("frozen geometry port == literal score_blind port (5 grids)", all(v["port_equal"] for v in geo.values()), geo)
    # v1/STAND angle uses pixel units and maps atan2==pi to 1.0 (outside every sector); frozen uses per-axis
    # normalised offsets and mod 2pi. => identical (labels rotated by 4) on EVEN SQUARE grids only.
    sq = ["128x128", "32x32", "64x64"]
    chk("STAND/v1 sectors == frozen rotated by 4 on even square grids (128,32,64)",
        all(geo[k]["stand_rot4_equal"] and geo[k]["annulus_equal"] for k in sq), {k: geo[k]["n_pixel_label_diff"] for k in sq})
    chk("STAND/v1 vs frozen DIFFER on odd/non-square grids (expected; documents why v1_1 switches)",
        geo["31x33"]["n_pixel_label_diff"] > 0 and geo["12x160"]["n_pixel_label_diff"] > 0,
        {k: geo[k]["n_pixel_label_diff"] for k in ("31x33", "12x160")})
    fz128, _ = sectors_masks_frozen(64, 64); st128, _ = sectors_masks(64, 64)
    b_f = score_B(sm, hr, fz128)["B"]; b_s = score_B(sm, hr, st128)["B"]
    chk("B (sector mean) invariant to v1->frozen relabelling", abs(b_f - b_s) < 1e-12, [b_f, b_s])
    tiny, _ = sectors_masks_frozen(3, 3)
    bt = score_B(np.random.default_rng(5).normal(size=(6, 3, 3)), np.random.default_rng(6).normal(size=(6, 3, 3)), tiny)
    chk("empty sectors -> UNKNOWN (not NaN-propagating)", bt["n_unknown_sectors"] + bt["n_valid_sectors"] == 8
        and all(sc["unknown_reason"] in (None, "empty_sector", "denominator_le_1e-6") for sc in bt["sectors"]),
        [bt["n_valid_sectors"], bt["n_unknown_sectors"]])
    dup_hr = hr[[0, 1, 1, 2, 3, 4, 4, 5, 6, 6, 7, 8, 9, 9, 10]]  # linspace(0,10,15).round() pattern (Nt_src=11)
    dup_sr = dup_hr + 0.01 * np.random.default_rng(8).standard_normal(dup_hr.shape)
    md = image_metrics(dup_sr, dup_hr)
    chk("duplicated HR frames: n_hr_static_pairs==4, E_ratio_nodup < E_ratio",
        md["n_hr_static_pairs"] == 4 and md["E_ratio_nodup"] < md["E_ratio"],
        [md["n_hr_static_pairs"], md["E_ratio"], md["E_ratio_nodup"]])
    vmm = volume_metrics(Vh.copy(), Vh, edv_norm=float(Vh.max()), ed_manual=int(np.argmax(Vh)), es_manual=int(np.argmin(Vh)))
    chk("manual ED/ES timing fields", vmm["dt_ES_sr_vs_manual_frames"] == 0 and vmm["dt_ED_hrseg_vs_manual_frames"] == 0,
        [vmm["dt_ES_sr_vs_manual_frames"], vmm["dt_ED_hrseg_vs_manual_frames"]])
    n_pass = sum(c["pass"] for c in checks)
    summary = {"spec": SPEC_VERSION, "selftest": "synthetic_toy_only", "n_checks": len(checks), "n_pass": n_pass,
               "status": "PASS" if n_pass == len(checks) else "FAIL", "numpy": np.__version__, "checks": checks}
    print(json.dumps(summary, indent=1, default=float))
    return 0 if n_pass == len(checks) else 1


def main(argv=None):
    if os.environ.get("CUDA_VISIBLE_DEVICES", None) not in ("", None):
        print("WARNING: CUDA_VISIBLE_DEVICES is set; this tool never uses GPUs. Run with CUDA_VISIBLE_DEVICES=\"\"",
              file=sys.stderr)
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--selftest", action="store_true")
    sp = p.add_subparsers(dest="cmd")
    q = sp.add_parser("image"); q.add_argument("--npz-dir", required=True); q.add_argument("--out", required=True)
    q = sp.add_parser("pair"); q.add_argument("--sr", required=True); q.add_argument("--hr", required=True)
    q = sp.add_parser("volume"); q.add_argument("--vol-csv", required=True); q.add_argument("--out", required=True)
    q.add_argument("--dt-s", type=float, default=None)
    q = sp.add_parser("correlate")
    for k in ("--csv", "--x", "--y", "--cluster", "--out"):
        q.add_argument(k, required=True)
    q.add_argument("--group", default="method"); q.add_argument("--B", type=int, default=DEFAULT_B)
    q.add_argument("--seed", type=int, default=DEFAULT_SEED)
    q.add_argument("--higher-x-better", type=int, default=1); q.add_argument("--higher-y-worse", type=int, default=1)
    q = sp.add_parser("contrast")
    for k in ("--csv", "--metric", "--a", "--b", "--case", "--cluster", "--out"):
        q.add_argument(k, required=True)
    q.add_argument("--B", type=int, default=DEFAULT_B); q.add_argument("--seed", type=int, default=DEFAULT_SEED)
    q.add_argument("--lower-is-better", type=int, default=1)
    a = p.parse_args(argv)
    if a.selftest:
        return selftest()
    if a.cmd is None:
        p.print_help(); return 2
    {"image": cmd_image, "pair": cmd_pair, "volume": cmd_volume, "correlate": cmd_correlate,
     "contrast": cmd_contrast}[a.cmd](a)
    return 0


if __name__ == "__main__":
    sys.exit(main())
