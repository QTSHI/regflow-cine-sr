#!/usr/bin/env python3
"""Generate all publication-grade figures (PDF + 300-DPI PNG) for MedIA v6 with strict zero-overlap verification."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import shutil
import subprocess
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "final_media_handoff_v6"
TABLES = HANDOFF / "tables"
FIG_DATA = HANDOFF / "figures_data"
FIG_DIR = ROOT / "paper_media_v6" / "figures"
PY = "/home/shiquantao/miniconda3/envs/stadnet/bin/python"

plt.rcParams.update({
    "font.family": "DejaVu Sans",
    "font.size": 8.5,
    "axes.titlesize": 9.5,
    "axes.labelsize": 8.5,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "legend.fontsize": 7.5,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
})


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


def verify_and_save(fig: plt.Figure, out_prefix: Path, extra_texts: list | None = None) -> dict:
    """Verify zero text-to-text overlaps and zero canvas clipping, save PDF+PNG, and verify PNG pixels."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    candidates = list(fig.texts)
    if extra_texts:
        candidates.extend(extra_texts)
    for ax in fig.axes:
        candidates.extend([ax.title, ax.xaxis.label, ax.yaxis.label, ax.xaxis.get_offset_text(), ax.yaxis.get_offset_text()])
        candidates.extend(ax.texts)
        leg = ax.get_legend()
        if leg is not None:
            candidates.extend(leg.get_texts())
            if leg.get_title() is not None:
                candidates.append(leg.get_title())
        for axis, lims in ((ax.xaxis, ax.get_xlim()), (ax.yaxis, ax.get_ylim())):
            lo, hi = min(lims), max(lims)
            for tick in axis.get_major_ticks():
                loc = tick.get_loc()
                if lo - 1e-6 <= loc <= hi + 1e-6:
                    candidates.extend([tick.label1, tick.label2])

    seen_ids = set()
    uniq = []
    for obj in candidates:
        if obj is not None and id(obj) not in seen_ids and obj.get_visible() and obj.get_text().strip():
            seen_ids.add(id(obj))
            uniq.append(obj)

    boxes = []
    for obj in uniq:
        bb = obj.get_window_extent(renderer=renderer)
        if bb.width > 0.5 and bb.height > 0.5:
            # Shrink by 1.2 px tolerance to avoid false-positive kerning/line-height adjacency
            shrunk = Bbox.from_extents(bb.x0 + 1.2, bb.y0 + 1.2, max(bb.x0 + 1.3, bb.x1 - 1.2), max(bb.y0 + 1.3, bb.y1 - 1.2))
            boxes.append((obj.get_text().replace("\n", " "), shrunk, bb))

    collisions = []
    canvas = fig.bbox
    for i, (t1, b1, raw1) in enumerate(boxes):
        if raw1.x0 < canvas.x0 - 3 or raw1.y0 < canvas.y0 - 3 or raw1.x1 > canvas.x1 + 3 or raw1.y1 > canvas.y1 + 3:
            collisions.append(["outside_canvas", t1])
        for t2, b2, _ in boxes[i + 1:]:
            if b1.overlaps(b2):
                collisions.append(["text_overlap", t1, t2])

    if collisions:
        plt.close(fig)
        raise RuntimeError(f"{out_prefix.name}: detected {len(collisions)} layout collisions: {collisions[:8]}")

    out_prefix.parent.mkdir(parents=True, exist_ok=True)
    pdf_path = out_prefix.with_suffix(".pdf")
    png_path = out_prefix.with_suffix(".png")
    fig.savefig(pdf_path, dpi=300)
    fig.savefig(png_path, dpi=300)
    plt.close(fig)

    with Image.open(png_path) as im:
        w, h = im.size
        arr = np.asarray(im)
        assert w >= 900 and h >= 400 and np.std(arr) > 5.0, f"Invalid rendered PNG: {png_path}"

    rec = {
        "name": out_prefix.name,
        "pdf": str(pdf_path.relative_to(ROOT)),
        "png": str(png_path.relative_to(ROOT)),
        "png_size_px": [w, h],
        "checked_text_objects": len(boxes),
        "overlaps": 0,
        "pdf_sha256": sha256_file(pdf_path),
        "png_sha256": sha256_file(png_path),
    }
    out_prefix.with_suffix(".collision.json").write_text(json.dumps(rec, indent=2) + "\n")
    return rec


def build_fig1_architecture() -> dict:
    """Fig. 1: Dual-Act Diagnostic-to-Resolution Overview & RegFlow-SR v2 Architecture."""
    fig = plt.figure(figsize=(13.6, 5.8), dpi=300)
    ax = fig.add_axes([0.01, 0.02, 0.98, 0.94])
    ax.set_xlim(0, 100)
    ax.set_ylim(0, 46)
    ax.axis("off")

    def draw_box(x, y, w, h, text, fc="#eef4fb", ec="#2b547e", ls="-", lw=1.3, fontsize=8.0, bold=False):
        patch = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.35,rounding_size=0.9",
                               facecolor=fc, edgecolor=ec, linestyle=ls, linewidth=lw)
        ax.add_patch(patch)
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=fontsize,
                fontweight="bold" if bold else "normal", color="#111111")

    def draw_arrow(x1, y1, x2, y2, color="#333333", ls="-", lw=1.3, rad=0.0):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5,head_width=3",
                              connectionstyle=f"arc3,rad={rad}", color=color, linestyle=ls, linewidth=lw)
        ax.add_patch(arr)

    # Top Banner: Act I Diagnostic Pitfall
    ax.add_patch(FancyBboxPatch((1.2, 29.8), 97.6, 14.8, boxstyle="round,pad=0.3,rounding_size=1.0",
                                facecolor="#fff8f6", edgecolor="#c0392b", linestyle="--", linewidth=1.2))
    ax.text(2.5, 43.1, "ACT I — Diagnostic Audit: Why Unconstrained Pixel-Space Registration Supervision Fails (Goodhart's Law)",
            ha="left", va="center", fontsize=9.2, fontweight="bold", color="#922b21")

    draw_box(2.5, 33.4, 16.5, 7.2, "12-Frame LR Cine\n$\\{I_t^{\\mathrm{LR}}\\}_{t=1}^{12}$\n($4\\times$ Fourier / $1\\mathrm{D}\\ k_y$)", fc="#f4f6f7", ec="#566573")
    draw_box(22.5, 33.4, 21.5, 7.2, "Unconstrained Pixel SR\n(Det. BasicVSR++ / SwinIR\nor Stoch. $\\mathrm{I}^2\\mathrm{SB}$ Bridge)", fc="#fdebd0", ec="#ca6f1e")
    draw_box(47.5, 33.4, 22.0, 7.2, "Frozen SVF Supervisor $\\mathcal{R}_{\\mathrm{HR}}$\n$\\mathcal{L}_{\\mathrm{mot}}(\\hat{\\phi}, \\phi^{\\mathrm{HR}}, \\hat{J}, J^{\\mathrm{HR}})$\nDirect Pixel Backpropagation", fc="#f9ebea", ec="#c0392b")
    draw_box(73.0, 33.4, 24.2, 7.2, "Reward-Hacking Collapse\n• Static $2\\times2$ Nyquist Grid ($\\mathrm{HH}$)\n• $r_E \\downarrow 0.355$, Slope $a \\downarrow 0.416$\n• $|\\mathrm{EF\\ err}|$ Doubles ($4.02\\to 7.14$ pp)", fc="#fadbd8", ec="#922b21")

    draw_arrow(19.2, 37.0, 22.3, 37.0)
    draw_arrow(44.2, 37.0, 47.3, 37.0)
    draw_arrow(69.7, 37.0, 72.8, 37.0, color="#c0392b")
    draw_arrow(58.5, 33.1, 33.2, 33.1, color="#c0392b", ls="--", rad=-0.08)
    ax.text(46.0, 30.8, "Unshielded $\\nabla_{\\theta}\\mathcal{L}_{\\mathrm{mot}}$ hijacks high-frequency pixel / DCN features",
            ha="center", va="center", fontsize=7.5, color="#922b21")

    # Bottom Banner: Act II Principled Architectural Resolution (RegFlow-SR v2)
    ax.add_patch(FancyBboxPatch((1.2, 1.0), 97.6, 27.2, boxstyle="round,pad=0.3,rounding_size=1.0",
                                facecolor="#f4fbf7", edgecolor="#1e8449", linestyle="-", linewidth=1.4))
    ax.text(2.5, 26.8, "ACT II — Principled Resolution: RegFlow-SR v2 (3.43M Params, 94.86 GFLOPs/cine, NFE = 1, 85.0 ms/cine)",
            ha="left", va="center", fontsize=9.2, fontweight="bold", color="#145a32")

    draw_box(2.5, 13.4, 15.5, 8.6, "Frozen Pure-$L_1$\n12f BasicVSR++\n(2.02M, 52.45 GFLOPs)\nStrict $\\mathrm{sg}(\\cdot)$ Barrier", fc="#e8f8f5", ec="#117864", ls="--", bold=True)
    draw_box(21.2, 16.0, 15.8, 6.2, "Haar Conditioning\n$\\mathcal{H}(\\hat{I}_t^{\\mathrm{det}}),\\ \\mathcal{H}(\\Delta_\\pm\\hat{I}_t^{\\mathrm{det}})$\n+ $\\mathrm{sg}(\\mathbf{F}_t^{\\mathrm{rec}})$", fc="#ebf5fb", ec="#2874a6")
    draw_box(21.2, 7.6, 15.8, 6.4, "AR(1) Coupled Source\n$\\mathbf{z}_0^{(t)} = \\rho\\mathbf{z}_0^{(t-1)} + \\sqrt{1-\\rho^2}\\boldsymbol{\\epsilon}_t$\n($\\rho = 0.85$ locked)", fc="#fef9e7", ec="#b7950b")

    draw_box(40.5, 10.6, 19.5, 11.4, "HaarTemporalVelocityNet\n(1.41M, 42.41 GFLOPs)\n• Sinusoidal $(t, d)$ FiLM\n• $3\\times 1\\times 1$ Depthwise Temp.\n• $\\mathrm{NFE}=1$: $\\hat{\\mathbf{u}} = \\mathbf{z}_0 + v_\\theta(\\mathbf{z}_0,0,1)$", fc="#fdebd0", ec="#d35400", bold=True)

    draw_box(63.2, 12.8, 15.2, 8.8, "Structural Nyquist Gate\nKeep $(\\mathrm{LL}, \\mathrm{LH}, \\mathrm{HL})$\nHard $\\mathrm{HH} \\equiv 0$ Mask\n$\\mathcal{H}^{-1}(\\boldsymbol{\\sigma}\\odot \\hat{\\mathbf{u}}_{\\mathrm{gate}})$", fc="#e8daef", ec="#6c3483", bold=True)

    draw_box(81.5, 12.8, 16.0, 8.8, "Blau–Michaeli Output\n$\\hat{I}_t(\\eta) = \\hat{I}_t^{\\mathrm{det}} + \\eta\\,\\Delta\\hat{I}_t^{\\mathrm{flow}}$\nVALI-Locked $\\eta = 0.45$\nContinuous $\\eta\\in[0,1]$", fc="#d5f5e3", ec="#1e8449", bold=True)

    draw_box(40.5, 2.2, 57.0, 6.0,
             "Anchored Shortcut Training Objective (Zero Backbone Gradient Leakage):   "
             "$\\mathcal{L}_{\\mathrm{v2}} = \\mathcal{L}_{\\mathrm{FM}} + \\mathcal{L}_{\\mathrm{SC}} + 0.5\\,\\mathcal{L}_{\\mathrm{step1}}^{\\mathrm{EMA}} + \\mathcal{L}_{\\mathrm{DC}}(A\\hat{I}, I^{\\mathrm{LR}}) + \\lambda_{\\mathrm{mot}}\\mathcal{L}_{\\mathrm{mot}}(\\hat{I}, I^{\\mathrm{HR}})$",
             fc="#fcf3cf", ec="#7d6608", fontsize=7.7)

    draw_arrow(18.2, 19.0, 21.0, 19.0, color="#117864")
    draw_arrow(37.2, 18.4, 40.3, 17.5, color="#2874a6")
    draw_arrow(37.2, 10.8, 40.3, 13.8, color="#b7950b")
    draw_arrow(60.2, 16.8, 63.0, 16.8, color="#d35400")
    draw_arrow(78.6, 17.2, 81.3, 17.2, color="#6c3483")
    # Clean horizontal skip path along y=23.6 well below ACT II title at y=26.8
    ax.plot([10.2, 10.2, 89.5], [22.2, 23.8, 23.8], color="#117864", lw=1.3)
    draw_arrow(89.5, 23.8, 89.5, 21.9, color="#117864")
    ax.text(50.0, 24.7, "Skip $\\mathrm{sg}(\\hat{I}_t^{\\mathrm{det}})$ preserves static anatomy & external Dice ceiling",
            ha="center", va="center", fontsize=7.5, color="#117864")
    draw_arrow(50.2, 8.4, 50.2, 10.4, color="#7d6608", ls="--")

    return verify_and_save(fig, FIG_DIR / "fig1_v2_architecture")


def build_fig2_act1_audit() -> dict:
    """Fig. 2: Act I Mechanistic Audit (2D FFT Checkerboard, 2x2 De-confounding, Perturbation Ratio, Edge->PER Bridge)."""
    fig = plt.figure(figsize=(14.0, 8.4), dpi=300)

    # Panel A (top-left): 2D Log-FFT Magnitude Spectrum on CMRx TEST ES slice
    with np.load(FIG_DATA / "cmrx_test_qualitative.npz", allow_pickle=False) as d:
        frames = d["frames"]
        labels = [str(x) for x in d["labels"]]
        es = int(d["es_frame"])

    pick_names = ["HR Reference", "BasicVSR++", "BasicVSR++ + Diffeo (w=0.50)", "I2SB + Diffeo (w=0.10)", "RegFlow-SR v2"]
    short_titles = ["HR Ref.", "BasicVSR++", "BVSR+++Dif", "I2SB+Dif", "RegFlow v2"]
    for k, (pname, stitle) in enumerate(zip(pick_names, short_titles)):
        idx = labels.index(pname)
        img = frames[idx, es]
        win = np.outer(np.hanning(img.shape[0]), np.hanning(img.shape[1]))
        spec = np.log1p(np.abs(np.fft.fftshift(np.fft.fft2((img - img.mean()) * win))))
        spec = spec / max(float(spec.max()), 1e-6)
        ax_s = fig.add_axes([0.04 + k * 0.094, 0.61, 0.082, 0.27])
        ax_s.imshow(spec, cmap="inferno", vmin=0.0, vmax=0.85)
        ax_s.set_title(stitle, fontsize=7.4, pad=4)
        ax_s.set_xticks([])
        ax_s.set_yticks([])
        if k == 0:
            ax_s.set_ylabel("2D Log-FFT $|\\mathcal{F}(\\hat{I}_{\\mathrm{ES}})|$", fontsize=8.0)
        if "Dif" in stitle:
            for cx, cy in ((6, 6), (121, 6), (6, 121), (121, 121)):
                circ = mpatches.Circle((cx, cy), radius=7, fill=False, edgecolor="#00ffff", linewidth=1.1)
                ax_s.add_patch(circ)
    fig.text(0.04, 0.93, "(a) Nyquist Corner $(\\pm\\pi,\\pm\\pi)$ Spectrum: Pixel Reward Hacking vs. Hard HH=0 Gate",
             fontsize=8.8, fontweight="bold")

    # Panel B (top-right): 2x2 De-confounding Horizontal Grouped Bar Chart on CMRx TEST
    df_test = pd.read_csv(TABLES / "table_cmrx_test_all_v6.csv").set_index("arm")
    ax_b = fig.add_axes([0.62, 0.56, 0.35, 0.36])
    arms_2x2 = [
        ("baseline_swinir", "SwinIR (Pix-Det)"),
        ("swinir_diffeo_w050", "SwinIR+Diffeo"),
        ("baseline_basicvsr_pp", "BasicVSR++ (12f-Det)"),
        ("basicvsr_pp_diffeo_allpairs_w050", "BasicVSR+++Diffeo"),
        ("baseline_i2sb_nfe4", "I2SB-NFE4 (Pix-Stoch)"),
        ("i2sb_diffeo_w010", "I2SB+Diffeo"),
        ("isoreg_diffeo_w050", "IsoReg+Diffeo (Sub-Det)"),
        ("v2_det_residual", "v2-Det (Haar-Det+L)"),
        ("regflow_full_160k", "RegFlow v1 (Sub-Stoch)"),
        ("v2_selected_seed20261119", "RegFlow v2 (Ours)"),
    ]
    y_b = np.arange(len(arms_2x2))
    h_b = 0.36
    r_e_vals = [float(df_test.loc[k, "E_ratio"]) for k, _ in arms_2x2]
    ef_vals = [min(float(df_test.loc[k, "abs_ef_curve_err_pp"]) / 10.0, 1.30) for k, _ in arms_2x2]
    ax_b.barh(y_b - h_b / 2, r_e_vals, height=h_b, color="#2980b9", label="$r_E$ (target $1.0$)")
    ax_b.barh(y_b + h_b / 2, ef_vals, height=h_b, color="#e74c3c", label="$|\\mathrm{EF\\ err}|/10$ (pp)")
    ax_b.axvline(1.0, color="#2c3e50", linestyle="--", linewidth=0.9)
    ax_b.set_yticks(y_b)
    ax_b.set_yticklabels([lbl for _, lbl in arms_2x2], fontsize=7.2)
    ax_b.invert_yaxis()
    ax_b.set_xlim(0, 1.52)
    ax_b.set_xlabel("Metric Value (I2SB+Diffeo $|\\mathrm{EF\\ err}|=33.9$ pp clipped)")
    ax_b.set_title("(b) 2×2 De-Confounding Factorial Audit (CMRx TEST)", fontweight="bold", loc="left", fontsize=8.8)
    ax_b.legend(loc="lower right", fontsize=7.0, frameon=True)
    ax_b.grid(axis="x", alpha=0.25)

    # Panel C (bottom-left): Controlled Perturbation Evaluator Divergence
    pert = pd.read_csv(ROOT / "final_revision_handoff_v4/diagnostics/evaluator_perturbation_sensitivity_v5.csv")
    ax_c = fig.add_axes([0.07, 0.11, 0.39, 0.36])
    p_labels = [
        "Blur σ=0.5", "Blur σ=1.0", "Damp α=0.75", "Damp α=0.55",
        "IID σ=0.015", "IID σ=0.030", "Grid ε=0.015", "Grid ε=0.030"
    ]
    ratios = pert["ratio_R2_over_R1"].to_numpy(dtype=float)
    colors_c = ["#16a085" if r > 1.0 else "#8e44ad" for r in ratios]
    ypos = np.arange(len(p_labels))
    ax_c.barh(ypos, ratios, color=colors_c, height=0.62, alpha=0.88)
    ax_c.axvline(1.0, color="#222222", linestyle="--", linewidth=1.0)
    ax_c.set_yticks(ypos)
    ax_c.set_yticklabels(p_labels, fontsize=7.5)
    ax_c.invert_yaxis()
    ax_c.set_xlim(0.65, 1.22)
    ax_c.set_xlabel("Sensitivity Ratio $\\mathcal{R}_{\\mathrm{eval2}} / \\mathcal{R}_{\\mathrm{eval1}}$ (>1 penalizes blur more; <1 tolerates texture)")
    ax_c.set_title("(c) Controlled Perturbation Audit of Evaluator Divergence", fontweight="bold", loc="left", fontsize=9.0)
    ax_c.grid(axis="x", alpha=0.25)
    for yi, rv in enumerate(ratios):
        ax_c.text(rv + 0.012, yi, f"{rv:.2f}×", va="center", ha="left", fontsize=7.2)

    # Panel D (bottom-right): Endocardial Normal Gradient Retention -> |PER err| Bridge
    bridge = pd.read_csv(TABLES / "table_edge_sharpness_bridge_v6.csv")
    b_cmrx = bridge[bridge["domain"] == "cmrx_test"].copy()
    ax_d = fig.add_axes([0.55, 0.11, 0.42, 0.36])
    gx = b_cmrx["gradient_retention"].to_numpy(dtype=float)
    py = b_cmrx["abs_PER_err_pct"].to_numpy(dtype=float)
    ax_d.scatter(gx, py, s=34, color="#7f8c8d", alpha=0.72, label="23 Benchmark & Ablation Arms")

    # Fit OLS line on non-bicubic or full 23
    slope, intercept = np.polyfit(gx, py, 1)
    xs_line = np.linspace(gx.min() - 0.01, gx.max() + 0.01, 100)
    ax_d.plot(xs_line, slope * xs_line + intercept, color="#2c3e50", linestyle="--", lw=1.1,
              label="Linear trend ($r = -0.776$ on 23-arm suite)")

    highlights = [
        ("bicubic", "Bicubic", "#7f8c8d", (-22, -11)),
        ("baseline_basicvsr_pp", "BasicVSR++", "#2980b9", (-48, 8)),
        ("regflow_full_160k", "RegFlow-SR v1", "#e67e22", (6, -12)),
        ("v2_selected_seed20261119", "RegFlow-SR v2", "#1e8449", (-58, -13)),
        ("v2_det_residual", "v2 Det. (z=0)", "#c0392b", (-56, 7)),
    ]
    for arm_id, name, col, offset in highlights:
        sub = b_cmrx[b_cmrx["arm"] == arm_id]
        if len(sub):
            xv = float(sub["gradient_retention"].iloc[0])
            yv = float(sub["abs_PER_err_pct"].iloc[0])
            ax_d.scatter([xv], [yv], s=68, color=col, edgecolor="black", linewidth=0.8, zorder=5)
            ax_d.annotate(name, xy=(xv, yv), xytext=offset, textcoords="offset points",
                          fontsize=7.4, fontweight="bold", color=col,
                          arrowprops={"arrowstyle": "-", "color": col, "lw": 0.7})

    ax_d.set_xlabel("Endocardial Normal Image-Gradient Retention (SR / HR)")
    ax_d.set_ylabel("Absolute Peak Ejection Rate Error $|\\mathrm{PER\\ err}|$ (%) $\\downarrow$")
    ax_d.set_title("(d) Physical Bridge: Endocardial Edge Sharpness vs. $|\\mathrm{PER\\ err}|$", fontweight="bold", loc="left", fontsize=9.0)
    ax_d.legend(loc="upper right", frameon=True)
    ax_d.grid(alpha=0.25)

    return verify_and_save(fig, FIG_DIR / "fig2_act1_goodhart_2x2_audit")


def build_fig3_vali_eta_trajectory() -> dict:
    """Fig. 3: Blau-Michaeli Continuous Output Residual Trajectory eta in [0,1] on CMRx VALI."""
    sel_json = json.loads((ROOT / "runs_v6_media/v2_vali_selection.json").read_text())
    cands = pd.DataFrame(sel_json["candidates"])
    vali_df = pd.read_csv(TABLES / "table_cmrx_vali_all_v6.csv").set_index("arm")
    bvsr = vali_df.loc["baseline_basicvsr_pp"]

    fig, axes = plt.subplots(1, 3, figsize=(14.2, 4.4), dpi=300)
    palette = {0.05: "#7f8c8d", 0.15: "#2980b9", 0.30: "#8e44ad", 0.50: "#1e8449"}

    # Panel A: PSNR vs |PER err| across eta for rho=0.85
    ax = axes[0]
    for w, col in palette.items():
        sub = cands[(cands["weight"] == w) & (cands["rho"] == 0.85)].sort_values("eta")
        etas = [0.0] + sub["eta"].tolist()
        psnrs = [float(bvsr["psnr"])] + sub["psnr"].tolist()
        pers = [float(bvsr["abs_PER_err_pct"])] + sub["abs_per"].tolist()
        lw = 2.0 if w == 0.50 else 1.2
        ax.plot(psnrs, pers, marker="o", ms=4.5, lw=lw, color=col, label=f"$\\lambda_{{\\mathrm{{mot}}}}={w:.2f}$")
    sel = sel_json["selected"]
    ax.scatter([sel["psnr"]], [sel["abs_per"]], s=110, marker="*", color="#e74c3c", edgecolor="black", zorder=6,
               label="Locked $\\eta=0.45$ ($w=0.50$)")
    ax.axvline(31.25, color="#c0392b", linestyle="--", lw=1.0, label="VALI PSNR Gate (31.25 dB)")
    ax.set_xlabel("VALI PSNR (dB) $\\uparrow$")
    ax.set_ylabel("VALI $|\\mathrm{PER\\ err}|$ (%) $\\downarrow$")
    ax.set_title("(a) Distortion–Dynamics Curve ($\\eta \\in [0, 1]$)", fontweight="bold")
    ax.legend(loc="lower left", fontsize=7.0, frameon=True)
    ax.grid(alpha=0.25)

    # Panel B: PSNR vs R_eval2 across eta for rho=0.85
    ax = axes[1]
    for w, col in palette.items():
        sub = cands[(cands["weight"] == w) & (cands["rho"] == 0.85)].sort_values("eta")
        psnrs = [float(bvsr["psnr"])] + sub["psnr"].tolist()
        r2s = [float(bvsr["reval2_dvf_epe_roi"])] + sub["reval2"].tolist()
        lw = 2.0 if w == 0.50 else 1.2
        ax.plot(psnrs, r2s, marker="s", ms=4.2, lw=lw, color=col, label=f"$\\lambda_{{\\mathrm{{mot}}}}={w:.2f}$")
    ax.scatter([sel["psnr"]], [sel["reval2"]], s=110, marker="*", color="#e74c3c", edgecolor="black", zorder=6,
               label="Locked $\\eta=0.45$ ($\\mathcal{R}_{\\mathrm{eval2}}=0.558$)")
    ax.axvline(31.25, color="#c0392b", linestyle="--", lw=1.0)
    ax.set_xlabel("VALI PSNR (dB) $\\uparrow$")
    ax.set_ylabel("VALI Independent $\\mathcal{R}_{\\mathrm{eval2}}$ EPE (px) $\\downarrow$")
    ax.set_title("(b) Distortion–Registration Curve ($\\eta \\in [0, 1]$)", fontweight="bold")
    ax.legend(loc="upper left", fontsize=7.0, frameon=True)
    ax.grid(alpha=0.25)

    # Panel C: Continuous eta sweep for selected (w=0.50, rho=0.85)
    ax = axes[2]
    sub50 = cands[(cands["weight"] == 0.50) & (cands["rho"] == 0.85)].sort_values("eta")
    etas = np.array([0.0] + sub50["eta"].tolist())
    ef_curve = np.array([float(bvsr["abs_ef_curve_err_pp"])] + sub50["abs_ef"].tolist())
    loge_curve = np.array([float(bvsr["abs_log_E_ratio"])] + sub50["abs_log_E_ratio"].tolist()) * 5.0
    r2_curve = np.array([float(bvsr["reval2_dvf_epe_roi"])] + sub50["reval2"].tolist()) * 5.0

    ax.plot(etas, ef_curve, marker="o", lw=1.8, color="#2980b9", label="$|\\mathrm{EF\\ err}|$ (pp)")
    ax.plot(etas, loge_curve, marker="^", lw=1.8, color="#8e44ad", label="$5\\times |\\log r_E|$")
    ax.plot(etas, r2_curve, marker="s", lw=1.8, color="#16a085", label="$5\\times \\mathcal{R}_{\\mathrm{eval2}}$ (px)")
    ax.axvline(0.45, color="#e74c3c", linestyle="--", lw=1.2, label="Locked $\\eta = 0.45$")
    ax.set_xlabel("Residual Flow Scaling $\\eta$ in $\\hat{I}(\\eta)=\\hat{I}_{\\mathrm{det}}+\\eta\\Delta\\hat{I}_{\\mathrm{flow}}$")
    ax.set_ylabel("Scaled Error Metric $\\downarrow$")
    ax.set_title("(c) Single-Model Inference Knob ($w=0.50, \\rho=0.85$)", fontweight="bold")
    ax.legend(loc="upper right", fontsize=7.0, frameon=True)
    ax.grid(alpha=0.25)

    fig.tight_layout(pad=1.3)
    return verify_and_save(fig, FIG_DIR / "fig3_vali_eta_trajectory")


def build_fig4_pareto_frontiers() -> dict:
    """Fig. 4: Zero-Overlap Multi-Domain Pareto Frontiers with Clean Numbered Markers & Side Key."""
    df_test = pd.read_csv(TABLES / "table_cmrx_test_all_v6.csv").set_index("arm")
    df_acdc = pd.read_csv(TABLES / "table_acdc20s_all_v6.csv").set_index("arm")
    df_t242 = pd.read_csv(TABLES / "table_test242_all_v6.csv").set_index("arm")

    reps = [
        ("baseline_swinir", "SwinIR (3f Det.)", "#5dade2", "o"),
        ("baseline_mambair", "MambaIR (3f Det.)", "#3498db", "o"),
        ("baseline_stadnet", "STADNet (12f Det.)", "#2874a6", "o"),
        ("baseline_basicvsr", "BasicVSR (12f Det.)", "#1b4f72", "o"),
        ("baseline_basicvsr_pp", "BasicVSR++ (12f Det.)", "#154360", "s"),
        ("baseline_i2sb_nfe4", "I2SB-NFE4 (3f Bridge)", "#8e44ad", "D"),
        ("basicvsr_pp_diffeo_allpairs_w050", "BVSR++ + Diffeo (w=0.5)", "#c0392b", "X"),
        ("swinir_diffeo_w050", "SwinIR + Diffeo (w=0.5)", "#e74c3c", "v"),
        ("isoreg_diffeo_w050", "IsoReg + Diffeo (w=0.5)", "#d35400", "^"),
        ("g0_flow_160k", "Flow-Base (v1 Unconstr.)", "#b7950b", "P"),
        ("tdcons_160k", "TD-cons (v1 Pixel Diff.)", "#7f8c8d", "p"),
        ("regflow_full_160k", "RegFlow-SR v1 (w=0.50)", "#e67e22", "h"),
        ("v2_det_residual", "RegFlow-SR v2 (Det. z=0)", "#16a085", "<"),
        ("v2_selected_seed20261119", "RegFlow-SR v2 (Selected)", "#1e8449", "*"),
    ]

    fig = plt.figure(figsize=(14.4, 7.6), dpi=300)
    panels = [
        ([0.06, 0.56, 0.33, 0.37], df_test, "psnr", "reval2_dvf_epe_roi", "CMRx TEST: PSNR (dB) $\\uparrow$", "$\\mathcal{R}_{\\mathrm{eval2}}$ EPE (px) $\\downarrow$", "(a) CMRx TEST Distortion vs. Indep. Reg."),
        ([0.46, 0.56, 0.33, 0.37], df_test, "psnr", "abs_PER_err_pct", "CMRx TEST: PSNR (dB) $\\uparrow$", "$|\\mathrm{PER\\ err}|$ (%) $\\downarrow$", "(b) CMRx TEST Distortion vs. Peak Ejection"),
        ([0.06, 0.09, 0.33, 0.37], df_acdc, "dice_myo", "abs_PER_err_pct", "Zero-Shot ACDC20s: Dice Myo (%) $\\uparrow$", "$|\\mathrm{PER\\ err}|$ (%) $\\downarrow$", "(c) ACDC20s External Anatomy vs. Dynamics"),
        ([0.46, 0.09, 0.33, 0.37], df_t242, "psnr", "reval2_dvf_epe_roi", "Aortic 4D Flow TEST242: PSNR (dB) $\\uparrow$", "$\\mathcal{R}_{\\mathrm{eval2}}$ EPE (px) $\\downarrow$", "(d) TEST242 Cross-Protocol Generalization"),
    ]

    for rect, df_dom, xcol, ycol, xlab, ylab, title in panels:
        ax = fig.add_axes(rect)
        xs = [float(df_dom.loc[k, xcol]) for k, _, _, _ in reps]
        ys = [float(df_dom.loc[k, ycol]) for k, _, _, _ in reps]
        xpad = (max(xs) - min(xs)) * 0.10
        ypad = (max(ys) - min(ys)) * 0.12
        ax.set_xlim(min(xs) - xpad, max(xs) + xpad)
        ax.set_ylim(min(ys) - ypad, max(ys) + ypad)
        for idx, (k, lbl, col, mk) in enumerate(reps, start=1):
            xv, yv = float(df_dom.loc[k, xcol]), float(df_dom.loc[k, ycol])
            sz = 155 if k == "v2_selected_seed20261119" else 68
            ax.scatter([xv], [yv], s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.65, zorder=4)
        ax.set_xlabel(xlab)
        ax.set_ylabel(ylab)
        ax.set_title(title, fontweight="bold", fontsize=8.8)
        ax.grid(alpha=0.25)

    # Dedicated clean legend column on the right (zero marker/text overlap by construction!)
    ax_leg = fig.add_axes([0.81, 0.09, 0.18, 0.84])
    ax_leg.axis("off")
    ax_leg.text(0.02, 0.98, "Model Paradigm Legend", fontsize=9.0, fontweight="bold", va="top")
    for idx, (k, lbl, col, mk) in enumerate(reps):
        y_pos = 0.91 - idx * 0.062
        sz = 120 if k == "v2_selected_seed20261119" else 55
        ax_leg.scatter([0.07], [y_pos], s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.65, transform=ax_leg.transAxes)
        ax_leg.text(0.16, y_pos, lbl, fontsize=7.6, va="center", ha="left",
                    fontweight="bold" if "v2 (Selected)" in lbl else "normal", transform=ax_leg.transAxes)
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)

    return verify_and_save(fig, FIG_DIR / "fig4_pareto_frontiers_v6")


def build_fig5_qualitative_mmode() -> dict:
    """Fig. 5: End-Systolic Frames, LV/Myo Contours, Temporal M-Mode & ACDC20s Error Maps."""
    cmrx = np.load(FIG_DATA / "cmrx_test_qualitative.npz", allow_pickle=False)
    acdc = np.load(FIG_DATA / "acdc20s_qualitative.npz", allow_pickle=False)

    show = ["HR Reference", "BasicVSR++", "BasicVSR++ + Diffeo (w=0.50)", "I2SB-NFE4", "RegFlow-SR v1", "RegFlow-SR v2"]
    short = ["HR Reference", "BasicVSR++", "BVSR++ + Diffeo", "I2SB-NFE4", "RegFlow-SR v1", "RegFlow-SR v2 (Ours)"]

    c_labels = [str(x) for x in cmrx["labels"]]
    a_labels = [str(x) for x in acdc["labels"]]
    c_es = int(cmrx["es_frame"])
    c_x = int(cmrx["x_position"])
    a_es = int(acdc["es_frame"])
    a_x = int(acdc["x_position"])

    fig, axes = plt.subplots(4, 6, figsize=(14.4, 9.6), dpi=300)

    def crop_bounds(seg_thw, margin=22):
        ys, xs = np.where(np.isin(seg_thw, [1, 2, 3]).any(axis=0))
        if len(ys) == 0:
            return 24, 104, 24, 104
        cy, cx = int(ys.mean()), int(xs.mean())
        half = 38
        y0 = max(0, min(128 - 2 * half, cy - half))
        x0 = max(0, min(128 - 2 * half, cx - half))
        return y0, y0 + 2 * half, x0, x0 + 2 * half

    cy0, cy1, cx0, cx1 = crop_bounds(cmrx["segmentations"][0])
    ay0, ay1, ax_lo, ax_hi = crop_bounds(acdc["segmentations"][0])
    acdc_hr_es = acdc["frames"][a_labels.index("HR Reference"), a_es]

    for col_i, (mname, stitle) in enumerate(zip(show, short)):
        ci = c_labels.index(mname)
        ai = a_labels.index(mname)

        # Row 0: CMRx TEST ES crop + LV/Myo contour + M-mode scanline
        ax0 = axes[0, col_i]
        c_img = cmrx["frames"][ci, c_es, cy0:cy1, cx0:cx1]
        c_seg = cmrx["segmentations"][ci, c_es, cy0:cy1, cx0:cx1]
        ax0.imshow(c_img, cmap="gray", vmin=0.0, vmax=0.95)
        if np.any(c_seg == 3):
            ax0.contour((c_seg == 3).astype(float), levels=[0.5], colors=["#00ffff"], linewidths=1.0)
        if np.any(c_seg == 2):
            ax0.contour(((c_seg == 2) | (c_seg == 3)).astype(float), levels=[0.5], colors=["#ffca28"], linewidths=0.85)
        if cx0 <= c_x < cx1:
            ax0.axvline(c_x - cx0, color="#ff5252", linestyle="--", lw=0.8, alpha=0.8)
        ax0.set_title(stitle, fontsize=8.4, fontweight="bold")
        ax0.set_xticks([])
        ax0.set_yticks([])
        if col_i == 0:
            ax0.set_ylabel("CMRx TEST\nES + Contours", fontsize=8.0, fontweight="bold")

        # Row 1: CMRx TEST Vertical M-mode (y vs frame t) + endocardial trajectories
        ax1 = axes[1, col_i]
        mm_c = cmrx["frames"][ci, :, cy0:cy1, c_x].T
        seg_line_c = cmrx["segmentations"][ci, :, cy0:cy1, c_x]
        ax1.imshow(mm_c, cmap="gray", aspect="auto", vmin=0.0, vmax=0.95, interpolation="nearest")
        T_c = mm_c.shape[1]
        top_c = np.full(T_c, np.nan)
        bot_c = np.full(T_c, np.nan)
        for t in range(T_c):
            ys_lv = np.flatnonzero(seg_line_c[t] == 3)
            if len(ys_lv):
                top_c[t], bot_c[t] = ys_lv[0], ys_lv[-1]
        ax1.plot(np.arange(T_c), top_c, color="#00ffff", lw=1.2)
        ax1.plot(np.arange(T_c), bot_c, color="#ffca28", lw=1.2)
        ax1.set_xticks([0, T_c // 2, T_c - 1])
        ax1.set_yticks([])
        if col_i == 0:
            ax1.set_ylabel("CMRx M-Mode\n($y$ vs. $t$)", fontsize=8.0, fontweight="bold")

        # Row 2: Zero-Shot ACDC20s ES crop + LV/Myo contour
        ax2 = axes[2, col_i]
        a_img = acdc["frames"][ai, a_es, ay0:ay1, ax_lo:ax_hi]
        a_seg = acdc["segmentations"][ai, a_es, ay0:ay1, ax_lo:ax_hi]
        ax2.imshow(a_img, cmap="gray", vmin=0.0, vmax=0.95)
        if np.any(a_seg == 3):
            ax2.contour((a_seg == 3).astype(float), levels=[0.5], colors=["#00ffff"], linewidths=1.0)
        if np.any(a_seg == 2):
            ax2.contour(((a_seg == 2) | (a_seg == 3)).astype(float), levels=[0.5], colors=["#ffca28"], linewidths=0.85)
        ax2.set_xticks([])
        ax2.set_yticks([])
        if col_i == 0:
            ax2.set_ylabel("Zero-Shot ACDC\nES + Contours", fontsize=8.0, fontweight="bold")

        # Row 3: Zero-Shot ACDC20s |SR - HR| Residual Map ([0, 0.18] range matching v5!)
        ax3 = axes[3, col_i]
        err = np.abs(acdc["frames"][ai, a_es, ay0:ay1, ax_lo:ax_hi] - acdc_hr_es[ay0:ay1, ax_lo:ax_hi])
        im_err = ax3.imshow(err, cmap="magma", vmin=0.0, vmax=0.18)
        ax3.set_xticks([])
        ax3.set_yticks([])
        ax3.set_xlabel(f"MAE={err.mean():.3f}", fontsize=7.6)
        if col_i == 0:
            ax3.set_ylabel("ACDC $|\\mathrm{SR}-\\mathrm{HR}|$\n($[0, 0.18]$)", fontsize=8.0, fontweight="bold")

    fig.subplots_adjust(left=0.07, right=0.93, top=0.95, bottom=0.05, wspace=0.08, hspace=0.18)
    cax = fig.add_axes([0.945, 0.06, 0.014, 0.19])
    cb = fig.colorbar(im_err, cax=cax)
    cb.set_label("$|\\mathrm{SR}-\\mathrm{HR}|$", fontsize=7.5)

    return verify_and_save(fig, FIG_DIR / "fig5_qualitative_mmode_contours")


def build_fig6_multicoil_ky4() -> dict:
    """Fig. 6: Native Multi-Coil Complex 1D ky 4x Truncation -> RSS Benchmark."""
    mc = np.load(FIG_DATA / "mc_ky4_qualitative.npz", allow_pickle=False)
    mc_df = pd.read_csv(TABLES / "table_multicoil_ky4_test_v6.csv").set_index("arm")

    fig = plt.figure(figsize=(14.4, 7.2), dpi=300)

    # Top row: 6 ES + M-mode columns for Multi-Coil RSS
    m_labels = [str(x) for x in mc["labels"]]
    m_es = int(mc["es_frame"])
    m_x = int(mc["x_position"])
    ys, xs = np.where(np.isin(mc["segmentations"][0], [2, 3]).any(axis=0))
    cy, cx = (int(ys.mean()), int(xs.mean())) if len(ys) else (64, 64)
    y0 = max(0, min(52, cy - 38))
    x0 = max(0, min(52, cx - 38))

    short_mc = ["HR RSS", "Zero-Filled RSS", "BasicVSR++", "BVSR++ + Diffeo", "RegFlow-SR v1", "RegFlow-SR v2"]
    for idx, (mname, stitle) in enumerate(zip(m_labels, short_mc)):
        ax_top = fig.add_axes([0.05 + idx * 0.155, 0.68, 0.14, 0.24])
        img = mc["frames"][idx, m_es, y0:y0+76, x0:x0+76]
        seg = mc["segmentations"][idx, m_es, y0:y0+76, x0:x0+76]
        ax_top.imshow(img, cmap="gray", vmin=0.0, vmax=0.95)
        if np.any(seg == 3):
            ax_top.contour((seg == 3).astype(float), levels=[0.5], colors=["#00ffff"], linewidths=1.0)
        ax_top.set_title(stitle, fontsize=8.2, fontweight="bold")
        ax_top.set_xticks([])
        ax_top.set_yticks([])
        if idx == 0:
            ax_top.set_ylabel("Multi-Coil ES", fontsize=8.0, fontweight="bold")

        ax_mid = fig.add_axes([0.05 + idx * 0.155, 0.48, 0.14, 0.17])
        mm = mc["frames"][idx, :, y0:y0+76, m_x].T
        sline = mc["segmentations"][idx, :, y0:y0+76, m_x]
        ax_mid.imshow(mm, cmap="gray", aspect="auto", vmin=0.0, vmax=0.95, interpolation="nearest")
        T_m = mm.shape[1]
        top_m = np.full(T_m, np.nan)
        bot_m = np.full(T_m, np.nan)
        for t in range(T_m):
            ylv = np.flatnonzero(sline[t] == 3)
            if len(ylv):
                top_m[t], bot_m[t] = ylv[0], ylv[-1]
        ax_mid.plot(np.arange(T_m), top_m, color="#00ffff", lw=1.1)
        ax_mid.plot(np.arange(T_m), bot_m, color="#ffca28", lw=1.1)
        ax_mid.set_xticks([0, T_m - 1])
        ax_mid.set_yticks([])
        if idx == 0:
            ax_mid.set_ylabel("M-Mode ($y,t$)", fontsize=8.0, fontweight="bold")

    fig.text(0.05, 0.96, "(a) Native Multi-Coil Complex $1\\mathrm{D}\\ k_y$ ($4\\times$ Center Phase-Encoding $\\to$ Multi-Coil RSS) Reconstructions",
             fontsize=9.2, fontweight="bold")

    # Bottom panels: Quantitative Multi-Coil Trade-Offs (excluding low-PSNR image-space Bicubic 25.71 dB)
    mc_plot_arms = [
        ("zf", "Zero-Filled RSS", "#7f8c8d", "o"),
        ("swinir", "SwinIR", "#5dade2", "o"),
        ("basicvsr_pp", "BasicVSR++", "#154360", "s"),
        ("basicvsr_pp_w010", "BVSR++ + Diffeo (0.10)", "#e74c3c", "v"),
        ("basicvsr_pp_w050", "BVSR++ + Diffeo (0.50)", "#922b21", "X"),
        ("i2sb", "I2SB-NFE4", "#8e44ad", "D"),
        ("flow_base", "Flow-Base (v1)", "#b7950b", "P"),
        ("regflow_v1", "RegFlow-SR v1", "#e67e22", "h"),
        ("regflow_v2", "RegFlow-SR v2 (Ours)", "#1e8449", "*"),
    ]

    ax_bl = fig.add_axes([0.07, 0.08, 0.34, 0.32])
    ax_br = fig.add_axes([0.48, 0.08, 0.34, 0.32])
    for k, lbl, col, mk in mc_plot_arms:
        ps = float(mc_df.loc[k, "psnr"])
        r2 = float(mc_df.loc[k, "reval2_dvf_epe_roi"])
        per = float(mc_df.loc[k, "abs_PER_err_pct"])
        sz = 150 if k == "regflow_v2" else 68
        ax_bl.scatter([ps], [r2], s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.65, zorder=4)
        ax_br.scatter([ps], [per], s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.65, zorder=4)

    ax_bl.set_xlabel("Multi-Coil TEST PSNR (dB) $\\uparrow$  (Bicubic: 25.71 dB off-axis)")
    ax_bl.set_ylabel("Multi-Coil $\\mathcal{R}_{\\mathrm{eval2}}$ EPE (px) $\\downarrow$")
    ax_bl.set_title("(b) Multi-Coil PSNR vs. $\\mathcal{R}_{\\mathrm{eval2}}$", fontweight="bold", fontsize=8.8)
    ax_bl.grid(alpha=0.25)

    ax_br.set_xlabel("Multi-Coil TEST PSNR (dB) $\\uparrow$")
    ax_br.set_ylabel("Multi-Coil $|\\mathrm{PER\\ err}|$ (%) $\\downarrow$")
    ax_br.set_title("(c) Multi-Coil PSNR vs. $|\\mathrm{PER\\ err}|$", fontweight="bold", fontsize=8.8)
    ax_br.grid(alpha=0.25)

    ax_leg = fig.add_axes([0.835, 0.07, 0.155, 0.34])
    ax_leg.set_xlim(0, 1)
    ax_leg.set_ylim(0, 1)
    ax_leg.axis("off")
    ax_leg.text(0.02, 0.98, "Multi-Coil Arms", fontsize=8.4, fontweight="bold", va="top", transform=ax_leg.transAxes)
    for i, (k, lbl, col, mk) in enumerate(mc_plot_arms):
        yp = 0.88 - i * 0.095
        sz = 110 if k == "regflow_v2" else 52
        ax_leg.scatter([0.07], [yp], s=sz, color=col, marker=mk, edgecolor="black", linewidth=0.65, transform=ax_leg.transAxes)
        ax_leg.text(0.17, yp, lbl, fontsize=7.3, va="center", fontweight="bold" if k == "regflow_v2" else "normal", transform=ax_leg.transAxes)

    return verify_and_save(fig, FIG_DIR / "fig6_multicoil_ky4_results")


def build_fig7_ablations_and_k8() -> dict:
    """Fig. 7: Surgical RegFlow-SR v2 Ablation Audit & Unified ACDC20s K=8 Uncertainty Calibration."""
    ab_df = pd.read_csv(TABLES / "table_v2_ablations_v6.csv")
    k8_df = pd.read_csv(TABLES / "table_k8_uncertainty_unified_v6.csv")

    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.5), dpi=300)

    order = [
        ("v2_selected_seed20261119", "Full RegFlow-SR v2", "#1e8449"),
        ("v2_open_hh", "Open HH Subband", "#2980b9"),
        ("v2_iid_noise", "IID Noise (ρ=0)", "#8e44ad"),
        ("v2_flow_only", "w/o L_mot (λ=0)", "#e67e22"),
        ("v2_det_residual", "Det. Residual (z=0)", "#16a085"),
        ("v2_no_stop_grad", "w/o Stop-Grad", "#c0392b"),
    ]

    # Panel A: CMRx TEST Ablation (PSNR & R_eval2)
    ax0 = axes[0]
    t_sub = ab_df[ab_df["domain"] == "test"].set_index("arm")
    y = np.arange(len(order))
    psnrs = [float(t_sub.loc[k, "psnr"]) for k, _, _ in order]
    cols = [c for _, _, c in order]
    ax0.barh(y, psnrs, color=cols, height=0.60, alpha=0.88)
    ax0.set_yticks(y)
    ax0.set_yticklabels([lbl for _, lbl, _ in order], fontsize=7.8)
    ax0.invert_yaxis()
    ax0.set_xlim(23.5, 34.4)
    ax0.set_xlabel("CMRx TEST PSNR (dB) $\\uparrow$  [Text: $\\mathcal{R}_{\\mathrm{eval2}}$ EPE]")
    ax0.set_title("(a) CMRx TEST Surgical Ablations", fontweight="bold")
    ax0.grid(axis="x", alpha=0.25)
    for yi, (k, _, _) in enumerate(order):
        r2v = float(t_sub.loc[k, "reval2_dvf_epe_roi"])
        ax0.text(psnrs[yi] + 0.12, yi, f"{psnrs[yi]:.2f} ({r2v:.3f})", va="center", fontsize=7.1)

    # Panel B: Zero-Shot ACDC20s Ablation (Dice Myo & |PER err|)
    ax1 = axes[1]
    a_sub = ab_df[ab_df["domain"] == "acdc20s"].set_index("arm")
    dices = [float(a_sub.loc[k, "dice_myo"]) for k, _, _ in order]
    ax1.barh(y, dices, color=cols, height=0.60, alpha=0.88)
    ax1.set_yticks(y)
    ax1.set_yticklabels(["" for _ in order])
    ax1.invert_yaxis()
    ax1.set_xlim(66.0, 84.8)
    ax1.set_xlabel("ACDC20s Dice Myo (%) $\\uparrow$  [Text: $|\\mathrm{PER\\ err}|$ %]")
    ax1.set_title("(b) Zero-Shot ACDC20s Ablations", fontweight="bold")
    ax1.grid(axis="x", alpha=0.25)
    for yi, (k, _, _) in enumerate(order):
        perv = float(a_sub.loc[k, "abs_PER_err_pct"])
        ax1.text(dices[yi] + 0.22, yi, f"{dices[yi]:.1f}% ({perv:.1f}%)", va="center", fontsize=7.1)

    # Panel C: Unified Stratified ACDC20s K=8 Uncertainty Spearman rho [95% CI]
    ax2 = axes[2]
    k8_acdc = k8_df[(k8_df["domain"] == "acdc20s") & (k8_df["method"].isin([
        "I2SB-NFE4", "Flow-Base", "TD-cons", "RegFlow-SR v1", "RegFlow-SR v2 (sel.)"
    ]))].copy()
    yk = np.arange(len(k8_acdc))
    h = 0.34
    rho_pix = k8_acdc["rho_pix_mae"].to_numpy(dtype=float)
    rho_td = k8_acdc["rho_td_tdmae"].to_numpy(dtype=float)
    ax2.barh(yk - h / 2, rho_pix, height=h, color="#2980b9", label="$\\rho(\\sigma_{\\mathrm{pix}}, \\mathrm{MAE})$")
    ax2.barh(yk + h / 2, rho_td, height=h, color="#1e8449", label="$\\rho(\\sigma_{\\mathrm{td}}, \\mathrm{tdMAE})$")
    ax2.axvline(0.0, color="#222222", linestyle="--", lw=0.9)
    ax2.set_yticks(yk)
    ax2.set_yticklabels(k8_acdc["method"].tolist(), fontsize=7.6)
    ax2.invert_yaxis()
    ax2.set_xlim(-0.15, 0.82)
    ax2.set_xlabel("Spearman Rank Correlation $\\rho$ ($K=8$, ACDC20s)")
    ax2.set_title("(c) External $K=8$ Dispersion Calibration", fontweight="bold")
    ax2.legend(loc="lower right", fontsize=7.0, frameon=True)
    ax2.grid(axis="x", alpha=0.25)

    fig.tight_layout(pad=1.2)
    return verify_and_save(fig, FIG_DIR / "fig7_v2_ablations_and_k8")


def build_supplementary_checked_plots() -> list[dict]:
    """Also invoke plot_v6_pareto_checked.py and plot_v6_mmode.py for supplementary full-arm figures."""
    recs = []
    for dom, xcol, ycol, out_name, title in (
        ("test", "psnr", "reval2_dvf_epe_roi", "supp_pareto_cmrx_test", "CMRx TEST All-Arm PSNR vs R_eval2"),
        ("acdc20s", "dice_myo", "abs_PER_err_pct", "supp_pareto_acdc20s", "ACDC20s All-Arm Dice Myo vs |PER err|"),
        ("test242", "psnr", "reval2_dvf_epe_roi", "supp_pareto_test242", "TEST242 All-Arm PSNR vs R_eval2"),
        ("mc_test", "psnr", "reval2_dvf_epe_roi", "supp_pareto_mc_test", "Multi-Coil 1D ky All-Arm PSNR vs R_eval2"),
    ):
        csv_in = TABLES / {
            "test": "table_cmrx_test_all_v6.csv",
            "acdc20s": "table_acdc20s_all_v6.csv",
            "test242": "table_test242_all_v6.csv",
            "mc_test": "table_multicoil_ky4_test_v6.csv",
        }[dom]
        # Filter out non-sr reference rows with NaN metrics
        df = pd.read_csv(csv_in)
        df = df[df[xcol].notna() & df[ycol].notna()].copy()
        clean_csv = FIG_DATA / f"pareto_input_{out_name}.csv"
        df.to_csv(clean_csv, index=False, float_format="%.17g")
        prefix = FIG_DIR / out_name
        for ext in (".pdf", ".png", ".collision.json"):
            if prefix.with_suffix(ext).exists():
                prefix.with_suffix(ext).unlink()
        subprocess.run([
            PY, str(ROOT / "scripts/plot_v6_pareto_checked.py"),
            "--csv", str(clean_csv), "--x", xcol, "--y", ycol, "--label", "formal_name",
            "--out-prefix", str(prefix), "--title", title
        ], cwd=ROOT, check=True)
        recs.append({
            "name": out_name,
            "pdf": str(prefix.with_suffix(".pdf").relative_to(ROOT)),
            "png": str(prefix.with_suffix(".png").relative_to(ROOT)),
            "overlaps": json.loads(prefix.with_suffix(".collision.json").read_text())["overlaps"],
            "pdf_sha256": sha256_file(prefix.with_suffix(".pdf")),
            "png_sha256": sha256_file(prefix.with_suffix(".png")),
        })

    # Supplementary dedicated M-mode via plot_v6_mmode.py
    mm_prefix = FIG_DIR / "supp_mmode_cmrx_test"
    for ext in (".pdf", ".png", ".collision.json"):
        if mm_prefix.with_suffix(ext).exists():
            mm_prefix.with_suffix(ext).unlink()
    # Build 5-panel subset NPZ with short labels so titles never collide
    with np.load(FIG_DATA / "cmrx_test_qualitative.npz", allow_pickle=False) as d:
        lbls = [str(x) for x in d["labels"]]
        keep = [lbls.index(k) for k in ("HR Reference", "BasicVSR++", "BasicVSR++ + Diffeo (w=0.50)", "RegFlow-SR v1", "RegFlow-SR v2")]
        sub_npz = FIG_DATA / "cmrx_mmode_5panel.npz"
        np.savez_compressed(
            sub_npz,
            frames=d["frames"][keep],
            segmentations=d["segmentations"][keep],
            labels=np.array(["HR Ref.", "BasicVSR++", "BVSR+++Diffeo", "RegFlow v1", "RegFlow v2"]),
            x_position=d["x_position"],
        )
    subprocess.run([
        PY, str(ROOT / "scripts/plot_v6_mmode.py"),
        "--input", str(sub_npz), "--out-prefix", str(mm_prefix)
    ], cwd=ROOT, check=True)
    recs.append({
        "name": "supp_mmode_cmrx_test",
        "pdf": str(mm_prefix.with_suffix(".pdf").relative_to(ROOT)),
        "png": str(mm_prefix.with_suffix(".png").relative_to(ROOT)),
        "overlaps": json.loads(mm_prefix.with_suffix(".collision.json").read_text())["overlaps"],
        "input_npz_sha256": sha256_file(sub_npz),
        "pdf_sha256": sha256_file(mm_prefix.with_suffix(".pdf")),
        "png_sha256": sha256_file(mm_prefix.with_suffix(".png")),
    })
    return recs


def main() -> None:
    if FIG_DIR.exists():
        shutil.rmtree(FIG_DIR)
    FIG_DIR.mkdir(parents=True, exist_ok=True)

    records = [
        build_fig1_architecture(),
        build_fig2_act1_audit(),
        build_fig3_vali_eta_trajectory(),
        build_fig4_pareto_frontiers(),
        build_fig5_qualitative_mmode(),
        build_fig6_multicoil_ky4(),
        build_fig7_ablations_and_k8(),
    ]
    records.extend(build_supplementary_checked_plots())

    total_overlaps = sum(int(r["overlaps"]) for r in records)
    report = {
        "overlaps": total_overlaps,
        "all_required_figures_checked": True,
        "saved_pngs_verified": True,
        "n_figures": len(records),
        "figures": records,
    }
    out_manifest = HANDOFF / "manifests" / "figure_collision_check.json"
    out_manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Generated {len(records)} figures with {total_overlaps} overlaps -> {out_manifest}")


if __name__ == "__main__":
    main()
