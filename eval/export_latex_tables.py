#!/usr/bin/env python3
"""Export clean MICCAI booktabs LaTeX tables from eval_cine_suite / eval_acdc_suite summary.json files."""

from __future__ import annotations

import argparse
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from eval.plot_pareto_front import extract_metric, load_summaries


@dataclass(frozen=True)
class ColumnSpec:
    key: str
    header: str
    fmt: str
    direction: str  # "max", "min", "target1", "abs_min", "none"
    fallbacks: tuple[str, ...] = ()


CMRX_BASE_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("psnr", r"PSNR $\uparrow$", ".2f", "max"),
    ColumnSpec("ssim", r"SSIM $\uparrow$", ".4f", "max"),
    ColumnSpec("td_mae", r"tdMAE $\downarrow$", ".4f", "min"),
    ColumnSpec("E_ratio", r"$r_E$ ($\to 1$)", ".3f", "target1"),
    ColumnSpec("abs_log_E_ratio", r"$|\log r_E| \downarrow$", ".3f", "min"),
    ColumnSpec("S2_ratio", r"$S_2$ ($\to 1$)", ".3f", "target1"),
    ColumnSpec("dvf_epe_roi", r"DVF-EPE $\downarrow$", ".3f", "min", fallbacks=("dvf_epe",)),
    ColumnSpec("jac_mae_roi", r"Jac-MAE $\downarrow$", ".3f", "min", fallbacks=("jac_mae",)),
    ColumnSpec("strain_rad_mae", r"StrainRad $\downarrow$", ".3f", "min"),
    ColumnSpec("strain_circ_mae", r"StrainCirc $\downarrow$", ".3f", "min"),
)

EXT_FLOW_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("ext_dvf_epe_roi", r"ext-DVF-EPE $\downarrow$", ".3f", "min", fallbacks=("ext_dvf_epe",)),
    ColumnSpec("ext_strain_rad_mae", r"ext-StrainRad $\downarrow$", ".3f", "min"),
    ColumnSpec("reval_dvf_epe_roi", r"$R_{eval}$ EPE $\downarrow$", ".3f", "min"),
    ColumnSpec("reval_strain_rad_mae", r"$R_{eval}$ StrainRad $\downarrow$", ".3f", "min"),
    ColumnSpec("tvl1_dvf_epe_roi", r"TV-L1 EPE $\downarrow$", ".3f", "min"),
    ColumnSpec("tvl1_strain_rad_mae", r"TV-L1 StrainRad $\downarrow$", ".3f", "min"),
    ColumnSpec("radial_vel_mae", r"Radius velocity MAE $\downarrow$", ".3f", "min"),
    ColumnSpec("fac_curve_mae", r"FAC curve MAE $\downarrow$", ".3f", "min"),
)

CMRX_CARDIAC_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("signed_PER_err_pct", r"PER err (\%)", ".2f", "none"),
    ColumnSpec("signed_ef_curve_err_pp", r"EF err (pp)", ".2f", "none"),
    ColumnSpec("abs_PER_err_pct", r"$|\mathrm{PER\ err}|$ (\%) $\downarrow$", ".2f", "min"),
    ColumnSpec("abs_ef_curve_err_pp", r"$|\mathrm{EF\ err}|$ (pp) $\downarrow$", ".2f", "min"),
    ColumnSpec("dt_ES_frames", r"$\Delta t_{\mathrm{ES}} \downarrow$", ".2f", "min"),
    ColumnSpec("vol_jerk_pct_sr", r"VolJerk (\%)", ".2f", "none"),
)

ACDC_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("dice_lv", r"Dice LV $\uparrow$", ".2f", "max"),
    ColumnSpec("dice_myo", r"Dice Myo $\uparrow$", ".2f", "max"),
    ColumnSpec("abs_lvef_err_vs_gt_pp", r"$|\mathrm{LVEF\ err}|$ (pp) $\downarrow$", ".2f", "min"),
    ColumnSpec("lvef_err_vs_gt_pp", r"LVEF err (pp)", ".2f", "none"),
    ColumnSpec("signed_PER_err_pct", r"PER err (\%)", ".2f", "none"),
    ColumnSpec("signed_ef_curve_err_pp", r"EF err (pp)", ".2f", "none"),
    ColumnSpec("abs_PER_err_pct", r"$|\mathrm{PER\ err}|$ (\%) $\downarrow$", ".2f", "min"),
    ColumnSpec("dt_ES_frames", r"$\Delta t_{\mathrm{ES}} \downarrow$", ".2f", "min"),
    ColumnSpec("vol_jerk_pct_sr", r"VolJerk (\%)", ".2f", "none"),
    ColumnSpec("psnr", r"PSNR $\uparrow$", ".2f", "max"),
    ColumnSpec("ssim", r"SSIM $\uparrow$", ".4f", "max"),
    ColumnSpec("abs_log_E_ratio", r"$|\log r_E| \downarrow$", ".3f", "min"),
    ColumnSpec("dvf_epe_roi", r"DVF-EPE $\downarrow$", ".3f", "min", fallbacks=("dvf_epe",)),
    ColumnSpec("strain_rad_mae", r"StrainRad $\downarrow$", ".3f", "min"),
    ColumnSpec("strain_circ_mae", r"StrainCirc $\downarrow$", ".3f", "min"),
)

ABLATION_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("psnr", r"PSNR $\uparrow$", ".2f", "max"),
    ColumnSpec("ssim", r"SSIM $\uparrow$", ".4f", "max"),
    ColumnSpec("E_ratio", r"$r_E$ ($\to 1$)", ".3f", "target1"),
    ColumnSpec("abs_log_E_ratio", r"$|\log r_E| \downarrow$", ".3f", "min"),
    ColumnSpec("S2_ratio", r"$S_2$ ($\to 1$)", ".3f", "target1"),
    ColumnSpec("dvf_epe_roi", r"DVF-EPE $\downarrow$", ".3f", "min", fallbacks=("dvf_epe",)),
    ColumnSpec("jac_mae_roi", r"Jac-MAE $\downarrow$", ".3f", "min", fallbacks=("jac_mae",)),
    ColumnSpec("strain_rad_mae", r"StrainRad $\downarrow$", ".3f", "min"),
    ColumnSpec("strain_circ_mae", r"StrainCirc $\downarrow$", ".3f", "min"),
    ColumnSpec("abs_PER_err_pct", r"$|\mathrm{PER\ err}|$ (\%) $\downarrow$", ".2f", "min"),
)

DEFAULT_EXCLUDE_RANK = {"hr", "hr_reference", "hr-ref", "oracle", "gt"}

COMPACT_COLUMNS: tuple[ColumnSpec, ...] = (
    ColumnSpec("psnr", r"PSNR $\uparrow$", ".2f", "max"),
    ColumnSpec("E_ratio", r"$r_E$", ".3f", "target1"),
    ColumnSpec("abs_log_E_ratio", r"$|\log r_E|$", ".3f", "min"),
    ColumnSpec("dvf_epe_roi", r"$R_{HR}$ EPE", ".3f", "min"),
    ColumnSpec("reval_dvf_epe_roi", r"$R_{eval}$ EPE", ".3f", "min"),
    ColumnSpec("tvl1_dvf_epe_roi", r"TV-L1 EPE", ".3f", "min"),
    ColumnSpec("ext_dvf_epe_roi", r"FB EPE", ".3f", "min"),
    ColumnSpec("strain_rad_mae", r"StrainRad", ".3f", "min"),
    ColumnSpec("abs_PER_err_pct", r"$|\mathrm{PER\ err}|$", ".2f", "min"),
    ColumnSpec("abs_ef_curve_err_pp", r"$|\mathrm{EF\ err}|$", ".2f", "min"),
)


def escape_latex(text: str) -> str:
    """Escape LaTeX special characters in plain method/label strings."""
    replacements = {
        "\\": r"\textbackslash{}",
        "&": r"\&",
        "%": r"\%",
        "$": r"\$",
        "#": r"\#",
        "_": r"\_",
        "{": r"\{",
        "}": r"\}",
        "~": r"\textasciitilde{}",
        "^": r"\textasciicircum{}",
    }
    return "".join(replacements.get(ch, ch) for ch in text)


def _rank_score(val: float, direction: str) -> float | None:
    if not math.isfinite(val) or direction == "none":
        return None
    if direction == "max":
        return -val
    if direction == "min":
        return val
    if direction == "target1":
        return abs(val - 1.0)
    if direction == "abs_min":
        return abs(val)
    raise ValueError(f"Unknown direction {direction!r}")


def select_columns(summaries: Sequence[dict[str, Any]], suite: str = "auto") -> list[ColumnSpec]:
    """Select an appropriate ordered list of columns for the given suite and summaries."""
    has_ext = any(
        math.isfinite(extract_metric(s, ec.key, ec.fallbacks))
        for s in summaries
        for ec in EXT_FLOW_COLUMNS
    )
    if suite == "acdc":
        cols = list(ACDC_COLUMNS)
        if has_ext:
            cols.extend(EXT_FLOW_COLUMNS)
        return cols
    if suite == "ablation":
        cols = list(ABLATION_COLUMNS)
        if has_ext:
            cols.extend(EXT_FLOW_COLUMNS)
        has_per = any(math.isfinite(extract_metric(s, "abs_PER_err_pct")) for s in summaries)
        return cols if has_per else [c for c in cols if c.key != "abs_PER_err_pct"]
    if suite == "cmrx":
        cols = list(CMRX_BASE_COLUMNS)
        if has_ext:
            cols.extend(EXT_FLOW_COLUMNS)
        has_cardiac = any(
            math.isfinite(extract_metric(s, ck.key, ck.fallbacks))
            for s in summaries
            for ck in CMRX_CARDIAC_COLUMNS
        )
        if has_cardiac:
            cols.extend(CMRX_CARDIAC_COLUMNS)
        return cols
    if suite != "auto":
        raise ValueError(f"Unsupported suite {suite!r}")

    is_acdc = any(
        math.isfinite(extract_metric(s, k))
        for s in summaries
        for k in ("dice_lv", "dice_myo", "abs_lvef_err_vs_gt_pp")
    )
    return select_columns(summaries, "acdc" if is_acdc else "cmrx")


def format_latex_table(
    summaries: Sequence[dict[str, Any]],
    *,
    suite: str = "auto",
    caption: str = "Quantitative comparison of static, motion-fidelity, and cardiac function metrics.",
    label: str = "tab:results",
    highlight: bool = True,
    resizebox: bool = True,
    tabular_only: bool = False,
    exclude_rank: Sequence[str] | None = None,
    compact: bool = False,
) -> str:
    """Format loaded summary dicts into a clean MICCAI booktabs LaTeX table string."""
    if not summaries:
        raise ValueError("At least one summary is required to export a LaTeX table")

    cols = ([c for c in COMPACT_COLUMNS if any(math.isfinite(extract_metric(s, c.key, c.fallbacks)) for s in summaries)]
            if compact else select_columns(summaries, suite=suite))
    excluded = set(DEFAULT_EXCLUDE_RANK)
    if exclude_rank:
        excluded.update(x.strip().lower() for x in exclude_rank)

    # Extract matrix of numeric values
    values: list[list[float]] = [
        [extract_metric(entry, col.key, col.fallbacks) for col in cols] for entry in summaries
    ]

    # Determine best and second-best row indices per column
    best_rows: list[set[int]] = [set() for _ in cols]
    second_rows: list[set[int]] = [set() for _ in cols]
    if highlight:
        for col_idx, col in enumerate(cols):
            scored: list[tuple[float, int]] = []
            for row_idx, entry in enumerate(summaries):
                if entry["label"].strip().lower() in excluded:
                    continue
                sc = _rank_score(values[row_idx][col_idx], col.direction)
                if sc is not None:
                    scored.append((sc, row_idx))
            if not scored:
                continue
            scored.sort(key=lambda x: x[0])
            best_sc = scored[0][0]
            second_sc: float | None = None
            for sc, _ in scored:
                if sc > best_sc + 1e-9:
                    second_sc = sc
                    break
            for sc, r_idx in scored:
                if abs(sc - best_sc) <= 1e-9:
                    best_rows[col_idx].add(r_idx)
                elif second_sc is not None and abs(sc - second_sc) <= 1e-9:
                    second_rows[col_idx].add(r_idx)

    col_align = "l" + "c" * len(cols)
    lines: list[str] = []
    if not tabular_only:
        lines.append(r"% Requires \usepackage{booktabs}" + (r" and \usepackage{graphicx}" if resizebox else ""))
        lines.append(r"\begin{table}[t]")
        lines.append(r"\centering")
        lines.append(rf"\caption{{{caption}}}")
        lines.append(rf"\label{{{label}}}")
        if resizebox:
            lines.append(r"\resizebox{\textwidth}{!}{%")

    lines.append(rf"\begin{{tabular}}{{{col_align}}}")
    lines.append(r"\toprule")
    headers = ["Method"] + [col.header for col in cols]
    lines.append(" & ".join(headers) + r" \\")
    lines.append(r"\midrule")

    for row_idx, entry in enumerate(summaries):
        row_cells = [escape_latex(entry["label"])]
        for col_idx, col in enumerate(cols):
            v = values[row_idx][col_idx]
            if not math.isfinite(v):
                row_cells.append("--")
                continue
            cell = format(v, col.fmt)
            if highlight:
                if row_idx in best_rows[col_idx]:
                    cell = rf"\textbf{{{cell}}}"
                elif row_idx in second_rows[col_idx]:
                    cell = rf"\underline{{{cell}}}"
            row_cells.append(cell)
        lines.append(" & ".join(row_cells) + r" \\")

    lines.append(r"\bottomrule")
    lines.append(r"\end{tabular}")

    if not tabular_only:
        if resizebox:
            lines.append(r"}")
        lines.append(r"\end{table}")

    return "\n".join(lines) + "\n"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Export MICCAI booktabs LaTeX table from summary.json files")
    p.add_argument("summaries", nargs="+", help="Paths to summary.json files")
    p.add_argument("--labels", nargs="+", default=None, help="Optional display labels matching summary paths")
    p.add_argument("--suite", default="auto", choices=["auto", "cmrx", "acdc", "ablation"])
    p.add_argument(
        "--caption",
        default="Quantitative comparison of static fidelity, diffeomorphic motion consistency, and cardiac function.",
    )
    p.add_argument("--label", default="tab:regflow_results", help="LaTeX \\label{...}")
    p.add_argument("--out", default=None, help="Optional output .tex file path")
    p.add_argument("--no-highlight", action="store_true", help="Disable bold/underline for best/second-best")
    p.add_argument("--no-resizebox", action="store_true", help="Omit \\resizebox{\\textwidth}{!}{...}")
    p.add_argument("--tabular-only", action="store_true", help="Emit only \\begin{tabular}...\\end{tabular}")
    p.add_argument("--short-labels", action="store_true", help="Use concise publication method names")
    p.add_argument("--compact", action="store_true", help="Export available core metrics without automatic scaling")
    p.add_argument("--exclude-rank", nargs="*", default=None, help="Labels excluded from best/2nd-best ranking")
    return p


def main(argv: Sequence[str] | None = None) -> str:
    args = build_parser().parse_args(argv)
    summaries = load_summaries(args.summaries, labels=args.labels, short_labels=args.short_labels)
    tex = format_latex_table(
        summaries,
        suite=args.suite,
        caption=args.caption,
        label=args.label,
        highlight=not args.no_highlight,
        resizebox=not (args.no_resizebox or args.compact),
        tabular_only=args.tabular_only,
        exclude_rank=args.exclude_rank,
        compact=args.compact,
    )
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(tex)
    print(tex, end="")
    return tex


if __name__ == "__main__":
    main()
