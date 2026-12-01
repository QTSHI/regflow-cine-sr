#!/usr/bin/env python3
"""Collect completed revision experiments into machine-readable comparison tables."""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from eval.compute_paper_stats import compute_and_export_stats
from eval.export_latex_tables import format_latex_table
from scripts.run_remaining_evaluations import arms, task_command


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    output = ROOT / "paper_tables/revision_results"
    output.mkdir(parents=True, exist_ok=True)
    manifest = {"cohort": "ACDC_TEST20_STRATIFIED", "domains": {}, "flow_inference_steps": 1,
                "notes": ["Patient-equal means; TEST242 uses case clusters.",
                          "R_eval was selected using VALI and never used for SR training.",
                          "Flow and RegFlow use one inference step; separate earlier four-step runs are excluded.",
                          "TEST242 is aortic 4D-flow MRI; cardiac volume metrics are not computed."]}
    for domain in ("acdc20s", "test", "test242", "vali"):
        runs = [task_command(domain, arm)[0] for arm in arms()]
        if any(not (run / "summary.json").is_file() for run in runs):
            raise FileNotFoundError(f"Incomplete independent evaluation for {domain}")
        rows = []
        summaries = []
        for run, arm in zip(runs, arms()):
            summary = json.loads((run / "summary.json").read_text())
            summary["label"] = arm[0]
            summaries.append(summary)
            row = {"method": summary["label"], "n_cines": summary.get("n_cines"),
                   "n_patients": summary.get("n_patients"), "source": str(run)}
            row.update(summary.get("patient_mean", {}))
            row.update(summary.get("cardiac_volume_mean", {}))
            rows.append(row)
        if domain == "acdc20s":
            run = ROOT / "runs/eval_acdc20s_hr_ref"
            summary = json.loads((run / "summary.json").read_text())
            summaries.append(summary)
            row = {"method": summary["label"], "n_cines": summary.get("n_cines"),
                   "n_patients": summary.get("n_patients"), "source": str(run)}
            row.update(summary.get("patient_mean", {}))
            rows.append(row)
        write_csv(output / f"{domain}_patient_means.csv", rows)
        suite = "acdc" if domain == "acdc20s" else "cmrx"
        (output / f"{domain}_compact.tex").write_text(format_latex_table(summaries, suite=suite, compact=True, resizebox=False))
        (output / f"{domain}_full.tex").write_text(format_latex_table(summaries, suite=suite))
        compute_and_export_stats(runs, labels=[summary["label"] for summary in summaries[:len(runs)]], ref="regflow_full_160k",
                                 domain="acdc" if domain == "acdc20s" else "test242" if domain == "test242" else "cmrx",
                                 B=10000, out_dir=output, prefix=f"{domain}_stats", dedup_families=True)
        manifest["domains"][domain] = {"n_arms": len(rows), "table": f"{domain}_patient_means.csv",
                                        "stats": f"{domain}_stats.json"}
    blur_path = ROOT / "paper_tables/farneback_blur_cmrx_test_nfe1.csv"
    if blur_path.is_file():
        with blur_path.open(newline="") as stream:
            rows = list(csv.DictReader(stream))
        blur_summary = []
        for sigma in sorted({float(row["sigma_px"]) for row in rows}):
            patients = {}
            for row in rows:
                if float(row["sigma_px"]) == sigma and math.isfinite(float(row["ext_dvf_epe_roi"])):
                    patients.setdefault(row["name"].split("_")[0], []).append(float(row["ext_dvf_epe_roi"]))
            values = [np.mean(v) for v in patients.values()]
            blur_summary.append({"sigma_px": sigma, "n_patients": len(values), "patient_mean_ext_dvf_epe_roi": float(np.mean(values))})
        write_csv(output / "farneback_blur_patient_means.csv", blur_summary)
        manifest["farneback_blur"] = {"per_cine": str(blur_path), "patient_means": "farneback_blur_patient_means.csv"}
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    weight_arms = [(0.0, "regflow_warp_only_160k"), (0.1, "regflow_full_w010_160k"),
                   (0.25, "regflow_full_w025_160k"), (0.5, "regflow_full_160k"), (1.0, "regflow_full_w100_160k")]
    tradeoff = []
    for weight, name in weight_arms:
        arm = next(item for item in arms() if item[0] == name)
        result_dir, _ = task_command("test", arm)
        summary = json.loads((result_dir / "summary.json").read_text())
        row = {"motion_weight": weight, "method": name}
        row["training_config"] = str((ROOT / arm[2]).parent / "run.json")
        row.update(summary.get("patient_mean", {}))
        row.update(summary.get("cardiac_volume_mean", {}))
        tradeoff.append(row)
    write_csv(output / "test_motion_weight_tradeoff.csv", tradeoff)
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.6))
    for axis, key, title in zip(axes, ("abs_log_E_ratio", "dvf_epe_roi"), ("|log temporal energy ratio|", "R_HR DVF-EPE")):
        axis.plot([row["psnr"] for row in tradeoff], [row[key] for row in tradeoff], marker="o")
        for row in tradeoff:
            axis.annotate(str(row["motion_weight"]), (row["psnr"], row[key]), xytext=(4, 4), textcoords="offset points")
        axis.set_xlabel("PSNR (dB)")
        axis.set_ylabel(title)
        axis.grid(alpha=0.2)
    figure.suptitle("CMRx TEST: discrete motion-weight trade-off")
    figure.tight_layout()
    figure.savefig(output / "test_motion_weight_tradeoff.pdf")
    figure.savefig(output / "test_motion_weight_tradeoff.png", dpi=180)
    plt.close(figure)
    manifest["motion_weight_tradeoff"] = "test_motion_weight_tradeoff.csv"
    ledger = ROOT / "paper_tables/model_resource_ledger.csv"
    manifest["resource_ledger"] = str(ledger) if ledger.is_file() else None
    summary_lines = ["# 实验成果台账", "", "Flow / RegFlow 主评测均为 NFE=1；独立配准器未参与 SR 训练。", "",
                     "| 数据域 | 患者级均值 | 统计结果 |", "| --- | --- | --- |"]
    for domain, info in manifest["domains"].items():
        summary_lines.append(f"| {domain} | [{info['table']}]({info['table']}) | [{domain}_stats_paired_contrasts.csv]({domain}_stats_paired_contrasts.csv) |")
    summary_lines += ["", "每域同时提供 Kendall 全模型和去同源结果、配对检验与 Holm 校正。",
                      "TEST242 为主动脉 4D Flow MRI，不计算心腔体积指标。", "",
                      "低通诊断：[患者均值](farneback_blur_patient_means.csv)；资源账本：[参数、显存和速度](../model_resource_ledger.csv)。",
                      "", "两个额外随机种子已启动，本批统计暂未包含其结果。",
                      "权重扫描的 w=0.1 与 w=1.0 使用了不同的对齐光度权重，不能视为单因素扫描。", ""]
    (output / "README.md").write_text("\n".join(summary_lines))
    from scripts.build_final_handoff import main as build_final_handoff
    build_final_handoff()
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


if __name__ == "__main__":
    main()
