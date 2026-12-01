#!/usr/bin/env python3
"""Build and audit the final revision handoff from completed NFE=1 results."""

from __future__ import annotations

import csv
import datetime
import json
import math
import shutil
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from scripts.run_remaining_evaluations import arms, task_command

HANDOFF = ROOT / "final_revision_handoff"
SOURCE = ROOT / "paper_tables/revision_results"
DOMAINS = {"test": "cmrx_test", "acdc20s": "acdc20s", "test242": "test242", "vali": "cmrx_vali"}


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def number(value: object) -> float:
    try:
        return float(value)
    except (ValueError, TypeError):
        return float("nan")


def main() -> None:
    if not (HANDOFF / "HANDOFF_SPEC.md").is_file():
        raise FileNotFoundError("Final handoff specification is missing")
    for directory in ("tables", "stats", "figures", "diagnostics", "manifests"):
        (HANDOFF / directory).mkdir(parents=True, exist_ok=True)
    model_names = [arm[0] for arm in arms()]
    if len(model_names) != 20 or len(set(model_names)) != 20 or any(arm[3] != 1 for arm in arms() if arm[1] == "flow"):
        raise ValueError("Unexpected model list or Flow inference step count")
    all_rows, sources = [], []
    domain_rows = {}
    for domain, target in DOMAINS.items():
        rows = read_csv(SOURCE / f"{domain}_patient_means.csv")
        methods = [row["method"] for row in rows if row["method"] != "HR_Reference"]
        if set(methods) != set(model_names) or len(methods) != 20:
            raise ValueError(f"{domain}: model labels do not match the 20-arm list")
        if domain == "acdc20s" and sum(row["method"] == "HR_Reference" for row in rows) != 1:
            raise ValueError("ACDC must include exactly one HR reference")
        for row in rows:
            row["domain"] = domain
            for signed, raw in (("signed_PER_err_pct", "PER_err_pct"), ("signed_ef_curve_err_pp", "ef_curve_err_pp")):
                left, right = number(row.get(signed)), number(row.get(raw))
                if math.isfinite(right) and (not math.isfinite(left) or abs(left - right) > 1e-8):
                    raise ValueError(f"{domain}/{row['method']}: signed metric {signed} missing or inconsistent")
            if domain == "acdc20s" and not math.isfinite(number(row.get("lvef_err_vs_gt_pp"))):
                raise ValueError(f"{domain}/{row['method']}: signed LVEF error missing")
        all_rows.extend(rows)
        domain_rows[domain] = {row["method"]: row for row in rows}
        for arm in arms():
            out, command = task_command(domain, arm)
            if not (out / "summary.json").is_file():
                raise FileNotFoundError(out / "summary.json")
            reuse = out / "reuse_source.json"
            if arm[1] == "flow" and reuse.is_file():
                raise ValueError(f"Flow result unexpectedly reused: {out}")
            checkpoint = Path(arm[2]) if arm[2] else None
            if checkpoint is not None and not checkpoint.is_absolute():
                checkpoint = ROOT / checkpoint
            run_config = checkpoint.parent / "run.json" if checkpoint is not None else None
            sources.append({"domain": domain, "model": arm[0], "run": str(out), "checkpoint": str(checkpoint) if checkpoint else None,
                            "training_run_config": str(run_config) if run_config is not None and run_config.is_file() else None,
                            "flow_steps": arm[3] if arm[1] == "flow" else None, "command": command,
                            "reuse_source": json.loads(reuse.read_text())["source"] if reuse.is_file() else None})
        for kind in ("compact", "full"):
            source = SOURCE / f"{domain}_{kind}.tex"
            shutil.copy2(source, HANDOFF / "tables" / f"table_{target}_{kind}.tex")
    write_csv(HANDOFF / "tables/patient_means_all_domains.csv", all_rows)

    audit = []
    for domain, target in DOMAINS.items():
        comparisons = read_csv(SOURCE / f"{domain}_stats_paired_contrasts.csv")
        patient_comparisons = [row for row in comparisons if row["level"] in ("cluster", "patient")]
        for row in patient_comparisons:
            ref = domain_rows[domain].get(row["ref"])
            comp = domain_rows[domain].get(row["comp"])
            if ref is None or comp is None:
                raise ValueError(f"Unknown contrast label: {domain} {row['ref']} {row['comp']}")
            left, right = number(ref.get(row["metric"])), number(comp.get(row["metric"]))
            measured = number(row["mean_diff_ref_minus_comp"])
            if math.isfinite(left) and math.isfinite(right) and math.isfinite(measured):
                delta = abs((left - right) - measured)
                audit.append({"domain": domain, "ref": row["ref"], "comp": row["comp"], "metric": row["metric"], "abs_difference": delta})
                if delta > 0.001:
                    raise ValueError(f"{domain}/{row['metric']}: table/contrast discrepancy {delta:.6f}")
        payload = json.loads((SOURCE / f"{domain}_stats.json").read_text())
        payload["paired_contrasts"] = [row for row in payload["paired_contrasts"] if row["level"] in ("cluster", "patient")]
        (HANDOFF / "stats" / f"paper_stats_{target}_final.json").write_text(json.dumps(payload, indent=2) + "\n")
        for suffix in ("_within_arm.csv", "_kendall.csv", "_kendall_dedup.csv"):
            shutil.copy2(SOURCE / f"{domain}_stats{suffix}", HANDOFF / "stats" / f"paper_stats_{target}_final{suffix}")
        write_csv(HANDOFF / "stats" / f"paper_stats_{target}_final_paired_contrasts.csv", patient_comparisons)
    write_csv(HANDOFF / "manifests/table_contrast_audit.csv", audit)

    for src, dst in ((ROOT / "paper_tables/model_resource_ledger.csv", "model_resource_ledger.csv"),
                     (ROOT / "paper_tables/farneback_blur_cmrx_test_nfe1.csv", "farneback_blur_cmrx_test_nfe1.csv"),
                     (ROOT / "runs/indep_eval_reg_v3/VALI_METRICS.json", "indep_eval_reg_v3_VALI_METRICS.json"),
                     (SOURCE / "farneback_blur_patient_means.csv", "farneback_blur_patient_means.csv")):
        shutil.copy2(src, HANDOFF / "diagnostics" / dst)
    shutil.copy2(ROOT / "data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt", HANDOFF / "manifests/ACDC_TEST20_STRATIFIED.txt")
    tradeoff_rows = read_csv(SOURCE / "test_motion_weight_tradeoff.csv")
    for row in tradeoff_rows:
        config_path = Path(row["training_config"]) if row.get("training_config") else ROOT / "runs" / row["method"] / "run.json"
        config = json.loads(config_path.read_text())["arguments"]
        row["align_photo_weight"] = config["align_photo_weight"]
    matched_tradeoff = len({row["align_photo_weight"] for row in tradeoff_rows}) == 1
    write_csv(HANDOFF / "tables/test_motion_weight_tradeoff.csv", tradeoff_rows)

    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    figure, axes = plt.subplots(1, 2, figsize=(9, 3.8))
    for axis, key, title in zip(axes, ("abs_log_E_ratio", "dvf_epe_roi"), ("|log temporal energy ratio|", "R_HR DVF-EPE")):
        axis.plot([number(row["psnr"]) for row in tradeoff_rows], [number(row[key]) for row in tradeoff_rows], marker="o")
        for row in tradeoff_rows:
            axis.annotate(row["motion_weight"], (number(row["psnr"]), number(row[key])), xytext=(4, 4), textcoords="offset points")
        axis.set_xlabel("PSNR (dB)")
        axis.set_ylabel(title)
        axis.grid(alpha=0.2)
    figure.suptitle("CMRx TEST: discrete motion-weight trade-off" if matched_tradeoff else "Exploratory: alignment photo weight also varies")
    figure.tight_layout()
    for extension in ("png", "pdf"):
        figure.savefig(HANDOFF / "figures" / f"test_motion_weight_tradeoff.{extension}", dpi=180)
    plt.close(figure)
    colors = plt.get_cmap("tab20")(np.linspace(0, 1, 20))
    for domain in ("test", "acdc20s", "test242"):
        metrics = [("abs_log_E_ratio", "|log temporal energy ratio|"), ("dvf_epe_roi", "R_HR DVF-EPE"),
                   ("abs_PER_err_pct", "Absolute PER error (%)")]
        metrics = [(key, label) for key, label in metrics if any(math.isfinite(number(row.get(key))) for row in domain_rows[domain].values())]
        figure, axes = plt.subplots(1, len(metrics), figsize=(5 * len(metrics), 6), squeeze=False)
        for index, name in enumerate(model_names):
            row = domain_rows[domain][name]
            for axis, (key, label) in zip(axes[0], metrics):
                x, y = number(row.get("psnr")), number(row.get(key))
                if math.isfinite(x) and math.isfinite(y):
                    axis.scatter(x, y, color=colors[index], label=name, s=32)
                axis.set_xlabel("PSNR (dB)")
                axis.set_ylabel(label)
                axis.grid(alpha=0.2)
        for axis, (key, _) in zip(axes[0], metrics):
            points = [(number(domain_rows[domain][name].get("psnr")), number(domain_rows[domain][name].get(key))) for name in model_names]
            ordered = sorted((x, y) for x, y in points if math.isfinite(x) and math.isfinite(y))
            frontier = [(x, y) for x, y in ordered if not any(other_x >= x and other_y <= y and (other_x > x or other_y < y) for other_x, other_y in ordered)]
            if frontier:
                axis.plot([point[0] for point in frontier], [point[1] for point in frontier], color="black", linewidth=0.8, alpha=0.65)
        handles, labels = axes[0][0].get_legend_handles_labels()
        figure.legend(handles, labels, loc="lower center", ncol=4, fontsize=7, frameon=False)
        figure.suptitle(f"{domain}: patient-equal model comparison (NFE=1 Flow)")
        figure.subplots_adjust(bottom=0.29, top=0.90, wspace=0.35)
        for extension in ("png", "pdf"):
            figure.savefig(HANDOFF / "figures" / f"pareto_{domain}.{extension}", dpi=180)
        plt.close(figure)

    attempts_path = ROOT / "runs/revision_monitor/attempts.json"
    attempts = json.loads(attempts_path.read_text()) if attempts_path.is_file() else {}
    failures = {"unresolved": [], "retry_counts": attempts, "completed_runs": len(sources)}
    (HANDOFF / "manifests/failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    snapshot = {"created_at": datetime.datetime.now().astimezone().isoformat(), "flow_nfe": 1,
                "protocol": {"scale": 4.0, "degradation": "fourier_magnitude", "seed": 20261119,
                             "batch_size": 2, "bootstrap_replicates": 10000,
                             "independent_registration_checkpoint": str(ROOT / "runs/indep_eval_reg_v3/reg_eval.pt"),
                             "segmentation_checkpoint": "/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt",
                             "acdc_manifest": str(ROOT / "data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt"),
                             "test242_segmenter": None},
                "models": model_names, "runs": sources, "table_contrast_max_abs_difference": max((row["abs_difference"] for row in audit), default=0.0)}
    (HANDOFF / "manifests/snapshot_final.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    lines = ["# 最终实验成果台账", "", f"生成时间：{snapshot['created_at']}。四域各 20 臂；ACDC 另含 HR 参考。", "",
             "- Flow / RegFlow NFE=1；I2SB 保留 NFE=1、NFE=4 和 K=4 设置。",
             "- 患者 / 簇等权，配对差与表格经 `manifests/table_contrast_audit.csv` 核对。",
             "- `R_eval` 使用 CMRx TRAIN 训练并在 VALI 上选择；未参与 SR 训练。",
             "- ACDC ED/ES 的 Dice 和 LVEF 相对人工 GT；全周期 PER / EF 相对 HR 分割参考。",
             "- TEST242 为主动脉 4D Flow MRI，未计算心腔指标；两个额外随机种子已启动，结果尚未纳入本批。",
             ("- 五点扫描的对齐光度权重一致。" if matched_tradeoff else "- 五点扫描有配置混杂：w=0.1 和 1.0 的 align-photo-weight 为 0.1，其余点为 1.0；不能将差异单独归因于运动权重。"),
             "- 分割器训练脚本指定每 5 例留出；权重本身缺少完整训练患者元数据，不能单凭权重证明谱系。", "",
             "## 产物", "", "- [患者级均值总表](tables/patient_means_all_domains.csv)",
             "- [统计](stats/)　[图表](figures/)　[诊断](diagnostics/)　[清单与审计](manifests/)",
             "- [全部模型及原始 runs 路径和命令](manifests/snapshot_final.json)", "", "## 原始结果索引", ""]
    lines.extend(f"- {row['domain']} / {row['model']}: `{row['run']}`" for row in sources)
    (HANDOFF / "README.md").write_text("\n".join(lines) + "\n")
    intermediate_readme = SOURCE / "README.md"
    if intermediate_readme.is_file():
        text = intermediate_readme.read_text().replace("原计划中两个额外随机种子为可选实验，尚未运行。", "两个额外随机种子已启动，本批统计暂未包含其结果。")
        if not matched_tradeoff:
            text += "\n权重扫描的 w=0.1 与 w=1.0 使用了不同的对齐光度权重，不能视为单因素扫描。\n"
        else:
            text = text.replace("权重扫描的 w=0.1 与 w=1.0 使用了不同的对齐光度权重，不能视为单因素扫描。", "五点扫描的对齐光度权重一致。")
        intermediate_readme.write_text(text)


if __name__ == "__main__":
    main()
