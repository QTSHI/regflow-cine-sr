#!/usr/bin/env python3
"""Snapshot completed independent evaluations without waiting for the final ledger."""

from __future__ import annotations

import csv
import datetime
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
OUTPUT = ROOT / "paper_tables/revision_progress"


def main() -> None:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    rows = []
    sources = []
    for summary_path in sorted((ROOT / "runs").glob("eval_*_indep_nfe1/summary.json")):
        summary = json.loads(summary_path.read_text())
        name = summary_path.parent.name
        domain = next((value for value in ("acdc20s", "test242", "test", "vali") if name.startswith(f"eval_{value}_")), "unknown")
        row = {"domain": domain, "method": summary.get("label", name), "n_patients": summary.get("n_patients"),
               "n_cines": summary.get("n_cines"), "source": str(summary_path)}
        row.update(summary.get("patient_mean", {}))
        row.update(summary.get("cardiac_volume_mean", {}))
        rows.append(row)
        sources.append(str(summary_path))
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with (OUTPUT / "completed_patient_means.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    counts = {domain: sum(row["domain"] == domain for row in rows) for domain in ("acdc20s", "test", "test242", "vali")}
    snapshot = {"created_at": datetime.datetime.now().astimezone().isoformat(), "completed": len(rows),
                "expected": 80, "by_domain": counts, "sources": sources}
    (OUTPUT / "snapshot.json").write_text(json.dumps(snapshot, indent=2) + "\n")
    lines = ["# 已完成实验临时台账", "", f"生成时间：{snapshot['created_at']}；完成 {len(rows)}/80 项。",
             "", "这是快照，不会随评测自动刷新；最终汇总完成后请查看 `paper_tables/revision_results/README.md`。",
             "", "Flow / RegFlow 采用 NFE=1；I2SB 保留各自的 NFE 和采样数。均值按患者或 TEST242 簇等权计算。",
             "", "| 数据域 | 已完成 |", "| --- | ---: |"]
    lines.extend(f"| {domain} | {count} |" for domain, count in counts.items())
    lines += ["", "- [已完成结果：患者级均值 CSV](completed_patient_means.csv)",
              "- [快照与原始 summary.json 路径](snapshot.json)",
              "- [ACDC HR 参考结果](../../runs/eval_acdc20s_hr_ref/summary.json)",
              "- [独立配准器 VALI 结果](../../runs/indep_eval_reg_v3/VALI_METRICS.json)",
              "- [RegFlow w=0.1 训练摘要](../../runs/regflow_full_w010_160k/training_summary.json)",
              "- [RegFlow w=1.0 训练摘要](../../runs/regflow_full_w100_160k/training_summary.json)",
              "- [BasicVSR++ w=0.5 训练摘要](../../runs/baselines/basicvsr_pp_diffeo_w05_320kf/training_summary.json)",
              "- [BasicVSR++ w=0.25 训练摘要](../../runs/baselines/basicvsr_pp_diffeo_w025_320kf/training_summary.json)",
              "- [ACDC 分层名单](../../data/acdc_noleak/ACDC_TEST20_STRATIFIED.txt)",
              "- [NFE=1 Farneback 低通诊断逐 cine 结果](../farneback_blur_cmrx_test_nfe1.csv)",
              "- [监控状态](../../runs/revision_monitor/status.json)",
              "", "此前 `paper_stats_*_v2` 使用旧结果，部分 Flow 为四步口径，不能当作本轮最终统计。", ""]
    (OUTPUT / "README.md").write_text("\n".join(lines))
    print(json.dumps({"output": str(OUTPUT), **{key: snapshot[key] for key in ("created_at", "completed", "expected", "by_domain")}}, ensure_ascii=False))


if __name__ == "__main__":
    main()
