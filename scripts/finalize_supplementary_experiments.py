#!/usr/bin/env python3
"""Rebuild the handoff with matched scans and three-seed robustness results."""

from __future__ import annotations

import csv
import datetime
import json
import math
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import scripts.build_final_handoff as handoff
import scripts.collect_revision_results as collect
import scripts.run_remaining_evaluations as base
from scripts.monitor_supplementary_experiments import DOMAINS, MODELS

MATCHED = {"regflow_full_w010_160k": "regflow_full_w010_matched_160k",
           "regflow_full_w100_160k": "regflow_full_w100_matched_160k"}
SEEDS = ((20261119, "regflow_full_160k"), (20261120, "regflow_full_seed20261120_160k"),
         (20261121, "regflow_full_seed20261121_160k"))


def validate_training() -> None:
    baseline = json.loads((ROOT / "runs/regflow_full_160k/run.json").read_text())["arguments"]
    keys = ("data_root", "list", "codec", "key", "layout", "condition_mode", "patch_size", "max_frames",
            "batch_size", "steps", "lr", "scale_min", "scale_max", "degradation", "flow_width", "ema_decay",
            "shortcut_fraction", "shortcut_weight", "align_channels", "max_disp", "align_smooth_weight",
            "align_photo_weight", "align_lr", "amp", "td_weight", "gamma", "alpha_jac", "beta_cyc")
    expected = {"regflow_full_seed20261120_160k": (20261120, 0.5),
                "regflow_full_seed20261121_160k": (20261121, 0.5),
                "regflow_full_w010_matched_160k": (20261119, 0.1),
                "regflow_full_w100_matched_160k": (20261119, 1.0)}
    for model, (seed, weight) in expected.items():
        config = json.loads((ROOT / "runs" / model / "run.json").read_text())["arguments"]
        mismatch = [key for key in keys if config.get(key) != baseline.get(key)]
        if (ROOT / config["reg_hr"]).resolve() != (ROOT / baseline["reg_hr"]).resolve():
            mismatch.append("reg_hr")
        if mismatch or config["seed"] != seed or config["motion_weight"] != weight:
            raise ValueError(f"{model}: training configuration mismatch {mismatch}")
        for domain in DOMAINS:
            out, _ = base.task_command(domain, (model, "flow", f"runs/{model}/model.pt", 1, 1))
            if not (out / "summary.json").is_file():
                raise FileNotFoundError(out / "summary.json")


def main() -> None:
    validate_training()
    subprocess.run([base.PYTHON, "-u", "scripts/profile_models.py", "--out", "paper_tables/model_resource_ledger.csv"], cwd=ROOT, check=True)
    original_arms = base.arms
    original_task = base.task_command

    def matched_arms():
        return [(name, kind, f"runs/{MATCHED[name]}/model.pt" if name in MATCHED else checkpoint, nfe, samples)
                for name, kind, checkpoint, nfe, samples in original_arms()]

    def matched_task(domain, arm):
        if arm[0] in MATCHED:
            return original_task(domain, (MATCHED[arm[0]], *arm[1:]))
        return original_task(domain, arm)

    collect.arms = matched_arms
    collect.task_command = matched_task
    handoff.arms = matched_arms
    handoff.task_command = matched_task
    collect.main()

    output = ROOT / "final_revision_handoff"
    per_seed, aggregate = [], []
    for domain in DOMAINS:
        seed_rows = []
        for seed, model in SEEDS:
            arm = (model, "flow", f"runs/{model}/model.pt", 1, 1)
            run, _ = original_task(domain, arm)
            summary = json.loads((run / "summary.json").read_text())
            row = {"domain": domain, "seed": seed, "model": model, "source": str(run),
                   "n_patients": summary.get("n_patients"), "n_cines": summary.get("n_cines")}
            row.update(summary.get("patient_mean", {}))
            row.update(summary.get("cardiac_volume_mean", {}))
            seed_rows.append(row)
            per_seed.append(row)
        for key in sorted(set.intersection(*(set(row) for row in seed_rows)) - {"domain", "seed", "model", "source", "n_patients", "n_cines", "seconds"}):
            values = [row[key] for row in seed_rows]
            if all(isinstance(value, (float, int)) and math.isfinite(float(value)) for value in values):
                aggregate.append({"domain": domain, "metric": key, "n_seeds": 3,
                                  "mean": float(np.mean(values)), "sample_std": float(np.std(values, ddof=1)),
                                  **{f"seed_{seed}": value for (seed, _), value in zip(SEEDS, values)}})
    handoff.write_csv(output / "tables/seed_robustness_patient_means.csv", per_seed)
    handoff.write_csv(output / "tables/seed_robustness_mean_std.csv", aggregate)
    snapshot_path = output / "manifests/snapshot_final.json"
    snapshot = json.loads(snapshot_path.read_text())
    snapshot["seed_robustness"] = {"seeds": [seed for seed, _ in SEEDS], "n_seeds": 3,
                                   "aggregation": "mean and sample standard deviation of patient/cluster-equal model means",
                                   "runs": [{"domain": row["domain"], "seed": row["seed"], "source": row["source"]} for row in per_seed]}
    snapshot["matched_weight_scan"] = MATCHED
    snapshot_path.write_text(json.dumps(snapshot, indent=2) + "\n")
    readme = output / "README.md"
    text = readme.read_text().replace("两个额外随机种子已启动，结果尚未纳入本批。", "三个随机种子的稳健性评测已完成，见 `tables/seed_robustness_mean_std.csv`。")
    text += "\n## 三种子稳健性\n\n- [逐种子患者级均值](tables/seed_robustness_patient_means.csv)\n- [三个种子的均值和样本标准差](tables/seed_robustness_mean_std.csv)\n"
    readme.write_text(text)
    marker = {"completed_at": datetime.datetime.now().astimezone().isoformat(), "models": list(MODELS),
              "domains": list(DOMAINS), "matched_weight_scan": MATCHED, "seed_count": 3}
    (output / "OVER.txt").write_text("OVER")
    (output / "manifests/supplementary_complete.json").write_text(json.dumps(marker, indent=2) + "\n")


if __name__ == "__main__":
    main()
