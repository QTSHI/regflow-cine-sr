#!/usr/bin/env python3
"""Run remaining independent-metric evaluations with one worker per permitted GPU."""

from __future__ import annotations

import concurrent.futures
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PYTHON = "/home/shiquantao/miniconda3/envs/stadnet/bin/python"
CMRX = "/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr"
TEST242 = "/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test"
TEST242_LIST = "/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt"
EXTERNAL = Path("/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs")
REG_EVAL = "runs/indep_eval_reg_v3/reg_eval.pt"


def arms() -> list[tuple[str, str, str, int, int]]:
    models = [("bicubic", "bicubic", "", 1, 1),
              ("g0_flow_160k", "flow", str(EXTERNAL / "g0_trainflow_160k_seed20261119_20261118T180826Z/F/flow.pt"), 1, 1),
              ("isoreg_160k", "flow", str(EXTERNAL / "isoreg_160k_seed20261119_20261118T191831Z/isoreg/regression.pt"), 1, 1)]
    models += [(name, "flow", f"runs/{name}/model.pt", 1, 1) for name in
               ("tdcons_160k", "regflow_warp_only_160k", "regflow_loss_only_160k", "regflow_full_w025_160k", "regflow_full_160k",
                "regflow_full_w010_160k", "regflow_full_w100_160k")]
    models += [(name, "baseline", f"runs/baselines/{directory}/model.pt", nfe, samples) for name, directory, nfe, samples in (
        ("baseline_basicvsr", "basicvsr_320kf", 1, 1), ("baseline_basicvsr_pp", "basicvsr_pp_320kf", 1, 1),
        ("baseline_swinir", "swinir_320kf", 1, 1), ("baseline_mambair", "mambair_320kf", 1, 1),
        ("baseline_stadnet", "stadnet_320kf", 1, 1), ("baseline_i2sb_nfe1", "i2sb_320kf", 1, 1),
        ("baseline_i2sb_nfe4", "i2sb_320kf", 4, 1), ("baseline_i2sb_nfe4_k4", "i2sb_320kf", 4, 4),
        ("basicvsr_pp_diffeo_w05", "basicvsr_pp_diffeo_w05_320kf", 1, 1),
        ("basicvsr_pp_diffeo_w025", "basicvsr_pp_diffeo_w025_320kf", 1, 1))]
    return models


def task_command(domain: str, arm: tuple[str, str, str, int, int]) -> tuple[Path, list[str]]:
    name, kind, checkpoint, nfe, samples = arm
    out = ROOT / "runs" / f"eval_{domain}_{name}_indep_nfe1"
    script = ("baselines/eval_acdc_baseline.py" if kind == "baseline" else "scripts/eval_acdc_suite.py") if domain == "acdc20s" else ("baselines/eval_baseline.py" if kind == "baseline" else "scripts/eval_cine_suite.py")
    cmd = [PYTHON, "-u", script, "--out", str(out), "--label", name, "--reg-eval", REG_EVAL, "--tvl1", "--device", "cuda"]
    if domain != "acdc20s":
        root, manifest = (TEST242, TEST242_LIST) if domain == "test242" else (CMRX, f"data/splits/{domain.upper()}.txt")
        cmd += ["--data-root", root, "--list", manifest]
        if domain == "test242":
            cmd += ["--segmenter", ""]
    if kind == "bicubic":
        cmd += ["--bicubic-only"]
    else:
        cmd += ["--checkpoint", checkpoint]
        cmd += ["--nfe", str(nfe), "--k-samples", str(samples)] if kind == "baseline" else ["--steps", str(nfe)]
    return out, cmd


def main() -> None:
    log_dir = ROOT / "runs/remaining_evaluations_logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    tasks = [task_command(domain, arm) for domain in ("acdc20s", "test", "test242", "vali") for arm in arms()]
    previous = {"basicvsr_pp_diffeo_w05": "basicvsr_pp_diffeo_w05",
                "basicvsr_pp_diffeo_w025": "basicvsr_pp_diffeo_w025"}
    for domain in ("acdc20s", "test", "test242", "vali"):
        for name, old_name in previous.items():
            destination = ROOT / "runs" / f"eval_{domain}_{name}_indep_nfe1"
            source = ROOT / "runs" / f"eval_{domain}_{old_name}_indep"
            summary = source / "summary.json"
            if summary.is_file() and not destination.exists():
                metrics = json.loads(summary.read_text()).get("patient_mean", {})
                if "reval_dvf_epe_roi" in metrics and "tvl1_dvf_epe_roi" in metrics:
                    shutil.copytree(source, destination)
                    (destination / "reuse_source.json").write_text(json.dumps({"source": str(source)}, indent=2) + "\n")
    source = ROOT / "runs/eval_acdc20s_basicvsr_pp_indep"
    destination = ROOT / "runs/eval_acdc20s_baseline_basicvsr_pp_indep_nfe1"
    if (source / "summary.json").is_file() and not destination.exists():
        shutil.copytree(source, destination)
        (destination / "reuse_source.json").write_text(json.dumps({"source": str(source)}, indent=2) + "\n")
    missing = [checkpoint for _, kind, checkpoint, _, _ in arms() if kind != "bicubic" and not (ROOT / checkpoint).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing model checkpoints: {missing}")
    failures = []

    def worker(gpu: int, assigned: list[tuple[Path, list[str]]]) -> None:
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        for out, cmd in assigned:
            summary = out / "summary.json"
            if summary.is_file():
                continue
            with (log_dir / f"{out.name}.log").open("w") as stream:
                result = subprocess.run(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT, check=False)
            if result.returncode or not summary.is_file():
                failures.append({"run": out.name, "returncode": result.returncode})
                print(f"FAILED {out.name} exit={result.returncode}", flush=True)
            else:
                print(f"DONE {out.name} gpu={gpu}", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        futures = [pool.submit(worker, gpu, tasks[index::3]) for index, gpu in enumerate((1, 2, 3))]
        for future in futures:
            future.result()
    (log_dir / "failures.json").write_text(json.dumps(failures, indent=2) + "\n")
    if failures:
        sys.exit(1)


if __name__ == "__main__":
    main()
