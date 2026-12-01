#!/usr/bin/env python3
"""Parallel 4-GPU training and evaluation orchestrator for MedIA v7 major revision.

Wave A + Wave B run concurrently across GPUs 0-3 (~3.5 hrs total wall-clock),
followed by comprehensive 4-domain / multi-coil / spectral evaluations.
"""
from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs_v7_media"
LOGS = OUT / "logs"
PY = "/home/shiquantao/miniconda3/envs/stadnet/bin/python"

CMRX = "/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr"
TEST242 = "/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test"
TEST242_LIST = "/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt"


def run_job(gpu: int, name: str, cmd: list[str], done_marker: Path) -> None:
    if done_marker.is_file():
        print(f"[GPU {gpu}] SKIP (already complete): {name}", flush=True)
        return
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               REGFLOW_TVL1_WORKERS="8")
    LOGS.mkdir(parents=True, exist_ok=True)
    log_path = LOGS / f"{name}.log"
    t0 = time.time()
    print(f"[GPU {gpu}] START: {name}", flush=True)
    with log_path.open("a") as log:
        log.write(f"\n=== START {name} GPU={gpu} ===\nCMD: {' '.join(cmd)}\n")
        log.flush()
        subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    if not done_marker.is_file():
        raise RuntimeError(f"{name} finished without expected marker {done_marker}")
    print(f"[GPU {gpu}] DONE ({(time.time() - t0)/60:.1f} min): {name}", flush=True)


def gpu0_pipeline() -> None:
    # 1. Fixed 1D ky low-pass DC Wavelet-RegFlow on 32x128 LR (~70 min)
    run_job(0, "train_regflow_v2_mc_ky4_lpdc", [
        PY, "-u", "scripts/train_regflow_v2.py",
        "--mc-ky4", "--mc-dc-mode", "ky_lowpass_zf",
        "--data-root", "data/cmrx_multicoil_ky4", "--list", "data/splits/TRAIN.txt",
        "--backbone", "runs_v6_media/basicvsr_pp_mc/model.pt",
        "--reg-hr", "runs_v6_media/reg_hr_mc/reg_hr_frozen.pt",
        "--motion-weight", "0.5", "--rho", "0.85", "--seed", "20261119",
        "--out", str(OUT / "regflow_v2_mc_ky4_lpdc"), "--device", "cuda",
    ], OUT / "regflow_v2_mc_ky4_lpdc/training_summary.json")

    # 2. Matched-LR I2SB-NFE4 on 32x128 LR (~10 min)
    run_job(0, "train_i2sb_mc_lr", [
        PY, "-u", "baselines/train_baseline.py",
        "--model", "i2sb", "--mc-ky4", "--mc-input", "lr",
        "--data-root", "data/cmrx_multicoil_ky4", "--list", "data/splits/TRAIN.txt",
        "--steps", "40000", "--batch-size", "8", "--seed", "20261119",
        "--out", str(OUT / "i2sb_mc_lr"), "--device", "cuda",
    ], OUT / "i2sb_mc_lr/training_summary.json")

    # 3. High-weight stress test w=2.0 (HH=0 vs Open HH) (~36 min each)
    run_job(0, "train_v2_stress_w200_closed_hh", [
        PY, "-u", "scripts/train_regflow_v2.py",
        "--motion-weight", "2.0", "--rho", "0.85", "--seed", "20261119",
        "--out", str(OUT / "v2_stress_w200_closed_hh"), "--device", "cuda",
    ], OUT / "v2_stress_w200_closed_hh/training_summary.json")

    run_job(0, "train_v2_stress_w200_open_hh", [
        PY, "-u", "scripts/train_regflow_v2.py",
        "--motion-weight", "2.0", "--rho", "0.85", "--open-hh", "--seed", "20261119",
        "--out", str(OUT / "v2_stress_w200_open_hh"), "--device", "cuda",
    ], OUT / "v2_stress_w200_open_hh/training_summary.json")


def gpu1_pipeline() -> None:
    # 1. Native 128x128 ZF-input BasicVSR++ (4x1 lossless pixel-unshuffle + ZF skip) (~100 min)
    run_job(1, "train_basicvsr_pp_mc_zf", [
        PY, "-u", "baselines/train_baseline.py",
        "--model", "basicvsr_pp", "--mc-ky4", "--mc-input", "zf",
        "--data-root", "data/cmrx_multicoil_ky4", "--list", "data/splits/TRAIN.txt",
        "--steps", "26667", "--batch-size", "1", "--seed", "20261119",
        "--out", str(OUT / "basicvsr_pp_mc_zf"), "--device", "cuda",
    ], OUT / "basicvsr_pp_mc_zf/training_summary.json")

    # 2. Native 128x128 ZF-input Wavelet-RegFlow with fixed 1D ky low-pass DC (~70 min)
    run_job(1, "train_regflow_v2_mc_zf_lpdc", [
        PY, "-u", "scripts/train_regflow_v2.py",
        "--mc-ky4", "--mc-dc-mode", "ky_lowpass_zf",
        "--data-root", "data/cmrx_multicoil_ky4", "--list", "data/splits/TRAIN.txt",
        "--backbone", str(OUT / "basicvsr_pp_mc_zf/model.pt"),
        "--reg-hr", "runs_v6_media/reg_hr_mc/reg_hr_frozen.pt",
        "--motion-weight", "0.5", "--rho", "0.85", "--seed", "20261119",
        "--out", str(OUT / "regflow_v2_mc_zf_lpdc"), "--device", "cuda",
    ], OUT / "regflow_v2_mc_zf_lpdc/training_summary.json")


def gpu2_pipeline() -> None:
    # 1. Native 128x128 ZF-input BasicVSR++ + Diffeo (w=0.50) (~110 min)
    run_job(2, "train_basicvsr_pp_diffeo_mc_zf_w050", [
        PY, "-u", "baselines/train_baseline.py",
        "--model", "basicvsr_pp", "--mc-ky4", "--mc-input", "zf",
        "--data-root", "data/cmrx_multicoil_ky4", "--list", "data/splits/TRAIN.txt",
        "--steps", "26667", "--batch-size", "1", "--seed", "20261119",
        "--motion-weight", "0.5", "--motion-pairs", "all",
        "--reg-hr", "runs_v6_media/reg_hr_mc/reg_hr_frozen.pt",
        "--out", str(OUT / "basicvsr_pp_diffeo_mc_zf_w050"), "--device", "cuda",
    ], OUT / "basicvsr_pp_diffeo_mc_zf_w050/training_summary.json")

    # 2. Unfrozen backbone de-confounder: low backbone LR (5e-6) + 2k warmup + w=0.50 (~120 min)
    run_job(2, "train_v2_unfrozen_lowlr_w050", [
        PY, "-u", "scripts/train_regflow_v2.py",
        "--no-stop-grad", "--backbone-lr", "5e-6", "--backbone-warmup-steps", "2000",
        "--motion-weight", "0.5", "--rho", "0.85", "--seed", "20261119",
        "--out", str(OUT / "v2_unfrozen_lowlr_w050"), "--device", "cuda",
    ], OUT / "v2_unfrozen_lowlr_w050/training_summary.json")


def gpu3_pipeline() -> None:
    # 1. Unfrozen backbone de-confounder: NO motion supervision (lambda_mot=0) (~110 min)
    run_job(3, "train_v2_unfrozen_w000", [
        PY, "-u", "scripts/train_regflow_v2.py",
        "--no-stop-grad", "--motion-weight", "0.0", "--rho", "0.85", "--seed", "20261119",
        "--out", str(OUT / "v2_unfrozen_w000"), "--device", "cuda",
    ], OUT / "v2_unfrozen_w000/training_summary.json")

    # 2. Extreme stress test w=5.0 (HH=0 vs Open HH) (~36 min each)
    run_job(3, "train_v2_stress_w500_closed_hh", [
        PY, "-u", "scripts/train_regflow_v2.py",
        "--motion-weight", "5.0", "--rho", "0.85", "--seed", "20261119",
        "--out", str(OUT / "v2_stress_w500_closed_hh"), "--device", "cuda",
    ], OUT / "v2_stress_w500_closed_hh/training_summary.json")

    run_job(3, "train_v2_stress_w500_open_hh", [
        PY, "-u", "scripts/train_regflow_v2.py",
        "--motion-weight", "5.0", "--rho", "0.85", "--open-hh", "--seed", "20261119",
        "--out", str(OUT / "v2_stress_w500_open_hh"), "--device", "cuda",
    ], OUT / "v2_stress_w500_open_hh/training_summary.json")


def evaluate_all_new_models() -> None:
    """Distribute all evaluation jobs across GPUs 0-3 in parallel."""
    mc_eval_specs = [
        ("regflow_v2_lpdc", "v2", OUT / "regflow_v2_mc_ky4_lpdc/model.pt", "auto", 0.45, 1),
        ("i2sb_lr", "baseline", OUT / "i2sb_mc_lr/model.pt", "lr", 1.0, 4),
        ("basicvsr_pp_zf", "baseline", OUT / "basicvsr_pp_mc_zf/model.pt", "zf", 1.0, 1),
        ("basicvsr_pp_diffeo_zf_w050", "baseline", OUT / "basicvsr_pp_diffeo_mc_zf_w050/model.pt", "zf", 1.0, 1),
        ("regflow_v2_zf_lpdc", "v2", OUT / "regflow_v2_mc_zf_lpdc/model.pt", "zf", 0.45, 1),
    ]
    iso_eval_specs = [
        ("v2_stress_w200_closed_hh", OUT / "v2_stress_w200_closed_hh/model.pt", 0.45),
        ("v2_stress_w200_open_hh", OUT / "v2_stress_w200_open_hh/model.pt", 0.45),
        ("v2_stress_w500_closed_hh", OUT / "v2_stress_w500_closed_hh/model.pt", 0.45),
        ("v2_stress_w500_open_hh", OUT / "v2_stress_w500_open_hh/model.pt", 0.45),
        ("v2_unfrozen_w000", OUT / "v2_unfrozen_w000/model.pt", 0.45),
        ("v2_unfrozen_lowlr_w050", OUT / "v2_unfrozen_lowlr_w050/model.pt", 0.45),
    ]

    tasks = []
    for lbl, kind, ckpt, mc_in, eta, nfe in mc_eval_specs:
        for dom in ("vali", "test"):
            tasks.append(("mc", lbl, kind, ckpt, mc_in, eta, nfe, dom))
    for lbl, ckpt, eta in iso_eval_specs:
        for dom in ("vali", "test", "acdc20s", "test242"):
            tasks.append(("iso", lbl, "v2", ckpt, "auto", eta, 1, dom))

    def eval_worker(gpu: int, my_tasks: list) -> None:
        for mode, lbl, kind, ckpt, mc_in, eta, nfe, dom in my_tasks:
            if mode == "mc":
                dest = OUT / f"mc_eval_{dom}_{lbl}"
                run_job(gpu, f"mc_eval_{dom}_{lbl}", [
                    PY, "-u", "scripts/eval_cine_suite.py",
                    "--mc-ky4", "--mc-input", mc_in, "--kind", kind,
                    "--checkpoint", str(ckpt), "--eta", str(eta), "--nfe", str(nfe),
                    "--data-root", "data/cmrx_multicoil_ky4", "--list", f"data/splits/{dom.upper()}.txt",
                    "--reg-hr", "runs_v6_media/reg_hr_mc/reg_hr_frozen.pt",
                    "--reg-eval", "runs_v6_media/reg_eval1_mc/reg_eval.pt",
                    "--tvl1", "--out", str(dest), "--label", lbl, "--device", "cuda",
                ], dest / "summary.json")

                dest_r2 = OUT / f"mc_reval2_{dom}_{lbl}"
                run_job(gpu, f"mc_reval2_{dom}_{lbl}", [
                    PY, "-u", "scripts/eval_v6_reval2_ols.py",
                    "--mc-ky4", "--mc-input", mc_in, "--kind", kind,
                    "--checkpoint", str(ckpt), "--eta", str(eta), "--nfe", str(nfe),
                    "--reg-eval2", "runs_v6_media/reg_eval2_mc/reg_eval2.pt",
                    "--domain", dom, "--out", str(dest_r2), "--device", "cuda",
                ], dest_r2 / "receipt.json")
            else:
                dest = OUT / f"v7_eval_{dom}_{lbl}"
                if dom == "acdc20s":
                    cmd = [
                        PY, "-u", "scripts/eval_acdc_suite.py",
                        "--kind", "v2", "--checkpoint", str(ckpt), "--eta", str(eta),
                        "--reg-eval", "runs/indep_eval_reg_v3/reg_eval.pt",
                        "--tvl1", "--out", str(dest), "--label", lbl, "--device", "cuda",
                    ]
                else:
                    cmd = [
                        PY, "-u", "scripts/eval_cine_suite.py",
                        "--kind", "v2", "--checkpoint", str(ckpt), "--eta", str(eta),
                        "--data-root", TEST242 if dom == "test242" else CMRX,
                        "--list", TEST242_LIST if dom == "test242" else f"data/splits/{dom.upper()}.txt",
                        "--reg-eval", "runs/indep_eval_reg_v3/reg_eval.pt",
                        "--tvl1", "--out", str(dest), "--label", lbl, "--device", "cuda",
                    ]
                    if dom == "test242":
                        cmd += ["--segmenter", ""]
                run_job(gpu, f"v7_eval_{dom}_{lbl}", cmd, dest / "summary.json")

                dest_r2 = OUT / f"v7_reval2_{dom}_{lbl}"
                run_job(gpu, f"v7_reval2_{dom}_{lbl}", [
                    PY, "-u", "scripts/eval_v6_reval2_ols.py",
                    "--kind", "v2", "--checkpoint", str(ckpt), "--eta", str(eta),
                    "--domain", dom, "--out", str(dest_r2), "--device", "cuda",
                ], dest_r2 / "receipt.json")

    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(eval_worker, g, tasks[g::4]) for g in range(4)]
        for f in futs:
            f.result()

    # Re-run spectral audit including ALL new stress & unfrozen v2 checkpoints!
    extra_args = []
    for lbl, ckpt, eta in iso_eval_specs:
        extra_args += ["--extra-v2", f"{lbl}:{ckpt}:{eta}"]
    run_job(0, "spectral_audit_v7_full", [
        PY, "-u", "scripts/run_v7_matched_eta_and_spectra.py",
        "--gpu", "0", "--skip-eval", "--spectral-out", str(OUT / "spectral_audit_v7_full"), *extra_args,
    ], OUT / "spectral_audit_v7_full/spectral_summary.csv")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--eval-only", action="store_true")
    p.add_argument("--train-only", action="store_true")
    p.add_argument("--gpu-worker", type=int, choices=(0, 1, 2, 3), default=None,
                   help="Run a single GPU training pipeline only")
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    LOGS.mkdir(parents=True, exist_ok=True)

    if args.gpu_worker is not None:
        [gpu0_pipeline, gpu1_pipeline, gpu2_pipeline, gpu3_pipeline][args.gpu_worker]()
        return

    if not args.eval_only:
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
            futs = [
                pool.submit(gpu0_pipeline),
                pool.submit(gpu1_pipeline),
                pool.submit(gpu2_pipeline),
                pool.submit(gpu3_pipeline),
            ]
            for f in futs:
                f.result()
        print("=== ALL v7 TRAINING COMPLETE ===", flush=True)

    if not args.train_only:
        evaluate_all_new_models()
        print("=== ALL v7 EVALUATIONS COMPLETE ===", flush=True)


if __name__ == "__main__":
    main()
