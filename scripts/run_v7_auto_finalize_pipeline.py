#!/usr/bin/env python3
"""Wait for final GPU-2 training (v2_unfrozen_lowlr_w050), then execute:
1. 4-GPU parallel 4-domain evaluation of v2_unfrozen_lowlr_w050 (~3 min)
2. Full 17-arm spectral audit + qualitative array extraction in parallel (~2.5 min)
3. Master patient CSVs + B=100,000 paired bootstrap (build_v7_master_tables_and_stats.py) (~2.5 min)
4. All v7 LaTeX tables + <1e-13 reconciliation (generate_v7_latex_tables_and_reconciliation.py)
5. All 15 zero-overlap v7 publication figures (generate_v7_publication_figures.py)
"""
from __future__ import annotations

import concurrent.futures
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "runs_v7_media"
PY = "/home/shiquantao/miniconda3/envs/stadnet/bin/python"
CMRX = "/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr"
TEST242 = "/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test"
TEST242_LIST = "/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt"


def wait_for_training() -> None:
    marker = OUT / "v2_unfrozen_lowlr_w050" / "training_summary.json"
    log_p = OUT / "logs" / "train_v2_unfrozen_lowlr_w050.log"
    while not marker.is_file():
        tail = ""
        if log_p.is_file():
            lines = log_p.read_text(errors="replace").strip().splitlines()
            tail = lines[-1] if lines else ""
        print(f"[{time.strftime('%H:%M:%S')}] Waiting for v2_unfrozen_lowlr_w050 ({tail})", flush=True)
        time.sleep(30)
    print(f"[{time.strftime('%H:%M:%S')}] DETECTED {marker}!", flush=True)


def eval_domain(gpu: int, dom: str) -> None:
    lbl = "v2_unfrozen_lowlr_w050"
    ckpt = OUT / f"{lbl}/model.pt"
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               REGFLOW_TVL1_WORKERS="8")
    d = OUT / f"v7_eval_{dom}_{lbl}"
    if not (d / "summary.json").is_file():
        print(f"[GPU {gpu}] START {d.name}", flush=True)
        if dom == "acdc20s":
            cmd = [PY, "-u", "scripts/eval_acdc_suite.py", "--kind", "v2", "--checkpoint", str(ckpt), "--eta", "0.45",
                   "--reg-eval", "runs/indep_eval_reg_v3/reg_eval.pt", "--tvl1", "--out", str(d), "--label", lbl, "--device", "cuda"]
        else:
            cmd = [PY, "-u", "scripts/eval_cine_suite.py", "--kind", "v2", "--checkpoint", str(ckpt), "--eta", "0.45",
                   "--data-root", TEST242 if dom == "test242" else CMRX,
                   "--list", TEST242_LIST if dom == "test242" else f"data/splits/{dom.upper()}.txt",
                   "--reg-eval", "runs/indep_eval_reg_v3/reg_eval.pt", "--tvl1", "--out", str(d), "--label", lbl, "--device", "cuda"]
            if dom == "test242":
                cmd += ["--segmenter", ""]
        subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    d2 = OUT / f"v7_reval2_{dom}_{lbl}"
    if not (d2 / "receipt.json").is_file():
        print(f"[GPU {gpu}] START {d2.name}", flush=True)
        subprocess.run([PY, "-u", "scripts/eval_v6_reval2_ols.py", "--kind", "v2", "--checkpoint", str(ckpt), "--eta", "0.45",
                        "--domain", dom, "--out", str(d2), "--device", "cuda"], cwd=ROOT, env=env, check=True)
    print(f"[GPU {gpu}] DONE {dom}", flush=True)


def run_spectra_and_qual() -> None:
    iso_specs = [
        ("v2_stress_w200_closed_hh", OUT / "v2_stress_w200_closed_hh/model.pt", "0.45"),
        ("v2_stress_w200_open_hh", OUT / "v2_stress_w200_open_hh/model.pt", "0.45"),
        ("v2_stress_w500_closed_hh", OUT / "v2_stress_w500_closed_hh/model.pt", "0.45"),
        ("v2_stress_w500_open_hh", OUT / "v2_stress_w500_open_hh/model.pt", "0.45"),
        ("v2_unfrozen_w000", OUT / "v2_unfrozen_w000/model.pt", "0.45"),
        ("v2_unfrozen_lowlr_w050", OUT / "v2_unfrozen_lowlr_w050/model.pt", "0.45"),
    ]
    extra = []
    for lbl, ck, eta in iso_specs:
        extra += ["--extra-v2", f"{lbl}:{ck}:{eta}"]

    def do_spectra() -> None:
        print("[GPU 0] START spectral_audit_v7_full", flush=True)
        subprocess.run([
            PY, "-u", "scripts/run_v7_matched_eta_and_spectra.py",
            "--gpu", "0", "--skip-eval", "--spectral-out", str(OUT / "spectral_audit_v7_full"), *extra
        ], cwd=ROOT, check=True)
        print("[GPU 0] DONE spectral_audit_v7_full", flush=True)

    def do_qual() -> None:
        print("[GPU 1] START extract_v7_qualitative_arrays.py", flush=True)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="1", OMP_NUM_THREADS="2")
        subprocess.run([PY, "-u", "scripts/extract_v7_qualitative_arrays.py"], cwd=ROOT, env=env, check=True)
        print("[GPU 1] DONE extract_v7_qualitative_arrays.py", flush=True)

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        f1 = pool.submit(do_spectra)
        f2 = pool.submit(do_qual)
        f1.result()
        f2.result()


def main() -> None:
    wait_for_training()
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(eval_domain, g, d) for g, d in enumerate(("vali", "test", "acdc20s", "test242"))]
        for f in futs:
            f.result()
    print("=== 4-DOMAIN EVAL OF v2_unfrozen_lowlr_w050 COMPLETE ===", flush=True)

    run_spectra_and_qual()
    print("=== SPECTRAL AUDIT & QUALITATIVE EXTRACTION COMPLETE ===", flush=True)

    print("=== START build_v7_master_tables_and_stats.py ===", flush=True)
    subprocess.run([PY, "-u", "scripts/build_v7_master_tables_and_stats.py"], cwd=ROOT, check=True)

    print("=== START generate_v7_latex_tables_and_reconciliation.py ===", flush=True)
    subprocess.run([PY, "-u", "scripts/generate_v7_latex_tables_and_reconciliation.py"], cwd=ROOT, check=True)

    print("=== START generate_v7_publication_figures.py ===", flush=True)
    subprocess.run([PY, "-u", "scripts/generate_v7_publication_figures.py"], cwd=ROOT, check=True)

    print("=== V7 AUTO-FINALIZE PIPELINE ALL DONE ===", flush=True)


if __name__ == "__main__":
    main()
