#!/usr/bin/env python3
"""Matched-eta (0.45 and 1.00) re-evaluation of existing v2 stochastic/deterministic checkpoints
plus full 2D FFT Nyquist corner & Haar subband (LL/LH/HL/HH) spectral audit."""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.registry import load_baseline_checkpoint
from regflow_sr.cli import normalized_cine
from regflow_sr.data import load_cine, make_lr, read_manifest
from regflow_sr.v2_haar_flow import haar_dwt, load_v2_checkpoint

PY = "/home/shiquantao/miniconda3/envs/stadnet/bin/python"
CMRX = "/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr"
TEST242 = "/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test"
TEST242_LIST = "/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt"
OUT = ROOT / "runs_v7_media"


def run_eval_pair(label: str, ckpt: Path, eta: float, gpu: int) -> None:
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS="2", OPENBLAS_NUM_THREADS="1",
               REGFLOW_TVL1_WORKERS="8")
    for domain in ("vali", "test", "acdc20s", "test242"):
        dest = OUT / f"v7_eval_{domain}_{label}"
        if not (dest / "summary.json").is_file():
            if domain == "acdc20s":
                cmd = [
                    PY, "-u", "scripts/eval_acdc_suite.py",
                    "--kind", "v2", "--checkpoint", str(ckpt), "--eta", str(eta),
                    "--reg-eval", "runs/indep_eval_reg_v3/reg_eval.pt",
                    "--tvl1", "--out", str(dest), "--label", label, "--device", "cuda",
                ]
            else:
                cmd = [
                    PY, "-u", "scripts/eval_cine_suite.py",
                    "--kind", "v2", "--checkpoint", str(ckpt), "--eta", str(eta),
                    "--data-root", TEST242 if domain == "test242" else CMRX,
                    "--list", TEST242_LIST if domain == "test242" else f"data/splits/{domain.upper()}.txt",
                    "--reg-eval", "runs/indep_eval_reg_v3/reg_eval.pt",
                    "--tvl1", "--out", str(dest), "--label", label, "--device", "cuda",
                ]
                if domain == "test242":
                    cmd += ["--segmenter", ""]
            print(f"[GPU {gpu}] {label} {domain} main eval...", flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)

        dest_r2 = OUT / f"v7_reval2_{domain}_{label}"
        if not (dest_r2 / "receipt.json").is_file():
            cmd_r2 = [
                PY, "-u", "scripts/eval_v6_reval2_ols.py",
                "--kind", "v2", "--checkpoint", str(ckpt), "--eta", str(eta),
                "--domain", domain, "--out", str(dest_r2), "--device", "cuda",
            ]
            print(f"[GPU {gpu}] {label} {domain} reval2+ols...", flush=True)
            subprocess.run(cmd_r2, cwd=ROOT, env=env, check=True)


def run_spectral_audit(device: torch.device, extra_v2_ckpts: list[tuple[str, Path, float]] | None = None,
                       out_dir: Path | None = None) -> None:
    """Compute exact 2D FFT Nyquist corner energy fraction and 2D Haar subband energies on CMRx TEST."""
    out_dir = out_dir or (OUT / "spectral_audit_cmrx_test")
    out_dir.mkdir(parents=True, exist_ok=True)
    paths = read_manifest(CMRX, ROOT / "data/splits/TEST.txt")

    h, w = 128, 128
    win = torch.outer(torch.hann_window(h, device=device), torch.hann_window(w, device=device))
    yy, xx = torch.meshgrid(torch.arange(h, device=device), torch.arange(w, device=device), indexing="ij")
    corners = torch.zeros((h, w), dtype=torch.bool, device=device)
    for cy, cx in ((0, 0), (0, w - 1), (h - 1, 0), (h - 1, w - 1)):
        corners |= ((yy - cy) ** 2 + (xx - cx) ** 2) <= 10 ** 2
    dc_mask = ((yy - h // 2) ** 2 + (xx - w // 2) ** 2) <= 3 ** 2
    non_dc = ~dc_mask

    # Load baseline models
    bvsr, _, _, _ = load_baseline_checkpoint(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt", device)
    bvsr_dif_p = ROOT / "runs/baselines/basicvsr_pp_diffeo_allpairs_w050_320kf/model.pt"
    if not bvsr_dif_p.is_file():
        cands = list(ROOT.glob("runs/*basicvsr*allpairs*w050*/model.pt")) + list(ROOT.glob("runs/baselines/*basicvsr*allpairs*w050*/model.pt"))
        bvsr_dif_p = cands[0] if cands else None
    bvsr_dif = load_baseline_checkpoint(bvsr_dif_p, device)[0] if bvsr_dif_p else None
    i2sb_dif_p = ROOT / "runs_v6_media/i2sb_diffeo_w010_320kf/model.pt"
    i2sb_dif = load_baseline_checkpoint(i2sb_dif_p, device)[0] if i2sb_dif_p.is_file() else None

    v2_specs = [
        ("v2_sel_eta045", ROOT / "runs_v6_media/v2_w050_rho085_seed20261119/model.pt", 0.45),
        ("v2_sel_eta100", ROOT / "runs_v6_media/v2_w050_rho085_seed20261119/model.pt", 1.00),
        ("v2_det_eta045", ROOT / "runs_v6_media/v2_selected_det_residual/model.pt", 0.45),
        ("v2_det_eta100", ROOT / "runs_v6_media/v2_selected_det_residual/model.pt", 1.00),
        ("v2_open_hh_eta045", ROOT / "runs_v6_media/v2_selected_open_hh/model.pt", 0.45),
        ("v2_flow_only_eta045", ROOT / "runs_v6_media/v2_selected_flow_only/model.pt", 0.45),
        ("v2_no_stop_grad_eta045", ROOT / "runs_v6_media/v2_selected_no_stop_grad/model.pt", 0.45),
    ]
    if extra_v2_ckpts:
        v2_specs.extend(extra_v2_ckpts)

    loaded_v2 = {lbl: (load_v2_checkpoint(p, device), eta) for lbl, p, eta in v2_specs if p.is_file()}

    arm_names = ["HR_Reference", "BasicVSR++"]
    if bvsr_dif is not None:
        arm_names.append("BasicVSR++_Diffeo_w050")
    if i2sb_dif is not None:
        arm_names.append("I2SB_Diffeo_w010")
    arm_names.extend(loaded_v2.keys())

    per_patient: dict[tuple[str, str], list[dict]] = {}
    from baselines.registry import infer_baseline_cine

    with torch.no_grad():
        for idx, path in enumerate(paths):
            pid = path.name.split("_")[0]
            hr, _ = normalized_cine(load_cine(path, key="HR", layout="HWT"))
            lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
            hr_g = hr.to(device)
            det_g = bvsr(lr.to(device), (h, w))

            preds = {"HR_Reference": hr_g, "BasicVSR++": det_g}
            if bvsr_dif is not None:
                preds["BasicVSR++_Diffeo_w050"] = bvsr_dif(lr.to(device), (h, w))
            if i2sb_dif is not None:
                sr_i2, _ = infer_baseline_cine(i2sb_dif, "i2sb", lr, (h, w), nfe=4, seed=20261119, device=device)
                preds["I2SB_Diffeo_w010"] = sr_i2.to(device)
            for lbl, ((m, cfg), eta) in loaded_v2.items():
                gen = torch.Generator(device=device).manual_seed(20261119)
                preds[lbl] = m(lr[None].to(device), (h, w), rho=cfg["rho"], eta=eta, generator=gen)[0]

            for arm, sr in preds.items():
                # 2D Haar subbands (image & residual vs BasicVSR++)
                c_img, _ = haar_dwt(sr)
                e_img = c_img.square().mean(dim=(0, 2, 3)).cpu().numpy()
                c_res, _ = haar_dwt(sr - det_g)
                e_res = c_res.square().mean(dim=(0, 2, 3)).cpu().numpy()
                # Temporal difference Haar energy
                c_td, _ = haar_dwt(sr[1:] - sr[:-1])
                e_td = c_td.square().mean(dim=(0, 2, 3)).cpu().numpy()
                # 2D FFT corner Nyquist power fraction
                centered = (sr[:, 0] - sr[:, 0].mean(dim=(-2, -1), keepdim=True)) * win[None]
                pwr = torch.fft.fftshift(torch.fft.fft2(centered), dim=(-2, -1)).abs().square()
                nyq_frac = float((pwr[:, corners].sum() / pwr[:, non_dc].sum().clamp_min(1e-12)).item())
                # Also high-freq axial (LH/HL) vs diagonal (HH) energy ratio relative to total high-freq
                hf_sum = float(e_img[1] + e_img[2] + e_img[3]) + 1e-12
                row = {
                    "fft_nyquist_corner_frac": nyq_frac,
                    "img_LL": float(e_img[0]), "img_LH": float(e_img[1]), "img_HL": float(e_img[2]), "img_HH": float(e_img[3]),
                    "res_LL": float(e_res[0]), "res_LH": float(e_res[1]), "res_HL": float(e_res[2]), "res_HH": float(e_res[3]),
                    "td_LL": float(e_td[0]), "td_LH": float(e_td[1]), "td_HL": float(e_td[2]), "td_HH": float(e_td[3]),
                    "img_HH_frac_of_HF": float(e_img[3] / hf_sum),
                }
                per_patient.setdefault((arm, pid), []).append(row)
            if (idx + 1) % 60 == 0:
                print(f"Spectral audit: {idx+1}/{len(paths)} cines", flush=True)

    summary_rows = []
    patient_rows = []
    keys = list(next(iter(per_patient.values()))[0].keys())
    for arm in arm_names:
        pids = sorted({pid for (a, pid) in per_patient if a == arm})
        p_means = []
        for pid in pids:
            vals = per_patient[(arm, pid)]
            prow = {"arm": arm, "patient": pid}
            for k in keys:
                prow[k] = float(np.mean([v[k] for v in vals]))
            patient_rows.append(prow)
            p_means.append(prow)
        srow = {"arm": arm, "n_patients": len(pids)}
        for k in keys:
            srow[k] = float(np.mean([pm[k] for pm in p_means]))
        summary_rows.append(srow)

    with (out_dir / "spectral_per_patient.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(patient_rows[0].keys()))
        w.writeheader()
        w.writerows(patient_rows)
    with (out_dir / "spectral_summary.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"Saved spectral audit -> {out_dir / 'spectral_summary.csv'}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--gpu", type=int, default=0)
    p.add_argument("--skip-eval", action="store_true")
    p.add_argument("--extra-v2", action="append", default=[], help="label:ckpt_path:eta")
    p.add_argument("--spectral-out", default=None)
    args = p.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    if not args.skip_eval:
        run_eval_pair("v2_sel_eta100", ROOT / "runs_v6_media/v2_w050_rho085_seed20261119/model.pt", 1.00, args.gpu)
        run_eval_pair("v2_det_eta045", ROOT / "runs_v6_media/v2_selected_det_residual/model.pt", 0.45, args.gpu)
    extra = []
    for item in args.extra_v2:
        lbl, pth, eta = item.split(":")
        extra.append((lbl, Path(pth), float(eta)))
    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpu)
    run_spectral_audit(torch.device("cuda" if torch.cuda.is_available() else "cpu"), extra,
                       Path(args.spectral_out) if args.spectral_out else None)


if __name__ == "__main__":
    main()
