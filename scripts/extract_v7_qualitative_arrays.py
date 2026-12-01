#!/usr/bin/env python3
"""Extract real reconstructed cines, segmentations, and outlier slices for v7 publication figures."""
from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.registry import MODEL_PARADIGM, infer_baseline_cine, load_baseline_checkpoint
from eval.metrics_motion import load_cardiac_segmenter
from regflow_sr.cli import normalized_cine
from regflow_sr.data import load_cine, make_lr, read_manifest
from regflow_sr.v2_haar_flow import load_v2_checkpoint
from scripts.eval_cine_suite import load_sr_arm, reconstruct_arm_cine, reconstruct_v2_cine
from scripts.train_and_eval_v7_second_segmenter import CardiacAttentionUNet

CMRX_ROOT = Path("/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr")
ACDC_ROOT = ROOT / "data" / "acdc_noleak"
MC_ROOT = ROOT / "data" / "cmrx_multicoil_ky4"
TEST242_ROOT = Path("/mnt/disk1/shiquantao/flowgs_cine_mvp/experiments/lab_flowgs_independent_20261106T172600Z/P1_pex_TEST242_magcinefm_20261110T181324Z/launch_data_root/test")
TEST242_LIST = Path("/mnt/disk1/shiquantao/loop_transformer_stadnet/data/real_data_list_patient_exclusive_20261025/TEST.txt")
SEG_CKPT = "/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt"
SEG2_CKPT = ROOT / "runs_v7_media/second_segmenter_attnunet/acdc_attnunet128.pt"
OUT_DIR = ROOT / "final_media_handoff_v7" / "figures_data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def run_iso_slice(hr_path: Path, segmenter, device: torch.device, extra_spectra_arms: bool = False) -> dict:
    hr, _ = normalized_cine(load_cine(hr_path, key="HR", layout="HWT"))
    lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
    out_size = tuple(hr.shape[-2:])

    specs = [
        ("HR Reference", "hr", None, 1, 1.0),
        ("BasicVSR++", "baseline", ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt", 1, 1.0),
        ("BasicVSR++ + Diffeo (w=0.50)", "baseline", ROOT / "runs/baselines/basicvsr_pp_diffeo_allpairs_w050_320kf/model.pt", 1, 1.0),
        ("I2SB-NFE4", "baseline", ROOT / "runs/baselines/i2sb_320kf/model.pt", 4, 1.0),
        ("I2SB + Diffeo (w=0.10)", "baseline", ROOT / "runs_v6_media/i2sb_diffeo_w010_320kf/model.pt", 4, 1.0),
        ("Latent-RegFlow", "flow", ROOT / "runs/regflow_full_160k/model.pt", 1, 1.0),
        ("Wavelet-RegFlow", "v2", ROOT / "runs_v6_media/v2_w050_rho085_seed20261119/model.pt", 1, 0.45),
        ("Wavelet-RegFlow (w/o L_mot)", "v2", ROOT / "runs_v6_media/v2_selected_flow_only/model.pt", 1, 0.45),
        ("Wavelet-RegFlow (Det. eta=0.45)", "v2", ROOT / "runs_v6_media/v2_selected_det_residual/model.pt", 1, 0.45),
        ("Wavelet-RegFlow (Det. eta=1.00)", "v2", ROOT / "runs_v6_media/v2_selected_det_residual/model.pt", 1, 1.00),
    ]
    if extra_spectra_arms:
        for lbl, p in [
            ("Wavelet-RegFlow (Open HH w=0.50)", ROOT / "runs_v6_media/v2_selected_open_hh/model.pt"),
            ("Wavelet-RegFlow (HH=0 w=2.0)", ROOT / "runs_v7_media/v2_stress_w200_closed_hh/model.pt"),
            ("Wavelet-RegFlow (Open HH w=2.0)", ROOT / "runs_v7_media/v2_stress_w200_open_hh/model.pt"),
            ("Wavelet-RegFlow (HH=0 w=5.0)", ROOT / "runs_v7_media/v2_stress_w500_closed_hh/model.pt"),
            ("Wavelet-RegFlow (Open HH w=5.0)", ROOT / "runs_v7_media/v2_stress_w500_open_hh/model.pt"),
            ("Wavelet-RegFlow (Unfrozen w=0)", ROOT / "runs_v7_media/v2_unfrozen_w000/model.pt"),
            ("Wavelet-RegFlow (Unfrozen w=0.50)", ROOT / "runs_v6_media/v2_selected_no_stop_grad/model.pt"),
            ("Wavelet-RegFlow (Unfrozen lowLR)", ROOT / "runs_v7_media/v2_unfrozen_lowlr_w050/model.pt"),
        ]:
            if p.is_file():
                specs.append((lbl, "v2", p, 1, 0.45))

    frames_list, segs_list, labels = [], [], []
    for label, kind, ckpt, nfe, eta in specs:
        if kind == "hr":
            sr = hr.clone()
        elif kind == "baseline":
            m, mname, _, _ = load_baseline_checkpoint(ckpt, device)
            sr, _ = infer_baseline_cine(m, mname, lr, out_size, batch_size=2, nfe=nfe, seed=20261119, device=device)
            del m
        elif kind == "flow":
            codec, cond, vel, mode = load_sr_arm(str(ckpt), None, device)
            sr, _ = reconstruct_arm_cine(codec, cond, vel, mode, lr, out_size, steps=1, seed=20261119, batch_size=2, device=device)
            del codec, cond, vel
        elif kind == "v2":
            vm, vcfg = load_v2_checkpoint(ckpt, device)
            sr, _ = reconstruct_v2_cine(vm, vcfg, lr, out_size, seed=20261119, eta=eta, device=device)
            del vm
        seg = segmenter(sr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy().astype(np.int32) if segmenter is not None else np.zeros((hr.shape[0], *out_size), dtype=np.int32)
        frames_list.append(sr[:, 0].cpu().numpy().astype(np.float32))
        segs_list.append(seg)
        labels.append(label)

    hr_seg = segs_list[0]
    ys, xs = np.where(np.any(hr_seg == 3, axis=0))
    x_pos = int(round(float(xs.mean()))) if len(xs) else out_size[1] // 2
    lv_areas = (hr_seg == 3).sum(axis=(1, 2))
    ed_idx = int(np.argmax(lv_areas)) if lv_areas.max() > 0 else 0
    es_idx = int(np.argmin(lv_areas)) if lv_areas.max() > 0 else hr.shape[0] // 2
    return {
        "frames": np.stack(frames_list, axis=0),
        "segmentations": np.stack(segs_list, axis=0),
        "labels": np.array(labels),
        "x_position": np.array(x_pos, dtype=np.int32),
        "ed_frame": np.array(ed_idx, dtype=np.int32),
        "es_frame": np.array(es_idx, dtype=np.int32),
        "source_file": np.array(hr_path.name),
    }


@torch.no_grad()
def run_mc_slice(mc_path: Path, segmenter, device: torch.device) -> dict:
    hr, factor = normalized_cine(load_cine(mc_path, key="HR", layout="HWT"))
    with np.load(mc_path, allow_pickle=False) as data:
        lr = torch.from_numpy(np.array(data["LR"] / factor, dtype=np.float32, copy=True))[:, None]
        zf = torch.from_numpy(np.array(data["ZF"] / factor, dtype=np.float32, copy=True))[:, None]
    out_size = tuple(hr.shape[-2:])

    specs = [
        ("HR RSS", "hr", None, "auto", 1),
        ("Zero-Filled RSS", "zf", None, "auto", 1),
        ("BasicVSR++ (ZF)", "baseline", ROOT / "runs_v7_media/basicvsr_pp_mc_zf/model.pt", "zf", 1),
        ("BasicVSR++ + Diffeo (ZF)", "baseline", ROOT / "runs_v7_media/basicvsr_pp_diffeo_mc_zf_w050/model.pt", "zf", 1),
        ("I2SB-NFE4 (ZF)", "baseline", ROOT / "runs_v6_media/i2sb_mc/model.pt", "zf", 4),
        ("Wavelet-RegFlow (ZF)", "v2", ROOT / "runs_v7_media/regflow_v2_mc_zf_lpdc/model.pt", "zf", 1),
        ("Wavelet-RegFlow (LR)", "v2", ROOT / "runs_v7_media/regflow_v2_mc_ky4_lpdc/model.pt", "lr", 1),
    ]
    frames_list, segs_list, labels = [], [], []
    for label, kind, ckpt, mc_in, nfe in specs:
        if kind == "hr":
            sr = hr.clone()
        elif kind == "zf":
            sr = zf.clone()
        elif kind == "baseline":
            m, mname, _, _ = load_baseline_checkpoint(ckpt, device)
            use_zf = getattr(m, "zf_unshuffle", False) or (MODEL_PARADIGM[mname] == "bridge_window" and mc_in != "lr")
            sr, _ = infer_baseline_cine(m, mname, lr, out_size, batch_size=2, nfe=nfe, seed=20261119, device=device,
                                        zf_t1hw=zf if use_zf else None)
            del m
        elif kind == "v2":
            vm, vcfg = load_v2_checkpoint(ckpt, device)
            v2_in = zf if getattr(vm.backbone, "zf_unshuffle", False) else lr
            sr, _ = reconstruct_v2_cine(vm, vcfg, v2_in, out_size, seed=20261119, eta=0.45, device=device)
            del vm
        seg = segmenter(sr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy().astype(np.int32)
        frames_list.append(sr[:, 0].cpu().numpy().astype(np.float32))
        segs_list.append(seg)
        labels.append(label)

    hr_seg = segs_list[0]
    ys, xs = np.where(np.any(hr_seg == 3, axis=0))
    x_pos = int(round(float(xs.mean()))) if len(xs) else out_size[1] // 2
    lv_areas = (hr_seg == 3).sum(axis=(1, 2))
    return {
        "frames": np.stack(frames_list, axis=0),
        "segmentations": np.stack(segs_list, axis=0),
        "labels": np.array(labels),
        "x_position": np.array(x_pos, dtype=np.int32),
        "ed_frame": np.array(int(np.argmax(lv_areas)), dtype=np.int32),
        "es_frame": np.array(int(np.argmin(lv_areas)), dtype=np.int32),
        "source_file": np.array(mc_path.name),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)

    cmrx_sel = CMRX_ROOT / "P007_z03.npz"
    acdc_sel = ACDC_ROOT / "hr" / "patient025_z02.npz"
    mc_sel = MC_ROOT / "P007_z03.npz"
    # Pick a high-motion aortic 4D Flow cine from TEST242 for flicker comparison
    t242_paths = read_manifest(TEST242_ROOT, TEST242_LIST)
    best_t242, best_td = t242_paths[0], -1.0
    for p in t242_paths[:60]:
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        td = float((hr[1:] - hr[:-1]).square().mean())
        if td > best_td:
            best_td, best_t242 = td, p

    np.savez_compressed(OUT_DIR / "cmrx_test_qualitative_v7.npz", **run_iso_slice(cmrx_sel, segmenter, device, extra_spectra_arms=True))
    np.savez_compressed(OUT_DIR / "acdc20s_qualitative_v7.npz", **run_iso_slice(acdc_sel, segmenter, device, extra_spectra_arms=False))
    np.savez_compressed(OUT_DIR / "mc_ky4_qualitative_v7.npz", **run_mc_slice(mc_sel, segmenter, device))
    np.savez_compressed(OUT_DIR / "test242_flicker_qualitative_v7.npz", **run_iso_slice(best_t242, None, device, extra_spectra_arms=False))

    # Extract outlier patient065 mid-slice for LVEF GT forensic inspection
    out_p65 = ACDC_ROOT / "hr" / "patient065_z04.npz"
    if not out_p65.is_file():
        out_p65 = sorted((ACDC_ROOT / "hr").glob("patient065_*.npz"))[3]
    np.savez_compressed(OUT_DIR / "acdc_outlier_p065_v7.npz", **run_iso_slice(out_p65, segmenter, device, extra_spectra_arms=False))

    receipt = {f.stem: {"file": str(f.relative_to(ROOT)), "sha256": sha256_file(f)} for f in sorted(OUT_DIR.glob("*.npz"))}
    (OUT_DIR / "qualitative_arrays_v7_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Saved v7 qualitative arrays:", json.dumps(receipt, indent=2), flush=True)


if __name__ == "__main__":
    main()
