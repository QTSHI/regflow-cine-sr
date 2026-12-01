#!/usr/bin/env python3
"""Extract real reconstructed cines and frozen ResUNet segmentations for v6 publication figures."""
from __future__ import annotations

import hashlib
import json
import os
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

CMRX_ROOT = Path("/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr")
ACDC_ROOT = ROOT / "data" / "acdc_noleak"
MC_ROOT = ROOT / "data" / "cmrx_multicoil_ky4"
SEG_CKPT = "/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt"
OUT_DIR = ROOT / "final_media_handoff_v6" / "figures_data"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for b in iter(lambda: f.read(1048576), b""):
            h.update(b)
    return h.hexdigest()


@torch.no_grad()
def select_best_lv_slice(paths: list[Path], segmenter, device: torch.device, prefer_prefix: str | None = None) -> Path:
    best_path = None
    best_score = -1.0
    candidates = [p for p in paths if (prefer_prefix is None or prefer_prefix in p.name)] or paths
    for p in candidates[:40]:
        hr, _ = normalized_cine(load_cine(p, key="HR", layout="HWT"))
        seg = segmenter(hr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()
        lv_areas = (seg == 3).sum(axis=(1, 2))
        myo_areas = (seg == 2).sum(axis=(1, 2))
        if lv_areas.min() >= 80 and myo_areas.min() >= 80:
            excursion = float(lv_areas.max() - lv_areas.min())
            if excursion > best_score:
                best_score = excursion
                best_path = p
    if best_path is None:
        best_path = candidates[len(candidates) // 2]
    return best_path


@torch.no_grad()
def run_models_iso(hr_path: Path, segmenter, device: torch.device) -> dict:
    hr, _ = normalized_cine(load_cine(hr_path, key="HR", layout="HWT"))
    lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
    out_size = tuple(hr.shape[-2:])

    specs = [
        ("HR Reference", "hr", None, 1),
        ("BasicVSR++", "baseline", ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt", 1),
        ("BasicVSR++ + Diffeo (w=0.50)", "baseline", ROOT / "runs/baselines/basicvsr_pp_diffeo_allpairs_w050_320kf/model.pt", 1),
        ("I2SB-NFE4", "baseline", ROOT / "runs/baselines/i2sb_320kf/model.pt", 4),
        ("I2SB + Diffeo (w=0.10)", "baseline", ROOT / "runs_v6_media/i2sb_diffeo_w010_320kf/model.pt", 4),
        ("RegFlow-SR v1", "flow", ROOT / "runs/regflow_full_160k/model.pt", 1),
        ("RegFlow-SR v2", "v2", ROOT / "runs_v6_media/v2_w050_rho085_seed20261119/model.pt", 1),
    ]

    frames_list = []
    segs_list = []
    labels = []

    for label, kind, ckpt, nfe in specs:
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
            sr, _ = reconstruct_v2_cine(vm, vcfg, lr, out_size, seed=20261119, eta=0.45, device=device)
            del vm
        seg = segmenter(sr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy().astype(np.int32)
        frames_list.append(sr[:, 0].cpu().numpy().astype(np.float32))
        segs_list.append(seg)
        labels.append(label)

    hr_seg = segs_list[0]
    ys, xs = np.where(np.any(hr_seg == 3, axis=0))
    x_pos = int(round(float(xs.mean()))) if len(xs) else out_size[1] // 2
    lv_areas = (hr_seg == 3).sum(axis=(1, 2))
    ed_idx = int(np.argmax(lv_areas))
    es_idx = int(np.argmin(lv_areas))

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
def run_models_mc(mc_path: Path, segmenter, device: torch.device) -> dict:
    hr, factor = normalized_cine(load_cine(mc_path, key="HR", layout="HWT"))
    with np.load(mc_path, allow_pickle=False) as data:
        lr = torch.from_numpy(np.array(data["LR"] / factor, dtype=np.float32, copy=True))[:, None]
        zf = torch.from_numpy(np.array(data["ZF"] / factor, dtype=np.float32, copy=True))[:, None]
    out_size = tuple(hr.shape[-2:])

    specs = [
        ("HR RSS", "hr", None, 1),
        ("Zero-Filled RSS", "zf", None, 1),
        ("BasicVSR++", "baseline", ROOT / "runs_v6_media/basicvsr_pp_mc/model.pt", 1),
        ("BasicVSR++ + Diffeo (w=0.50)", "baseline", ROOT / "runs_v6_media/basicvsr_pp_diffeo_mc_w050/model.pt", 1),
        ("RegFlow-SR v1", "flow", ROOT / "runs_v6_media/regflow_full_mc_ky4/model.pt", 1),
        ("RegFlow-SR v2", "v2", ROOT / "runs_v6_media/regflow_v2_mc_ky4/model.pt", 1),
    ]

    frames_list = []
    segs_list = []
    labels = []

    for label, kind, ckpt, nfe in specs:
        if kind == "hr":
            sr = hr.clone()
        elif kind == "zf":
            sr = zf.clone()
        elif kind == "baseline":
            m, mname, _, _ = load_baseline_checkpoint(ckpt, device)
            sr, _ = infer_baseline_cine(
                m, mname, lr, out_size, batch_size=2, nfe=nfe, seed=20261119, device=device,
                zf_t1hw=zf if MODEL_PARADIGM[mname] == "bridge_window" else None
            )
            del m
        elif kind == "flow":
            codec, cond, vel, mode = load_sr_arm(str(ckpt), None, device)
            sr, _ = reconstruct_arm_cine(codec, cond, vel, mode, lr, out_size, steps=1, seed=20261119, batch_size=2, device=device)
            del codec, cond, vel
        elif kind == "v2":
            vm, vcfg = load_v2_checkpoint(ckpt, device)
            sr, _ = reconstruct_v2_cine(vm, vcfg, lr, out_size, seed=20261119, eta=0.45, device=device)
            del vm
        seg = segmenter(sr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy().astype(np.int32)
        frames_list.append(sr[:, 0].cpu().numpy().astype(np.float32))
        segs_list.append(seg)
        labels.append(label)

    hr_seg = segs_list[0]
    ys, xs = np.where(np.any(hr_seg == 3, axis=0))
    x_pos = int(round(float(xs.mean()))) if len(xs) else out_size[1] // 2
    lv_areas = (hr_seg == 3).sum(axis=(1, 2))
    ed_idx = int(np.argmax(lv_areas))
    es_idx = int(np.argmin(lv_areas))

    return {
        "frames": np.stack(frames_list, axis=0),
        "segmentations": np.stack(segs_list, axis=0),
        "labels": np.array(labels),
        "x_position": np.array(x_pos, dtype=np.int32),
        "ed_frame": np.array(ed_idx, dtype=np.int32),
        "es_frame": np.array(es_idx, dtype=np.int32),
        "source_file": np.array(mc_path.name),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda:0")
    segmenter = load_cardiac_segmenter(SEG_CKPT, device)

    cmrx_paths = read_manifest(CMRX_ROOT, ROOT / "data/splits/TEST.txt")
    acdc_paths = read_manifest(ACDC_ROOT / "hr", ACDC_ROOT / "ACDC_TEST20_STRATIFIED.txt")
    mc_paths = read_manifest(MC_ROOT, ROOT / "data/splits/TEST.txt")

    cmrx_sel = select_best_lv_slice(cmrx_paths, segmenter, device)
    acdc_sel = select_best_lv_slice(acdc_paths, segmenter, device, prefer_prefix="patient025")
    mc_sel = MC_ROOT / cmrx_sel.name if (MC_ROOT / cmrx_sel.name).is_file() else select_best_lv_slice(mc_paths, segmenter, device)

    print("Selected slices:", cmrx_sel.name, acdc_sel.name, mc_sel.name)

    cmrx_out = OUT_DIR / "cmrx_test_qualitative.npz"
    acdc_out = OUT_DIR / "acdc20s_qualitative.npz"
    mc_out = OUT_DIR / "mc_ky4_qualitative.npz"

    np.savez_compressed(cmrx_out, **run_models_iso(cmrx_sel, segmenter, device))
    np.savez_compressed(acdc_out, **run_models_iso(acdc_sel, segmenter, device))
    np.savez_compressed(mc_out, **run_models_mc(mc_sel, segmenter, device))

    receipt = {
        "cmrx_test_qualitative": {"file": str(cmrx_out.relative_to(ROOT)), "slice": cmrx_sel.name, "sha256": sha256_file(cmrx_out)},
        "acdc20s_qualitative": {"file": str(acdc_out.relative_to(ROOT)), "slice": acdc_sel.name, "sha256": sha256_file(acdc_out)},
        "mc_ky4_qualitative": {"file": str(mc_out.relative_to(ROOT)), "slice": mc_sel.name, "sha256": sha256_file(mc_out)},
    }
    (OUT_DIR / "qualitative_arrays_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print("Saved qualitative arrays:", json.dumps(receipt, indent=2))


if __name__ == "__main__":
    main()
