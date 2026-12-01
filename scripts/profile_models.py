#!/usr/bin/env python3
"""Profile model parameters and synchronized synthetic-cine inference on one GPU."""

from __future__ import annotations

import argparse
import csv
import gc
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from baselines.registry import infer_baseline_cine, load_baseline_checkpoint
from scripts.eval_cine_suite import load_sr_arm, reconstruct_arm_cine, reconstruct_v2_cine


def parameters(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", default="paper_tables/model_resource_ledger.csv")
    parser.add_argument("--frames", type=int, default=12)
    parser.add_argument("--size", type=int, default=128)
    parser.add_argument("--repeats", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--device", default="cuda")
    parser.add_argument('--kind', choices=('all', 'v2'), default='all')
    parser.add_argument('--checkpoint', help='v2 checkpoint for --kind v2')
    parser.add_argument('--eta', type=float, default=1.)
    args = parser.parse_args()
    if min(args.frames, args.size, args.repeats, args.batch_size) < 1 or args.size % 4:
        parser.error("dimensions, repeats, and batch-size must be positive; size must be divisible by 4")
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        parser.error("a CUDA GPU is required for the resource ledger")
    generator = torch.Generator().manual_seed(20261119)
    lr = torch.rand(args.frames, 1, args.size // 4, args.size // 4, generator=generator)
    size = (args.size, args.size)
    base = ROOT / "runs/baselines"
    flow_root = Path("/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs")
    arms = [("Bicubic", "bicubic", None, 1, 1),
            ("Flow-Base", "flow", flow_root / "g0_trainflow_160k_seed20261119_20261118T180826Z/F/flow.pt", 1, 1),
            ("IsoReg", "flow", flow_root / "isoreg_160k_seed20261119_20261118T191831Z/isoreg/regression.pt", 1, 1)]
    arms += [(name, "flow", ROOT / "runs" / directory / "model.pt", 1, 1) for name, directory in (
        ("TD-cons", "tdcons_160k"), ("Warp-Only", "regflow_warp_only_160k"),
        ("Loss-Only", "regflow_loss_only_160k"), ("RegFlow-SR w0.25", "regflow_full_w025_160k"),
        ("RegFlow-SR", "regflow_full_160k"), ("RegFlow-SR w0.1", "regflow_full_w010_matched_160k"),
        ("RegFlow-SR w1.0", "regflow_full_w100_matched_160k"),
        ("RegFlow-SR seed20261120", "regflow_full_seed20261120_160k"),
        ("RegFlow-SR seed20261121", "regflow_full_seed20261121_160k"))]
    arms += [(name, "baseline", base / directory / "model.pt", nfe, samples) for name, directory, nfe, samples in (
        ("SwinIR", "swinir_320kf", 1, 1), ("MambaIR", "mambair_320kf", 1, 1),
        ("STADNet", "stadnet_320kf", 1, 1), ("BasicVSR", "basicvsr_320kf", 1, 1),
        ("BasicVSR++", "basicvsr_pp_320kf", 1, 1), ("I2SB-NFE1", "i2sb_320kf", 1, 1),
        ("I2SB-NFE4", "i2sb_320kf", 4, 1), ("I2SB-NFE4-K4", "i2sb_320kf", 4, 4),
        ("BasicVSR++ w0.5", "basicvsr_pp_diffeo_w05_320kf", 1, 1),
        ("BasicVSR++ w0.25", "basicvsr_pp_diffeo_w025_320kf", 1, 1))]
    if args.kind == 'v2':
        if not args.checkpoint:
            parser.error('--checkpoint is required for --kind v2')
        arms = [('RegFlow-SR v2', 'v2', Path(args.checkpoint), 1, 1)]
    rows = []
    for label, kind, checkpoint, nfe, samples in arms:
        gc.collect()
        torch.cuda.empty_cache()
        codec_n = velocity_n = condition_n = align_n = 0
        if kind == "flow":
            codec, condition, velocity, mode = load_sr_arm(str(checkpoint), None, device)
            codec_n, velocity_n, condition_n = parameters(codec), parameters(velocity), parameters(condition)
            align_n = parameters(condition.motion_align) if getattr(condition, "motion_align", None) is not None else 0
            def infer():
                return reconstruct_arm_cine(codec, condition, velocity, mode, lr, size, steps=nfe,
                                            seed=20261119, batch_size=args.batch_size, device=device)[1]
            total = codec_n + velocity_n + condition_n
        elif kind == 'v2':
            from regflow_sr.v2_haar_flow import load_v2_checkpoint
            model, config = load_v2_checkpoint(checkpoint, device)
            total = parameters(model)
            velocity_n = parameters(model.velocity)
            def infer():
                return reconstruct_v2_cine(model, config, lr, size, seed=20261119, eta=args.eta, device=device)[1]
        elif kind == "baseline":
            model, model_name, _, _ = load_baseline_checkpoint(checkpoint, device)
            total = parameters(model)
            def infer():
                return infer_baseline_cine(model, model_name, lr, size, batch_size=args.batch_size,
                                           nfe=nfe, k_samples=samples, seed=20261119, device=device)[1]
        else:
            total = 0
            def infer():
                torch.cuda.synchronize(device)
                start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                start.record()
                F.interpolate(lr.to(device), size=size, mode="bicubic", align_corners=False).cpu()
                end.record()
                torch.cuda.synchronize(device)
                return start.elapsed_time(end) / 1000
        infer()
        torch.cuda.reset_peak_memory_stats(device)
        seconds = [infer() for _ in range(args.repeats)]
        rows.append({"model": label, "parameters_m": total / 1e6, "codec_m": codec_n / 1e6,
                     "velocity_m": velocity_n / 1e6, "condition_m": condition_n / 1e6,
                     "align_m_in_condition": align_n / 1e6, "peak_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20,
                     "ms_per_cine": float(np.mean(seconds) * 1000), "ms_per_frame": float(np.mean(seconds) * 1000 / args.frames),
                     "frames": args.frames, "height": args.size, "width": args.size, "nfe": nfe, "samples": samples,
                     "batch_size": args.batch_size, "repeats": args.repeats, "gpu": torch.cuda.get_device_name(device)})
        if kind == "flow":
            del codec, condition, velocity
        elif kind in ('baseline', 'v2'):
            del model
        print(label, rows[-1], flush=True)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    main()
