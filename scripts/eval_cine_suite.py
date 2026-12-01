#!/usr/bin/env python3
"""Unified motion-fidelity evaluation script for RegFlow-SR, flow_base/isoreg, and Bicubic."""

from __future__ import annotations

import argparse
import copy
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from eval.metrics_motion import compute_lv_volume_metrics, evaluate_single_cine, load_cardiac_segmenter, resolve_case_id
from regflow_sr.cli import load_checkpoint, normalized_cine, resolve_device, sync
from regflow_sr.codec import DetailCodec
from regflow_sr.data import cine_windows, load_cine, make_lr, read_manifest
from regflow_sr.flow import VelocityNet, euler_sample
from regflow_sr.motion_align import AlignedConditionEncoder
from regflow_sr.motion_losses import load_frozen_hr_reg
from regflow_sr.eval_reg_indep import load_independent_registration


def load_sr_arm(ckpt_path: str, codec_fallback: str | None, device: torch.device):
    """Load any of: stage='regflow_sr', stage='flow', or stage='latent_regression'."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    stage = ckpt.get("stage")
    if stage not in ("flow", "latent_regression", "regflow_sr"):
        raise ValueError(f"Unsupported checkpoint stage {stage!r} in {ckpt_path}")

    codec = DetailCodec(**ckpt["architecture"]).to(device)
    codec.condition_mode = ckpt["input_config"]["condition_mode"]
    codec.input_config = ckpt["input_config"]
    codec.load_state_dict(ckpt["codec"], strict=True)
    codec.eval().requires_grad_(False)

    if stage == "latent_regression":
        flow_arch = ckpt["head_architecture"]
        vel = VelocityNet(**flow_arch).to(device).eval()
        vel.load_state_dict(ckpt["head_ema"], strict=True)
        cond = copy.deepcopy(codec.condition_encoder).to(device).eval()
        cond.load_state_dict(ckpt["condition_ema"], strict=True)
        mode = "isoreg"
    elif stage == "flow":
        flow_arch = ckpt["flow_architecture"]
        vel = VelocityNet(**flow_arch).to(device).eval()
        vel.load_state_dict(ckpt["velocity_ema"], strict=True)
        cond = copy.deepcopy(codec.condition_encoder).to(device).eval()
        cond.load_state_dict(ckpt["condition_ema"], strict=True)
        mode = "flow"
    else:
        flow_arch = ckpt["flow_architecture"]
        vel = VelocityNet(**flow_arch).to(device).eval()
        vel.load_state_dict(ckpt["velocity_ema"], strict=True)
        align_cfg = ckpt.get("align_config", {"use_motion_align": False, "align_channels": 32, "max_disp": 12.0})
        cond = AlignedConditionEncoder(
            copy.deepcopy(codec.condition_encoder),
            use_motion_align=bool(align_cfg["use_motion_align"]),
            align_channels=int(align_cfg["align_channels"]),
            max_disp=float(align_cfg["max_disp"]),
        ).to(device).eval()
        cond.load_state_dict(ckpt["condition_ema"], strict=True)
        mode = ckpt.get("mode", "flow")

    vel.requires_grad_(False)
    cond.requires_grad_(False)
    return codec, cond, vel, mode


@torch.no_grad()
def reconstruct_arm_cine(
    codec: DetailCodec,
    cond,
    vel: VelocityNet,
    mode: str,
    lr_t1hw: torch.Tensor,
    out_size: tuple[int, int],
    *,
    steps: int = 1,
    seed: int = 20261119,
    batch_size: int = 2,
    device: torch.device,
) -> tuple[torch.Tensor, float]:
    windows = cine_windows(lr_t1hw, getattr(codec, "condition_mode", "three-frame"))
    t_len = len(lr_t1hw)
    gen = torch.Generator(device=device).manual_seed(seed)
    z_shape = (t_len, codec.latent_channels, *codec.latent_size(out_size))
    if mode == "isoreg":
        noise = torch.zeros(z_shape, device=device, dtype=lr_t1hw.dtype)
    else:
        noise = torch.randn(z_shape, device=device, dtype=lr_t1hw.dtype, generator=gen)

    outs = []
    sync(device)
    t0 = time.perf_counter()
    for first in range(0, t_len, batch_size):
        lr_b = lr_t1hw[first : first + batch_size].to(device)
        win_b = windows[first : first + batch_size].to(device)
        z_b = noise[first : first + batch_size]
        c_b = cond(win_b, out_size)
        if mode == "isoreg":
            z_hat = vel(z_b, 0.0, c_b, 1.0)
        else:
            z_hat, _ = euler_sample(vel, c_b, steps=steps, initial_noise=z_b)
        sr_b = codec.decode(z_hat, lr_b, out_size, lr_window=win_b)
        outs.append(sr_b.cpu())
    sync(device)
    dt = time.perf_counter() - t0
    return torch.cat(outs, dim=0), dt


@torch.no_grad()
def reconstruct_v2_cine(model, config, lr_t1hw, out_size, *, seed, eta, device):
    gen = torch.Generator(device=device).manual_seed(seed)
    sync(device)
    t0 = time.perf_counter()
    sr = model(lr_t1hw[None].to(device), out_size, rho=config['rho'],
               eta=eta, generator=gen)[0]
    sync(device)
    return sr.cpu(), time.perf_counter() - t0


def main() -> None:
    p = argparse.ArgumentParser(description="Evaluate SR checkpoints on motion fidelity suite")
    p.add_argument("--data-root", required=True)
    p.add_argument("--list", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--label", required=True)
    p.add_argument("--checkpoint", default=None, help="Checkpoint path, or omit with --bicubic-only")
    p.add_argument('--kind', choices=('flow', 'v2', 'baseline'), default='flow')
    p.add_argument('--eta', type=float, default=1.)
    p.add_argument('--mc-ky4', action='store_true')
    p.add_argument('--mc-input', choices=('auto', 'lr', 'zf'), default='auto')
    p.add_argument('--zf-only', action='store_true', help='Evaluate stored multicoil ZF directly')
    p.add_argument('--nfe', type=int, default=4)
    p.add_argument("--bicubic-only", action="store_true")
    p.add_argument("--reg-hr", default=str(WS_ROOT / "runs/diffeo_reg_hr/reg_hr_frozen.pt"))
    p.add_argument("--segmenter", default="/home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt")
    p.add_argument("--reg-eval", default=None)
    p.add_argument("--tvl1", action="store_true", help="Compute CPU TV-L1 flow metrics")
    p.add_argument("--steps", type=int, default=1)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--seed", type=int, default=20261119)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--device", default="auto")
    args = p.parse_args()

    device = resolve_device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    paths = read_manifest(args.data_root, args.list)
    if args.limit > 0:
        paths = paths[: args.limit]
    root = Path(args.data_root).resolve()

    reg_hr = load_frozen_hr_reg(args.reg_hr, device) if args.reg_hr and Path(args.reg_hr).is_file() else None
    segmenter = load_cardiac_segmenter(args.segmenter, device) if args.segmenter and Path(args.segmenter).is_file() else None
    reg_eval = load_independent_registration(args.reg_eval, device) if args.reg_eval else None

    if args.zf_only and not args.mc_ky4:
        p.error('--zf-only requires --mc-ky4')
    if not args.bicubic_only and not args.zf_only:
        if not args.checkpoint:
            raise ValueError("--checkpoint is required unless --bicubic-only is set")
        if args.kind == 'v2':
            from regflow_sr.v2_haar_flow import load_v2_checkpoint
            v2_model, v2_config = load_v2_checkpoint(args.checkpoint, device)
        elif args.kind == 'baseline':
            from baselines.registry import load_baseline_checkpoint
            base_model, base_name, _, _ = load_baseline_checkpoint(args.checkpoint, device)
        else:
            codec, cond, vel, mode = load_sr_arm(args.checkpoint, None, device)
    else:
        codec = cond = vel = mode = None

    rows = []
    patient_vol_sr: dict[str, np.ndarray] = {}
    patient_vol_hr: dict[str, np.ndarray] = {}
    warmed = False
    for path in paths:
        hr, factor = normalized_cine(load_cine(path, key="HR", layout="HWT"))
        if args.mc_ky4:
            with np.load(path, allow_pickle=False) as data:
                lr = torch.from_numpy(np.array(data['LR'] / factor, dtype=np.float32, copy=True))[:, None]
                zf = torch.from_numpy(np.array(data['ZF'] / factor, dtype=np.float32, copy=True))[:, None]
            if lr.shape[-2:] != (32, 128) or zf.shape != hr.shape:
                raise ValueError(f'invalid multicoil inputs: {path}')
        else:
            lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
        out_size = tuple(hr.shape[-2:])

        if args.zf_only:
            sr, dt = zf, 0.
        elif args.bicubic_only:
            t0 = time.perf_counter()
            sr = F.interpolate(lr, size=out_size, mode="bicubic", align_corners=False)
            dt = time.perf_counter() - t0
        elif args.kind == 'v2':
            v2_in = zf if (args.mc_ky4 and getattr(v2_model.backbone, 'zf_unshuffle', False)) else lr
            if not warmed:
                reconstruct_v2_cine(v2_model, v2_config, v2_in, out_size, seed=args.seed, eta=args.eta, device=device)
                warmed = True
            sr, dt = reconstruct_v2_cine(v2_model, v2_config, v2_in, out_size, seed=args.seed, eta=args.eta, device=device)
        elif args.kind == 'baseline':
            from baselines.registry import MODEL_PARADIGM, infer_baseline_cine
            use_zf = args.mc_ky4 and (
                getattr(base_model, 'zf_unshuffle', False)
                or (MODEL_PARADIGM[base_name] == 'bridge_window' and args.mc_input != 'lr')
            )
            sr, dt = infer_baseline_cine(base_model, base_name, lr, out_size, batch_size=args.batch_size,
                                         nfe=args.nfe, seed=args.seed, device=device,
                                         zf_t1hw=zf if use_zf else None)
        else:
            if not warmed:
                reconstruct_arm_cine(codec, cond, vel, mode, lr, out_size, steps=args.steps, seed=args.seed, batch_size=args.batch_size, device=device)
                warmed = True
            sr, dt = reconstruct_arm_cine(
                codec, cond, vel, mode, lr, out_size, steps=args.steps, seed=args.seed, batch_size=args.batch_size, device=device
            )

        rel = path.relative_to(root).as_posix()
        pid = resolve_case_id(rel)

        roi_mask = None
        center_yx = None
        if segmenter is not None:
            with torch.no_grad():
                seg_hr = segmenter(hr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()  # [T, H, W]
                seg_sr = segmenter(sr.clamp(0.0, 1.0).to(device)).argmax(dim=1).cpu().numpy()  # [T, H, W]
            lv_area_hr = (seg_hr == 3).sum(axis=(1, 2)).astype(np.float64)
            lv_area_sr = (seg_sr == 3).sum(axis=(1, 2)).astype(np.float64)
            if pid not in patient_vol_hr:
                patient_vol_hr[pid] = lv_area_hr.copy()
                patient_vol_sr[pid] = lv_area_sr.copy()
            elif patient_vol_hr[pid].shape == lv_area_hr.shape:
                patient_vol_hr[pid] += lv_area_hr
                patient_vol_sr[pid] += lv_area_sr

            myo_union = np.any(seg_hr == 2, axis=0)
            lv_union = np.any(seg_hr == 3, axis=0)
            if int(myo_union.sum()) >= 30 and int(lv_union.sum()) >= 20:
                roi_mask = myo_union
                ys, xs = np.where(lv_union)
                center_yx = (float(ys.mean()), float(xs.mean()))

        metrics = evaluate_single_cine(sr, hr, reg_hr=reg_hr, reg_eval=reg_eval, roi_mask_hw=roi_mask, center_yx=center_yx,
                                       compute_tvl1=args.tvl1,
                                       lv_masks=(seg_sr == 3, seg_hr == 3) if segmenter is not None else None)
        row = {"name": rel, "patient": pid, "method": args.label, "seconds": dt}
        row.update(metrics)
        rows.append(row)

    csv_path = out / "per_cine_metrics.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    # Patient-equal summary (mean within patient, then across patients)
    patients = sorted({r["patient"] for r in rows})
    num_keys = [k for k in rows[0] if k not in ("name", "patient", "method")]
    summary = {"label": args.label, "n_cines": len(rows), "n_patients": len(patients), "patient_mean": {}}
    for k in num_keys:
        pvals = []
        for p_id in patients:
            vals = [r[k] for r in rows if r["patient"] == p_id and np.isfinite(r[k])]
            if vals:
                pvals.append(float(np.mean(vals)))
        summary["patient_mean"][k] = float(np.mean(pvals)) if pvals else float("nan")

    if patient_vol_hr:
        vol_rows = []
        for p_id in patients:
            if p_id in patient_vol_hr and float(np.max(patient_vol_hr[p_id])) > 0.0:
                vm = compute_lv_volume_metrics(patient_vol_sr[p_id], patient_vol_hr[p_id])
                vm["patient"] = p_id
                vm["method"] = args.label
                vol_rows.append(vm)
        if vol_rows:
            with (out / "per_patient_volume_metrics.csv").open("w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=list(vol_rows[0].keys()))
                w.writeheader()
                w.writerows(vol_rows)
            vkeys = [k for k in vol_rows[0] if k not in ("patient", "method")]
            summary["cardiac_volume_mean"] = {
                k: float(np.nanmean([r[k] for r in vol_rows])) for k in vkeys
            }

    (out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
