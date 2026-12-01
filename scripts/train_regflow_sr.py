#!/usr/bin/env python3
"""Unified trainer for same-backbone RegFlow-SR & ablation arms on cardiac cine MRI.

Supported arms (--arm):
  - isoreg            : deterministic latent regression (zero noise input)
  - flow_base         : CFM + shortcut flow matching (F320k equivalent)
  - tdcons            : CFM + shortcut + pixel-difference L1 on NFE1 decode (TD320k equiv)
  - regflow_warp_only : CFM + shortcut + BidirectionalMotionAlign (no DiffeoMotionLoss)
  - regflow_loss_only : CFM + shortcut + DiffeoMotionLoss (no BidirectionalMotionAlign)
  - regflow_full      : CFM + shortcut + BidirectionalMotionAlign + DiffeoMotionLoss
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
import copy
import csv
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from data.cine_datasets import CineCache, CineWindowPairDataset
from regflow_sr.cli import (
    data_protocol,
    infinite_batches,
    input_config,
    load_checkpoint,
    resolve_device,
    run_metadata,
    seed_everything,
    sync,
    training_summary,
    validate_training,
    write_json,
)
from regflow_sr.data import degrade_window
from regflow_sr.flow import FlowObjective, VelocityNet, update_ema
from regflow_sr.motion_align import AlignedConditionEncoder
from regflow_sr.motion_losses import DiffeoMotionLoss, load_frozen_hr_reg


ARM_CONFIGS = {
    "isoreg": dict(mode="isoreg", use_align=False, use_td=False, use_motion_loss=False),
    "isoreg_diffeo": dict(mode="isoreg", use_align=False, use_td=False, use_motion_loss=True),
    "flow_base": dict(mode="flow", use_align=False, use_td=False, use_motion_loss=False),
    "tdcons": dict(mode="flow", use_align=False, use_td=True, use_motion_loss=False),
    "regflow_warp_only": dict(mode="flow", use_align=True, use_td=False, use_motion_loss=False),
    "regflow_loss_only": dict(mode="flow", use_align=False, use_td=False, use_motion_loss=True),
    "regflow_full": dict(mode="flow", use_align=True, use_td=False, use_motion_loss=True),
}


def nfe1_decode(
    velocity: VelocityNet,
    cond: torch.Tensor,
    codec,
    lr: torch.Tensor,
    lr_window: torch.Tensor,
    out_size: tuple[int, int],
) -> torch.Tensor:
    """Single-step Euler flow integration (t=0, step_size=1) followed by differentiable frozen codec decode."""
    batch = lr.shape[0]
    latent_hw = codec.latent_size(out_size)
    z0 = torch.randn(
        (batch, codec.latent_channels, *latent_hw),
        dtype=lr.dtype,
        device=lr.device,
    )
    t = z0.new_zeros((batch,))
    step_size = z0.new_ones((batch,))
    vel_pred = velocity(z0, t, cond, step_size=step_size)
    z_hat = z0 + vel_pred
    return codec.decode(z_hat, lr, out_size, lr_window=lr_window)


def temporal_difference_l1(
    pred_a: torch.Tensor,
    pred_b: torch.Tensor,
    hr_a: torch.Tensor,
    hr_b: torch.Tensor,
    valid_mask: torch.Tensor,
) -> torch.Tensor:
    residual = (pred_b - pred_a) - (hr_b - hr_a)
    if valid_mask.dtype != torch.bool:
        valid_mask = valid_mask.bool()
    if not bool(valid_mask.any()):
        return residual.new_zeros(())
    return residual[valid_mask].abs().mean()


def _step_optimizers(
    loss: torch.Tensor,
    opt_main: torch.optim.Optimizer,
    main_params: list[torch.nn.Parameter],
    opt_align: torch.optim.Optimizer | None = None,
    align_params: list[torch.nn.Parameter] | None = None,
) -> float:
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss: training stopped rather than silently skipping updates")
    opt_main.zero_grad(set_to_none=True)
    if opt_align is not None:
        opt_align.zero_grad(set_to_none=True)
    loss.backward()
    grad_norm = float(torch.nn.utils.clip_grad_norm_(main_params, 1.0, error_if_nonfinite=True))
    if opt_align is not None and align_params:
        torch.nn.utils.clip_grad_norm_(align_params, 1.0, error_if_nonfinite=True)
    opt_main.step()
    if opt_align is not None:
        opt_align.step()
    return grad_norm


def train(args: argparse.Namespace) -> Path:
    validate_training(args)
    if args.arm not in ARM_CONFIGS:
        raise ValueError(f"Unknown arm {args.arm!r}")
    arm_cfg = ARM_CONFIGS[args.arm]
    if arm_cfg["use_motion_loss"] and not args.reg_hr:
        raise ValueError(f"--reg-hr is required for arm={args.arm}")

    seed_everything(args.seed)
    device = resolve_device(args.device)

    if args.mc_ky4:
        from baselines.train_baseline import _BaselineCineCache
        cache = _BaselineCineCache(args.data_root, args.list, key=args.key, layout=args.layout, mc_ky4=True)
    else:
        cache = CineCache(args.data_root, args.list, key=args.key, layout=args.layout)
    dataset = CineWindowPairDataset(
        args.data_root,
        args.list,
        key=args.key,
        layout=args.layout,
        condition_mode=args.condition_mode,
        cache=cache,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        drop_last=False,
        generator=torch.Generator().manual_seed(args.seed),
    )

    if args.mc_ky4:
        from regflow_sr.codec import DetailCodec
        checkpoint = torch.load(args.codec, map_location=device, weights_only=True)
        if checkpoint.get('stage') != 'codec_mc_ky4':
            raise ValueError('multicoil training requires codec_mc_ky4')
        codec = DetailCodec(**checkpoint['architecture']).to(device)
        codec.load_state_dict(checkpoint['codec'], strict=True)
        codec.condition_mode = 'three-frame'
        codec.eval().requires_grad_(False)
    else:
        checkpoint, codec = load_checkpoint(args.codec, device)
        if checkpoint["stage"] != "codec":
            raise ValueError("--codec must point to a stage='codec' checkpoint")
        if checkpoint["input_config"] != input_config(args):
            raise ValueError("condition_mode must match pretrained codec")
        if checkpoint["data_protocol"] != data_protocol(args):
            raise ValueError("data_protocol must match pretrained codec")

    condition = AlignedConditionEncoder(
        copy.deepcopy(codec.condition_encoder),
        use_motion_align=arm_cfg["use_align"],
        align_channels=args.align_channels,
        max_disp=args.max_disp,
    ).to(device).requires_grad_(True).train()
    condition_ema = copy.deepcopy(condition).requires_grad_(False).eval()

    arch = checkpoint["architecture"]
    flow_arch = dict(
        latent_channels=arch["latent_channels"],
        condition_channels=arch["latent_channels"],
        width=args.flow_width,
    )
    velocity = VelocityNet(**flow_arch).to(device).train()
    velocity_ema = copy.deepcopy(velocity).requires_grad_(False).eval()

    objective = FlowObjective(args.shortcut_fraction, args.shortcut_weight)
    motion_loss_fn = None
    if arm_cfg["use_motion_loss"]:
        reg_hr = load_frozen_hr_reg(args.reg_hr, device)
        motion_loss_fn = DiffeoMotionLoss(
            reg_hr,
            gamma=args.gamma,
            alpha_jac=args.alpha_jac,
            beta_cyc=args.beta_cyc,
        ).to(device)

    main_params = list(condition.condition_encoder.parameters()) + list(velocity.parameters())
    align_params = list(condition.motion_align.parameters()) if condition.motion_align is not None else []
    parameters = main_params + align_params
    optimizer = torch.optim.AdamW(main_params, lr=args.lr)
    align_optimizer = (
        torch.optim.AdamW(align_params, lr=args.align_lr, eps=1e-8, weight_decay=1e-4)
        if align_params
        else None
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    start_step = 0
    existing_rows: list[dict[str, str]] = []
    if getattr(args, "resume", None):
        resume_path = Path(args.resume)
        resume_ckpt = torch.load(resume_path, map_location=device, weights_only=True)
        if resume_ckpt.get("stage") != "regflow_sr" or resume_ckpt.get("arm") != args.arm:
            raise ValueError(f"Resume checkpoint {resume_path} does not match arm={args.arm}")
        start_step = int(resume_ckpt["completed_steps"])
        velocity.load_state_dict(resume_ckpt["velocity"], strict=True)
        velocity_ema.load_state_dict(resume_ckpt["velocity_ema"], strict=True)
        condition.load_state_dict(resume_ckpt["condition"], strict=True)
        condition_ema.load_state_dict(resume_ckpt["condition_ema"], strict=True)
        opt_sidecar = resume_path.with_name(f"opt_{start_step}.pt")
        if opt_sidecar.is_file():
            opt_state = torch.load(opt_sidecar, map_location=device, weights_only=True)
            optimizer.load_state_dict(opt_state["optimizer"])
            if align_optimizer is not None and opt_state.get("align_optimizer") is not None:
                align_optimizer.load_state_dict(opt_state["align_optimizer"])
        loss_csv_path = out / "loss.csv"
        if loss_csv_path.is_file():
            with loss_csv_path.open("r", newline="") as f:
                for row in csv.DictReader(f):
                    if int(row["step"]) <= start_step:
                        existing_rows.append(row)
        print(f"Resuming {args.arm} from {resume_path} at step {start_step}/{args.steps} (kept {len(existing_rows)} loss rows)", flush=True)

    metadata = run_metadata(args, "regflow_sr")
    metadata["arm"] = args.arm
    metadata["arm_config"] = arm_cfg
    metadata["input_config"] = input_config(args)
    metadata["data_protocol"] = data_protocol(args)
    if args.mc_ky4:
        metadata['data_protocol'] = {'degradation': 'native_multicoil_ky4', 'scale_hw': [4, 1],
                                     'normalization': 'whole HR cine max; same divisor for LR'}
    metadata["training_frames_indexed"] = len(dataset)
    metadata["training_data_root_resolved"] = str(cache.root)
    metadata["codec_sha256"] = hashlib.sha256(Path(args.codec).read_bytes()).hexdigest()
    if args.reg_hr:
        metadata["reg_hr_sha256"] = hashlib.sha256(Path(args.reg_hr).read_bytes()).hexdigest()
    if start_step > 0:
        metadata["resumed_from"] = str(args.resume)
        metadata["resumed_step"] = start_step
    write_json(out / "run.json", metadata)

    iterator = infinite_batches(loader)
    order_digest = hashlib.sha256()
    for _ in range(start_step):
        batch = next(iterator)
        order_digest.update(repr(list(zip(batch["name"], batch["frame"].tolist()))).encode())
        _ = random.uniform(args.scale_min, args.scale_max)

    sync(device)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    fieldnames = [
        "step",
        "total",
        "fm",
        "shortcut",
        "td",
        "motion",
        "dvf",
        "jac",
        "cyc",
        "align_smooth",
        "align_photo",
        "phi_mean",
        "grad_norm",
    ]

    use_bf16 = getattr(args, "amp", "none") == "bf16" and device.type == "cuda"
    if args.mc_ky4 and start_step:
        raise ValueError('multicoil exposure accounting does not yet support resume')
    frame_exposure = 0
    motion_pair_exposure = 0

    with (out / "loss.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        if existing_rows:
            writer.writerows(existing_rows)
            stream.flush()
        for step in range(start_step + 1, args.steps + 1):
            batch = next(iterator)
            order_digest.update(repr(list(zip(batch["name"], batch["frame"].tolist()))).encode())
            hr = batch["hr_center"].to(device)
            frame_exposure += hr.shape[0]
            hr_window = batch["hr_window"].to(device)
            scale = random.uniform(args.scale_min, args.scale_max)
            if args.mc_ky4:
                lr_window = batch['lr_window'].to(device)
                lr = lr_window[:, 1:2]
            else:
                lr, lr_window, _ = degrade_window(hr_window, scale, args.degradation)
            out_size = tuple(hr.shape[-2:])

            with torch.no_grad():
                target, _ = codec.encode_target(hr, lr)

            amp_ctx = (
                torch.amp.autocast("cuda", dtype=torch.bfloat16)
                if use_bf16
                else nullcontext()
            )
            with amp_ctx:
                with torch.no_grad():
                    c_ema = condition_ema(lr_window, out_size)
                c, aux_align = condition(lr_window, out_size, return_aux=True)

                if arm_cfg["mode"] == "isoreg":
                    pred_lat = velocity(torch.zeros_like(target), 0.0, c, 1.0)
                    loss_fm = F.mse_loss(pred_lat.float(), target.float())
                    loss_sc = loss_fm.new_zeros(())
                    total = loss_fm
                else:
                    losses = objective(velocity, velocity_ema, target, c, ema_condition=c_ema)
                    loss_fm = losses["fm"]
                    loss_sc = losses["shortcut"]
                    total = losses["total"]

                if arm_cfg["use_align"]:
                    if args.align_smooth_weight > 0.0:
                        total = total + args.align_smooth_weight * aux_align["align_smooth"].float()
                    if args.align_photo_weight > 0.0:
                        total = total + args.align_photo_weight * aux_align["align_photo"].float()

                loss_td = total.new_zeros(())
                loss_mot = total.new_zeros(())
                loss_dvf = total.new_zeros(())
                loss_jac = total.new_zeros(())
                loss_cyc = total.new_zeros(())

                if arm_cfg["use_td"] or arm_cfg["use_motion_loss"]:
                    hr_n = batch["hr_next"].to(device)
                    hr_window_n = batch["hr_next_window"].to(device)
                    valid = batch["valid_pair"].to(device)
                    if arm_cfg['use_motion_loss']:
                        motion_pair_exposure += int(valid.sum())
                    if args.mc_ky4:
                        lr_window_n = batch['lr_next_window'].to(device)
                        lr_n = lr_window_n[:, 1:2]
                    else:
                        lr_n, lr_window_n, _ = degrade_window(hr_window_n, scale, args.degradation)
                    c_n = condition(lr_window_n, out_size)

                    if arm_cfg["mode"] == "isoreg":
                        pred_a = codec.decode(pred_lat, lr, out_size, lr_window=lr_window)
                        pred_lat_n = velocity(torch.zeros_like(target), 0.0, c_n, 1.0)
                        pred_b = codec.decode(pred_lat_n, lr_n, out_size, lr_window=lr_window_n)
                    else:
                        pred_a = nfe1_decode(velocity, c, codec, lr, lr_window, out_size)
                        pred_b = nfe1_decode(velocity, c_n, codec, lr_n, lr_window_n, out_size)

                    if arm_cfg["use_td"]:
                        loss_td = temporal_difference_l1(pred_a.float(), pred_b.float(), hr, hr_n, valid)
                        total = total + args.td_weight * loss_td

                    if arm_cfg["use_motion_loss"] and motion_loss_fn is not None:
                        mloss = motion_loss_fn(pred_a, pred_b, hr, hr_n, valid)
                        loss_mot = mloss["motion"]
                        loss_dvf = mloss["dvf"]
                        loss_jac = mloss["jac"]
                        loss_cyc = mloss["cyc"]
                        total = total + args.motion_weight * loss_mot

            grad_norm = _step_optimizers(total, optimizer, main_params, align_optimizer, align_params)
            update_ema(velocity_ema, velocity, args.ema_decay)
            update_ema(condition_ema, condition, args.ema_decay)

            if "phi_prev" in aux_align:
                phi_mean = float(
                    0.5 * (aux_align["phi_prev"].detach().abs().mean() + aux_align["phi_next"].detach().abs().mean())
                )
            else:
                phi_mean = 0.0

            row = {
                "step": step,
                "total": float(total.detach()),
                "fm": float(loss_fm.detach()),
                "shortcut": float(loss_sc.detach()),
                "td": float(loss_td.detach()),
                "motion": float(loss_mot.detach()),
                "dvf": float(loss_dvf.detach()),
                "jac": float(loss_jac.detach()),
                "cyc": float(loss_cyc.detach()),
                "align_smooth": float(aux_align["align_smooth"].detach()),
                "align_photo": float(aux_align["align_photo"].detach()),
                "phi_mean": phi_mean,
                "grad_norm": grad_norm,
            }
            writer.writerow(row)
            if step == start_step + 1 or step % args.log_every == 0 or step == args.steps:
                stream.flush()
                print(
                    f"[{args.arm} {step}/{args.steps}] tot={row['total']:.5f} fm={row['fm']:.5f} "
                    f"mot={row['motion']:.5f} (dvf={row['dvf']:.4f}, jac={row['jac']:.4f}, cyc={row['cyc']:.4f}) "
                    f"td={row['td']:.5f} photo={row['align_photo']:.5f} |phi|={row['phi_mean']:.4f}",
                    flush=True,
                )
            if args.save_every > 0 and step % args.save_every == 0 and step < args.steps:
                _save_ckpt(out / f"ckpt_{step}.pt", args, arm_cfg, arch, flow_arch, codec, velocity, velocity_ema, condition, condition_ema, metadata, step)
                torch.save(
                    {
                        "optimizer": optimizer.state_dict(),
                        "align_optimizer": align_optimizer.state_dict() if align_optimizer is not None else None,
                        "step": step,
                    },
                    out / f"opt_{step}.pt",
                )

    training_summary(out, device, start, parameters, order_digest)
    if args.mc_ky4:
        (out / 'exposure.json').write_text(json.dumps({'target_frame_exposure': frame_exposure,
            'motion_pair_exposure': motion_pair_exposure}, indent=2) + '\n')
    final_path = out / "model.pt"
    _save_ckpt(final_path, args, arm_cfg, arch, flow_arch, codec, velocity, velocity_ema, condition, condition_ema, metadata, args.steps)
    print(f"Saved checkpoint: {final_path}", flush=True)
    return final_path


def _save_ckpt(path: Path, args, arm_cfg, arch, flow_arch, codec, velocity, velocity_ema, condition, condition_ema, metadata, step: int):
    torch.save(
        {
            "format_version": 2,
            "stage": "regflow_sr",
            "arm": args.arm,
            "mode": arm_cfg["mode"],
            "input_config": input_config(args),
            "data_protocol": metadata['data_protocol'],
            "architecture": arch,
            "flow_architecture": flow_arch,
            "align_config": {
                "use_motion_align": arm_cfg["use_align"],
                "align_channels": args.align_channels,
                "max_disp": args.max_disp,
            },
            "codec": codec.state_dict(),
            "velocity": velocity.state_dict(),
            "velocity_ema": velocity_ema.state_dict(),
            "condition": condition.state_dict(),
            "condition_ema": condition_ema.state_dict(),
            "metadata": metadata,
            "completed_steps": step,
        },
        path,
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train RegFlow-SR and same-backbone ablation arms")
    p.add_argument("--arm", required=True, choices=list(ARM_CONFIGS))
    p.add_argument(
        "--data-root",
        default="/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr",
    )
    p.add_argument("--list", default=str(WS_ROOT / "data/splits/TRAIN.txt"))
    p.add_argument('--mc-ky4', action='store_true', help='Use native aligned multicoil ky4 inputs')
    p.add_argument("--out", required=True)
    p.add_argument(
        "--codec",
        default="/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs/codec_24k_seed20261119_20261118T175148Z/codec/codec.pt",
    )
    p.add_argument("--reg-hr", default=str(WS_ROOT / "runs/diffeo_reg_hr/reg_hr_frozen.pt"))
    p.add_argument("--key", default="HR")
    p.add_argument("--layout", default="HWT")
    p.add_argument("--condition-mode", default="three-frame")
    p.add_argument("--patch-size", type=int, default=0)
    p.add_argument("--max-frames", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=2)
    p.add_argument("--steps", type=int, default=160000)
    p.add_argument("--lr", type=float, default=5e-5)
    p.add_argument("--scale-min", type=float, default=4.0)
    p.add_argument("--scale-max", type=float, default=4.0)
    p.add_argument("--degradation", default="fourier_magnitude")
    p.add_argument("--flow-width", type=int, default=128)
    p.add_argument("--ema-decay", type=float, default=0.999)
    p.add_argument("--shortcut-fraction", type=float, default=0.25)
    p.add_argument("--shortcut-weight", type=float, default=1.0)
    p.add_argument("--align-channels", type=int, default=32)
    p.add_argument("--max-disp", type=float, default=12.0)
    p.add_argument("--align-smooth-weight", type=float, default=1e-3)
    p.add_argument("--align-photo-weight", type=float, default=0.1)
    p.add_argument("--align-lr", type=float, default=3e-4)
    p.add_argument("--amp", choices=("none", "bf16"), default="none")
    p.add_argument("--td-weight", type=float, default=10.0)
    p.add_argument("--motion-weight", type=float, default=0.5)
    p.add_argument("--gamma", type=float, default=5.0)
    p.add_argument("--alpha-jac", type=float, default=0.5)
    p.add_argument("--beta-cyc", type=float, default=0.1)
    p.add_argument("--seed", type=int, default=20261119)
    p.add_argument("--log-every", type=int, default=100)
    p.add_argument("--save-every", type=int, default=40000)
    p.add_argument("--resume", default=None)
    p.add_argument("--device", default="auto")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
