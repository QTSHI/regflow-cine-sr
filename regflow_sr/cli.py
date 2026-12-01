"""Two-stage training, LR-only inference and explicitly synthetic smoke checks."""

from __future__ import annotations

import argparse
import copy
import csv
import hashlib
import json
import math
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from . import __version__
from .codec import DetailCodec
from .data import CineFrames, load_cine, make_lr, read_manifest, cine_windows, degrade_window
from .flow import FlowObjective, VelocityNet, euler_sample, update_ema
from .metrics import gradient_loss, image_metrics, temporal_difference_error


PAPER = "https://arxiv.org/html/2605.22147v1"


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n")


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_device(name):
    if name == "auto":
        name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is not available; use --device cpu or a CUDA PyTorch environment")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("This prototype has been designed for CPU/CUDA; other devices are not validated")
    return device


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def new_run(out):
    directory = Path(out)
    directory.mkdir(parents=True, exist_ok=False)
    return directory


def run_metadata(args, stage):
    metadata = {
        "implementation": "受 FlowGS 启发的轻量三帧 Gaussian-FM 原型",
        "version": __version__, "paper": PAPER, "stage": stage,
        "torch_version": str(torch.__version__), "arguments": vars(args),
        "evidence_boundary": "Functional prototype; no claim of official reproduction or clinical performance.",
    }
    if getattr(args, "list", None):
        path = Path(args.list)
        metadata["manifest_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return metadata


def architecture(args):
    return dict(latent_channels=args.latent_channels, width=args.width,
                kernel_count=args.kernel_count, radius=args.radius, query_chunk=args.query_chunk)


def dataset_loader(args):
    dataset = CineFrames(args.data_root, args.list, key=args.key, layout=args.layout,
                         patch_size=args.patch_size, max_frames=args.max_frames,
                         condition_mode=getattr(args, "condition_mode", "center"))
    if not len(dataset):
        raise ValueError("Training dataset has no frames")
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=True,
                        num_workers=0, drop_last=False,
                        generator=torch.Generator().manual_seed(args.seed))
    return dataset, loader


def infinite_batches(loader):
    while True:
        yield from loader


def validate_training(args):
    if args.steps < 1 or args.batch_size < 1 or args.log_every < 1:
        raise ValueError("steps, batch-size, log-every must be positive")
    if not (math.isfinite(args.lr) and args.lr > 0):
        raise ValueError("learning rate must be finite and positive")
    if not (1 <= args.scale_min <= args.scale_max and math.isfinite(args.scale_max)):
        raise ValueError("scales must satisfy 1 <= scale-min <= scale-max")


def input_config(args):
    return {"condition_mode": getattr(args, "condition_mode", "center"),
            "condition_channels": 3, "boundary_rule": "replicate"}


def data_protocol(args):
    return {"normalization": "whole HR cine / max(abs(HR)); zero cine unchanged",
            "lr_normalization": "none", "degradation": args.degradation,
            "fft_norm": "forward", "scale_min": args.scale_min, "scale_max": args.scale_max,
            "patch_size": args.patch_size, "key": args.key, "layout": args.layout}


def training_summary(out, device, start, parameters, order_digest):
    sync(device)
    write_json(out / "training_summary.json", {
        "seconds": time.perf_counter() - start,
        "peak_allocated_bytes": torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None,
        "trainable_parameters": sum(p.numel() for p in parameters),
        "sample_order_sha256": order_digest.hexdigest(), "finite_losses_and_gradients": True})


def finish_step(loss, optimizer, parameters):
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite loss: training stopped rather than silently skipping updates")
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    gradient_norm = torch.nn.utils.clip_grad_norm_(parameters, 1.0, error_if_nonfinite=True)
    optimizer.step()
    return float(gradient_norm)


def pretrain(args):
    validate_training(args)
    if args.kl_weight < 0 or args.gradient_weight < 0:
        raise ValueError("loss weights must be nonnegative")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    dataset, loader = dataset_loader(args)
    codec = DetailCodec(**architecture(args)).to(device).train()
    codec.condition_mode = input_config(args)["condition_mode"]
    parameters = list(codec.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    out = new_run(args.out)
    metadata = run_metadata(args, "codec")
    metadata["input_config"] = input_config(args)
    metadata["data_protocol"] = data_protocol(args)
    metadata["training_frames_indexed"] = len(dataset)
    metadata["training_data_root_resolved"] = str(dataset.root)
    metadata["training_cines"] = [str(path.relative_to(dataset.root)) for path in dataset.files]
    write_json(out / "run.json", metadata)
    (out / "frozen_manifest.txt").write_text(Path(args.list).read_text())
    iterator = infinite_batches(loader)
    history = []
    order_digest = hashlib.sha256()
    sync(device)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with (out / "loss.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "total", "l1", "gradient", "kl",
                                                    "grad_norm", "nominal_scale", "scale_h", "scale_w"])
        writer.writeheader()
        for step in range(1, args.steps + 1):
            batch = next(iterator)
            order_digest.update(repr(list(zip(batch["name"], batch["frame"].tolist()))).encode())
            hr = batch["hr_center"].to(device)
            hr_window = batch["hr_window"].to(device)
            scale = random.uniform(args.scale_min, args.scale_max)
            lr, lr_window, effective = degrade_window(hr_window, scale, args.degradation)
            target, kl = codec.encode_target(hr, lr)
            sr = codec.decode(target, lr, hr.shape[-2:], lr_window=lr_window)
            l1 = F.l1_loss(sr, hr)
            gradient = gradient_loss(sr, hr)
            total = l1 + args.kl_weight * kl + args.gradient_weight * gradient
            grad_norm = finish_step(total, optimizer, parameters)
            row = dict(step=step, total=float(total.detach()), l1=float(l1.detach()),
                       gradient=float(gradient.detach()), kl=float(kl.detach()), grad_norm=grad_norm,
                       nominal_scale=scale, scale_h=effective[0], scale_w=effective[1])
            history.append(row)
            writer.writerow(row)
            if step == 1 or step == args.steps or step % args.log_every == 0:
                stream.flush()
                print(f"codec {step}/{args.steps}: L1={row['l1']:.6f}, scale={scale:.3f}", flush=True)
    training_summary(out, device, start, parameters, order_digest)
    codec.eval()
    checkpoint = {"format_version": 2, "input_config": input_config(args), "data_protocol": data_protocol(args), "stage": "codec", "architecture": architecture(args),
                  "codec": codec.state_dict(), "metadata": metadata, "completed_steps": args.steps}
    torch.save(checkpoint, out / "codec.pt")
    return out / "codec.pt", history


def load_checkpoint(path, device):
    # Accept only this program's tensor/basic-type checkpoints, using safe loading.
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("format_version") != 2 or checkpoint.get("stage") not in ("codec", "flow"):
        raise ValueError("Unsupported checkpoint: legacy one-channel/v1 checkpoints require retraining with this three-channel MVP; no silent migration")
    config = checkpoint.get("input_config", {})
    if config.get("condition_channels") != 3 or config.get("boundary_rule") != "replicate" or config.get("condition_mode") not in ("center", "three-frame"):
        raise ValueError("Invalid checkpoint window configuration")
    codec = DetailCodec(**checkpoint["architecture"]).to(device)
    codec.condition_mode = config["condition_mode"]
    codec.input_config = config
    codec.load_state_dict(checkpoint["codec"], strict=True)
    codec.eval().requires_grad_(False)
    return checkpoint, codec


def train_flow(args):
    validate_training(args)
    if not 0 <= args.ema_decay < 1:
        raise ValueError("ema-decay must lie in [0,1)")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    dataset, loader = dataset_loader(args)
    checkpoint, codec = load_checkpoint(args.codec, device)
    if checkpoint["stage"] != "codec":
        raise ValueError("--codec must point to the codec-stage checkpoint")
    if checkpoint["input_config"] != input_config(args):
        raise ValueError("flow condition mode must match pretrained codec")
    if checkpoint["data_protocol"] != data_protocol(args):
        raise ValueError("flow data protocol must match pretrained codec")
    condition = copy.deepcopy(codec.condition_encoder).requires_grad_(True).train()
    condition_ema = copy.deepcopy(condition).requires_grad_(False).eval()
    arch = checkpoint["architecture"]
    flow_arch = dict(latent_channels=arch["latent_channels"], condition_channels=arch["latent_channels"],
                     width=args.flow_width)
    velocity = VelocityNet(**flow_arch).to(device).train()
    velocity_ema = copy.deepcopy(velocity).requires_grad_(False).eval()
    objective = FlowObjective(args.shortcut_fraction, args.shortcut_weight)
    parameters = list(condition.parameters()) + list(velocity.parameters())
    optimizer = torch.optim.AdamW(parameters, lr=args.lr)
    out = new_run(args.out)
    metadata = run_metadata(args, "flow")
    metadata["input_config"] = input_config(args)
    metadata["data_protocol"] = data_protocol(args)
    metadata["training_frames_indexed"] = len(dataset)
    metadata["training_data_root_resolved"] = str(dataset.root)
    metadata["training_cines"] = [str(path.relative_to(dataset.root)) for path in dataset.files]
    metadata["codec_sha256"] = hashlib.sha256(Path(args.codec).read_bytes()).hexdigest()
    metadata["codec_training_metadata"] = checkpoint["metadata"]
    write_json(out / "run.json", metadata)
    (out / "frozen_manifest.txt").write_text(Path(args.list).read_text())
    iterator = infinite_batches(loader)
    history = []
    order_digest = hashlib.sha256()
    sync(device)
    start = time.perf_counter()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    with (out / "loss.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=["step", "total", "fm", "shortcut", "grad_norm",
                                                    "nominal_scale", "scale_h", "scale_w"])
        writer.writeheader()
        for step in range(1, args.steps + 1):
            batch = next(iterator)
            order_digest.update(repr(list(zip(batch["name"], batch["frame"].tolist()))).encode())
            hr = batch["hr_center"].to(device)
            hr_window = batch["hr_window"].to(device)
            scale = random.uniform(args.scale_min, args.scale_max)
            lr, lr_window, effective = degrade_window(hr_window, scale, args.degradation)
            with torch.no_grad():
                target, _ = codec.encode_target(hr, lr)
                c_ema = condition_ema(lr_window, hr.shape[-2:])
            c = condition(lr_window, hr.shape[-2:])
            losses = objective(velocity, velocity_ema, target, c, ema_condition=c_ema)
            grad_norm = finish_step(losses["total"], optimizer, parameters)
            update_ema(velocity_ema, velocity, args.ema_decay)
            update_ema(condition_ema, condition, args.ema_decay)
            row = {name: float(losses[name].detach()) for name in ("total", "fm", "shortcut")}
            row.update(step=step, grad_norm=grad_norm, nominal_scale=scale,
                       scale_h=effective[0], scale_w=effective[1])
            history.append(row)
            writer.writerow(row)
            if step == 1 or step == args.steps or step % args.log_every == 0:
                stream.flush()
                print(f"flow {step}/{args.steps}: loss={row['total']:.6f}, SC={row['shortcut']:.6f}", flush=True)
    training_summary(out, device, start, parameters, order_digest)
    torch.save({"format_version": 2, "input_config": input_config(args), "data_protocol": data_protocol(args), "stage": "flow", "architecture": arch, "flow_architecture": flow_arch,
                "codec": codec.state_dict(), "velocity": velocity.state_dict(),
                "velocity_ema": velocity_ema.state_dict(), "condition": condition.state_dict(),
                "condition_ema": condition_ema.state_dict(), "metadata": metadata,
                "completed_steps": args.steps}, out / "flow.pt")
    return out / "flow.pt", history


def load_inference(path, device, use_online=False):
    checkpoint, codec = load_checkpoint(path, device)
    if checkpoint["stage"] != "flow":
        raise ValueError("Inference needs a trained flow checkpoint, not the HR-assisted codec checkpoint")
    velocity = VelocityNet(**checkpoint["flow_architecture"]).to(device)
    condition = copy.deepcopy(codec.condition_encoder).to(device)
    velocity.load_state_dict(checkpoint["velocity" if use_online else "velocity_ema"], strict=True)
    condition.load_state_dict(checkpoint["condition" if use_online else "condition_ema"], strict=True)
    velocity.eval().requires_grad_(False)
    condition.eval().requires_grad_(False)
    return codec, condition, velocity


@torch.no_grad()
def reconstruct_cine(codec, condition, velocity, lr, out_size, steps=1, seed=20261011, batch_size=1):
    """LR-only center-frame generation conditioned on full-cine windows.

    Input lr [T,1,H,W] can reside on CPU. Return CPU SR and timing metadata.
    One NFE refers to each frame's velocity update, not one call for the cine.
    """
    if lr.ndim != 4 or lr.shape[1] != 1 or len(lr) < 1 or batch_size < 1:
        raise ValueError("Expected nonempty LR cine [T,1,H,W] and positive batch-size")
    device = next(codec.parameters()).device
    generator = torch.Generator(device=device).manual_seed(seed)
    outputs = []
    total_calls = 0
    sync(device)
    start = time.perf_counter()
    # Construct from the full cine before batching, and draw all independent noise
    # at once so the sampling seed has the same meaning for every batch size.
    windows = cine_windows(lr, getattr(codec, "condition_mode", "center"))
    initial_noise = torch.randn((len(lr), codec.latent_channels, *codec.latent_size(out_size)),
                                device=device, dtype=lr.dtype, generator=generator)
    for first in range(0, len(lr), batch_size):
        batch = lr[first:first + batch_size].to(device)
        window = windows[first:first + batch_size].to(device)
        c = condition(window, out_size)
        z, nfe = euler_sample(velocity, c, steps=steps,
                             initial_noise=initial_noise[first:first + batch_size])
        sr = codec.decode(z, batch, out_size, lr_window=window)
        if not torch.isfinite(sr).all():
            raise FloatingPointError("Nonfinite generated image")
        outputs.append(sr.cpu())
        total_calls += nfe
    sync(device)
    duration = time.perf_counter() - start
    return torch.cat(outputs), {"model_seconds": duration, "seconds_per_frame": duration / len(lr),
                               "velocity_nfe_per_frame": steps, "velocity_calls_total": total_calls,
                               "frames": len(lr), "batch_size": batch_size,
                               "condition_mode": getattr(codec, "condition_mode", "center"),
                               "condition_channels": 3, "boundary_rule": "replicate",
                               "timing_includes": "LR transfer, condition encoder, Euler flow, codec/renderer, output CPU transfer",
                               "timing_excludes": "file loading, normalization, metrics; no warm-up; not a benchmark"}


def normalized_cine(array):
    factor = float(np.abs(array).max())
    if factor == 0:
        factor = 1.0
    return torch.from_numpy(np.array(array / factor, dtype=np.float32, copy=True))[:, None], factor


def output_size(lr, args):
    if args.height is not None or args.width is not None:
        if args.height is None or args.width is None or args.height < 1 or args.width < 1:
            raise ValueError("Specify both positive --height and --width")
        size = (args.height, args.width)
    else:
        if not (args.scale is not None and math.isfinite(args.scale) and args.scale >= 1):
            raise ValueError("Specify --scale >=1 or both --height and --width")
        size = tuple(max(1, round(n * args.scale)) for n in lr.shape[-2:])
    if any(a < b for a, b in zip(size, lr.shape[-2:])):
        raise ValueError("SR output dimensions must not be smaller than LR")
    return size


def infer(args):
    device = resolve_device(args.device)
    codec, condition, velocity = load_inference(args.checkpoint, device, args.online)
    array = load_cine(args.input, key=args.key, layout=args.layout)
    if args.normalization == "max_abs":
        lr, factor = normalized_cine(array)
    else:
        lr = torch.from_numpy(array.copy())[:, None]
        factor = 1.0
    size = output_size(lr, args)
    out = Path(args.out)
    if out.suffix != ".npy":
        raise ValueError("--out must end in .npy")
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError("Refusing to overwrite an existing inference result")
    sr, timings = reconstruct_cine(codec, condition, velocity, lr, size, args.steps,
                                  args.seed, args.batch_size)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Restore only the LR-derived intensity scale; HR never participates here.
    np.save(out, (sr[:, 0].numpy() * factor).astype(np.float32))
    metadata = run_metadata(args, "inference")
    metadata.update(timings, output_shape=list(sr[:, 0].shape), lr_normalization_factor=factor,
                    effective_scale=[size[i] / lr.shape[-2 + i] for i in (0, 1)],
                    center_frame_latent=True, temporal_consistency_guaranteed=False,
                    output_clipped=False)
    write_json(out.with_suffix(".json"), metadata)
    print(f"Saved {out}; shape={tuple(sr[:, 0].shape)}, NFE/frame={args.steps}")
    return sr, metadata


def evaluate(args):
    if args.limit < 0 or args.batch_size < 1:
        raise ValueError("limit must be nonnegative; batch-size must be positive")
    if not args.scales or any(not math.isfinite(s) or s < 1 for s in args.scales):
        raise ValueError("Evaluation scales must be finite and >=1")
    device = resolve_device(args.device)
    codec, condition, velocity = load_inference(args.checkpoint, device, args.online)
    paths = read_manifest(args.data_root, args.list)
    if args.limit:
        paths = paths[:args.limit]
    checkpoint_metadata = torch.load(args.checkpoint, map_location="cpu", weights_only=True)["metadata"]
    root = Path(args.data_root).resolve()
    test_names = {str(path.relative_to(root)) for path in paths}
    overlaps = set()
    comparable_stages = []
    for stage_metadata in (checkpoint_metadata, checkpoint_metadata.get("codec_training_metadata", {})):
        if stage_metadata.get("training_data_root_resolved") == str(root):
            comparable_stages.append(stage_metadata.get("stage", "unknown"))
            overlaps.update(test_names.intersection(stage_metadata.get("training_cines", [])))
    if overlaps and not args.allow_training_overlap:
        raise ValueError("Evaluation contains training cines: " + ", ".join(sorted(overlaps)[:5])
                         + "; use a held-out list, or --allow-training-overlap for labeled diagnostics")
    out = new_run(args.out)
    rows = []
    warmed = False
    for path_index, path in enumerate(paths):
        hr, _ = normalized_cine(load_cine(path, key=args.key, layout=args.layout))
        for scale in args.scales:
            lr, effective = make_lr(hr, scale, args.degradation)
            if not warmed:
                reconstruct_cine(codec, condition, velocity, lr, hr.shape[-2:],
                                 args.steps, args.seed, args.batch_size)
                warmed = True
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            sr, timings = reconstruct_cine(codec, condition, velocity, lr, hr.shape[-2:],
                                          args.steps, args.seed, args.batch_size)
            peak_bytes = torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
            sync(device)
            base_start = time.perf_counter()
            base = F.interpolate(lr.to(device), size=hr.shape[-2:], mode="bicubic", align_corners=False).cpu()
            sync(device)
            base_seconds = time.perf_counter() - base_start
            if path_index < getattr(args, "save_cines", 0):
                # Local-only derived magnitude images; no identifying name in figure files.
                np.savez_compressed(out / f"cine_{path_index:03d}_scale_{scale:g}.npz",
                                    hr=hr[:, 0].numpy(), lr=lr[:, 0].numpy(),
                                    sr=sr[:, 0].numpy(), bicubic=base[:, 0].numpy())
            for label, prediction in (("prototype", sr), ("bicubic", base)):
                scores = image_metrics(prediction.clamp(0, 1) if args.clip_metrics else prediction, hr)
                row = {"name": str(path.relative_to(Path(args.data_root).resolve())), "method": label,
                       "nominal_scale": scale, "scale_h": effective[0], "scale_w": effective[1],
                       "frames": len(hr), "psnr": float(scores["psnr"].mean()),
                       "ssim": float(scores["ssim"].mean()), "mae": float(scores["mae"].mean()),
                       "temporal_difference_mae": temporal_difference_error(prediction, hr),
                       "model_seconds": timings["model_seconds"] if label == "prototype" else base_seconds,
                       "peak_allocated_bytes": peak_bytes if label == "prototype" else None,
                       "velocity_nfe_per_frame": args.steps if label == "prototype" else 0}
                rows.append(row)
            print(f"evaluated {path.name}, nominal scale={scale:g}, actual={effective}", flush=True)
    if not rows:
        raise ValueError("Evaluation manifest has no cines")
    with (out / "cine_metrics.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    metadata = run_metadata(args, "evaluation")
    metadata.update(aggregation="per-cine means; correlated frames are not independent patient samples",
                    degradation_note="Synthetic HR-derived LR; fourier_magnitude is not measured multi-coil k-space",
                    metrics_clip_sr=args.clip_metrics, psnr_peak=1, ssim="valid Gaussian sigma=1.5, window<=11",
                    timing="One full-cine warm-up per evaluation; actual full-cine wall time includes transfers, encoders, Euler, renderer; single measurement, no repeated speed benchmark",
                    input_config=codec.input_config,
                    checkpoint_sha256=hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest(),
                    training_cine_overlap=sorted(overlaps), overlap_comparable_stages=comparable_stages,
                    subject_identity_independence="Not verified automatically; requires subject/source mapping")
    write_json(out / "evaluation.json", metadata)
    return rows


def synthetic_data(out):
    """Moving ellipses for software tests only, not patient images or MRI simulation."""
    yy, xx = np.mgrid[-1:1:24j, -1:1:24j]
    out.mkdir(parents=True, exist_ok=False)
    for index in range(3):
        frames = []
        for t in range(3):
            center = .08 * math.sin(t * 2 * math.pi / 3 + index)
            image = np.exp(-((xx - center)**2 / .13 + yy**2 / .21))
            image += .2 * np.exp(-((xx + .35)**2 + (yy - .2)**2) / .04)
            frames.append(image.astype(np.float32))
        np.save(out / f"SYNTHETIC_{index:03}.npy", np.stack(frames))
    (out / "TRAIN.txt").write_text("SYNTHETIC_000.npy\nSYNTHETIC_001.npy\n")
    (out / "TEST.txt").write_text("SYNTHETIC_002.npy\n")


def smoke(args):
    torch.set_num_threads(1)
    out = new_run(args.out)
    synthetic_data(out / "synthetic_data")
    common = dict(condition_mode=getattr(args, "condition_mode", "center"), data_root=str(out / "synthetic_data"), list=str(out / "synthetic_data/TRAIN.txt"),
                  key="HR", layout="HWT", patch_size=24, max_frames=0, batch_size=2,
                  scale_min=2., scale_max=4., degradation="bicubic", device="cpu", seed=args.seed,
                  steps=args.steps, lr=.001, log_every=max(1, args.steps // 2))
    codec_args = argparse.Namespace(**common, out=str(out / "codec_stage"), latent_channels=4, width=8,
                                   kernel_count=4, radius=1, query_chunk=128, kl_weight=1e-6, gradient_weight=0.)
    codec_path, codec_history = pretrain(codec_args)
    flow_args = argparse.Namespace(**common, out=str(out / "flow_stage"), codec=str(codec_path), flow_width=8,
                                  ema_decay=.9, shortcut_fraction=.25, shortcut_weight=1.)
    flow_path, flow_history = train_flow(flow_args)
    codec, condition, velocity = load_inference(flow_path, torch.device("cpu"))
    hr, _ = normalized_cine(load_cine(out / "synthetic_data/SYNTHETIC_002.npy"))
    lr, _ = make_lr(hr, 4., "bicubic")
    np.save(out / "lr_only.npy", lr[:, 0].numpy())
    dimensions = []
    for scale in (2., 2.5, 3.3, 4.):
        size = tuple(round(n * scale) for n in lr.shape[-2:])
        sr, timings = reconstruct_cine(codec, condition, velocity, lr, size, seed=args.seed)
        if tuple(sr.shape) != (3, 1, *size) or timings["velocity_nfe_per_frame"] != 1:
            raise AssertionError("Unexpected output shape or NFE")
        sr_repeat, _ = reconstruct_cine(codec, condition, velocity, lr, size, seed=args.seed)
        torch.testing.assert_close(sr, sr_repeat, rtol=0, atol=0)
        dimensions.append({"nominal_scale": scale, "output_shape": list(sr[:, 0].shape),
                           "effective_scale": [size[i] / lr.shape[-2 + i] for i in (0, 1)], "nfe_per_frame": 1})
    infer_args = argparse.Namespace(checkpoint=str(flow_path), input=str(out / "lr_only.npy"),
                                   out=str(out / "sr.npy"), key="LR", layout="HWT", scale=4., height=None,
                                   width=None, device="cpu", online=False, steps=1, batch_size=1, seed=args.seed)
    infer_args.normalization = "none"
    infer(infer_args)
    report = {"test_data": "Synthetic moving ellipses; no patient MRI", "clinical_performance": "NOT_EVALUATED",
              "codec_training_steps": len(codec_history), "flow_training_steps": len(flow_history),
              "codec_first_l1": codec_history[0]["l1"], "codec_last_l1": codec_history[-1]["l1"],
              "losses_finite": all(math.isfinite(row["total"]) for row in codec_history + flow_history),
              "shortcut_updates_observed": sum(row["shortcut"] > 0 for row in flow_history),
              "checkpoint_reload": "passed", "lr_only_inference": "passed",
              "fixed_seed_repeatability_cpu": "passed", "scale_outputs": dimensions,
              "warning": "Output sizes establish software support, not restored anatomical detail or scale generalization."}
    write_json(out / "smoke_report.json", report)
    print(f"Synthetic smoke check passed: {out / 'smoke_report.json'}", flush=True)
    return report


def parser():
    p = argparse.ArgumentParser(description="FlowGS-inspired lightweight three-frame Gaussian-FM prototype")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("pretrain", "train-flow"):
        q = sub.add_parser(name)
        q.add_argument("--data-root", required=True)
        q.add_argument("--list", required=True)
        q.add_argument("--out", required=True, help="New run directory; existing directories are rejected")
        q.add_argument("--key", default="HR")
        q.add_argument("--layout", choices=["HWT", "THW"], default="HWT", help="MAT layout; NPY/NPZ always THW")
        q.add_argument("--condition-mode", choices=["center", "three-frame"], default="center")
        q.add_argument("--patch-size", type=int, default=0)
        q.add_argument("--max-frames", type=int, default=0)
        q.add_argument("--batch-size", type=int, default=4)
        q.add_argument("--steps", type=int, default=2000)
        q.add_argument("--lr", type=float, default=1e-4)
        q.add_argument("--scale-min", type=float, default=4.)
        q.add_argument("--scale-max", type=float, default=4.)
        q.add_argument("--degradation", choices=["bicubic", "fourier_magnitude"], default="fourier_magnitude")
        q.add_argument("--device", default="auto")
        q.add_argument("--seed", type=int, default=20261011)
        q.add_argument("--log-every", type=int, default=100)
    q = sub.choices["pretrain"]
    q.add_argument("--latent-channels", type=int, default=4)
    q.add_argument("--width", type=int, default=32)
    q.add_argument("--kernel-count", type=int, default=16)
    q.add_argument("--radius", type=int, default=3)
    q.add_argument("--query-chunk", type=int, default=4096)
    q.add_argument("--kl-weight", type=float, default=1e-6)
    q.add_argument("--gradient-weight", type=float, default=0.)
    q = sub.choices["train-flow"]
    q.add_argument("--codec", required=True)
    q.add_argument("--flow-width", type=int, default=32)
    q.add_argument("--ema-decay", type=float, default=.999)
    q.add_argument("--shortcut-fraction", type=float, default=.25)
    q.add_argument("--shortcut-weight", type=float, default=1.)
    q = sub.add_parser("infer")
    q.add_argument("--input", required=True, help="LR-only .npy/.npz/.mat cine")
    q.add_argument("--key", default="LR")
    q.add_argument("--layout", choices=["HWT", "THW"], default="HWT")
    q.add_argument("--out", required=True, help="New .npy result and accompanying .json")
    q.add_argument("--scale", type=float)
    q.add_argument("--normalization", choices=["none", "max_abs"], default="none",
                   help="none preserves preprocessed LR; max_abs uses LR-only scaling, explicitly selected")
    q.add_argument("--height", type=int)
    q.add_argument("--width", type=int)
    q = sub.add_parser("evaluate")
    q.add_argument("--data-root", required=True)
    q.add_argument("--list", required=True)
    q.add_argument("--out", required=True)
    q.add_argument("--key", default="HR")
    q.add_argument("--layout", choices=["HWT", "THW"], default="HWT")
    q.add_argument("--scales", type=float, nargs="+", default=[4.])
    q.add_argument("--degradation", choices=["bicubic", "fourier_magnitude"], default="fourier_magnitude")
    q.add_argument("--limit", type=int, default=0)
    q.add_argument("--save-cines", type=int, default=0, help="Save first N local comparison sequences")
    q.add_argument("--clip-metrics", action="store_true", help="Clip SR to [0,1] for image metrics; temporal metric stays raw")
    q.add_argument("--allow-training-overlap", action="store_true", help="Permit explicitly labeled training-set diagnostics")
    for name in ("infer", "evaluate"):
        q = sub.choices[name]
        q.add_argument("--checkpoint", required=True)
        q.add_argument("--device", default="auto")
        q.add_argument("--steps", type=int, default=1)
        q.add_argument("--batch-size", type=int, default=1)
        q.add_argument("--seed", type=int, default=20261011)
        q.add_argument("--online", action="store_true", help="Use paired online models instead of the default paired EMA")
    q = sub.add_parser("smoke")
    q.add_argument("--condition-mode", choices=["center", "three-frame"], default="center")
    q.add_argument("--out", required=True)
    q.add_argument("--steps", type=int, default=12)
    q.add_argument("--seed", type=int, default=20261011)
    return p


def main():
    args = parser().parse_args()
    try:
        {"pretrain": pretrain, "train-flow": train_flow, "infer": infer,
         "evaluate": evaluate, "smoke": smoke}[args.command](args)
    except (ValueError, FileNotFoundError, FileExistsError, FloatingPointError) as error:
        print(f"Error: {error}", file=sys.stderr)
        raise SystemExit(2) from error

