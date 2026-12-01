#!/usr/bin/env python3
"""Train and validate the frozen HR diffeomorphic registration supervisor R_HR."""

from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from data.cine_datasets import CineCache, CinePairDataset
from regflow_sr.diffeo_reg import (
    DiffeomorphicUNet,
    LocalNCCLoss,
    compose_flows,
    compute_jacobian_det,
    flow_smoothness_l2,
)


def seed_all(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@torch.no_grad()
def evaluate_registration(model: DiffeomorphicUNet, loader: DataLoader, ncc_fn: LocalNCCLoss, device: torch.device) -> dict:
    model.eval()
    unwarped_nccs, warped_nccs = [], []
    unwarped_l1s, warped_l1s = [], []
    folding_pcts, cyc_errs, flow_mags = [], [], []

    for batch in loader:
        img_a = batch["img_a"].to(device)
        img_b = batch["img_b"].to(device)
        warped_b, flow_ab, _ = model(img_a, img_b, return_velocity=True)
        _, flow_ba, _ = model(img_b, img_a, return_velocity=True)

        ncc_unw = 1.0 - ncc_fn(img_a, img_b)
        ncc_wrp = 1.0 - ncc_fn(img_a, warped_b)
        unwarped_nccs.append(float(ncc_unw.item()))
        warped_nccs.append(float(ncc_wrp.item()))
        unwarped_l1s.append(float((img_a - img_b).abs().mean().item()))
        warped_l1s.append(float((img_a - warped_b).abs().mean().item()))

        det = compute_jacobian_det(flow_ab)
        folding_pcts.append(float((det <= 0.0).float().mean().item() * 100.0))

        cyc = compose_flows(flow_ab, flow_ba)
        cyc_errs.append(float(cyc.norm(dim=1).mean().item()))
        flow_mags.append(float(flow_ab.norm(dim=1).mean().item()))

    return {
        "n_batches": len(unwarped_nccs),
        "unwarped_ncc2": float(np.mean(unwarped_nccs)),
        "warped_ncc2": float(np.mean(warped_nccs)),
        "ncc2_gain": float(np.mean(warped_nccs) - np.mean(unwarped_nccs)),
        "unwarped_l1": float(np.mean(unwarped_l1s)),
        "warped_l1": float(np.mean(warped_l1s)),
        "folding_pct": float(np.mean(folding_pcts)),
        "cycle_err_px": float(np.mean(cyc_errs)),
        "mean_flow_mag_px": float(np.mean(flow_mags)),
    }


def train(args: argparse.Namespace) -> None:
    seed_all(args.seed)
    device = torch.device("cuda" if (args.device == "auto" and torch.cuda.is_available()) else args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    train_cache = CineCache(args.data_root, args.train_list)
    vali_cache = CineCache(args.data_root, args.vali_list)
    train_ds = CinePairDataset(args.data_root, args.train_list, frame_gaps=(1, 2), cache=train_cache)
    vali_ds = CinePairDataset(args.data_root, args.vali_list, frame_gaps=(1,), cache=vali_cache)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, drop_last=True, num_workers=0)
    vali_loader = DataLoader(vali_ds, batch_size=args.batch_size, shuffle=False, drop_last=False, num_workers=0)

    model = DiffeomorphicUNet(in_channels=2, base_channels=args.base_channels, int_steps=args.int_steps).to(device)
    ncc_fn = LocalNCCLoss(window_size=9).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.steps, eta_min=1e-6)

    def infinite_iter():
        while True:
            yield from train_loader

    it = infinite_iter()
    t0 = time.perf_counter()
    with (out / "loss.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["step", "total", "ncc", "l1", "smooth", "cyc"])
        writer.writeheader()
        for step in range(1, args.steps + 1):
            model.train()
            batch = next(it)
            img_a = batch["img_a"].to(device)
            img_b = batch["img_b"].to(device)

            warped_b, flow_ab, vel_ab = model(img_a, img_b, return_velocity=True)
            warped_a, flow_ba, vel_ba = model(img_b, img_a, return_velocity=True)

            loss_ncc = 0.5 * (ncc_fn(img_a, warped_b) + ncc_fn(img_b, warped_a))
            loss_l1 = 0.5 * ((img_a - warped_b).abs().mean() + (img_b - warped_a).abs().mean())
            loss_smooth = 0.5 * (flow_smoothness_l2(vel_ab) + flow_smoothness_l2(vel_ba))
            loss_cyc = 0.5 * (
                compose_flows(flow_ab, flow_ba).abs().mean() + compose_flows(flow_ba, flow_ab).abs().mean()
            )

            total = loss_ncc + args.l1_weight * loss_l1 + args.smooth_weight * loss_smooth + args.cyc_weight * loss_cyc
            optimizer.zero_grad(set_to_none=True)
            total.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()

            if step == 1 or step % args.log_every == 0 or step == args.steps:
                row = {
                    "step": step,
                    "total": float(total.item()),
                    "ncc": float(loss_ncc.item()),
                    "l1": float(loss_l1.item()),
                    "smooth": float(loss_smooth.item()),
                    "cyc": float(loss_cyc.item()),
                }
                writer.writerow(row)
                f.flush()
                print(
                    f"[R_HR {step}/{args.steps}] tot={row['total']:.4f} ncc={row['ncc']:.4f} "
                    f"l1={row['l1']:.4f} sm={row['smooth']:.4f} cyc={row['cyc']:.4f}",
                    flush=True,
                )

    vali_metrics = evaluate_registration(model, vali_loader, ncc_fn, device)
    vali_metrics["train_seconds"] = time.perf_counter() - t0
    vali_metrics["train_pairs"] = len(train_ds)
    vali_metrics["vali_pairs"] = len(vali_ds)
    print("VALI_METRICS:", json.dumps(vali_metrics, indent=2), flush=True)

    (out / "VALI_METRICS.json").write_text(json.dumps(vali_metrics, indent=2) + "\n")
    ckpt = {
        "stage": "diffeo_reg_hr",
        "config": {
            "in_channels": 2,
            "base_channels": args.base_channels,
            "int_steps": args.int_steps,
            "seed": args.seed,
            "steps": args.steps,
        },
        "state_dict": model.state_dict(),
        "vali_metrics": vali_metrics,
    }
    torch.save(ckpt, out / "reg_hr_frozen.pt")
    print(f"Saved frozen registration checkpoint to {out / 'reg_hr_frozen.pt'}", flush=True)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Train frozen HR diffeomorphic registration supervisor R_HR")
    p.add_argument(
        "--data-root",
        default="/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr",
    )
    p.add_argument("--train-list", default=str(WS_ROOT / "data/splits/TRAIN.txt"))
    p.add_argument("--vali-list", default=str(WS_ROOT / "data/splits/VALI.txt"))
    p.add_argument("--out", default=str(WS_ROOT / "runs/diffeo_reg_hr"))
    p.add_argument("--base-channels", type=int, default=32)
    p.add_argument("--int-steps", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--steps", type=int, default=8000)
    p.add_argument("--lr", type=float, default=2e-4)
    p.add_argument("--l1-weight", type=float, default=0.5)
    p.add_argument("--smooth-weight", type=float, default=0.015)
    p.add_argument("--cyc-weight", type=float, default=0.01)
    p.add_argument("--seed", type=int, default=20261119)
    p.add_argument("--log-every", type=int, default=500)
    p.add_argument("--device", default="auto")
    return p


if __name__ == "__main__":
    train(build_parser().parse_args())
