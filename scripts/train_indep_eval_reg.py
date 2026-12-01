#!/usr/bin/env python3
"""Train an evaluation-only registration model on CMRx TRAIN, validate on VALI."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.cine_datasets import CineCache, CinePairDataset
from regflow_sr.diffeo_reg import LocalNCCLoss, flow_smoothness_l2
from regflow_sr.eval_reg_indep import IndependentRegistration
from scripts.train_diffeo_reg import seed_all


def ssim_loss(fixed: torch.Tensor, warped: torch.Tensor) -> torch.Tensor:
    mean_a = F.avg_pool2d(fixed, 7, 1, 3)
    mean_b = F.avg_pool2d(warped, 7, 1, 3)
    var_a = F.avg_pool2d(fixed.square(), 7, 1, 3) - mean_a.square()
    var_b = F.avg_pool2d(warped.square(), 7, 1, 3) - mean_b.square()
    covariance = F.avg_pool2d(fixed * warped, 7, 1, 3) - mean_a * mean_b
    score = ((2 * mean_a * mean_b + 0.01 ** 2) * (2 * covariance + 0.03 ** 2) /
             ((mean_a.square() + mean_b.square() + 0.01 ** 2) * (var_a + var_b + 0.03 ** 2)))
    return 1 - score.mean()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", default="/mnt/disk2/shiquantao/cmrx2023_onboard_20261116T150821Z/stage4_20261116T185657Z/runs/preprocess_CMRX2023_20261116T192855Z/hr")
    parser.add_argument("--train-list", default=str(ROOT / "data/splits/TRAIN.txt"))
    parser.add_argument("--vali-list", default=str(ROOT / "data/splits/VALI.txt"))
    parser.add_argument("--out", default=str(ROOT / "runs/indep_eval_reg"))
    parser.add_argument("--resume", default=None, help="Continue from an independent evaluation checkpoint")
    parser.add_argument("--channels", type=int, default=24)
    parser.add_argument("--steps", type=int, default=8000)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--smooth-weight", type=float, default=0.015)
    parser.add_argument("--seed", type=int, default=20261122)
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()
    if args.steps < 1 or args.batch_size < 1:
        parser.error("steps and batch-size must be positive")
    manifests = [Path(args.train_list), Path(args.vali_list)]
    patient_sets = [{Path(line.strip()).name.split("_")[0] for line in path.read_text().splitlines() if line.strip()}
                    for path in manifests]
    if patient_sets[0] & patient_sets[1]:
        parser.error("train and validation manifests contain overlapping patients")
    seed_all(args.seed)
    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available() else "cpu" if args.device == "auto" else args.device)
    loaders = []
    for manifest, shuffle in ((args.train_list, True), (args.vali_list, False)):
        cache = CineCache(args.data_root, manifest)
        dataset = CinePairDataset(args.data_root, manifest, frame_gaps=(1,), cache=cache)
        loaders.append(DataLoader(dataset, batch_size=args.batch_size, shuffle=shuffle))
    train_loader, vali_loader = loaders
    model = IndependentRegistration(args.channels).to(device)
    if args.resume:
        checkpoint = torch.load(args.resume, map_location=device, weights_only=True)
        if checkpoint.get("stage") != "independent_eval_registration" or checkpoint.get("channels") != args.channels:
            parser.error("resume checkpoint has an incompatible stage or channel count")
        model.load_state_dict(checkpoint["state_dict"], strict=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)
    iterator = iter(train_loader)
    for step in range(1, args.steps + 1):
        try:
            batch = next(iterator)
        except StopIteration:
            iterator = iter(train_loader)
            batch = next(iterator)
        fixed, moving = batch["img_a"].to(device), batch["img_b"].to(device)
        warped, flow = model(fixed, moving)
        loss = ((fixed - warped).square() + 1e-6).sqrt().mean() + ssim_loss(fixed, warped) + args.smooth_weight * flow_smoothness_l2(flow)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 1 or step % 500 == 0 or step == args.steps:
            print(f"[R_eval {step}/{args.steps}] loss={loss.item():.5f}", flush=True)
    model.eval()
    ncc = LocalNCCLoss(window_size=9).to(device)
    scores, sizes = [], []
    with torch.no_grad():
        for batch in vali_loader:
            fixed, moving = batch["img_a"].to(device), batch["img_b"].to(device)
            warped, _ = model(fixed, moving)
            scores.append(float((1 - ncc(fixed, warped)).item()) * len(fixed))
            sizes.append(len(fixed))
    metrics = {"warped_ncc2": sum(scores) / sum(sizes), "n_pairs": sum(sizes)}
    metrics["passes_ncc2_085"] = metrics["warped_ncc2"] > 0.85
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "VALI_METRICS.json").write_text(json.dumps(metrics, indent=2) + "\n")
    torch.save({"stage": "independent_eval_registration", "channels": args.channels,
                "state_dict": model.state_dict(), "arguments": vars(args), "vali_metrics": metrics,
                "manifest_sha256": {path.name: hashlib.sha256(path.read_bytes()).hexdigest() for path in manifests}}, out / "reg_eval.pt")
    print(json.dumps(metrics, indent=2), flush=True)


if __name__ == "__main__":
    main()
