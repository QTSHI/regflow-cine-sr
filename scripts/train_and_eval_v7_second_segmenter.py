#!/usr/bin/env python3
"""Train a second, architecturally independent 2D Attention-UNet cardiac segmenter
strictly on the 80 non-holdout ACDC patients (idx%5 != 4, zero ACDC20s leakage)
and cross-audit primary SR models on CMRx TEST and ACDC20s."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from baselines.registry import load_baseline_checkpoint
from eval.metrics_motion import compute_lv_volume_metrics
from regflow_sr.cli import normalized_cine, seed_everything
from regflow_sr.data import load_cine, make_lr, read_manifest
from regflow_sr.v2_haar_flow import load_v2_checkpoint
from scripts.eval_acdc_suite import dice_3d
from scripts.eval_cine_suite import load_sr_arm, reconstruct_v2_cine
from scripts.run_v4_reval2_and_diagnostics import CMRX_ROOT, reconstruct_arm


class _ConvGNBlock(nn.Module):
    """GroupNorm + GELU double-convolution block (distinct from ResUNet's BatchNorm+SiLU)."""
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        g = 8 if out_ch % 8 == 0 else 4
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
            nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False),
            nn.GroupNorm(g, out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class _AttentionGate(nn.Module):
    def __init__(self, gate_ch: int, skip_ch: int, inter_ch: int) -> None:
        super().__init__()
        self.wg = nn.Conv2d(gate_ch, inter_ch, 1, bias=False)
        self.wx = nn.Conv2d(skip_ch, inter_ch, 1, bias=False)
        self.psi = nn.Sequential(nn.GELU(), nn.Conv2d(inter_ch, 1, 1), nn.Sigmoid())

    def forward(self, g: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        return x * self.psi(self.wg(g) + self.wx(x))


class CardiacAttentionUNet(nn.Module):
    """Architecturally distinct 2D Attention-UNet (GroupNorm+GELU+Attention Gates+Deep Supervision)."""
    def __init__(self, in_ch: int = 1, num_classes: int = 4, base: int = 40) -> None:
        super().__init__()
        c1, c2, c3, c4 = base, base * 2, base * 4, base * 8
        self.enc1 = _ConvGNBlock(in_ch, c1)
        self.enc2 = _ConvGNBlock(c1, c2)
        self.enc3 = _ConvGNBlock(c2, c3)
        self.enc4 = _ConvGNBlock(c3, c4)
        self.down = nn.AvgPool2d(2)
        self.bot = _ConvGNBlock(c4, c4)
        self.ag4 = _AttentionGate(c4, c4, c3)
        self.dec4 = _ConvGNBlock(c4 + c4, c3)
        self.ag3 = _AttentionGate(c3, c3, c2)
        self.dec3 = _ConvGNBlock(c3 + c3, c2)
        self.ag2 = _AttentionGate(c2, c2, c1)
        self.dec2 = _ConvGNBlock(c2 + c2, c1)
        self.ag1 = _AttentionGate(c1, c1, c1 // 2)
        self.dec1 = _ConvGNBlock(c1 + c1, c1)
        self.head = nn.Conv2d(c1, num_classes, 1)
        self.aux2 = nn.Conv2d(c1, num_classes, 1)
        self.aux3 = nn.Conv2d(c2, num_classes, 1)

    def forward(self, x: torch.Tensor, return_aux: bool = False):
        e1 = self.enc1(x)
        e2 = self.enc2(self.down(e1))
        e3 = self.enc3(self.down(e2))
        e4 = self.enc4(self.down(e3))
        b = self.bot(self.down(e4))
        u4 = F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False)
        d4 = self.dec4(torch.cat([u4, self.ag4(u4, e4)], dim=1))
        u3 = F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False)
        d3 = self.dec3(torch.cat([u3, self.ag3(u3, e3)], dim=1))
        u2 = F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat([u2, self.ag2(u2, e2)], dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat([u1, self.ag1(u1, e1)], dim=1))
        logits = self.head(d1)
        if return_aux:
            a2 = F.interpolate(self.aux2(d2), size=x.shape[-2:], mode="bilinear", align_corners=False)
            a3 = F.interpolate(self.aux3(d3), size=x.shape[-2:], mode="bilinear", align_corners=False)
            return logits, a2, a3
        return logits


class ACDCSliceDataset(Dataset):
    def __init__(self, items: list[tuple[np.ndarray, np.ndarray]], augment: bool = True) -> None:
        self.items = items
        self.augment = augment

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int):
        img, mask = self.items[idx]
        img = img.copy()
        mask = mask.copy()
        if self.augment:
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[:, ::-1])
                mask = np.ascontiguousarray(mask[:, ::-1])
            if np.random.rand() < 0.5:
                img = np.ascontiguousarray(img[::-1, :])
                mask = np.ascontiguousarray(mask[::-1, :])
            k = np.random.randint(0, 4)
            if k:
                img = np.ascontiguousarray(np.rot90(img, k))
                mask = np.ascontiguousarray(np.rot90(mask, k))
            # Mild intensity gamma/contrast jitter
            scale = float(np.random.uniform(0.85, 1.15))
            bias = float(np.random.uniform(-0.05, 0.05))
            img = np.clip(img * scale + bias, 0.0, 1.0)
        return torch.from_numpy(img[None]), torch.from_numpy(mask.astype(np.int64))


def dice_ce_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    ce = F.cross_entropy(logits, targets)
    probs = F.softmax(logits, dim=1)
    onehot = F.one_hot(targets, num_classes=4).permute(0, 3, 1, 2).float()
    inter = (probs[:, 1:] * onehot[:, 1:]).sum(dim=(0, 2, 3))
    denom = probs[:, 1:].sum(dim=(0, 2, 3)) + onehot[:, 1:].sum(dim=(0, 2, 3))
    dice = 1.0 - ((2.0 * inter + 1e-4) / (denom + 1e-4)).mean()
    return 0.5 * ce + 0.5 * dice


def train_second_segmenter(out_dir: Path, device: torch.device, epochs: int = 80) -> Path:
    ckpt_path = out_dir / "acdc_attnunet128.pt"
    if ckpt_path.is_file() and (out_dir / "train_summary.json").is_file():
        return ckpt_path

    seed_everything(20261127)
    acdc_dir = ROOT / "data/acdc_noleak"
    holdout_pids = sorted({l.strip().split("_")[0] for l in (acdc_dir / "ACDC_TEST20_STRATIFIED.txt").read_text().splitlines() if l.strip()})
    assert len(holdout_pids) == 20
    holdout_set = set(holdout_pids)

    train_items, val_items = [], []
    all_pids = [f"patient{i:03d}" for i in range(1, 101)]
    train_pids = [p for p in all_pids if p not in holdout_set]
    assert len(train_pids) == 80 and not (set(train_pids) & holdout_set)

    # Use 8 patients out of 80 for internal early-selection only (zero ACDC20s contact)
    val_internal = set(train_pids[::10])
    for pid in train_pids:
        gt = np.load(acdc_dir / "gt" / f"{pid}.npz")
        ed_f, es_f = int(gt["ed_frame"]), int(gt["es_frame"])
        ed_gt, es_gt = gt["ed_gt"], gt["es_gt"]
        nz = ed_gt.shape[0]
        target_list = val_items if pid in val_internal else train_items
        for z in range(nz):
            hr, _ = normalized_cine(load_cine(acdc_dir / "hr" / f"{pid}_z{z:02d}.npz", key="HR", layout="HWT"))
            hr_np = hr[:, 0].numpy().clip(0.0, 1.0)
            target_list.append((hr_np[ed_f], ed_gt[z]))
            target_list.append((hr_np[es_f], es_gt[z]))

    train_loader = DataLoader(ACDCSliceDataset(train_items, augment=True), batch_size=32, shuffle=True, drop_last=False)
    val_loader = DataLoader(ACDCSliceDataset(val_items, augment=False), batch_size=32, shuffle=False)

    model = CardiacAttentionUNet(in_ch=1, num_classes=4, base=40).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

    best_dice = -1.0
    best_state = None
    t0 = time.time()
    for ep in range(1, epochs + 1):
        model.train()
        for x, y in train_loader:
            x, y = x.to(device), y.to(device)
            logits, a2, a3 = model(x, return_aux=True)
            loss = dice_ce_loss(logits, y) + 0.25 * dice_ce_loss(a2, y) + 0.15 * dice_ce_loss(a3, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
        sched.step()

        model.eval()
        myo_inter = myo_denom = lv_inter = lv_denom = 0.0
        with torch.no_grad():
            for x, y in val_loader:
                pred = model(x.to(device)).argmax(1).cpu().numpy()
                yn = y.numpy()
                myo_inter += float(((pred == 2) & (yn == 2)).sum())
                myo_denom += float((pred == 2).sum() + (yn == 2).sum())
                lv_inter += float(((pred == 3) & (yn == 3)).sum())
                lv_denom += float((pred == 3).sum() + (yn == 3).sum())
        d_myo = 200.0 * myo_inter / max(myo_denom, 1.0)
        d_lv = 200.0 * lv_inter / max(lv_denom, 1.0)
        score = 0.5 * (d_myo + d_lv)
        if score > best_dice:
            best_dice = score
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}
        if ep % 20 == 0 or ep == epochs:
            print(f"[AttnUNet ep {ep}/{epochs}] val_myo={d_myo:.2f}% val_lv={d_lv:.2f}% best={best_dice:.2f}%", flush=True)

    torch.save({"arch": "CardiacAttentionUNet", "base": 40, "state_dict": best_state}, ckpt_path)
    (out_dir / "train_summary.json").write_text(json.dumps({
        "arch": "CardiacAttentionUNet (GroupNorm+GELU+AttentionGates+DeepSup)",
        "n_params": int(sum(p.numel() for p in model.parameters())),
        "n_train_patients": len(train_pids) - len(val_internal),
        "n_internal_val_patients": len(val_internal),
        "holdout_excluded_patients": holdout_pids,
        "best_internal_val_dice": best_dice,
        "elapsed_seconds": time.time() - t0,
    }, indent=2) + "\n")
    return ckpt_path


def evaluate_cross_segmenter(ckpt_path: Path, out_dir: Path, device: torch.device) -> None:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    seg = CardiacAttentionUNet(in_ch=1, num_classes=4, base=int(ckpt["base"])).to(device)
    seg.load_state_dict(ckpt["state_dict"], strict=True)
    seg.eval().requires_grad_(False)

    # Find BasicVSR++ + Diffeo checkpoint
    bvsr_dif_p = ROOT / "runs/baselines/basicvsr_pp_diffeo_allpairs_w050_320kf/model.pt"
    if not bvsr_dif_p.is_file():
        cands = list(ROOT.glob("runs/*basicvsr*allpairs*w050*/model.pt")) + list(ROOT.glob("runs/baselines/*basicvsr*allpairs*w050*/model.pt"))
        bvsr_dif_p = cands[0]

    arms = [
        ("hr_ref", "hr", None, 1, 1, 1.0),
        ("bicubic", "bicubic", None, 1, 1, 1.0),
        ("baseline_stadnet", "baseline", str(ROOT / "runs/baselines/stadnet_320kf/model.pt"), 1, 1, 1.0),
        ("baseline_basicvsr_pp", "baseline", str(ROOT / "runs/baselines/basicvsr_pp_320kf/model.pt"), 1, 1, 1.0),
        ("basicvsr_pp_diffeo_allpairs_w050", "baseline", str(bvsr_dif_p), 1, 1, 1.0),
        ("baseline_i2sb_nfe4", "baseline", str(ROOT / "runs/baselines/i2sb_320kf/model.pt"), 4, 1, 1.0),
        ("regflow_full_160k", "flow", str(ROOT / "runs/regflow_full_160k/model.pt"), 1, 1, 1.0),
        ("v2_selected_seed20261119", "v2", str(ROOT / "runs_v6_media/v2_w050_rho085_seed20261119/model.pt"), 1, 1, 0.45),
        ("v2_flow_only", "v2", str(ROOT / "runs_v6_media/v2_selected_flow_only/model.pt"), 1, 1, 0.45),
        ("v2_det_eta045", "v2", str(ROOT / "runs_v6_media/v2_selected_det_residual/model.pt"), 1, 1, 0.45),
        ("v2_det_eta100", "v2", str(ROOT / "runs_v6_media/v2_selected_det_residual/model.pt"), 1, 1, 1.00),
    ]
    # Check STADNet / regflow_full paths cleanly from v4 master if needed
    v4_master = pd.read_csv(ROOT / "final_revision_handoff_v4/tables/patient_means_all_domains_v4.csv")
    fixed_arms = []
    for name, kind, ck, nfe, samp, eta in arms:
        if ck is not None and not Path(ck).is_file():
            # Search under runs/
            hits = list(ROOT.glob(f"runs/**/{name.replace('baseline_', '')}*/model.pt"))
            if not hits and name == "regflow_full_160k":
                hits = list(ROOT.glob("runs/regflow_full_160k/*.pt"))
            ck = str(hits[0]) if hits else None
        if kind in ("hr", "bicubic") or (ck is not None and Path(ck).is_file()):
            fixed_arms.append((name, kind, ck, nfe, samp, eta))

    # Evaluate on CMRx TEST and ACDC20s
    acdc_dir = ROOT / "data/acdc_noleak"
    cmrx_paths = read_manifest(CMRX_ROOT, ROOT / "data/splits/TEST.txt")
    cmrx_by_pid = defaultdict(list)
    for p in cmrx_paths:
        cmrx_by_pid[p.name.split("_")[0]].append(p)

    acdc_lines = [l.strip() for l in (acdc_dir / "ACDC_TEST20_STRATIFIED.txt").read_text().splitlines() if l.strip()]
    acdc_by_pid = defaultdict(list)
    for rel in acdc_lines:
        acdc_by_pid[rel.split("_")[0]].append(acdc_dir / "hr" / rel)

    cmrx_rows, acdc_rows = [], []
    for name, kind, ck, nfe, samp, eta in fixed_arms:
        if kind == "flow":
            loaded = load_sr_arm(ck, None, device)
        elif kind == "baseline":
            loaded = load_baseline_checkpoint(ck, device)
        elif kind == "v2":
            loaded = load_v2_checkpoint(ck, device)
        else:
            loaded = None

        # CMRx TEST
        for pid, paths in sorted(cmrx_by_pid.items()):
            v_hr = v_sr = None
            for sp in sorted(paths):
                hr, _ = normalized_cine(load_cine(sp, key="HR", layout="HWT"))
                lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
                out_size = tuple(hr.shape[-2:])
                if kind == "hr":
                    sr = hr
                elif kind == "v2":
                    sr, _ = reconstruct_v2_cine(*loaded, lr, out_size, seed=20261119, eta=eta, device=device)
                else:
                    sr = reconstruct_arm(kind, loaded, lr, out_size, nfe, samp, device).cpu()
                with torch.no_grad():
                    sh = seg(hr.clamp(0, 1).to(device)).argmax(1).cpu().numpy()
                    ss = seg(sr.clamp(0, 1).to(device)).argmax(1).cpu().numpy()
                lh = (sh == 3).sum(axis=(1, 2)).astype(np.float64)
                ls = (ss == 3).sum(axis=(1, 2)).astype(np.float64)
                v_hr = lh.copy() if v_hr is None else (v_hr + lh)
                v_sr = ls.copy() if v_sr is None else (v_sr + ls)
            vm = compute_lv_volume_metrics(v_sr, v_hr)
            cmrx_rows.append({"domain": "cmrx_test", "arm": name, "patient": pid, **vm})

        # ACDC20s
        for pid, paths in sorted(acdc_by_pid.items()):
            gt = np.load(acdc_dir / "gt" / f"{pid}.npz")
            ed_gt, es_gt = gt["ed_gt"], gt["es_gt"]
            ed_f, es_f = int(gt["ed_frame"]), int(gt["es_frame"])
            sp_xyz = tuple(float(x) for x in gt["spacing_xyz"])
            vox_ml = (sp_xyz[0] * sp_xyz[1] * sp_xyz[2]) / 1000.0
            gt_edv = float((ed_gt == 3).sum() * vox_ml)
            gt_esv = float((es_gt == 3).sum() * vox_ml)
            gt_lvef = float((gt_edv - gt_esv) / max(gt_edv, 1e-6) * 100.0)
            v_hr = v_sr = None
            ed_p, es_p = [], []
            for sp in sorted(paths):
                hr, _ = normalized_cine(load_cine(sp, key="HR", layout="HWT"))
                lr, _ = make_lr(hr, 4.0, "fourier_magnitude")
                out_size = tuple(hr.shape[-2:])
                if kind == "hr":
                    sr = hr
                elif kind == "v2":
                    sr, _ = reconstruct_v2_cine(*loaded, lr, out_size, seed=20261119, eta=eta, device=device)
                else:
                    sr = reconstruct_arm(kind, loaded, lr, out_size, nfe, samp, device).cpu()
                with torch.no_grad():
                    sh = seg(hr.clamp(0, 1).to(device)).argmax(1).cpu().numpy()
                    ss = seg(sr.clamp(0, 1).to(device)).argmax(1).cpu().numpy()
                ed_p.append(ss[ed_f])
                es_p.append(ss[es_f])
                lh = (sh == 3).sum(axis=(1, 2)).astype(np.float64) * vox_ml
                ls = (ss == 3).sum(axis=(1, 2)).astype(np.float64) * vox_ml
                v_hr = lh.copy() if v_hr is None else (v_hr + lh)
                v_sr = ls.copy() if v_sr is None else (v_sr + ls)
            ed_zyx, es_zyx = np.stack(ed_p), np.stack(es_p)
            p_edv = float((ed_zyx == 3).sum() * vox_ml)
            p_esv = float((es_zyx == 3).sum() * vox_ml)
            p_lvef = float((p_edv - p_esv) / max(p_edv, 1e-6) * 100.0)
            vm = compute_lv_volume_metrics(v_sr, v_hr, edv_norm=gt_edv if gt_edv > 0 else None)
            acdc_rows.append({
                "domain": "acdc20s", "arm": name, "patient": pid,
                "dice_lv": 0.5 * (dice_3d(ed_zyx, ed_gt, 3) + dice_3d(es_zyx, es_gt, 3)),
                "dice_myo": 0.5 * (dice_3d(ed_zyx, ed_gt, 2) + dice_3d(es_zyx, es_gt, 2)),
                "lvef_err_vs_gt_pp": p_lvef - gt_lvef,
                "abs_lvef_err_vs_gt_pp": abs(p_lvef - gt_lvef),
                **vm,
            })
        print(f"2nd segmenter eval done: {name}", flush=True)
        del loaded

    df_c = pd.DataFrame(cmrx_rows)
    df_a = pd.DataFrame(acdc_rows)
    df_c.to_csv(out_dir / "attnunet_cmrx_test_patients.csv", index=False, float_format="%.6f")
    df_a.to_csv(out_dir / "attnunet_acdc20s_patients.csv", index=False, float_format="%.6f")
    df_c.groupby("arm", as_index=False).mean(numeric_only=True).to_csv(out_dir / "attnunet_cmrx_test_summary.csv", index=False, float_format="%.6f")
    df_a.groupby("arm", as_index=False).mean(numeric_only=True).to_csv(out_dir / "attnunet_acdc20s_summary.csv", index=False, float_format="%.6f")
    print(f"Saved 2nd independent segmenter cross-validation -> {out_dir}", flush=True)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--device", default="cuda")
    p.add_argument("--epochs", type=int, default=80)
    p.add_argument("--out", default=str(ROOT / "runs_v7_media/second_segmenter_attnunet"))
    args = p.parse_args()
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    ckpt = train_second_segmenter(out_dir, device, epochs=args.epochs)
    evaluate_cross_segmenter(ckpt, out_dir, device)


if __name__ == "__main__":
    main()
