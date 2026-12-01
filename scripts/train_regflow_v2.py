#!/usr/bin/env python3
"""Train Haar residual flow on full normalized CMRx TRAIN sequences."""
import argparse
import copy
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from baselines.registry import load_baseline_checkpoint
from baselines.train_baseline import _BaselineCineCache, DEFAULT_DATA_ROOT
from regflow_sr.cli import seed_everything
from regflow_sr.data import make_lr
from regflow_sr.flow import update_ema
from regflow_sr.motion_losses import DiffeoMotionLoss, load_frozen_hr_reg
from regflow_sr.v2_haar_flow import HaarTemporalVelocityNet, anchored_v2_loss, haar_dwt


def sha(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1048576), b''):
            h.update(b)
    return h.hexdigest()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', required=True)
    p.add_argument('--data-root', default=DEFAULT_DATA_ROOT)
    p.add_argument('--list', default='data/splits/TRAIN.txt')
    p.add_argument('--backbone', default='runs/baselines/basicvsr_pp_320kf/model.pt')
    p.add_argument('--reg-hr', default='runs/diffeo_reg_hr/reg_hr_frozen.pt')
    p.add_argument('--steps', type=int, default=26667)
    p.add_argument('--max-cines', type=int, default=0, help='smoke only')
    p.add_argument('--mc-ky4', action='store_true', help='Use native aligned multicoil LR inputs')
    p.add_argument('--mc-dc-mode', choices=('ky_lowpass_zf', 'ky_lowpass_lr', 'legacy_decimate'),
                   default='ky_lowpass_zf', help='Multicoil data-consistency surrogate operator')
    p.add_argument('--seed', type=int, default=20261119)
    p.add_argument('--motion-weight', type=float, default=.03)
    p.add_argument('--rho', type=float, default=.85)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--backbone-lr', type=float, default=2e-5)
    p.add_argument('--backbone-warmup-steps', type=int, default=0)
    p.add_argument('--no-stop-grad', action='store_true')
    p.add_argument('--open-hh', action='store_true')
    p.add_argument('--deterministic', action='store_true')
    p.add_argument('--device', default='cuda')
    args = p.parse_args()
    if args.steps < 1 or args.max_cines < 0 or args.motion_weight < 0 or not 0 <= args.rho < 1:
        p.error('invalid training settings')
    seed_everything(args.seed)
    device = torch.device(args.device)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    cache = _BaselineCineCache(args.data_root, args.list, max_cines=args.max_cines, mc_ky4=args.mc_ky4)
    backbone, name, cfg, _ = load_baseline_checkpoint(args.backbone, device)
    if name != 'basicvsr_pp':
        raise ValueError('backbone must be BasicVSR++')
    backbone.eval()
    samples = []
    sums = torch.zeros(4, dtype=torch.float64)
    sums2 = torch.zeros(4, dtype=torch.float64)
    count = 0
    started = time.time()
    use_zf_backbone = bool(getattr(backbone, 'zf_unshuffle', False))
    for i, path in enumerate(cache.files):
        hr = torch.from_numpy(cache.cines[path].copy())[:, None]
        if hr.shape[0] != 12:
            raise ValueError(f'expected 12 frames: {path}')
        if args.mc_ky4:
            lr = torch.from_numpy(cache.lr_cines[path].copy())[:, None]
            zf = torch.from_numpy(cache.zf_cines[path].copy())[:, None]
        else:
            lr, _ = make_lr(hr, 4, 'fourier_magnitude')
            zf = None
        backbone_in = zf if use_zf_backbone else lr
        with torch.no_grad():
            det, feat = backbone.forward_with_features(backbone_in[None].to(device), tuple(hr.shape[-2:]))
        det, feat = det.cpu(), feat.cpu()
        coeff, _ = haar_dwt((hr[None] - det).flatten(0, 1))
        c = coeff.double().permute(1, 0, 2, 3).reshape(4, -1)
        sums += c.sum(1); sums2 += c.square().sum(1); count += c.shape[1]
        samples.append((hr, lr, zf, det, feat))
        if (i + 1) % 100 == 0:
            print(f'cache {i+1}/{len(cache.files)}', flush=True)
    sigma = ((sums2 / count - (sums / count).square()).clamp_min(1e-12).sqrt()).float().to(device)
    velocity = HaarTemporalVelocityNet().to(device)
    ema = copy.deepcopy(velocity).eval().requires_grad_(False)
    backbone.requires_grad_(args.no_stop_grad)
    parameters = list(velocity.parameters()) + (list(backbone.parameters()) if args.no_stop_grad else [])
    groups = [{'params': velocity.parameters(), 'lr': args.lr}]
    if args.no_stop_grad:
        groups.append({'params': backbone.parameters(), 'lr': args.backbone_lr})
    optimizer = torch.optim.AdamW(groups)
    motion = DiffeoMotionLoss(load_frozen_hr_reg(args.reg_hr, device)).to(device) if args.motion_weight else None
    gen = torch.Generator().manual_seed(args.seed)
    frame_count = pair_count = 0
    with (out / 'loss.csv').open('x', newline='') as log:
        writer = csv.writer(log)
        writer.writerow(['step', 'total', 'fm', 'shortcut', 'dc', 'backbone', 'step1', 'motion'])
        for step in range(1, args.steps + 1):
            if args.no_stop_grad and args.backbone_warmup_steps > 0:
                warm_scale = min(1.0, step / float(args.backbone_warmup_steps))
                optimizer.param_groups[1]['lr'] = args.backbone_lr * warm_scale
            index = int(torch.randint(len(samples), (), generator=gen))
            hr, lr, zf, det, feat = samples[index]
            hr = hr[None].to(device)
            if args.no_stop_grad:
                bb_in = (zf if use_zf_backbone else lr)[None].to(device)
                det, feat = backbone._forward_with_features(bb_in, tuple(hr.shape[-2:]))
            else:
                det, feat = det.to(device), feat.to(device)
            target, _ = haar_dwt((hr - det.detach()).flatten(0, 1))
            target = target.reshape(1, hr.shape[1], 4, *target.shape[-2:]) / sigma.reshape(1, 1, 4, 1, 1)
            losses = anchored_v2_loss(velocity, ema, target, det, feat, hr, sigma, rho=args.rho,
                motion_loss=motion, motion_weight=args.motion_weight, zero_hh_residual=not args.open_hh,
                deterministic=args.deterministic, lr_input=lr[None].to(device), mc_ky4=args.mc_ky4,
                backbone_trainable=args.no_stop_grad,
                zf_input=zf[None].to(device) if zf is not None else None,
                mc_dc_mode=args.mc_dc_mode)
            if not torch.isfinite(losses['total']):
                raise FloatingPointError(f'nonfinite loss at {step}')
            optimizer.zero_grad(set_to_none=True)
            losses['total'].backward()
            torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            update_ema(ema, velocity, .999)
            frame_count += hr.shape[1]; pair_count += hr.shape[1] - 1
            writer.writerow([step] + [float(losses[k].detach()) for k in ('total','fm','shortcut','dc','backbone','step1','motion')])
            if step % 100 == 0:
                log.flush()
                print(f'step {step}/{args.steps} loss={float(losses["total"].detach()):.6f}', flush=True)
    torch.save({'stage': 'regflow_v2', 'velocity': velocity.state_dict(), 'velocity_ema': ema.state_dict(),
                'backbone': backbone.state_dict(), 'backbone_config': cfg, 'sigma': sigma.cpu(),
                'config': vars(args), 'backbone_sha256': sha(args.backbone), 'train_list_sha256': sha(args.list)}, out / 'model.pt')
    (out / 'training_summary.json').write_text(json.dumps({'steps': args.steps, 'frame_exposure': frame_count,
        'pair_exposure': pair_count, 'n_train_cines': len(samples), 'elapsed_seconds': time.time()-started,
        'smoke': bool(args.max_cines), 'sigma': sigma.tolist()}, indent=2) + '\n')


if __name__ == '__main__':
    main()
