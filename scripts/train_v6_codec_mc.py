#!/usr/bin/env python3
"""Train DetailCodec on aligned native multicoil HR and ky4 LR windows."""
import argparse
import csv
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from regflow_sr.cli import seed_everything
from regflow_sr.codec import DetailCodec
from regflow_sr.data import read_manifest
from regflow_sr.metrics import gradient_loss


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/cmrx_multicoil_ky4')
    p.add_argument('--list', default='data/splits/TRAIN.txt')
    p.add_argument('--architecture-reference', default='/mnt/disk2/shiquantao/cine_fs_xparadigm_20261119/runs/codec_24k_seed20261119_20261118T175148Z/codec/codec.pt')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=24000)
    p.add_argument('--batch-size', type=int, default=2)
    p.add_argument('--max-cines', type=int, default=0, help='smoke only')
    p.add_argument('--seed', type=int, default=20261119)
    p.add_argument('--lr', type=float, default=5e-5)
    p.add_argument('--kl-weight', type=float, default=1e-6)
    p.add_argument('--gradient-weight', type=float, default=0.)
    p.add_argument('--device', default='cuda')
    a = p.parse_args()
    if a.steps < 1 or a.batch_size < 1 or a.max_cines < 0:
        p.error('invalid training settings')
    seed_everything(a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    paths = read_manifest(a.data_root, a.list)
    if a.max_cines: paths = paths[:a.max_cines]
    cines = []
    for path in paths:
        with np.load(path, allow_pickle=False) as data:
            hr, low = data['HR'].astype(np.float32), data['LR'].astype(np.float32)
        if hr.shape != (12, 128, 128) or low.shape != (12, 32, 128):
            raise ValueError(f'unexpected multicoil cine geometry: {path}')
        denom = float(np.max(np.abs(hr)))
        if not np.isfinite(hr).all() or not np.isfinite(low).all() or denom <= 0:
            raise ValueError(f'invalid multicoil cine: {path}')
        cines.append((torch.from_numpy(hr / denom), torch.from_numpy(low / denom)))
    ref = torch.load(a.architecture_reference, map_location='cpu', weights_only=True)
    if ref.get('stage') != 'codec': raise ValueError('invalid architecture reference')
    device = torch.device(a.device)
    model = DetailCodec(**ref['architecture']).to(device).train()
    model.condition_mode = 'three-frame'
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr)
    gen = torch.Generator().manual_seed(a.seed)
    with (out / 'loss.csv').open('x', newline='') as stream:
        writer = csv.writer(stream); writer.writerow(['step', 'l1', 'gradient', 'kl', 'total'])
        for step in range(1, a.steps + 1):
            batch_hr = []; batch_win = []
            for _ in range(a.batch_size):
                index = int(torch.randint(len(cines), (), generator=gen))
                t = int(torch.randint(12, (), generator=gen))
                hr, low = cines[index]
                batch_hr.append(hr[t:t+1]); batch_win.append(low[[max(t-1,0), t, min(t+1,11)]])
            hr = torch.stack(batch_hr).to(device)
            win = torch.stack(batch_win).to(device)
            lr = win[:, 1:2]
            latent, kl = model.encode_target(hr, lr)
            sr = model.decode(latent, lr, (128, 128), lr_window=win)
            l1 = F.l1_loss(sr, hr); grad = gradient_loss(sr, hr)
            loss = l1 + a.kl_weight*kl + a.gradient_weight*grad
            if not torch.isfinite(loss): raise FloatingPointError(f'nonfinite loss: {step}')
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
            opt.step()
            writer.writerow([step, float(l1.detach()), float(grad.detach()), float(kl.detach()), float(loss.detach())])
            if step % 500 == 0 or step == 1:
                stream.flush(); print(f'codec_mc {step}/{a.steps} loss={float(loss.detach()):.6f}', flush=True)
    torch.save({'stage': 'codec_mc_ky4', 'architecture': ref['architecture'], 'codec': model.state_dict(),
                'input_config': {'condition_mode': 'three-frame'}, 'arguments': vars(a),
                'manifest_sha256': hashlib.sha256(Path(a.list).read_bytes()).hexdigest()}, out / 'codec.pt')
    (out / 'training_summary.json').write_text(json.dumps({'steps': a.steps, 'n_cines': len(cines),
        'frame_exposure': a.steps*a.batch_size, 'smoke': bool(a.max_cines), 'scale_hw': [4,1]}, indent=2) + '\n')


if __name__ == '__main__':
    main()
