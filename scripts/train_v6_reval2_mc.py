#!/usr/bin/env python3
"""Train a direct-displacement independent registration evaluator on multicoil HR."""
import argparse
import json
import sys
from pathlib import Path

import torch
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data.cine_datasets import CineCache, CinePairDataset
from regflow_sr.diffeo_reg import LocalNCCLoss
from scripts.run_v3_revision_extras import DirectUNetRegistration, bending_energy_2d, seed_all


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data-root', default='data/cmrx_multicoil_ky4')
    p.add_argument('--train-list', default='data/splits/TRAIN.txt')
    p.add_argument('--vali-list', default='data/splits/VALI.txt')
    p.add_argument('--out', required=True)
    p.add_argument('--steps', type=int, default=10000)
    p.add_argument('--batch-size', type=int, default=16)
    p.add_argument('--device', default='cuda')
    p.add_argument('--seed', type=int, default=20261199)
    a = p.parse_args()
    if a.steps < 1 or a.batch_size < 1:
        p.error('steps and batch size must be positive')
    out = Path(a.out); out.mkdir(parents=True, exist_ok=False)
    seed_all(a.seed)
    device = torch.device(a.device)
    def loader(manifest, shuffle):
        cache = CineCache(a.data_root, manifest)
        return DataLoader(CinePairDataset(a.data_root, manifest, frame_gaps=(1,), cache=cache),
                          batch_size=a.batch_size, shuffle=shuffle)
    train, vali = loader(a.train_list, True), loader(a.vali_list, False)
    model = DirectUNetRegistration(base=24).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=3e-4)
    ncc = LocalNCCLoss(window_size=9).to(device)
    iterator = iter(train)
    for step in range(1, a.steps + 1):
        try: batch = next(iterator)
        except StopIteration:
            iterator = iter(train); batch = next(iterator)
        fixed, moving = batch['img_a'].to(device), batch['img_b'].to(device)
        warped, flow = model(fixed, moving)
        loss = (fixed-warped).abs().mean() + .5*ncc(fixed, warped) + .05*bending_energy_2d(flow)
        if not torch.isfinite(loss):
            raise FloatingPointError(f'nonfinite loss at step {step}')
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        opt.step()
        if step == 1 or step % 1000 == 0 or step == a.steps:
            print(f'R_eval2_mc {step}/{a.steps} loss={loss.item():.5f}', flush=True)
    model.eval()
    scores = []; sizes = []
    with torch.no_grad():
        for batch in vali:
            fixed, moving = batch['img_a'].to(device), batch['img_b'].to(device)
            warped, _ = model(fixed, moving)
            scores.append(float(1-ncc(fixed, warped))*len(fixed)); sizes.append(len(fixed))
    value = sum(scores)/sum(sizes)
    torch.save({'stage': 'independent_eval_registration_v2', 'base': 24, 'seed': a.seed,
                'state_dict': model.state_dict(), 'data_root': a.data_root}, out / 'reg_eval2.pt')
    metrics = {'warped_ncc2': value, 'n_pairs': sum(sizes), 'passes_ncc2_085': value > .85}
    (out / 'VALI_METRICS.json').write_text(json.dumps(metrics, indent=2) + '\n')
    print(json.dumps(metrics), flush=True)


if __name__ == '__main__':
    main()
