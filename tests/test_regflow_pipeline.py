"""Automated unit and sanity tests for RegFlow-SR pipeline (Step 2 & Step 5)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

WS_ROOT = Path(__file__).resolve().parent.parent
if str(WS_ROOT) not in sys.path:
    sys.path.insert(0, str(WS_ROOT))

from data.prepare_acdc_noleak import center_crop_or_pad_128
from eval.metrics_motion import compute_dvf_and_strain_metrics, evaluate_single_cine
from regflow_sr.codec import DetailCodec
from regflow_sr.data import make_lr
from regflow_sr.diffeo_reg import (
    DiffeomorphicUNet,
    SpatialTransformer,
    VecInt,
    compose_flows,
    compute_jacobian_det,
)
from regflow_sr.flow import FlowObjective, VelocityNet
from regflow_sr.motion_align import AlignedConditionEncoder, BidirectionalMotionAlign
from regflow_sr.motion_losses import DiffeoMotionLoss


def test_cmrxrecon_split_disjoint_and_acdc_manifest():
    manifest = json.loads((WS_ROOT / "WORKSPACE_MANIFEST.json").read_text())
    sp = manifest["cmrx2023_splits"]
    assert sp["train"]["n_patients"] == 83
    assert sp["vali"]["n_patients"] == 12
    assert sp["test"]["n_patients"] == 24
    assert sp["patient_overlap_train_vali"] == 0
    assert sp["patient_overlap_train_test"] == 0
    assert sp["patient_overlap_vali_test"] == 0

    acdc_manifest = json.loads((WS_ROOT / "data/acdc_noleak/MANIFEST.json").read_text())
    assert acdc_manifest["gt_used_in_crop"] is False
    assert acdc_manifest["n_patients_total"] == 100
    assert acdc_manifest["n_cines_all100"] == 951


def test_acdc_center_crop_invariant_to_gt_and_shape():
    rng = np.random.default_rng(42)
    vol = rng.random((154, 224, 4, 12), dtype=np.float32)
    crop1, info1 = center_crop_or_pad_128(vol)
    assert crop1.shape == (128, 128, 4, 12)
    assert info1["y0"] == (154 - 128) // 2
    assert info1["x0"] == (224 - 128) // 2

    # Small volume (<128) gets centered zero-padded to 128x128
    small = np.ones((96, 110, 2), dtype=np.float32)
    crop_small, info_small = center_crop_or_pad_128(small)
    assert crop_small.shape == (128, 128, 2)
    assert info_small["pad_h"] == 32 and info_small["pad_w"] == 18


def test_degradation_matches_original_mvp_bitwise():
    mvp_root = Path("/mnt/disk1/shiquantao/flowgs_cine_mvp")
    sys.path.insert(0, str(mvp_root))
    from flowgs_cine.data import make_lr as mvp_make_lr

    torch.manual_seed(0)
    x = torch.rand(4, 1, 128, 128)
    lr_new, eff_new = make_lr(x, 4.0, "fourier_magnitude")
    lr_mvp, eff_mvp = mvp_make_lr(x, 4.0, "fourier_magnitude")
    assert eff_new == eff_mvp == (4.0, 4.0)
    assert torch.equal(lr_new, lr_mvp)


def test_spatial_transformer_axis_alignment_and_svf_invertibility():
    # Create a Gaussian blob at (y=32, x=40) in img_a and shifted by (dy=+3, dx=-4) in img_b -> (35, 36)
    h, w = 64, 64
    yy, xx = torch.meshgrid(torch.arange(h, dtype=torch.float32), torch.arange(w, dtype=torch.float32), indexing="ij")
    img_a = torch.exp(-((yy - 32.0) ** 2 + (xx - 40.0) ** 2) / (2.0 * 4.0 ** 2))[None, None]
    img_b = torch.exp(-((yy - 35.0) ** 2 + (xx - 36.0) ** 2) / (2.0 * 4.0 ** 2))[None, None]

    # Pull warp: warped(y, x) = img_b(y + dy, x + dx). Since feature in img_b is at (y+3, x-4),
    # flow=(+3, -4) should pull img_b back onto img_a!
    flow = torch.zeros(1, 2, h, w)
    flow[:, 0] = 3.0
    flow[:, 1] = -4.0
    st = SpatialTransformer()
    warped = st(img_b, flow)
    assert (warped - img_a).abs().max().item() < 1e-5

    # SVF integration: exp(v) and exp(-v) are inverses and detJ > 0 everywhere
    vec_int = VecInt(nsteps=7)
    vel = torch.zeros(1, 2, h, w)
    vel[:, 0] = 2.0 * torch.sin(2.0 * torch.pi * yy / h)
    vel[:, 1] = 2.0 * torch.cos(2.0 * torch.pi * xx / w)
    phi_fwd = vec_int(vel)
    phi_inv = vec_int(-vel)
    det_j = compute_jacobian_det(phi_fwd)
    assert float(det_j.min().item()) > 0.0
    comp = compose_flows(phi_fwd, phi_inv)
    assert comp[:, :, 4:-4, 4:-4].abs().mean().item() < 0.05


def test_regflow_sr_gradients_and_frozen_modules():
    torch.manual_seed(123)
    codec = DetailCodec(latent_channels=4, width=16, kernel_count=4, radius=2, query_chunk=512).eval().requires_grad_(False)
    reg_hr = DiffeomorphicUNet(in_channels=2, base_channels=8, int_steps=5).eval().requires_grad_(False)
    cond = AlignedConditionEncoder(copy.deepcopy(codec.condition_encoder), use_motion_align=True, align_channels=8).train()
    vel = VelocityNet(latent_channels=4, condition_channels=4, width=16).train()

    codec_snap = {k: v.clone() for k, v in codec.state_dict().items()}
    reg_snap = {k: v.clone() for k, v in reg_hr.state_dict().items()}

    loss_fn = DiffeoMotionLoss(reg_hr, gamma=5.0, alpha_jac=0.5, beta_cyc=0.1)
    objective = FlowObjective()

    from regflow_sr.data import degrade_window
    hr_win_a = torch.rand(2, 3, 32, 32)
    hr_win_b = torch.rand(2, 3, 32, 32)
    hr_a = hr_win_a[:, 1:2]
    hr_b = hr_win_b[:, 1:2]
    lr_a, lr_win_a, _ = degrade_window(hr_win_a, 4.0, "fourier_magnitude")
    lr_b, lr_win_b, _ = degrade_window(hr_win_b, 4.0, "fourier_magnitude")

    with torch.no_grad():
        target, _ = codec.encode_target(hr_a, lr_a)
    c_a, aux = cond(lr_win_a, (32, 32), return_aux=True)
    c_b = cond(lr_win_b, (32, 32))
    fm_losses = objective(vel, vel, target, c_a, ema_condition=c_a.detach())

    z0_a = torch.randn(2, 4, 4, 4)
    z0_b = torch.randn(2, 4, 4, 4)
    pred_a = codec.decode(z0_a + vel(z0_a, 0.0, c_a, 1.0), lr_a, (32, 32), lr_window=lr_win_a)
    pred_b = codec.decode(z0_b + vel(z0_b, 0.0, c_b, 1.0), lr_b, (32, 32), lr_window=lr_win_b)
    mot = loss_fn(pred_a, pred_b, hr_a, hr_b, torch.tensor([True, True]))

    total = fm_losses["total"] + 0.5 * mot["motion"] + 1e-3 * aux["align_smooth"]
    total.backward()

    # Check gradients flow into motion_align (non-zero on flow_head), condition_encoder, and velocity
    align_grads = [p.grad for p in cond.motion_align.parameters() if p.grad is not None]
    assert len(align_grads) > 0
    assert any(torch.isfinite(g).all() and g.abs().sum().item() > 0.0 for g in align_grads)
    vel_grads = [p.grad for p in vel.parameters() if p.grad is not None]
    assert len(vel_grads) > 0 and all(torch.isfinite(g).all() for g in vel_grads)

    # Check frozen codec and frozen R_HR have zero grads and unchanged weights
    assert all(p.grad is None for p in codec.parameters())
    assert all(p.grad is None for p in reg_hr.parameters())
    for k, v in codec.state_dict().items():
        assert torch.equal(v, codec_snap[k])
    for k, v in reg_hr.state_dict().items():
        assert torch.equal(v, reg_snap[k])


def test_eval_metrics_motion_suite():
    torch.manual_seed(7)
    reg_hr = DiffeomorphicUNet(in_channels=2, base_channels=8, int_steps=5).eval()
    hr = torch.rand(6, 1, 64, 64)
    sr_same = hr.clone()
    m_id = evaluate_single_cine(sr_same, hr, reg_hr=reg_hr)
    assert m_id["dvf_epe"] == pytest.approx(0.0, abs=1e-6)
    assert m_id["strain_rad_mae"] == pytest.approx(0.0, abs=1e-6)
    assert abs(m_id["E_ratio"] - 1.0) < 1e-6

    sr_noisy = (hr + 0.05 * torch.randn_like(hr)).clamp(0.0, 1.0)
    m_noisy = evaluate_single_cine(sr_noisy, hr, reg_hr=reg_hr)
    assert m_noisy["E_ratio"] > 1.0
    assert m_noisy["dvf_epe"] > 0.0
    assert m_noisy["strain_circ_mae"] > 0.0
