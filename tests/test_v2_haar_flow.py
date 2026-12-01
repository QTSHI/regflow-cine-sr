import pytest
import torch

from baselines.basicvsr_pp import BasicVSRPlusPlusCine
from regflow_sr.v2_haar_flow import haar_dwt, haar_idwt, ar1_noise, ky_lowpass_1d, HaarTemporalVelocityNet, RegFlowV2, shortcut_flow_loss, anchored_v2_loss


@pytest.mark.parametrize('shape', [(2, 1, 16, 18), (2, 1, 15, 17)])
def test_haar_is_orthonormal_and_invertible(shape):
    torch.manual_seed(1)
    x = torch.randn(shape)
    c, size = haar_dwt(x)
    torch.testing.assert_close(haar_idwt(c, size), x, atol=1e-6, rtol=0)
    if shape[-1] % 2 == shape[-2] % 2 == 0:
        torch.testing.assert_close(x.square().sum(), c.square().sum())


def test_ar1_distribution():
    torch.manual_seed(4)
    z = ar1_noise((64, 12, 4, 8, 8), .85, device='cpu', dtype=torch.float32)
    assert abs(z.var().item() - 1) < .04
    assert abs(torch.corrcoef(torch.stack((z[:, :-1].flatten(), z[:, 1:].flatten())))[0, 1].item() - .85) < .02


@pytest.mark.parametrize('frames', [12, 15])
def test_end_to_end_frozen_backbone(frames):
    torch.set_num_threads(1)
    torch.manual_seed(7)
    backbone = BasicVSRPlusPlusCine(dim=4, num_blocks=1, flow_channels=4, deform_groups=1, grid_iters=1)
    lr = torch.rand(1, frames, 1, 4, 4)
    expected = backbone(lr, (16, 16))
    actual, features = backbone.forward_with_features(lr, (16, 16))
    assert torch.equal(expected.detach(), actual)
    assert not features.requires_grad and features.shape == (1, frames, 4, 4, 4)
    model = RegFlowV2(backbone, HaarTemporalVelocityNet(width=4, recurrent_channels=4), torch.ones(4))
    output = model(lr, (16, 16), rho=.85)
    assert output.shape == (1, frames, 1, 16, 16)
    output.square().mean().backward()
    assert all(p.grad is None for p in model.backbone.parameters())
    assert model.velocity.out.weight.grad is not None


@pytest.mark.parametrize('fraction', [0., 1.])
def test_correlated_shortcut_objective_backpropagates(fraction):
    torch.set_num_threads(1)
    model = HaarTemporalVelocityNet(width=4, recurrent_channels=4)
    teacher = HaarTemporalVelocityNet(width=4, recurrent_channels=4).requires_grad_(False)
    torch.nn.init.normal_(teacher.out.weight, std=.01)
    target = torch.randn(2, 3, 4, 4, 4)
    det = torch.rand(2, 3, 1, 8, 8)
    features = torch.rand(2, 3, 4, 2, 2)
    losses = shortcut_flow_loss(model, teacher, target, det, features, rho=.85, shortcut_fraction=fraction)
    assert torch.isfinite(losses['total'])
    losses['total'].backward()
    assert model.out.weight.grad.abs().sum() > 0
    assert all(p.grad is None for p in teacher.parameters())


def test_no_stop_gradient_reaches_backbone():
    torch.set_num_threads(1)
    backbone = BasicVSRPlusPlusCine(dim=4, num_blocks=1, flow_channels=4, deform_groups=1, grid_iters=1)
    model = RegFlowV2(backbone, HaarTemporalVelocityNet(width=4, recurrent_channels=4), torch.ones(4), stop_grad=False)
    model(torch.rand(1, 2, 1, 4, 4), (16, 16)).square().mean().backward()
    assert model.backbone.feat_extract[0].weight.grad is not None
    assert model.backbone.feat_extract[0].weight.grad.abs().sum() > 0


def test_zero_output_velocity_leaves_sampled_noise_in_residual():
    model = HaarTemporalVelocityNet(width=4, recurrent_channels=4)
    assert torch.count_nonzero(model.out.weight) == 0
    assert torch.count_nonzero(model.out.bias) == 0


@pytest.mark.parametrize('zero_hh', [True, False])
def test_residual_hh_gate(zero_hh):
    torch.set_num_threads(1)
    backbone = BasicVSRPlusPlusCine(dim=4, num_blocks=1, flow_channels=4, deform_groups=1, grid_iters=1)
    model = RegFlowV2(backbone, HaarTemporalVelocityNet(width=4, recurrent_channels=4),
                      torch.ones(4), zero_hh_residual=zero_hh)
    lr = torch.rand(1, 2, 1, 4, 4)
    det, _ = backbone.forward_with_features(lr, (16, 16))
    output = model(lr, (16, 16), generator=torch.Generator().manual_seed(4))
    residual, _ = haar_dwt((output-det).reshape(2, 1, 16, 16))
    if zero_hh:
        assert residual[:, 3].abs().max() < 1e-6
    else:
        assert residual[:, 3].abs().mean() > .1


def test_eta_scales_output_residual_and_deterministic_mode_uses_zero_noise():
    torch.set_num_threads(1)
    backbone = BasicVSRPlusPlusCine(dim=4, num_blocks=1, flow_channels=4, deform_groups=1, grid_iters=1)
    velocity = HaarTemporalVelocityNet(width=4, recurrent_channels=4)
    torch.nn.init.normal_(velocity.out.weight, std=0.05)
    model = RegFlowV2(backbone, velocity, torch.ones(4))
    lr = torch.rand(1, 2, 1, 4, 4)
    det = model(lr, (16, 16), eta=0.)
    full = model(lr, (16, 16), eta=1., generator=torch.Generator().manual_seed(9))
    part = model(lr, (16, 16), eta=.35, generator=torch.Generator().manual_seed(9))
    torch.testing.assert_close(part, det + .35 * (full - det), atol=1e-6, rtol=1e-6)
    model.deterministic = True
    det_0 = model(lr, (16, 16), eta=0., generator=torch.Generator().manual_seed(9))
    det_half_a = model(lr, (16, 16), eta=.45, generator=torch.Generator().manual_seed(9))
    det_half_b = model(lr, (16, 16), eta=.45, generator=torch.Generator().manual_seed(12))
    det_full = model(lr, (16, 16), eta=1., generator=torch.Generator().manual_seed(12))
    torch.testing.assert_close(det_0, det, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(det_half_a, det_half_b, atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(det_half_a, det + .45 * (det_full - det), atol=1e-6, rtol=1e-6)


def test_ky_lowpass_1d_and_multicoil_dc_backpropagates():
    torch.set_num_threads(1)
    torch.manual_seed(3)
    x = torch.rand(2, 1, 16, 16, requires_grad=True)
    lp = ky_lowpass_1d(x, keep_frac=0.25)
    assert lp.shape == x.shape and torch.isfinite(lp).all()
    # Constant signal along y is preserved identically by centered low-pass
    const = torch.ones(1, 1, 16, 16) * 0.7
    torch.testing.assert_close(ky_lowpass_1d(const, keep_frac=0.25), const, atol=1e-5, rtol=0)
    lp.mean().backward()
    assert x.grad is not None and torch.isfinite(x.grad).all() and x.grad.abs().sum() > 0

    velocity = HaarTemporalVelocityNet(width=4, recurrent_channels=4)
    ema = HaarTemporalVelocityNet(width=4, recurrent_channels=4).requires_grad_(False)
    hr = torch.rand(1, 2, 1, 16, 16)
    det = torch.rand_like(hr)
    features = torch.rand(1, 2, 4, 4, 16)
    target = torch.randn(1, 2, 4, 8, 8)
    zf = ky_lowpass_1d(hr.flatten(0, 1)).view_as(hr)
    losses = anchored_v2_loss(velocity, ema, target, det, features, hr, torch.ones(4),
                              rho=.85, lr_input=zf[..., ::4, :], mc_ky4=True,
                              zf_input=zf, mc_dc_mode='ky_lowpass_zf')
    assert torch.isfinite(losses['dc']) and torch.isfinite(losses['total'])
    losses['total'].backward()
    assert velocity.out.weight.grad.abs().sum() > 0


def test_basicvsr_pp_zf_unshuffle_mode():
    torch.set_num_threads(1)
    model = BasicVSRPlusPlusCine(dim=4, num_blocks=1, flow_channels=4, deform_groups=1,
                                 grid_iters=1, scale_hw=(4, 1), zf_unshuffle=True)
    zf = torch.rand(1, 3, 1, 16, 16)
    out, feat = model._forward_with_features(zf, (16, 16))
    assert out.shape == (1, 3, 1, 16, 16) and feat.shape == (1, 3, 4, 4, 16)
    out.square().mean().backward()
    assert model.feat_extract[0].weight.grad is not None
    assert model.feat_extract[0].weight.grad.abs().sum() > 0


def test_anchored_loss_uses_every_adjacent_pair_and_backpropagates():
    torch.set_num_threads(1)
    velocity = HaarTemporalVelocityNet(width=4, recurrent_channels=4)
    ema = HaarTemporalVelocityNet(width=4, recurrent_channels=4).requires_grad_(False)
    hr = torch.rand(1, 3, 1, 8, 8)
    det = torch.rand_like(hr, requires_grad=True)
    features = torch.rand(1, 3, 4, 2, 2)
    target = torch.randn(1, 3, 4, 4, 4)
    observed = []
    def motion(pa, pb, ha, hb, valid):
        observed.append(int(valid.sum()))
        return {'motion': (pb - pa - hb + ha).abs().mean()}
    losses = anchored_v2_loss(velocity, ema, target, det, features, hr, torch.ones(4),
                              rho=.85, motion_loss=motion, motion_weight=.03,
                              lr_input=torch.rand(1, 3, 1, 2, 2))
    losses['total'].backward()
    assert observed == [2]
    assert torch.isfinite(losses['total'])
    assert velocity.out.weight.grad.abs().sum() > 0
    assert det.grad.abs().sum() > 0
