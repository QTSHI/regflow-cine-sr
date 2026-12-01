import torch

from baselines.i2sb import I2SBUNet
from scripts.train_regflow_sr import ARM_CONFIGS
from baselines.swinir import SwinIRCine
from baselines.basicvsr_pp import BasicVSRPlusPlusCine
from baselines.common import VerticalPixelShuffle2


def test_bridge_rollout_matches_inference_and_propagates_gradients():
    torch.set_num_threads(1)
    model = I2SBUNet(base=4)
    # Nonzero output head allows gradients to reach the body too.
    torch.nn.init.normal_(model.out_head.weight, std=0.01)
    window = torch.rand(1, 3, 8, 8)
    expected = model.sample_bridge(window, nfe=4, seed=123)
    torch.manual_seed(123)
    actual = model.sample_bridge_trainable(window, nfe=4)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert model.enc1[0].weight.grad.abs().sum().item() > 0
    assert model.out_head.weight.grad.abs().sum().item() > 0


def test_isoreg_diffeo_is_the_deterministic_unaligned_control():
    assert ARM_CONFIGS['isoreg_diffeo'] == dict(
        mode='isoreg', use_align=False, use_td=False, use_motion_loss=True
    )


def test_vertical_shuffle_and_anisotropic_models():
    torch.set_num_threads(1)
    x = torch.tensor([[[[1., 2.]], [[3., 4.]]]])
    torch.testing.assert_close(VerticalPixelShuffle2()(x), torch.tensor([[[[1., 2.], [3., 4.]]]]))
    swin = SwinIRCine(dim=8, num_stages=1, num_heads=2, window_size=4, scale_hw=(4, 1))
    window = torch.rand(1, 3, 4, 8)
    assert swin(window, window[:, 1:2], (16, 8)).shape == (1, 1, 16, 8)
    model = BasicVSRPlusPlusCine(dim=4, num_blocks=1, flow_channels=4, deform_groups=1, grid_iters=1, scale_hw=(4, 1))
    assert model(torch.rand(1, 2, 1, 4, 8), (16, 8)).shape == (1, 2, 1, 16, 8)


def test_legacy_head_checkpoint_compatibility():
    from baselines.common import make_pixelshuffle_4x, make_upsampler
    legacy = make_pixelshuffle_4x(8)
    new = make_upsampler(8, (4, 4))
    new.load_state_dict(legacy.state_dict(), strict=True)
    x = torch.rand(1, 8, 3, 5)
    torch.testing.assert_close(new(x), legacy(x))


def test_boundary_normal_retention_on_same_image():
    import numpy as np
    from scripts.run_v6_edge_sharpness_per_bridge import boundary_sums
    yy, xx = np.mgrid[:32, :32]
    mask = (yy - 16)**2 + (xx - 16)**2 < 8**2
    img = mask.astype(np.float32)[None]
    values = boundary_sums(img, img, mask[None], img, img)
    assert values[4] > 0
    assert values[0] > 0
    assert values[0] == values[1] == values[2] == values[3]


def test_i2sb_uses_supplied_zf_window_without_resampling():
    from baselines.registry import infer_baseline_cine
    class Recorder(torch.nn.Module):
        def sample_bridge(self, bic_window, **kwargs):
            return bic_window[:, 1:2]
    lr = torch.zeros(3, 1, 2, 8)
    zf = torch.arange(3 * 8 * 8, dtype=torch.float32).reshape(3, 1, 8, 8)
    result, _ = infer_baseline_cine(Recorder(), 'i2sb', lr, (8, 8), device=torch.device('cpu'), zf_t1hw=zf)
    torch.testing.assert_close(result, zf)
