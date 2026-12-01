"""Experimental frozen-backbone spatiotemporal Haar residual flow components."""
from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F
from .flow import _TimeStepEmbedding, _ResidualBlock, _batch_scalar, _groups


def haar_dwt(x: Tensor) -> tuple[Tensor, tuple[int, int]]:
    """Orthonormal Haar transform; preserve original size for odd dimensions."""
    if x.ndim != 4 or x.shape[1] != 1:
        raise ValueError('expected [N,1,H,W]')
    h, w = x.shape[-2:]
    x = F.pad(x, (0, w % 2, 0, h % 2), mode='replicate')
    a, b = x[..., 0::2, 0::2], x[..., 0::2, 1::2]
    c, d = x[..., 1::2, 0::2], x[..., 1::2, 1::2]
    return torch.cat(((a+b+c+d)*.5, (a-b+c-d)*.5,
                      (a+b-c-d)*.5, (a-b-c+d)*.5), dim=1), (h, w)


def haar_idwt(coeff: Tensor, size: tuple[int, int]) -> Tensor:
    if coeff.ndim != 4 or coeff.shape[1] != 4:
        raise ValueError('expected [N,4,H,W]')
    ll, lh, hl, hh = coeff.chunk(4, dim=1)
    a = (ll+lh+hl+hh)*.5
    b = (ll-lh+hl-hh)*.5
    c = (ll+lh-hl-hh)*.5
    d = (ll-lh-hl+hh)*.5
    row1 = torch.stack((a, b), dim=-1).flatten(-2)
    row2 = torch.stack((c, d), dim=-1).flatten(-2)
    out = torch.stack((row1, row2), dim=-2).flatten(-3, -2)
    h, w = size
    if h not in (out.shape[-2], out.shape[-2]-1) or w not in (out.shape[-1], out.shape[-1]-1):
        raise ValueError('size incompatible with coefficients')
    return out[..., :h, :w]


def ar1_noise(shape: tuple[int, ...], rho: float, *, device, dtype, generator=None) -> Tensor:
    if len(shape) != 5 or shape[1] < 1 or not -1.0 < rho < 1.0:
        raise ValueError('expected [B,T,C,H,W] and -1 < rho < 1')
    eps = torch.randn(shape, device=device, dtype=dtype, generator=generator)
    frames = [eps[:, 0]]
    scale = math.sqrt(1-rho*rho)
    for i in range(1, shape[1]):
        frames.append(rho * frames[-1] + scale * eps[:, i])
    return torch.stack(frames, dim=1)


def shortcut_flow_loss(velocity, ema_velocity, target: Tensor, det: Tensor, features: Tensor,
                       *, rho: float, shortcut_fraction: float = .5, generator=None):
    """Per-cine FM/shortcut mixture using a stationary AR(1) source distribution."""
    if target.ndim != 5 or not 0 <= shortcut_fraction <= 1:
        raise ValueError('invalid target or shortcut fraction')
    batch = target.shape[0]
    if not batch or det.shape[:2] != target.shape[:2] or features.shape[:2] != target.shape[:2]:
        raise ValueError('conditioning and targets must have matching sequence dimensions')
    target, det, features = target.detach(), det.detach(), features.detach()
    z0 = ar1_noise(tuple(target.shape), rho, device=target.device, dtype=target.dtype, generator=generator)
    mask = torch.rand(batch, device=target.device, generator=generator) < shortcut_fraction
    fm = target.new_zeros(())
    shortcut = target.new_zeros(())
    if (~mask).any():
        count = int((~mask).sum())
        t = torch.rand(count, device=target.device, dtype=target.dtype, generator=generator)
        noise, clean = z0[~mask], target[~mask]
        zt = torch.lerp(noise, clean, t[:, None, None, None, None])
        pred = velocity(zt, t, torch.zeros_like(t), det[~mask], features[~mask])
        fm = F.mse_loss(pred.float(), (clean-noise).float()) * (count / batch)
    if mask.any():
        count = int(mask.sum())
        powers = torch.randint(1, 8, (count,), device=target.device, generator=generator)
        grids = 2 ** powers
        d = grids.to(target.dtype).reciprocal()
        indexes = torch.floor(torch.rand(count, device=target.device, generator=generator) * (grids-1))
        t = indexes.to(target.dtype) * d
        noise, clean = z0[mask], target[mask]
        zt = torch.lerp(noise, clean, t[:, None, None, None, None])
        with torch.no_grad():
            first = ema_velocity(zt, t, d, det[mask], features[mask])
            second = ema_velocity(zt + d[:, None, None, None, None]*first, t+d, d, det[mask], features[mask])
            teacher = (first + second) * .5
        pred = velocity(zt, t, 2*d, det[mask], features[mask])
        shortcut = F.mse_loss(pred.float(), teacher.float()) * (count / batch)
    return {'total': fm + shortcut, 'fm': fm, 'shortcut': shortcut}


def ky_lowpass_1d(x: Tensor, keep_frac: float = 0.25) -> Tensor:
    """Centered 1D phase-encoding (y-axis) Fourier low-pass magnitude surrogate."""
    if not 0.0 < keep_frac <= 1.0:
        raise ValueError('keep_frac must lie in (0, 1]')
    h = x.shape[-2]
    low = max(1, round(h * keep_frac))
    lo = h // 2 - low // 2
    hi = lo + low
    k = torch.fft.fftshift(torch.fft.fft(torch.fft.ifftshift(x.float(), dim=-2), dim=-2, norm='ortho'), dim=-2)
    mask = torch.zeros(h, device=x.device, dtype=k.real.dtype)
    mask[lo:hi] = 1.0
    k_trunc = k * mask.view(*([1] * (x.ndim - 2)), h, 1)
    recon = torch.fft.fftshift(torch.fft.ifft(torch.fft.ifftshift(k_trunc, dim=-2), dim=-2, norm='ortho'), dim=-2)
    return torch.sqrt(recon.real.square() + recon.imag.square() + 1e-12)


def anchored_v2_loss(velocity, ema_velocity, target: Tensor, det: Tensor, features: Tensor,
                     hr: Tensor, sigma: Tensor, *, rho: float, motion_loss=None,
                     motion_weight: float = 0., zero_hh_residual: bool = True,
                     deterministic: bool = False, lr_input: Tensor, mc_ky4: bool = False,
                     backbone_trainable: bool = False, zf_input: Tensor | None = None,
                     mc_dc_mode: str = 'ky_lowpass_zf'):
    """Shortcut distillation, measurement consistency and pairwise motion loss."""
    if hr.shape != det.shape or target.shape[:2] != hr.shape[:2] or target.shape[2] != 4:
        raise ValueError('incompatible sequence shapes')
    if motion_weight < 0 or (motion_weight and motion_loss is None):
        raise ValueError('motion supervision requires a nonnegative weight and a loss')
    if deterministic:
        zero = target.new_zeros(())
        flow = {'total': zero, 'fm': zero, 'shortcut': zero}
    else:
        flow = shortcut_flow_loss(velocity, ema_velocity, target, det, features, rho=rho)
    z = torch.zeros_like(target) if deterministic else ar1_noise(
        tuple(target.shape), rho, device=target.device, dtype=target.dtype)
    det_c, feat_c = det.detach(), features.detach()
    v_step = velocity(z, 0., 1., det_c, feat_c)
    pred = z + v_step
    if deterministic:
        step = F.mse_loss(pred.float(), target.detach().float())
    else:
        with torch.no_grad():
            v_h1 = ema_velocity(z, 0., .5, det_c, feat_c)
            v_h2 = ema_velocity(z + .5 * v_h1, .5, .5, det_c, feat_c)
            teacher = .5 * (v_h1 + v_h2)
        step = F.mse_loss(v_step.float(), teacher.float())
    if zero_hh_residual:
        pred = torch.cat((pred[:, :, :3], torch.zeros_like(pred[:, :, 3:4])), dim=2)
    batch, frames = hr.shape[:2]
    scale = sigma.reshape(1, 1, 4, 1, 1)
    decoded = haar_idwt((pred * scale).flatten(0, 1), hr.shape[-2:]).view_as(hr)
    sr = det + decoded
    if mc_ky4:
        if mc_dc_mode == 'ky_lowpass_zf':
            if zf_input is None:
                raise ValueError('mc_dc_mode=ky_lowpass_zf requires zf_input')
            measured = ky_lowpass_1d(sr.flatten(0, 1), keep_frac=0.25)
            dc = F.l1_loss(measured.float(), zf_input.flatten(0, 1).float())
        elif mc_dc_mode == 'ky_lowpass_lr':
            measured = ky_lowpass_1d(sr.flatten(0, 1), keep_frac=0.25)[..., ::4, :]
            dc = F.l1_loss(measured.float(), lr_input.flatten(0, 1).float())
        elif mc_dc_mode == 'legacy_decimate':
            measured = sr.flatten(0, 1)[..., ::4, :]
            dc = F.l1_loss(measured.float(), lr_input.flatten(0, 1).float())
        else:
            raise ValueError(f'unsupported mc_dc_mode: {mc_dc_mode!r}')
    else:
        from .data import make_lr
        measured, _ = make_lr(sr.flatten(0, 1), 4., 'fourier_magnitude')
        dc = F.l1_loss(measured.float(), lr_input.flatten(0, 1).float())
    backbone = F.l1_loss(det.float(), hr.float()) if backbone_trainable else hr.new_zeros(())
    motion = hr.new_zeros(())
    if motion_weight:
        valid = torch.ones(batch * (frames - 1), dtype=torch.bool, device=hr.device)
        motion = motion_loss(sr[:, :-1].flatten(0, 1), sr[:, 1:].flatten(0, 1),
                             hr[:, :-1].flatten(0, 1), hr[:, 1:].flatten(0, 1), valid)['motion']
    total = flow['total'] + dc + .5 * step + backbone + motion_weight * motion
    return {'total': total, 'fm': flow['fm'], 'shortcut': flow['shortcut'],
            'dc': dc, 'backbone': backbone, 'step1': step, 'motion': motion, 'sr': sr}


class HaarTemporalVelocityNet(nn.Module):
    """Sinusoidal time/step FiLM residual network with temporal convolutions."""

    def __init__(self, width: int = 64, recurrent_channels: int = 48):
        super().__init__()
        if width < 4:
            raise ValueError('width must be at least 4')
        self.width = width
        embedding_channels = 4 * width
        self.embedding = _TimeStepEmbedding(embedding_channels)
        self.stem = nn.Conv2d(16, width, 3, padding=1)
        self.encoder = nn.ModuleList([_ResidualBlock(width, embedding_channels) for _ in range(2)])
        self.encoder_temporal = nn.Conv3d(width, width, (3, 1, 1), groups=width)
        self.down = nn.Conv2d(width, 2 * width, 3, stride=2, padding=1)
        self.rec = nn.Conv2d(recurrent_channels, 2 * width, 1)
        self.middle = nn.ModuleList([_ResidualBlock(2 * width, embedding_channels) for _ in range(3)])
        self.middle_temporal = nn.ModuleList([nn.Conv3d(2 * width, 2 * width, (3, 1, 1), groups=2 * width) for _ in range(3)])
        self.fuse = nn.Conv2d(3 * width, width, 1)
        self.decoder = nn.ModuleList([_ResidualBlock(width, embedding_channels) for _ in range(2)])
        # Keep the original FiLM block and dense first convolution, while using
        # two groups in its second convolution to reduce full-cine compute.
        for block in (*self.encoder, *self.middle, *self.decoder):
            channels = block.conv2.in_channels
            if channels % 2 == 0:
                block.conv2 = nn.Conv2d(channels, channels, 3, padding=1, groups=2)
        self.out_norm = nn.GroupNorm(_groups(width), width)
        self.out = nn.Conv2d(width, 4, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    @staticmethod
    def temporal_conv(x: Tensor, conv: nn.Module, batch: int, frames: int) -> Tensor:
        _, channels, h, w = x.shape
        x = x.view(batch, frames, channels, h, w).permute(0, 2, 1, 3, 4)
        x = conv(F.pad(x, (0, 0, 0, 0, 1, 1), mode='replicate'))
        return x.permute(0, 2, 1, 3, 4).reshape(batch * frames, channels, h, w)

    def forward(self, z: Tensor, time: Tensor | float, step_size: Tensor | float,
                det: Tensor, features: Tensor) -> Tensor:
        if z.ndim != 5 or z.shape[2] != 4 or det.ndim != 5 or features.ndim != 5:
            raise ValueError('expected z, det, features as [B,T,C,H,W]')
        batch, frames, _, h, w = z.shape
        if det.shape[:3] != (batch, frames, 1) or features.shape[:2] != (batch, frames):
            raise ValueError('incompatible sequence dimensions')
        nxt = torch.cat((det[:, 1:], det[:, -1:]), dim=1)
        prev = torch.cat((det[:, :1], det[:, :-1]), dim=1)
        def transform(x):
            coeff, _ = haar_dwt(x.reshape(batch*frames, 1, *x.shape[-2:]))
            return coeff.reshape(batch, frames, 4, h, w)
        t = _batch_scalar(time, batch, z, 'time')
        d = _batch_scalar(step_size, batch, z, 'step_size')
        embedding = self.embedding(t, d).repeat_interleave(frames, dim=0)
        inp = torch.cat((z, transform(det), transform(nxt-det), transform(det-prev)), dim=2)
        skip = self.stem(inp.flatten(0, 1))
        for block in self.encoder:
            skip = block(skip, embedding)
        skip = skip + self.temporal_conv(skip, self.encoder_temporal, batch, frames)
        bottleneck = self.down(skip)
        f = features.flatten(0, 1)
        if f.shape[-2:] != bottleneck.shape[-2:]:
            f = F.interpolate(f, size=bottleneck.shape[-2:], mode='bilinear', align_corners=False)
        bottleneck = bottleneck + self.rec(f)
        for block, temporal in zip(self.middle, self.middle_temporal):
            bottleneck = block(bottleneck, embedding)
            bottleneck = bottleneck + self.temporal_conv(bottleneck, temporal, batch, frames)
        up = F.interpolate(bottleneck, size=(h, w), mode='bilinear', align_corners=False)
        decoded = self.fuse(torch.cat((skip, up), dim=1))
        for block in self.decoder:
            decoded = block(decoded, embedding)
        return self.out(F.silu(self.out_norm(decoded))).view(batch, frames, 4, h, w)


class RegFlowV2(nn.Module):
    def __init__(self, backbone: nn.Module, velocity: HaarTemporalVelocityNet, sigma: Tensor, stop_grad: bool = True,
                 zero_hh_residual: bool = True, deterministic: bool = False):
        super().__init__()
        if sigma.numel() != 4 or not torch.isfinite(sigma).all() or not (sigma > 0).all():
            raise ValueError('sigma must contain four finite positive TRAIN residual standard deviations')
        self.stop_grad = bool(stop_grad)
        self.zero_hh_residual = bool(zero_hh_residual)
        self.deterministic = bool(deterministic)
        self.backbone = backbone.requires_grad_(not self.stop_grad)
        if self.stop_grad:
            self.backbone.eval()
        self.velocity = velocity
        self.register_buffer('sigma', sigma.reshape(1, 1, 4, 1, 1).detach().clone())

    def train(self, mode: bool = True):
        super().train(mode)
        if self.stop_grad:
            self.backbone.eval()
        return self

    def forward(self, lr: Tensor, out_size: tuple[int, int], *, rho: float = .85,
                eta: float = 1.0, generator=None) -> Tensor:
        if not 0 <= eta <= 1:
            raise ValueError('eta must be in [0,1]')
        if self.stop_grad:
            det, features = self.backbone.forward_with_features(lr, out_size)
        else:
            det, features = self.backbone._forward_with_features(lr, out_size)
        if det.ndim != 5:
            raise ValueError('expected batched cine [B,T,1,H,W]')
        if eta == 0:
            return det
        b, t = det.shape[:2]
        h, w = (out_size[0]+1)//2, (out_size[1]+1)//2
        shape = (b, t, 4, h, w)
        z = (torch.zeros(shape, device=det.device, dtype=det.dtype) if self.deterministic else
             ar1_noise(shape, rho, device=det.device, dtype=det.dtype, generator=generator))
        pred = z + self.velocity(z, 0., 1., det, features)
        if self.zero_hh_residual:
            pred = torch.cat((pred[:, :, :3], torch.zeros_like(pred[:, :, 3:4])), dim=2)
        residual = haar_idwt((pred * self.sigma).flatten(0, 1), out_size).view(b,t,1,*out_size)
        return det + eta * residual


def load_v2_checkpoint(path, device):
    """Load the full online backbone and EMA velocity from a v2 training checkpoint."""
    from baselines.registry import build_baseline_model
    ckpt = torch.load(str(path), map_location=device, weights_only=True)
    if ckpt.get('stage') != 'regflow_v2':
        raise ValueError('expected regflow_v2 checkpoint')
    backbone, _ = build_baseline_model('basicvsr_pp', ckpt['backbone_config'])
    backbone.load_state_dict(ckpt['backbone'], strict=True)
    velocity = HaarTemporalVelocityNet()
    velocity.load_state_dict(ckpt['velocity_ema'], strict=True)
    model = RegFlowV2(backbone, velocity, ckpt['sigma'],
                      zero_hh_residual=not ckpt['config']['open_hh'],
                      deterministic=ckpt['config'].get('deterministic', False)).to(device).eval()
    return model, ckpt['config']
