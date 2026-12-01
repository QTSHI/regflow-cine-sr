"""Independent grayscale cine prototype: conditional flow and shortcut training.

This is a compact implementation inspired by FlowGS, not the authors' code.
Flow time runs from Gaussian noise at t=0 to the target latent at t=1.
``step_size`` is the duration represented by a velocity prediction: FM uses
zero, the shortcut teacher uses d, and the shortcut student uses 2*d.
"""

from __future__ import annotations

import math
from numbers import Integral

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _batch_scalar(value, batch: int, reference: Tensor, name: str) -> Tensor:
    value = torch.as_tensor(value, device=reference.device, dtype=reference.dtype)
    if value.ndim == 0:
        return value.expand(batch)
    if value.ndim == 2 and value.shape == (batch, 1):
        return value[:, 0]
    if value.ndim != 1 or value.shape[0] not in (1, batch):
        raise ValueError(f"{name} must be scalar, [B], or [B,1]; got {tuple(value.shape)}")
    return value.expand(batch)


def _groups(channels: int) -> int:
    # Keep at least four channels per group, including a 1x1 bottleneck at B=1.
    for groups in (8, 4, 2, 1):
        if channels % groups == 0 and channels // groups >= 4:
            return groups
    return 1


class _TimeStepEmbedding(nn.Module):
    def __init__(self, output_channels: int, frequency_count: int = 16):
        super().__init__()
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(frequency_count) / max(frequency_count - 1, 1)
        )
        self.register_buffer("frequencies", frequencies)
        self.mlp = nn.Sequential(
            nn.Linear(2 * (1 + 2 * frequency_count), output_channels),
            nn.SiLU(),
            nn.Linear(output_channels, output_channels),
        )

    def forward(self, t: Tensor, step_size: Tensor) -> Tensor:
        # Include the raw scalars as well as distinct sinusoidal embeddings.
        components = []
        for scalar in (t, step_size):
            phase = scalar[:, None] * self.frequencies[None, :] * 1000.0
            components.extend((scalar[:, None], phase.sin(), phase.cos()))
        return self.mlp(torch.cat(components, dim=1))


class _ResidualBlock(nn.Module):
    def __init__(self, channels: int, embedding_channels: int):
        super().__init__()
        self.norm1 = nn.GroupNorm(_groups(channels), channels)
        self.norm2 = nn.GroupNorm(_groups(channels), channels)
        self.conv1 = nn.Conv2d(channels, channels, 3, padding=1)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1)
        self.affine = nn.Linear(embedding_channels, 2 * channels)

    def forward(self, x: Tensor, embedding: Tensor) -> Tensor:
        h = self.conv1(F.silu(self.norm1(x)))
        scale, shift = self.affine(embedding).chunk(2, dim=1)
        h = self.norm2(h) * (1.0 + scale[:, :, None, None]) + shift[:, :, None, None]
        return x + self.conv2(F.silu(h))


class VelocityNet(nn.Module):
    """Small residual U-Net with explicit flow-time and step-duration inputs.

    Inputs are z [B,Cz,H,W] and condition [B,Cc,H,W]; t and step_size can
    be scalars or batch tensors. Odd spatial sizes and 1x1 latents are supported.
    """

    def __init__(self, latent_channels=4, condition_channels=4, width=32):
        super().__init__()
        if latent_channels <= 0 or condition_channels <= 0 or width < 4:
            raise ValueError("latent/condition channels must be positive and width must be >=4")
        self.latent_channels = int(latent_channels)
        self.condition_channels = int(condition_channels)
        self.width = int(width)
        embedding_channels = 4 * self.width
        self.embedding = _TimeStepEmbedding(embedding_channels)
        self.input = nn.Conv2d(self.latent_channels + self.condition_channels, self.width, 3, padding=1)
        self.enc = _ResidualBlock(self.width, embedding_channels)
        self.down = nn.Conv2d(self.width, 2 * self.width, 3, stride=2, padding=1)
        self.middle1 = _ResidualBlock(2 * self.width, embedding_channels)
        self.middle2 = _ResidualBlock(2 * self.width, embedding_channels)
        self.up = nn.Conv2d(2 * self.width, self.width, 3, padding=1)
        self.fuse = nn.Conv2d(2 * self.width, self.width, 1)
        self.dec = _ResidualBlock(self.width, embedding_channels)
        self.output_norm = nn.GroupNorm(_groups(self.width), self.width)
        self.output = nn.Conv2d(self.width, self.latent_channels, 3, padding=1)

    def forward(self, z: Tensor, t, condition: Tensor, step_size) -> Tensor:
        if z.ndim != 4 or condition.ndim != 4:
            raise ValueError("z and condition must have shape [B,C,H,W]")
        if z.shape[0] != condition.shape[0] or z.shape[-2:] != condition.shape[-2:]:
            raise ValueError("z and condition must have matching batch and spatial sizes")
        if z.shape[1] != self.latent_channels or condition.shape[1] != self.condition_channels:
            raise ValueError("z/condition channels differ from the VelocityNet configuration")
        if z.device != condition.device:
            raise ValueError("z and condition must be on the same device")
        t = _batch_scalar(t, z.shape[0], z, "t")
        step_size = _batch_scalar(step_size, z.shape[0], z, "step_size")
        embedding = self.embedding(t, step_size)
        h = self.input(torch.cat((z, condition.to(dtype=z.dtype)), dim=1))
        skip = self.enc(h, embedding)
        h = self.middle2(self.middle1(self.down(skip), embedding), embedding)
        h = self.up(F.interpolate(h, size=skip.shape[-2:], mode="bilinear", align_corners=False))
        h = self.dec(self.fuse(torch.cat((h, skip), dim=1)), embedding)
        return self.output(F.silu(self.output_norm(h)))


class FlowObjective(nn.Module):
    """CFM/shortcut mixture with Bernoulli selection per example.

    With B=1, the loss branch is still randomly selected; it is never determined
    by rounding ``B * shortcut_fraction`` to zero. Returned ``fm`` and
    ``shortcut`` are sums divided by the full batch size, so
    total = fm + shortcut_weight * shortcut. In expectation the default mixture
    is 75% FM and 25% shortcut. ``shortcut_max_power=7`` samples d uniformly
    from {1/2, 1/4, ..., 1/128}; the student duration is 2*d, not d.

    ema_condition should come from the paired EMA condition encoder under
    no_grad. Omitting it is supported for fixed/non-learned conditioning.
    """

    def __init__(self, shortcut_fraction=0.25, shortcut_weight=1.0, shortcut_max_power=7):
        super().__init__()
        if not 0.0 <= shortcut_fraction <= 1.0:
            raise ValueError("shortcut_fraction must lie in [0,1]")
        if shortcut_weight < 0.0:
            raise ValueError("shortcut_weight must be nonnegative")
        if not isinstance(shortcut_max_power, Integral) or not 1 <= shortcut_max_power <= 20:
            raise ValueError("shortcut_max_power must be an integer between 1 and 20")
        self.shortcut_fraction = float(shortcut_fraction)
        self.shortcut_weight = float(shortcut_weight)
        self.shortcut_max_power = int(shortcut_max_power)

    def sample_shortcut_times(self, batch: int, device, dtype=torch.float32, generator=None):
        """Return legal (t,d), with t on the d-grid and t+2*d<=1.

        The k=1 draw has d=0.5 and necessarily t=0: the student sees h=1,
        exactly the inference duration used by Euler with one step.
        """
        if batch <= 0:
            raise ValueError("batch must be positive")
        powers = torch.randint(1, self.shortcut_max_power + 1, (batch,), device=device, generator=generator)
        grid_sizes = 2 ** powers
        d = grid_sizes.to(dtype=dtype).reciprocal()
        uniform = torch.rand(batch, device=device, dtype=torch.float32, generator=generator)
        indices = torch.floor(uniform * (grid_sizes - 1)).to(dtype=dtype)
        return indices * d, d

    def forward(self, net, ema_net, target: Tensor, condition: Tensor, generator=None, *, ema_condition=None):
        if target.ndim != 4 or condition.ndim != 4 or target.shape[0] < 1:
            raise ValueError("target/condition must be nonempty [B,C,H,W] tensors")
        if target.shape[0] != condition.shape[0] or target.shape[-2:] != condition.shape[-2:]:
            raise ValueError("target and condition must have matching batch/spatial sizes")
        if target.device != condition.device or not target.is_floating_point():
            raise ValueError("target must be floating point and share the condition device")
        if ema_condition is not None and ema_condition.shape != condition.shape:
            raise ValueError("ema_condition must have the same shape as condition")
        batch = target.shape[0]
        target = target.detach()
        z0 = torch.randn(target.shape, dtype=target.dtype, device=target.device, generator=generator)
        shortcut_mask = torch.rand(batch, device=target.device, generator=generator) < self.shortcut_fraction
        fm_mask = ~shortcut_mask
        loss_fm = target.new_zeros((), dtype=torch.float32)
        loss_shortcut = target.new_zeros((), dtype=torch.float32)

        if fm_mask.any():
            count = int(fm_mask.sum().item())
            t = torch.rand(count, device=target.device, dtype=target.dtype, generator=generator)
            noise, clean = z0[fm_mask], target[fm_mask]
            z_t = torch.lerp(noise, clean, t[:, None, None, None])
            pred = net(z_t, t, condition[fm_mask], step_size=torch.zeros_like(t))
            loss_fm = (pred.float() - (clean - noise).float()).square().mean() * (count / batch)

        if shortcut_mask.any():
            if ema_net is None:
                raise ValueError("ema_net is required for shortcut examples")
            count = int(shortcut_mask.sum().item())
            t, d = self.sample_shortcut_times(count, target.device, target.dtype, generator)
            noise, clean = z0[shortcut_mask], target[shortcut_mask]
            z_t = torch.lerp(noise, clean, t[:, None, None, None])
            teacher_condition = condition.detach() if ema_condition is None else ema_condition.detach()
            with torch.no_grad():
                v_first = ema_net(z_t, t, teacher_condition[shortcut_mask], step_size=d)
                midpoint = z_t + d[:, None, None, None] * v_first
                v_second = ema_net(midpoint, t + d, teacher_condition[shortcut_mask], step_size=d)
                target_velocity = ((v_first + v_second) * 0.5).detach()
            pred = net(z_t, t, condition[shortcut_mask], step_size=2.0 * d)
            loss_shortcut = (pred.float() - target_velocity.float()).square().mean() * (count / batch)

        return {
            "total": loss_fm + self.shortcut_weight * loss_shortcut,
            "fm": loss_fm,
            "shortcut": loss_shortcut,
        }


@torch.no_grad()
def euler_sample(net, condition: Tensor, steps=1, generator=None, initial_noise=None):
    """Sample using only conditioning and noise, returning (latent, NFE).

    Each Euler evaluation receives its actual integration duration h=1/steps.
    NFE counts calls to the velocity network, excluding condition encoding and
    Gaussian rendering. The caller selects eval mode and paired EMA models.
    """
    if isinstance(steps, bool) or not isinstance(steps, Integral) or steps <= 0:
        raise ValueError("steps must be a positive integer")
    if condition.ndim != 4 or condition.shape[0] < 1 or not condition.is_floating_point():
        raise ValueError("condition must be a nonempty floating-point [B,C,H,W] tensor")
    latent_channels = int(getattr(net, "latent_channels", condition.shape[1]))
    shape = (condition.shape[0], latent_channels, *condition.shape[-2:])
    if initial_noise is None:
        z = torch.randn(shape, dtype=condition.dtype, device=condition.device, generator=generator)
    else:
        if tuple(initial_noise.shape) != shape:
            raise ValueError(f"initial_noise must have shape {shape}")
        z = initial_noise.to(device=condition.device, dtype=condition.dtype)
    h = 1.0 / int(steps)
    step_size = z.new_full((z.shape[0],), h)
    nfe = 0
    for index in range(int(steps)):
        t = z.new_full((z.shape[0],), index * h)
        velocity = net(z, t, condition, step_size=step_size)
        nfe += 1
        z = z + h * velocity
    return z, nfe


@torch.no_grad()
def update_ema(ema: nn.Module, net: nn.Module, decay):
    """EMA all floating parameters/buffers; copy nonfloating buffers exactly."""
    if not 0.0 <= decay <= 1.0:
        raise ValueError("EMA decay must lie in [0,1]")
    pairs = (
        (dict(ema.named_parameters()), dict(net.named_parameters())),
        (dict(ema.named_buffers()), dict(net.named_buffers())),
    )
    for destination, source in pairs:
        if destination.keys() != source.keys():
            raise ValueError("EMA and online modules must have identical parameter/buffer names")
        for name, value in destination.items():
            online = source[name]
            if value.shape != online.shape:
                raise ValueError(f"EMA tensor shape mismatch for {name}")
            online = online.detach().to(device=value.device, dtype=value.dtype)
            if value.is_floating_point() or value.is_complex():
                value.mul_(decay).add_(online, alpha=1.0 - decay)
            else:
                value.copy_(online)
