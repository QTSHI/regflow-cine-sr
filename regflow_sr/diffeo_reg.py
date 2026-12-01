"""2D Stationary Velocity Field (SVF) diffeomorphic cardiac registration network.

Conventions:
  - Displacement fields ``flow`` have shape [B, 2, H, W] in PIXEL units, where:
      flow[:, 0] is vertical displacement (dy, along H / row axis)
      flow[:, 1] is horizontal displacement (dx, along W / col axis)
  - SpatialTransformer implements pull/backward warping:
      warped(y, x) = src(y + dy(y, x), x + dx(y, x))
    so if a feature moves by (+dy, +dx) from frame A to frame B, then warping
    frame B with phi_{A->B} = (+dy, +dx) aligns frame B onto frame A's coordinates.
"""

from __future__ import annotations

import math

import torch
from torch import Tensor, nn
from torch.nn import functional as F


def _identity_grid(height: int, width: int, device: torch.device, dtype: torch.dtype) -> Tensor:
    """Return pixel-coordinate grid of shape [1, 2, H, W] with (y, x) channels."""
    yy = torch.arange(height, device=device, dtype=dtype)
    xx = torch.arange(width, device=device, dtype=dtype)
    grid_y, grid_x = torch.meshgrid(yy, xx, indexing="ij")
    return torch.stack((grid_y, grid_x), dim=0).unsqueeze(0)


class SpatialTransformer(nn.Module):
    """Differentiable 2D pull-warping via F.grid_sample(align_corners=True)."""

    def __init__(self, mode: str = "bilinear", padding_mode: str = "border") -> None:
        super().__init__()
        self.mode = mode
        self.padding_mode = padding_mode

    def forward(self, src: Tensor, flow: Tensor) -> Tensor:
        if src.ndim != 4 or flow.ndim != 4 or flow.shape[1] != 2:
            raise ValueError(f"Expected src [B,C,H,W] and flow [B,2,H,W]; got {src.shape}, {flow.shape}")
        if src.shape[0] != flow.shape[0] or src.shape[-2:] != flow.shape[-2:]:
            raise ValueError(f"Shape mismatch between src {src.shape} and flow {flow.shape}")
        _, _, height, width = src.shape
        base = _identity_grid(height, width, src.device, src.dtype)
        locs = base + flow.to(dtype=src.dtype)  # [B, 2, H, W] in (y, x) pixel coords
        # Normalize to [-1, 1] and reorder to (x, y) for grid_sample
        norm_x = (2.0 * locs[:, 1] / max(width - 1, 1)) - 1.0
        norm_y = (2.0 * locs[:, 0] / max(height - 1, 1)) - 1.0
        grid = torch.stack((norm_x, norm_y), dim=-1)  # [B, H, W, 2]
        return F.grid_sample(src, grid, mode=self.mode, padding_mode=self.padding_mode, align_corners=True)


class VecInt(nn.Module):
    """Integrate a stationary velocity field via scaling-and-squaring."""

    def __init__(self, nsteps: int = 7) -> None:
        super().__init__()
        if nsteps < 0:
            raise ValueError("nsteps must be non-negative")
        self.nsteps = int(nsteps)
        self.transformer = SpatialTransformer(mode="bilinear", padding_mode="border")

    def forward(self, vec: Tensor) -> Tensor:
        scale = 1.0 / (2 ** self.nsteps)
        flow = vec * scale
        for _ in range(self.nsteps):
            flow = flow + self.transformer(flow, flow)
        return flow


def compose_flows(flow_a: Tensor, flow_b: Tensor) -> Tensor:
    """Compose two displacement fields: (id + flow_a) o (id + flow_b) - id."""
    transformer = SpatialTransformer(mode="bilinear", padding_mode="border")
    return flow_b + transformer(flow_a, flow_b)


def compute_jacobian_det(flow: Tensor) -> Tensor:
    """Compute Jacobian determinant det(I + grad(flow)) -> [B, 1, H, W]."""
    if flow.ndim != 4 or flow.shape[1] != 2:
        raise ValueError(f"Expected flow [B,2,H,W], got {flow.shape}")
    # Replicate-pad by 1 so central differences keep [B, 1, H, W] shape
    padded = F.pad(flow, (1, 1, 1, 1), mode="replicate")
    dy_uy = 0.5 * (padded[:, 0, 2:, 1:-1] - padded[:, 0, :-2, 1:-1])
    dx_uy = 0.5 * (padded[:, 0, 1:-1, 2:] - padded[:, 0, 1:-1, :-2])
    dy_ux = 0.5 * (padded[:, 1, 2:, 1:-1] - padded[:, 1, :-2, 1:-1])
    dx_ux = 0.5 * (padded[:, 1, 1:-1, 2:] - padded[:, 1, 1:-1, :-2])
    det = (1.0 + dy_uy) * (1.0 + dx_ux) - dx_uy * dy_ux
    return det.unsqueeze(1)


class _ConvBlock(nn.Module):
    def __init__(self, in_ch: int, out_ch: int) -> None:
        super().__init__()
        groups = 8 if out_ch % 8 == 0 else (4 if out_ch % 4 == 0 else 1)
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv2d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(groups, out_ch),
            nn.LeakyReLU(0.2, inplace=True),
        )

    def forward(self, x: Tensor) -> Tensor:
        return self.net(x)


class DiffeomorphicUNet(nn.Module):
    """4-level 2D U-Net predicting a Stationary Velocity Field v [B, 2, H, W]."""

    def __init__(self, in_channels: int = 2, base_channels: int = 32, int_steps: int = 7) -> None:
        super().__init__()
        c = int(base_channels)
        self.in_channels = int(in_channels)
        self.base_channels = c
        self.int_steps = int(int_steps)

        self.enc1 = _ConvBlock(in_channels, c)
        self.enc2 = _ConvBlock(c, c * 2)
        self.enc3 = _ConvBlock(c * 2, c * 4)
        self.enc4 = _ConvBlock(c * 4, c * 4)

        self.dec3 = _ConvBlock(c * 4 + c * 4, c * 4)
        self.dec2 = _ConvBlock(c * 4 + c * 2, c * 2)
        self.dec1 = _ConvBlock(c * 2 + c, c)

        self.vel_head = nn.Conv2d(c, 2, 3, padding=1)
        nn.init.normal_(self.vel_head.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.vel_head.bias)

        self.integrate = VecInt(nsteps=self.int_steps)
        self.transformer = SpatialTransformer(mode="bilinear", padding_mode="border")

    def predict_velocity(self, img_a: Tensor, img_b: Tensor) -> Tensor:
        x = torch.cat((img_a, img_b), dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(F.avg_pool2d(e1, 2))
        e3 = self.enc3(F.avg_pool2d(e2, 2))
        e4 = self.enc4(F.avg_pool2d(e3, 2))

        d3 = self.dec3(torch.cat((F.interpolate(e4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3), dim=1))
        d2 = self.dec2(torch.cat((F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2), dim=1))
        d1 = self.dec1(torch.cat((F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1), dim=1))
        return self.vel_head(d1)

    def forward(self, img_a: Tensor, img_b: Tensor, return_velocity: bool = False):
        """Predict forward flow phi_{a->b} (warps b onto a) and warped_b."""
        vel = self.predict_velocity(img_a, img_b)
        flow = self.integrate(vel)
        warped_b = self.transformer(img_b, flow)
        if return_velocity:
            return warped_b, flow, vel
        return warped_b, flow


class LocalNCCLoss(nn.Module):
    """Local normalized cross-correlation loss (returns 1 - mean(NCC) in [0, 2])."""

    def __init__(self, window_size: int = 9, eps: float = 1e-5) -> None:
        super().__init__()
        self.window_size = int(window_size)
        self.eps = float(eps)

    def forward(self, target: Tensor, warped: Tensor) -> Tensor:
        win = self.window_size
        pad = win // 2
        filt = torch.ones((1, 1, win, win), device=target.device, dtype=target.dtype)
        win_size = float(win * win)

        t_sum = F.conv2d(target, filt, padding=pad)
        w_sum = F.conv2d(warped, filt, padding=pad)
        t2_sum = F.conv2d(target * target, filt, padding=pad)
        w2_sum = F.conv2d(warped * warped, filt, padding=pad)
        tw_sum = F.conv2d(target * warped, filt, padding=pad)

        t_mean = t_sum / win_size
        w_mean = w_sum / win_size

        cross = tw_sum - w_mean * t_sum - t_mean * w_sum + t_mean * w_mean * win_size
        t_var = (t2_sum - 2.0 * t_mean * t_sum + t_mean * t_mean * win_size).clamp_min(self.eps)
        w_var = (w2_sum - 2.0 * w_mean * w_sum + w_mean * w_mean * win_size).clamp_min(self.eps)

        cc = (cross * cross) / (t_var * w_var)
        return 1.0 - cc.mean()


def flow_smoothness_l2(flow: Tensor) -> Tensor:
    """Spatial gradient L2 smoothness penalty on velocity or displacement field."""
    dy = flow[:, :, 1:, :] - flow[:, :, :-1, :]
    dx = flow[:, :, :, 1:] - flow[:, :, :, :-1]
    return 0.5 * (dy.square().mean() + dx.square().mean())
