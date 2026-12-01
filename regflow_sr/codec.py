"""Small grayscale detail codec for an independent FlowGS-inspired prototype."""

import math
from typing import Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F

from .renderer import GaussianRenderer, _positive_integer, resolve_size


def _grayscale(image: torch.Tensor, name: str) -> None:
    if image.ndim != 4 or image.shape[1] != 1:
        raise ValueError(f"{name} must be [B,1,H,W], got {tuple(image.shape)}")
    if any(dimension < 1 for dimension in image.shape):
        raise ValueError(f"{name} must have non-empty dimensions")
    if not image.is_floating_point() or image.is_complex():
        raise ValueError(f"{name} must be a real floating-point tensor")


def _resize(image: torch.Tensor, size: Tuple[int, int], mode: str) -> torch.Tensor:
    if tuple(image.shape[-2:]) == size:
        return image
    return F.interpolate(image, size=size, mode=mode, align_corners=False)


class ResidualBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(channels, channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, 3, padding=1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return F.silu(features + self.block(features))


class EncoderBackbone(nn.Module):
    """Three padded stride-two layers give ceil(H/8), ceil(W/8)."""

    def __init__(self, input_channels: int, width: int) -> None:
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv2d(input_channels, width, 3, padding=1),
            nn.SiLU(),
            ResidualBlock(width),
            nn.Conv2d(width, width, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(width, 2 * width, 3, stride=2, padding=1),
            nn.SiLU(),
            nn.Conv2d(2 * width, 2 * width, 3, stride=2, padding=1),
            nn.SiLU(),
            ResidualBlock(2 * width),
        )

    def forward(self, image: torch.Tensor) -> torch.Tensor:
        return self.network(image)


class ConditionEncoder(nn.Module):
    """Independent LR-only condition module, suitable for ``copy.deepcopy``.

    Resize LR to the requested image size before /8 encoding. This is a
    deterministic small CNN, not the paper's pretrained condition architecture.
    """

    def __init__(self, latent_channels: int = 4, width: int = 32) -> None:
        super().__init__()
        self.latent_channels = _positive_integer(latent_channels, "latent_channels")
        self.width = _positive_integer(width, "width")
        self.backbone = EncoderBackbone(3, self.width)
        self.projection = nn.Conv2d(2 * self.width, self.latent_channels, 1)

    def forward(self, lr_window: torch.Tensor, out_size: Sequence[int]) -> torch.Tensor:
        if lr_window.ndim != 4 or lr_window.shape[1] != 3:
            raise ValueError("lr_window must be [B,3,h,w]")
        size = resolve_size(out_size, lr_window.shape[-2:])
        lr_at_target = _resize(lr_window, size, "bicubic")
        return self.projection(self.backbone(lr_at_target))


class DetailCodec(nn.Module):
    """Encode paired training images and decode LR-only predicted latents.

    ``encode_target`` uses HR and bicubic LR-upsample concatenation, returns
    the posterior mean (no stochastic draw) and a scalar Gaussian KL penalty.
    ``decode`` uses only the supplied latent, LR image and target dimensions.
    Its condition encoder receives gradients during codec pretraining; a copy
    can subsequently be adapted with the velocity model while this codec is
    frozen. No input or output intensity clipping is performed here.
    """

    def __init__(
        self,
        latent_channels: int = 4,
        width: int = 32,
        kernel_count: int = 16,
        radius: int = 3,
        query_chunk: int = 4096,
    ) -> None:
        super().__init__()
        self.latent_channels = _positive_integer(latent_channels, "latent_channels")
        self.width = _positive_integer(width, "width")
        self.detail_backbone = EncoderBackbone(2, self.width)
        self.posterior = nn.Conv2d(2 * self.width, 2 * self.latent_channels, 1)
        # Keep this as an independent nn.Module attribute: the flow stage copies it.
        self.condition_encoder = ConditionEncoder(self.latent_channels, self.width)
        self.lr_features = nn.Sequential(
            nn.Conv2d(1, self.width, 3, padding=1),
            nn.SiLU(),
            ResidualBlock(self.width),
        )
        self.latent_features = nn.Conv2d(self.latent_channels, self.width, 1)
        self.condition_features = nn.Conv2d(self.latent_channels, self.width, 1)
        self.scale_embedding = nn.Sequential(
            nn.Linear(2, self.width), nn.SiLU(), nn.Linear(self.width, self.width)
        )
        self.fusion = nn.Sequential(
            nn.Conv2d(3 * self.width, self.width, 3, padding=1),
            nn.SiLU(),
            ResidualBlock(self.width),
            ResidualBlock(self.width),
        )
        self.renderer = GaussianRenderer(
            self.width,
            hidden_channels=self.width,
            kernel_count=kernel_count,
            radius=radius,
            query_chunk=query_chunk,
        )
        self.residual_head = nn.Sequential(
            nn.Conv2d(self.width, self.width, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.width, 1, 3, padding=1),
        )
        # Start from bicubic LR; the residual is learned during pretraining.
        nn.init.zeros_(self.residual_head[-1].weight)
        nn.init.zeros_(self.residual_head[-1].bias)

    @staticmethod
    def latent_size(out_size: Sequence[int]) -> Tuple[int, int]:
        height, width = resolve_size(out_size, out_size)
        return (height + 7) // 8, (width + 7) // 8

    def encode_target(self, hr_center: torch.Tensor, lr_center: torch.Tensor):
        _grayscale(hr_center, "hr_center")
        _grayscale(lr_center, "lr_center")
        if hr_center.shape[0] != lr_center.shape[0]:
            raise ValueError("hr_center and lr_center must have the same batch size")
        if hr_center.device != lr_center.device or hr_center.dtype != lr_center.dtype:
            raise ValueError("hr_center and lr_center must have the same device and dtype")
        size = tuple(hr_center.shape[-2:])
        paired_image = torch.cat((hr_center, _resize(lr_center, size, "bicubic")), dim=1)
        mean, log_variance = self.posterior(self.detail_backbone(paired_image)).chunk(2, dim=1)
        log_variance = log_variance.clamp(-12.0, 8.0)
        kl = 0.5 * (
            mean.square() + log_variance.exp() - 1.0 - log_variance
        ).mean()
        return mean, kl

    def encode_condition(self, lr_window: torch.Tensor, out_size: Sequence[int]) -> torch.Tensor:
        return self.condition_encoder(lr_window, out_size)

    def decode(
        self, z: torch.Tensor, lr_center: torch.Tensor, out_size: Sequence[int], *, lr_window=None
    ) -> torch.Tensor:
        _grayscale(lr_center, "lr_center")
        size = resolve_size(out_size, lr_center.shape[-2:])
        if z.ndim != 4 or z.shape[1] != self.latent_channels:
            raise ValueError(f"z must be [B,{self.latent_channels},Hz,Wz]")
        if z.shape[0] != lr_center.shape[0] or tuple(z.shape[-2:]) != self.latent_size(size):
            raise ValueError(
                f"z batch/spatial size must match LR batch and latent size {self.latent_size(size)}, "
                f"got {tuple(z.shape)}"
            )
        if z.device != lr_center.device or z.dtype != lr_center.dtype:
            raise ValueError("z and lr_center must have the same device and dtype")
        lr_size = tuple(lr_center.shape[-2:])
        if lr_window is None:
            if getattr(self, "condition_mode", "center") != "center":
                raise ValueError("three-frame decoder requires explicit lr_window")
            lr_window = lr_center.repeat(1, 3, 1, 1)
        if lr_window.shape != (lr_center.shape[0], 3, *lr_center.shape[-2:]):
            raise ValueError("lr_window batch/spatial dimensions must match lr_center")
        if not torch.equal(lr_window[:, 1:2], lr_center):
            raise ValueError("lr_window middle channel must equal lr_center")
        condition = self.encode_condition(lr_window, size)
        latent_features = self.latent_features(_resize(z, lr_size, "bilinear"))
        condition_features = self.condition_features(_resize(condition, lr_size, "bilinear"))
        low_resolution_features = self.lr_features(lr_center)
        scale = lr_center.new_tensor(
            (math.log(size[0] / lr_size[0]), math.log(size[1] / lr_size[1]))
        ).expand(lr_center.shape[0], -1)
        scale_features = self.scale_embedding(scale)[:, :, None, None]
        features = self.fusion(torch.cat(
            (latent_features, condition_features, low_resolution_features), dim=1
        )) + scale_features
        rendered_features = self.renderer(features, size)
        residual = self.residual_head(rendered_features)
        return _resize(lr_center, size, "bicubic") + residual
