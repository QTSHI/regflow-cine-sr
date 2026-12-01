"""Independent coarse-to-fine direct displacement registration for evaluation."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

from regflow_sr.diffeo_reg import SpatialTransformer


class ResidualFlowStage(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.input = nn.Conv2d(4, channels, 3, padding=1)
        self.block = nn.Sequential(nn.InstanceNorm2d(channels, affine=True), nn.PReLU(channels),
                                   nn.Conv2d(channels, channels, 3, padding=1),
                                   nn.InstanceNorm2d(channels, affine=True), nn.PReLU(channels),
                                   nn.Conv2d(channels, channels, 3, padding=1))
        self.output = nn.Conv2d(channels, 2, 3, padding=1)
        nn.init.zeros_(self.output.weight)
        nn.init.zeros_(self.output.bias)

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        features = self.input(inputs)
        return self.output(features + self.block(features))


class IndependentRegistration(nn.Module):
    def __init__(self, channels: int = 24) -> None:
        super().__init__()
        self.stages = nn.ModuleList([ResidualFlowStage(channels) for _ in range(3)])
        self.warp = SpatialTransformer()

    def forward(self, fixed: torch.Tensor, moving: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        height, width = fixed.shape[-2:]
        flow = None
        for stage, divisor in zip(self.stages, (4, 2, 1)):
            size = (max(height // divisor, 4), max(width // divisor, 4))
            fixed_scale = F.interpolate(fixed, size=size, mode="bilinear", align_corners=True)
            moving_scale = F.interpolate(moving, size=size, mode="bilinear", align_corners=True)
            if flow is None:
                flow = fixed.new_zeros((fixed.shape[0], 2, *size))
            else:
                old_height, old_width = flow.shape[-2:]
                flow = F.interpolate(flow, size=size, mode="bilinear", align_corners=True)
                scale = flow.new_tensor([(size[0] - 1) / max(old_height - 1, 1),
                                         (size[1] - 1) / max(old_width - 1, 1)])[None, :, None, None]
                flow = flow * scale
            warped = self.warp(moving_scale, flow)
            flow = flow + stage(torch.cat((fixed_scale, warped, flow), dim=1))
        return self.warp(moving, flow), flow


def load_independent_registration(path: str, device: torch.device) -> IndependentRegistration:
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if checkpoint.get("stage") != "independent_eval_registration":
        raise ValueError("Expected an independent evaluation registration checkpoint")
    model = IndependentRegistration(channels=int(checkpoint["channels"])).to(device)
    model.load_state_dict(checkpoint["state_dict"], strict=True)
    return model.eval().requires_grad_(False)
