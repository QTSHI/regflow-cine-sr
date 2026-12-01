"""Frontend differentiable bidirectional motion alignment for RegFlow-SR."""

from __future__ import annotations

from typing import Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from .diffeo_reg import SpatialTransformer, flow_smoothness_l2


def _gn_groups(channels: int) -> int:
    return 8 if channels % 8 == 0 else (4 if channels % 4 == 0 else 1)


def _norm_conv_block(in_ch: int, out_ch: int, stride: int = 1, two_layers: bool = True) -> nn.Sequential:
    layers: list[nn.Module] = [
        nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1),
        nn.GroupNorm(_gn_groups(out_ch), out_ch),
        nn.SiLU(),
    ]
    if two_layers:
        layers.extend(
            [
                nn.Conv2d(out_ch, out_ch, 3, padding=1),
                nn.GroupNorm(_gn_groups(out_ch), out_ch),
                nn.SiLU(),
            ]
        )
    return nn.Sequential(*layers)


class _FlowPyramidHead(nn.Module):
    """Lightweight multi-scale Conv head estimating pairwise displacement [B, 2, H, W]."""

    def __init__(self, hidden_channels: int = 32, max_disp: float = 12.0) -> None:
        super().__init__()
        c = int(hidden_channels)
        self.max_disp = float(max_disp)
        self.enc1 = _norm_conv_block(2, c, stride=1, two_layers=True)
        self.enc2 = _norm_conv_block(c, c * 2, stride=2, two_layers=True)
        self.enc3 = _norm_conv_block(c * 2, c * 2, stride=2, two_layers=True)
        self.dec2 = _norm_conv_block(c * 4, c * 2, stride=1, two_layers=False)
        self.dec1 = _norm_conv_block(c * 3, c, stride=1, two_layers=True)
        self.out_flow = nn.Conv2d(c, 2, 3, padding=1)
        # Near-identity init avoids zero-gradient saddle into backbone layers
        nn.init.normal_(self.out_flow.weight, mean=0.0, std=1e-4)
        nn.init.zeros_(self.out_flow.bias)

    def forward(self, ref_frame: Tensor, src_frame: Tensor) -> Tensor:
        x = torch.cat((ref_frame, src_frame), dim=1)
        e1 = self.enc1(x)
        e2 = self.enc2(e1)
        e3 = self.enc3(e2)
        u2 = F.interpolate(e3, size=e2.shape[-2:], mode="bilinear", align_corners=False)
        d2 = self.dec2(torch.cat((u2, e2), dim=1))
        u1 = F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False)
        d1 = self.dec1(torch.cat((u1, e1), dim=1))
        raw = self.out_flow(d1)
        return self.max_disp * torch.tanh(raw / self.max_disp)


class BidirectionalMotionAlign(nn.Module):
    """Estimate phi_{t-1->t} and phi_{t+1->t} and warp neighbor frames onto center frame t."""

    def __init__(self, hidden_channels: int = 32, max_disp: float = 12.0) -> None:
        super().__init__()
        self.flow_head = _FlowPyramidHead(hidden_channels=hidden_channels, max_disp=max_disp)
        self.transformer = SpatialTransformer(mode="bilinear", padding_mode="border")

    def forward(self, frames_3ch: Tensor, return_flows: bool = False):
        if frames_3ch.ndim != 4 or frames_3ch.shape[1] != 3:
            raise ValueError(f"Expected 3-frame window [B,3,H,W], got {tuple(frames_3ch.shape)}")
        prev_f = frames_3ch[:, 0:1]
        curr_f = frames_3ch[:, 1:2]
        next_f = frames_3ch[:, 2:3]

        phi_prev = self.flow_head(curr_f, prev_f)
        phi_next = self.flow_head(curr_f, next_f)

        warped_prev = self.transformer(prev_f, phi_prev)
        warped_next = self.transformer(next_f, phi_next)
        aligned = torch.cat((warped_prev, curr_f, warped_next), dim=1)
        if return_flows:
            return aligned, (phi_prev, phi_next)
        return aligned


class AlignedConditionEncoder(nn.Module):
    """Wrapper combining optional BidirectionalMotionAlign with the standard ConditionEncoder.

    Keeping ConditionEncoder untouched guarantees exact architectural parity across
    ``use_motion_align=False`` and ``use_motion_align=True`` ablation arms.
    """

    def __init__(
        self,
        condition_encoder: nn.Module,
        use_motion_align: bool = True,
        align_channels: int = 32,
        max_disp: float = 12.0,
    ) -> None:
        super().__init__()
        self.condition_encoder = condition_encoder
        self.use_motion_align = bool(use_motion_align)
        self.motion_align = (
            BidirectionalMotionAlign(hidden_channels=align_channels, max_disp=max_disp)
            if self.use_motion_align
            else None
        )

    def forward(self, lr_window: Tensor, out_size: Sequence[int], return_aux: bool = False):
        size = (int(out_size[0]), int(out_size[1]))
        if not self.use_motion_align or self.motion_align is None:
            cond = self.condition_encoder(lr_window, size)
            if return_aux:
                return cond, {
                    "align_smooth": cond.new_zeros(()),
                    "align_photo": cond.new_zeros(()),
                }
            return cond

        lr_up = (
            lr_window
            if tuple(lr_window.shape[-2:]) == size
            else F.interpolate(lr_window, size=size, mode="bicubic", align_corners=False)
        )
        aligned_window, (phi_prev, phi_next) = self.motion_align(lr_up, return_flows=True)
        cond = self.condition_encoder(aligned_window, size)
        if return_aux:
            smooth = 0.5 * (flow_smoothness_l2(phi_prev) + flow_smoothness_l2(phi_next))
            curr_f = aligned_window[:, 1:2]
            photo = 0.5 * (
                (aligned_window[:, 0:1] - curr_f).abs().mean()
                + (aligned_window[:, 2:3] - curr_f).abs().mean()
            )
            return cond, {
                "align_smooth": smooth,
                "align_photo": photo,
                "phi_prev": phi_prev,
                "phi_next": phi_next,
            }
        return cond
