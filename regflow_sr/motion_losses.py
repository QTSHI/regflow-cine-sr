"""Frozen HR diffeomorphic motion-fidelity loss for RegFlow-SR."""

from __future__ import annotations

import torch
from torch import Tensor, nn

from .diffeo_reg import DiffeomorphicUNet, compose_flows, compute_jacobian_det


def load_frozen_hr_reg(ckpt_path: str, device: torch.device) -> DiffeomorphicUNet:
    """Load and freeze the pretrained HR diffeomorphic registration supervisor."""
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=True)
    if ckpt.get("stage") != "diffeo_reg_hr":
        raise ValueError(f"Expected stage='diffeo_reg_hr', got {ckpt.get('stage')!r}")
    cfg = ckpt["config"]
    model = DiffeomorphicUNet(
        in_channels=int(cfg["in_channels"]),
        base_channels=int(cfg["base_channels"]),
        int_steps=int(cfg["int_steps"]),
    ).to(device)
    model.load_state_dict(ckpt["state_dict"], strict=True)
    model.eval().requires_grad_(False)
    return model


class DiffeoMotionLoss(nn.Module):
    """Noise-adaptive diffeomorphic motion-fidelity loss (DVF + Jacobian + Cycle).

    Uses a frozen HR registration network R_HR. Gradients flow into ``pred_a`` and
    ``pred_b`` while R_HR parameters remain frozen (requires_grad=False).
    """

    def __init__(
        self,
        reg_hr_frozen: DiffeomorphicUNet,
        *,
        gamma: float = 5.0,
        alpha_jac: float = 0.5,
        beta_cyc: float = 0.1,
    ) -> None:
        super().__init__()
        self.reg_hr = reg_hr_frozen
        for p in self.reg_hr.parameters():
            p.requires_grad_(False)
        self.reg_hr.eval()
        self.gamma = float(gamma)
        self.alpha_jac = float(alpha_jac)
        self.beta_cyc = float(beta_cyc)

    def forward(
        self,
        pred_a: Tensor,
        pred_b: Tensor,
        hr_a: Tensor,
        hr_b: Tensor,
        valid_mask: Tensor,
    ) -> dict[str, Tensor]:
        if valid_mask.dtype != torch.bool:
            valid_mask = valid_mask.bool()
        if not bool(valid_mask.any()):
            zero = pred_a.new_zeros(())
            return {"motion": zero, "dvf": zero, "jac": zero, "cyc": zero}

        pa = pred_a[valid_mask].float()
        pb = pred_b[valid_mask].float()
        ha = hr_a[valid_mask].float()
        hb = hr_b[valid_mask].float()

        with torch.no_grad():
            warped_hb, phi_hr_ab = self.reg_hr(ha, hb)
            warped_ha, phi_hr_ba = self.reg_hr(hb, ha)
            jac_hr_ab = compute_jacobian_det(phi_hr_ab)
            jac_hr_ba = compute_jacobian_det(phi_hr_ba)
            w_ab = torch.exp(-self.gamma * (ha - warped_hb).abs()).detach()
            w_ba = torch.exp(-self.gamma * (hb - warped_ha).abs()).detach()

        # Gradients flow through pa, pb into the SR generator
        _, phi_sr_ab = self.reg_hr(pa, pb)
        _, phi_sr_ba = self.reg_hr(pb, pa)
        jac_sr_ab = compute_jacobian_det(phi_sr_ab)
        jac_sr_ba = compute_jacobian_det(phi_sr_ba)

        loss_dvf = 0.5 * (
            (w_ab * (phi_sr_ab - phi_hr_ab).abs()).mean()
            + (w_ba * (phi_sr_ba - phi_hr_ba).abs()).mean()
        )
        loss_jac = 0.5 * (
            (w_ab * (jac_sr_ab - jac_hr_ab).abs()).mean()
            + (w_ba * (jac_sr_ba - jac_hr_ba).abs()).mean()
        )
        cyc_ab = compose_flows(phi_sr_ab, phi_sr_ba)
        cyc_ba = compose_flows(phi_sr_ba, phi_sr_ab)
        loss_cyc = 0.5 * (cyc_ab.abs().mean() + cyc_ba.abs().mean())

        loss_motion = loss_dvf + self.alpha_jac * loss_jac + self.beta_cyc * loss_cyc
        return {
            "motion": loss_motion,
            "dvf": loss_dvf,
            "jac": loss_jac,
            "cyc": loss_cyc,
        }
