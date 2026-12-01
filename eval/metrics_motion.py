"""Unified motion-fidelity evaluation metrics: static + generic temporal + diffeomorphic strain/DVF + cardiac function."""

from __future__ import annotations

import math
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from typing import Optional

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from eval.dyn_metrics_v1_1 import TEST242_CLUSTER_RE, sectors_masks_frozen, test242_cluster, volume_metrics
from eval.dyn_metrics_v1_1 import image_metrics as dyn_image_metrics
from regflow_sr.diffeo_reg import DiffeomorphicUNet, compute_jacobian_det
from regflow_sr.metrics import image_metrics as static_image_metrics
from regflow_sr.metrics import temporal_difference_error

_TVL1_POOL: Optional[ProcessPoolExecutor] = None


def _tvl1_pair_seq(frames: np.ndarray) -> torch.Tensor:
    from skimage.registration import optical_flow_tvl1

    workers = int(os.environ.get("REGFLOW_TVL1_WORKERS", "1"))
    if workers < 1:
        raise ValueError("REGFLOW_TVL1_WORKERS must be positive")
    if workers == 1:
        flows = [optical_flow_tvl1(first, second) for first, second in zip(frames[:-1], frames[1:])]
    else:
        global _TVL1_POOL
        if _TVL1_POOL is None:
            _TVL1_POOL = ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context("spawn"))
        flows = list(_TVL1_POOL.map(optical_flow_tvl1, frames[:-1], frames[1:]))
    return torch.from_numpy(np.stack(flows))


def resolve_case_id(rel_path: str) -> str:
    """Resolve patient/case cluster ID, using Center+P-number for TEST242 filenames."""
    return test242_cluster(rel_path) if TEST242_CLUSTER_RE.search(rel_path) else rel_path.split("_")[0]


class CardiacResUNet(nn.Module):
    """Exact architecture matching /home/shiquantao/step2_cardiac_segmentation_20261115/acdc_resunet128.pt."""

    class _ResBlock(nn.Module):
        def __init__(self, in_ch: int, out_ch: int) -> None:
            super().__init__()
            self.conv1 = nn.Conv2d(in_ch, out_ch, 3, padding=1, bias=False)
            self.bn1 = nn.BatchNorm2d(out_ch)
            self.conv2 = nn.Conv2d(out_ch, out_ch, 3, padding=1, bias=False)
            self.bn2 = nn.BatchNorm2d(out_ch)
            self.skip = nn.Conv2d(in_ch, out_ch, 1, bias=False) if in_ch != out_ch else nn.Identity()

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            h = F.silu(self.bn1(self.conv1(x)))
            h = self.bn2(self.conv2(h))
            return F.silu(h + self.skip(x))

    def __init__(self, in_ch: int = 1, num_classes: int = 4, base: int = 48) -> None:
        super().__init__()
        self.enc1 = self._ResBlock(in_ch, base)
        self.enc2 = self._ResBlock(base, base * 2)
        self.enc3 = self._ResBlock(base * 2, base * 4)
        self.enc4 = self._ResBlock(base * 4, base * 8)
        self.pool = nn.MaxPool2d(2)
        self.bottleneck = self._ResBlock(base * 8, base * 8)
        self.dec4 = self._ResBlock(base * 8 + base * 8, base * 4)
        self.dec3 = self._ResBlock(base * 4 + base * 4, base * 2)
        self.dec2 = self._ResBlock(base * 2 + base * 2, base)
        self.dec1 = self._ResBlock(base + base, base)
        self.head = nn.Conv2d(base, num_classes, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        b = self.bottleneck(self.pool(e4))
        d4 = self.dec4(torch.cat([F.interpolate(b, size=e4.shape[-2:], mode="bilinear", align_corners=False), e4], dim=1))
        d3 = self.dec3(torch.cat([F.interpolate(d4, size=e3.shape[-2:], mode="bilinear", align_corners=False), e3], dim=1))
        d2 = self.dec2(torch.cat([F.interpolate(d3, size=e2.shape[-2:], mode="bilinear", align_corners=False), e2], dim=1))
        d1 = self.dec1(torch.cat([F.interpolate(d2, size=e1.shape[-2:], mode="bilinear", align_corners=False), e1], dim=1))
        return self.head(d1)


def load_cardiac_segmenter(ckpt_path: str, device: torch.device) -> CardiacResUNet:
    model = CardiacResUNet(in_ch=1, num_classes=4, base=48).to(device)
    state = torch.load(ckpt_path, map_location=device, weights_only=True)
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model


def _green_lagrange_radial_circ_strain(
    flow: torch.Tensor, center_yx: tuple[float, float]
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute radial (e_rr) and circumferential (e_tt) Green-Lagrange strain [B, 1, H, W]."""
    _, _, h, w = flow.shape
    padded = F.pad(flow, (1, 1, 1, 1), mode="replicate")
    dy_uy = 0.5 * (padded[:, 0, 2:, 1:-1] - padded[:, 0, :-2, 1:-1])
    dx_uy = 0.5 * (padded[:, 0, 1:-1, 2:] - padded[:, 0, 1:-1, :-2])
    dy_ux = 0.5 * (padded[:, 1, 2:, 1:-1] - padded[:, 1, :-2, 1:-1])
    dx_ux = 0.5 * (padded[:, 1, 1:-1, 2:] - padded[:, 1, 1:-1, :-2])

    e_yy = dy_uy + 0.5 * (dy_uy * dy_uy + dy_ux * dy_ux)
    e_xx = dx_ux + 0.5 * (dx_uy * dx_uy + dx_ux * dx_ux)
    e_yx = 0.5 * (dx_uy + dy_ux + dy_uy * dx_uy + dy_ux * dx_ux)

    yy = torch.arange(h, device=flow.device, dtype=flow.dtype) - float(center_yx[0])
    xx = torch.arange(w, device=flow.device, dtype=flow.dtype) - float(center_yx[1])
    gy, gx = torch.meshgrid(yy, xx, indexing="ij")
    rr = torch.sqrt(gy * gy + gx * gx).clamp_min(1e-3)
    ry = (gy / rr)[None]
    rx = (gx / rr)[None]
    ty = -rx
    tx = ry

    e_rr = ry * ry * e_yy + 2.0 * ry * rx * e_yx + rx * rx * e_xx
    e_tt = ty * ty * e_yy + 2.0 * ty * tx * e_yx + tx * tx * e_xx
    return e_rr.unsqueeze(1), e_tt.unsqueeze(1)


def _compare_dvf_fields(
    phi_sr: torch.Tensor,
    phi_hr: torch.Tensor,
    roi_mask_hw: Optional[np.ndarray],
    center_yx: Optional[tuple[float, float]],
) -> dict[str, float]:
    """Compare [B, 2, H, W] (dy, dx) displacement fields via EPE, Jacobian det MAE, and strain MAE."""
    b_len, _, h, w = phi_sr.shape
    device = phi_sr.device
    jac_sr = compute_jacobian_det(phi_sr)
    jac_hr = compute_jacobian_det(phi_hr)

    if center_yx is None:
        center_yx = ((h - 1) / 2.0, (w - 1) / 2.0)
    err_sr, ett_sr = _green_lagrange_radial_circ_strain(phi_sr, center_yx)
    err_hr, ett_hr = _green_lagrange_radial_circ_strain(phi_hr, center_yx)

    if roi_mask_hw is None:
        _, roi_mask_hw = sectors_masks_frozen(h, w)
    roi = torch.as_tensor(roi_mask_hw, device=device, dtype=torch.bool)
    if not bool(roi.any()):
        roi = torch.ones((h, w), device=device, dtype=torch.bool)
    roi_4d = roi.view(1, 1, h, w).expand(b_len, 1, h, w)

    epe_map = (phi_sr - phi_hr).norm(dim=1, keepdim=True)
    jac_diff = (jac_sr - jac_hr).abs()
    srad_diff = (err_sr - err_hr).abs()
    scirc_diff = (ett_sr - ett_hr).abs()

    return {
        "dvf_epe": float(epe_map.mean().item()),
        "dvf_epe_roi": float(epe_map[roi_4d].mean().item()),
        "jac_mae": float(jac_diff.mean().item()),
        "jac_mae_roi": float(jac_diff[roi_4d].mean().item()),
        "strain_rad_mae": float(srad_diff[roi_4d].mean().item()),
        "strain_circ_mae": float(scirc_diff[roi_4d].mean().item()),
    }


@torch.no_grad()
def compute_dvf_and_strain_metrics(
    sr_t1hw: torch.Tensor,
    hr_t1hw: torch.Tensor,
    reg_hr: DiffeomorphicUNet,
    roi_mask_hw: Optional[np.ndarray] = None,
    center_yx: Optional[tuple[float, float]] = None,
) -> dict[str, float]:
    """Compute DVF Endpoint Error, Jacobian MAE, and radial/circumferential strain MAE."""
    if sr_t1hw.shape != hr_t1hw.shape or sr_t1hw.ndim != 4 or sr_t1hw.shape[1] != 1:
        raise ValueError(f"Expected matching [T,1,H,W] tensors, got {sr_t1hw.shape}, {hr_t1hw.shape}")
    t_len = sr_t1hw.shape[0]
    if t_len < 2:
        return {
            "dvf_epe": float("nan"),
            "dvf_epe_roi": float("nan"),
            "jac_mae": float("nan"),
            "jac_mae_roi": float("nan"),
            "strain_rad_mae": float("nan"),
            "strain_circ_mae": float("nan"),
        }

    device = next(reg_hr.parameters()).device
    sr_a = sr_t1hw[:-1].to(device=device, dtype=torch.float32)
    sr_b = sr_t1hw[1:].to(device=device, dtype=torch.float32)
    hr_a = hr_t1hw[:-1].to(device=device, dtype=torch.float32)
    hr_b = hr_t1hw[1:].to(device=device, dtype=torch.float32)

    _, phi_sr = reg_hr(sr_a, sr_b)
    _, phi_hr = reg_hr(hr_a, hr_b)
    return _compare_dvf_fields(phi_sr, phi_hr, roi_mask_hw=roi_mask_hw, center_yx=center_yx)


def _farneback_pair_seq(seq_thw: np.ndarray) -> torch.Tensor:
    """Compute classical dense Farneback flow [T-1, 2, H, W] in (dy, dx) pixel units."""
    scaled = np.ascontiguousarray(seq_thw * 255.0, dtype=np.float32)
    flows = []
    for t in range(scaled.shape[0] - 1):
        flow_xy = cv2.calcOpticalFlowFarneback(
            scaled[t],
            scaled[t + 1],
            None,
            0.5,
            3,
            15,
            3,
            5,
            1.2,
            0,
        )
        # cv2 returns (dx, dy); reorder to (dy, dx) to match DiffeomorphicUNet convention
        flows.append(np.stack((flow_xy[..., 1], flow_xy[..., 0]), axis=0))
    return torch.from_numpy(np.stack(flows, axis=0).astype(np.float32))


def compute_ext_farneback_metrics(
    sr_t1hw: torch.Tensor,
    hr_t1hw: torch.Tensor,
    roi_mask_hw: Optional[np.ndarray] = None,
    center_yx: Optional[tuple[float, float]] = None,
) -> dict[str, float]:
    """Training-free classical Farneback optical flow DVF/Jacobian/strain error metrics."""
    if sr_t1hw.shape != hr_t1hw.shape or sr_t1hw.ndim != 4 or sr_t1hw.shape[1] != 1:
        raise ValueError(f"Expected matching [T,1,H,W] tensors, got {sr_t1hw.shape}, {hr_t1hw.shape}")
    if sr_t1hw.shape[0] < 2:
        return {
            "ext_dvf_epe": float("nan"),
            "ext_dvf_epe_roi": float("nan"),
            "ext_jac_mae_roi": float("nan"),
            "ext_strain_rad_mae": float("nan"),
            "ext_strain_circ_mae": float("nan"),
        }

    phi_sr = _farneback_pair_seq(sr_t1hw[:, 0].detach().cpu().numpy())
    phi_hr = _farneback_pair_seq(hr_t1hw[:, 0].detach().cpu().numpy())
    comp = _compare_dvf_fields(phi_sr, phi_hr, roi_mask_hw=roi_mask_hw, center_yx=center_yx)
    return {
        "ext_dvf_epe": comp["dvf_epe"],
        "ext_dvf_epe_roi": comp["dvf_epe_roi"],
        "ext_jac_mae_roi": comp["jac_mae_roi"],
        "ext_strain_rad_mae": comp["strain_rad_mae"],
        "ext_strain_circ_mae": comp["strain_circ_mae"],
    }


def evaluate_single_cine(
    sr_t1hw: torch.Tensor,
    hr_t1hw: torch.Tensor,
    *,
    reg_hr: Optional[DiffeomorphicUNet] = None,
    reg_eval: Optional[nn.Module] = None,
    roi_mask_hw: Optional[np.ndarray] = None,
    center_yx: Optional[tuple[float, float]] = None,
    compute_ext_flow: bool = True,
    compute_tvl1: bool = False,
    lv_masks: Optional[tuple[np.ndarray, np.ndarray]] = None,
) -> dict[str, float]:
    """Compute full suite of static, generic sequence, and registration/strain metrics for one cine."""
    st = static_image_metrics(sr_t1hw, hr_t1hw)
    td_mae = temporal_difference_error(sr_t1hw, hr_t1hw)
    dyn = dyn_image_metrics(sr_t1hw[:, 0].cpu().numpy(), hr_t1hw[:, 0].cpu().numpy())

    row = {
        "psnr": float(st["psnr"].mean().item()),
        "ssim": float(st["ssim"].mean().item()),
        "mae": float(st["mae"].mean().item()),
        "td_mae": float(td_mae) if td_mae is not None else float("nan"),
        "E_ratio": float(dyn["E_ratio"]),
        "E_ratio_nodup": float(dyn["E_ratio_nodup"]),
        "abs_log_E_ratio": float(dyn["abs_log_E_ratio"]),
        "S2_ratio": float(dyn["S2_ratio"]),
        "amp_ret_c64": float(dyn["amp_ret_c64"]),
        "dt_trough_proxy_frames": float(dyn["dt_trough_proxy_frames"]),
        "dt_peak_proxy_frames": float(dyn["dt_peak_proxy_frames"]),
        "B_HR_cyclic": float(dyn["B_HR_cyclic"]),
    }
    if reg_hr is not None:
        row.update(
            compute_dvf_and_strain_metrics(
                sr_t1hw,
                hr_t1hw,
                reg_hr,
                roi_mask_hw=roi_mask_hw,
                center_yx=center_yx,
            )
        )
    if compute_ext_flow:
        row.update(
            compute_ext_farneback_metrics(
                sr_t1hw,
                hr_t1hw,
                roi_mask_hw=roi_mask_hw,
                center_yx=center_yx,
            )
        )
    if reg_eval is not None:
        comparison = compute_dvf_and_strain_metrics(sr_t1hw, hr_t1hw, reg_eval,
                                                    roi_mask_hw=roi_mask_hw, center_yx=center_yx)
        row.update(reval_dvf_epe_roi=comparison["dvf_epe_roi"], reval_strain_rad_mae=comparison["strain_rad_mae"])
    if compute_tvl1:
        if sr_t1hw.shape[0] < 2:
            row.update(tvl1_dvf_epe_roi=float("nan"), tvl1_strain_rad_mae=float("nan"))
        else:
            fields = []
            for cine in (sr_t1hw, hr_t1hw):
                frames = cine[:, 0].detach().cpu().numpy().astype(np.float32)
                fields.append(_tvl1_pair_seq(frames))
            comparison = _compare_dvf_fields(*fields, roi_mask_hw=roi_mask_hw, center_yx=center_yx)
            row.update(tvl1_dvf_epe_roi=comparison["dvf_epe_roi"], tvl1_strain_rad_mae=comparison["strain_rad_mae"])
    if lv_masks is not None:
        mask_sr, mask_hr = lv_masks
        area_sr = np.asarray(mask_sr, dtype=bool).sum(axis=(1, 2)).astype(np.float64)
        area_hr = np.asarray(mask_hr, dtype=bool).sum(axis=(1, 2)).astype(np.float64)
        if len(area_sr) < 2 or area_hr.max() == 0 or area_sr.max() == 0:
            row.update(radial_vel_mae=float("nan"), fac_curve_mae=float("nan"))
        else:
            radius_sr = np.sqrt(area_sr / np.pi)
            radius_hr = np.sqrt(area_hr / np.pi)
            row["radial_vel_mae"] = float(np.mean(np.abs(np.diff(radius_sr) - np.diff(radius_hr))))
            row["fac_curve_mae"] = float(np.mean(np.abs((1 - area_sr / area_sr.max()) - (1 - area_hr / area_hr.max()))))
    return row


def compute_lv_volume_metrics(V_sr: np.ndarray, V_hr: np.ndarray, edv_norm: float | None = None) -> dict[str, float]:
    """Thin wrapper over dyn_metrics_v1_1.volume_metrics for cardiac curve metrics."""
    vm = volume_metrics(V_sr, V_hr, edv_norm=edv_norm)
    ef_err = float(vm["ef_curve_err_pp"])
    return {
        "sv_ret": float(vm["sv_ret"]),
        "ef_curve_sr_pct": float(vm["ef_curve_sr_pct"]),
        "ef_curve_hr_pct": float(vm["ef_curve_hr_pct"]),
        "ef_curve_err_pp": ef_err,
        "signed_ef_curve_err_pp": ef_err,
        "abs_ef_curve_err_pp": abs(ef_err) if math.isfinite(ef_err) else float("nan"),
        "dt_ES_frames": float(vm["dt_ES_frames"]),
        "dt_ED_frames": float(vm["dt_ED_frames"]),
        "PER_err_pct": float(vm["PER_err_pct"]),
        "signed_PER_err_pct": float(vm["PER_err_pct"]),
        "abs_PER_err_pct": abs(float(vm["PER_err_pct"])) if math.isfinite(vm["PER_err_pct"]) else float("nan"),
        "PFR_err_pct": float(vm["PFR_err_pct"]),
        "jerk_ratio": float(vm["jerk_ratio"]),
        "vol_jerk_pct_sr": float(vm["vol_jerk_pct_sr"]),
        "vol_jerk_pct_hr": float(vm["vol_jerk_pct_hr"]),
    }
