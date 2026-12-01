"""Image fidelity and cine temporal-error metrics, with explicit conventions."""

import torch
from torch.nn import functional as F


def image_metrics(sr, hr):
    """Per-frame PSNR (peak=1, MSE floor 1e-12), valid Gaussian SSIM, MAE.

    Inputs [T,1,H,W]. Neither image is implicitly clipped or renormalized.
    SSIM uses an 11x11 Gaussian (sigma=1.5), or smaller odd window on tiny
    synthetic inputs, with valid convolution rather than boundary padding.
    """
    if sr.shape != hr.shape or sr.ndim != 4 or sr.shape[1] != 1:
        raise ValueError("metric inputs must be matching [T,1,H,W]")
    if not torch.isfinite(sr).all() or not torch.isfinite(hr).all():
        raise ValueError("metric inputs must be finite")
    sr, hr = sr.float(), hr.float()
    mse = (sr - hr).square().flatten(1).mean(1)
    psnr = -10 * mse.clamp_min(1e-12).log10()
    mae = (sr - hr).abs().flatten(1).mean(1)
    window = min(11, *sr.shape[-2:])
    if window % 2 == 0:
        window -= 1
    x = torch.arange(window, device=sr.device, dtype=sr.dtype) - (window - 1) / 2
    g = torch.exp(-x.square() / (2 * 1.5**2))
    g = g / g.sum()
    kernel = (g[:, None] * g[None, :])[None, None]
    mean_s, mean_h = F.conv2d(sr, kernel), F.conv2d(hr, kernel)
    var_s = F.conv2d(sr.square(), kernel) - mean_s.square()
    var_h = F.conv2d(hr.square(), kernel) - mean_h.square()
    cov = F.conv2d(sr * hr, kernel) - mean_s * mean_h
    numerator = (2 * mean_s * mean_h + .01**2) * (2 * cov + .03**2)
    denominator = (mean_s.square() + mean_h.square() + .01**2) * (var_s + var_h + .03**2)
    ssim = (numerator / denominator.clamp_min(1e-12)).flatten(1).mean(1)
    return {"psnr": psnr, "ssim": ssim, "mae": mae}


def temporal_difference_error(sr, hr):
    """Mean absolute error of consecutive-frame differences; not a clinical metric."""
    if sr.shape != hr.shape:
        raise ValueError("temporal metric inputs must have matching shape")
    if len(sr) < 2:
        return None
    return float(((sr[1:] - sr[:-1]) - (hr[1:] - hr[:-1])).abs().mean())


def gradient_loss(sr, hr):
    terms = []
    if sr.shape[-1] > 1:
        terms.append(((sr[..., 1:] - sr[..., :-1]) - (hr[..., 1:] - hr[..., :-1])).abs().mean())
    if sr.shape[-2] > 1:
        terms.append(((sr[..., 1:, :] - sr[..., :-1, :]) - (hr[..., 1:, :] - hr[..., :-1, :])).abs().mean())
    return sum(terms) / len(terms) if terms else sr.sum() * 0

