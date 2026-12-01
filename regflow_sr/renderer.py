"""Continuous, locally supported Gaussian feature interpolation.

This is an independently written, LR-grid-anchored approximation. It is not
the target-grid Gaussian feature field or unnormalised accumulation in the
FlowGS paper. See MODEL_NOTES.md for the differences.
"""

import math
from numbers import Integral
from typing import Optional, Sequence, Tuple

import torch
from torch import nn
from torch.nn import functional as F


def _positive_integer(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def resolve_size(
    out_size: Optional[Sequence[int]], input_size: Sequence[int]
) -> Tuple[int, int]:
    """Validate an integer (height, width), defaulting to the input size."""
    candidate = input_size if out_size is None else out_size
    if len(candidate) != 2:
        raise ValueError("out_size must contain exactly (height, width)")
    return (
        _positive_integer(candidate[0], "output height"),
        _positive_integer(candidate[1], "output width"),
    )


class GaussianRenderer(nn.Module):
    """Query a learned Gaussian kernel bank at arbitrary output pixel centres.

    Each input-grid feature chooses a softmax mixture of K shared Gaussian
    kernels. Their covariance is positive definite by a Cholesky construction.
    Output features are the locally normalised weighted sum of input features.
    Coordinates and covariance are measured in *input-grid pixel units*.

    ``radius >= 1`` sets the square stencil around the nearest input-grid point.
    A compact C1 taper vanishes at half-width ``radius + 0.5``, so points
    entering/leaving the stencil have zero value and first derivative.
    Log-domain normalisation preserves constants even for very narrow kernels.
    ``query_chunk`` limits temporary query tensors. Chunking does not remove
    the activation storage required for a complete backward pass.
    """

    def __init__(
        self,
        feature_channels: int,
        hidden_channels: int = 32,
        kernel_count: int = 16,
        radius: int = 3,
        query_chunk: int = 4096,
    ) -> None:
        super().__init__()
        self.feature_channels = _positive_integer(feature_channels, "feature_channels")
        self.hidden_channels = _positive_integer(hidden_channels, "hidden_channels")
        self.kernel_count = _positive_integer(kernel_count, "kernel_count")
        self.query_chunk = _positive_integer(query_chunk, "query_chunk")
        if isinstance(radius, bool) or not isinstance(radius, Integral) or radius < 1:
            raise ValueError("radius must be a positive integer for continuous support")
        self.radius = int(radius)
        self.minimum_sigma = 0.05
        self.covariance_epsilon = 1e-6

        self.kernel_logits = nn.Sequential(
            nn.Conv2d(self.feature_channels, self.hidden_channels, 3, padding=1),
            nn.SiLU(),
            nn.Conv2d(self.hidden_channels, self.kernel_count, 1),
        )
        nn.init.zeros_(self.kernel_logits[-1].weight)
        nn.init.zeros_(self.kernel_logits[-1].bias)

        # Distinct widths and correlations give the bank useful initial variety.
        widths = torch.linspace(0.35, 1.25, self.kernel_count)
        diag_x = torch.log(torch.expm1(widths - self.minimum_sigma))
        diag_y = torch.log(torch.expm1(widths.flip(0) - self.minimum_sigma))
        phases = torch.linspace(0.0, 2.0 * math.pi, self.kernel_count)
        off_diagonal = torch.atanh(0.2 * torch.sin(phases))
        self.raw_cholesky = nn.Parameter(
            torch.stack((diag_x, off_diagonal, diag_y), dim=-1)
        )
        offsets = torch.arange(-self.radius, self.radius + 1, dtype=torch.long)
        offset_y, offset_x = torch.meshgrid(offsets, offsets, indexing="ij")
        self.register_buffer(
            "neighbour_offsets",
            torch.stack((offset_y.flatten(), offset_x.flatten()), dim=-1),
            persistent=False,
        )

    def _covariance_entries(self, dtype: torch.dtype):
        raw = self.raw_cholesky.to(dtype=dtype)
        a = F.softplus(raw[:, 0]) + self.minimum_sigma
        b = 0.75 * torch.tanh(raw[:, 1])
        c = F.softplus(raw[:, 2]) + self.minimum_sigma
        eps = self.covariance_epsilon
        xx = a.square() + eps
        xy = a * b
        yy = b.square() + c.square() + eps
        # Algebraically equivalent to xx*yy-xy**2, avoiding cancellation.
        determinant = a.square() * c.square() + eps * (
            a.square() + b.square() + c.square()
        ) + eps * eps
        return xx, xy, yy, determinant

    def kernel_covariances(self) -> torch.Tensor:
        """Return [K, 2, 2] SPD covariances for inspection or regularisation."""
        xx, xy, yy, _ = self._covariance_entries(self.raw_cholesky.dtype)
        return torch.stack(
            (torch.stack((xx, xy), dim=-1), torch.stack((xy, yy), dim=-1)),
            dim=-2,
        )

    def _normalised_weights(
        self, neighbour_log_mixture, delta_y, delta_x, valid, kernel_metric
    ):
        """Production weights for one query chunk; no probability-space floor.

        Mixtures retain the complete Gaussian density and are combined before
        normalising over spatial neighbours. Safe log arguments keep exact
        support boundaries differentiable without evaluating log(0).
        """
        inverse_xx, inverse_xy, inverse_yy, log_density_factor = kernel_metric
        mahalanobis = (
            delta_x.square()[..., None] * inverse_xx
            + 2.0 * (delta_x * delta_y)[..., None] * inverse_xy
            + delta_y.square()[..., None] * inverse_yy
        )
        log_gaussian = -0.5 * mahalanobis.clamp_min(0.0) + log_density_factor
        log_components = neighbour_log_mixture + log_gaussian.permute(2, 0, 1)[None]
        # Reject unrepresentable inputs before logsumexp: an all -inf kernel
        # slice has undefined backward even when subsequently masked to zero.
        if not torch.isfinite(log_components).all():
            raise FloatingPointError("Gaussian log components must be finite")
        log_weights = torch.logsumexp(log_components, dim=1)
        support = self.radius + 0.5
        ux = 1.0 - (delta_x / support).square()
        uy = 1.0 - (delta_y / support).square()
        positive = valid & (ux > 0.0) & (uy > 0.0)
        safe_ux = torch.where(positive, ux, torch.ones_like(ux))
        safe_uy = torch.where(positive, uy, torch.ones_like(uy))
        log_taper = 2.0 * (safe_ux.log() + safe_uy.log())
        log_weights = torch.where(
            positive[None], log_weights + log_taper[None],
            torch.full_like(log_weights, -torch.inf),
        )
        if torch.isnan(log_weights).any() or torch.isposinf(log_weights).any():
            raise FloatingPointError("non-finite Gaussian log weights")
        if not torch.isfinite(log_weights).any(dim=-1).all():
            raise FloatingPointError("query has no finite positive Gaussian support")
        return F.softmax(log_weights, dim=-1)

    def forward(
        self, features: torch.Tensor, out_size: Optional[Sequence[int]] = None
    ) -> torch.Tensor:
        if features.ndim != 4 or features.shape[1] != self.feature_channels:
            raise ValueError(
                f"features must be [B,{self.feature_channels},H,W], "
                f"got {tuple(features.shape)}"
            )
        if not features.is_floating_point() or features.is_complex():
            raise ValueError("features must be real floating-point tensors")
        if not torch.isfinite(features).all():
            raise ValueError("features must be finite")
        batch, channels, height, width = features.shape
        if batch < 1 or height < 1 or width < 1:
            raise ValueError("features must have non-empty batch and spatial dimensions")
        out_height, out_width = resolve_size(out_size, (height, width))
        compute_dtype = (
            features.dtype if features.dtype in (torch.float32, torch.float64) else torch.float32
        )

        logits = self.kernel_logits(features).to(compute_dtype)
        if not torch.isfinite(logits).all():
            raise FloatingPointError("kernel logits must be finite")
        log_mixture = F.log_softmax(logits, dim=1)
        feature_flat = features.flatten(2)
        log_mixture_flat = log_mixture.flatten(2)
        xx, xy, yy, determinant = self._covariance_entries(compute_dtype)
        if not all(torch.isfinite(x).all() for x in (xx, xy, yy, determinant)) or not (determinant > 0).all():
            raise FloatingPointError("Gaussian covariance must be finite and positive")
        inverse_xx = yy / determinant
        inverse_xy = -xy / determinant
        inverse_yy = xx / determinant
        log_density_factor = -math.log(2.0 * math.pi) - 0.5 * determinant.log()
        kernel_metric = (inverse_xx, inverse_xy, inverse_yy, log_density_factor)
        offsets = self.neighbour_offsets
        neighbour_count = offsets.shape[0]
        result_chunks = []

        for start in range(0, out_height * out_width, self.query_chunk):
            stop = min(start + self.query_chunk, out_height * out_width)
            query_index = torch.arange(start, stop, device=features.device)
            # align_corners=False pixel-centre convention, including boundaries.
            query_y = (torch.div(query_index, out_width, rounding_mode="floor").to(compute_dtype)
                       + 0.5) * (height / out_height) - 0.5
            query_x = (torch.remainder(query_index, out_width).to(compute_dtype)
                       + 0.5) * (width / out_width) - 0.5
            nearest_y = torch.floor(query_y + 0.5).long()
            nearest_x = torch.floor(query_x + 0.5).long()
            neighbour_y = nearest_y[:, None] + offsets[None, :, 0]
            neighbour_x = nearest_x[:, None] + offsets[None, :, 1]
            valid = (
                (neighbour_y >= 0) & (neighbour_y < height)
                & (neighbour_x >= 0) & (neighbour_x < width)
            )
            gather_index = (
                neighbour_y.clamp(0, height - 1) * width
                + neighbour_x.clamp(0, width - 1)
            ).reshape(-1)
            delta_y = query_y[:, None] - neighbour_y.to(compute_dtype)
            delta_x = query_x[:, None] - neighbour_x.to(compute_dtype)
            count = stop - start
            neighbour_log_mixture = log_mixture_flat.index_select(2, gather_index).reshape(
                batch, self.kernel_count, count, neighbour_count
            )
            weights = self._normalised_weights(
                neighbour_log_mixture, delta_y, delta_x, valid, kernel_metric
            )
            neighbour_features = feature_flat.index_select(2, gather_index).reshape(
                batch, channels, count, neighbour_count
            ).to(compute_dtype)
            rendered = (neighbour_features * weights[:, None]).sum(dim=-1)
            result_chunks.append(rendered.to(features.dtype))

        return torch.cat(result_chunks, dim=-1).reshape(
            batch, channels, out_height, out_width
        )
