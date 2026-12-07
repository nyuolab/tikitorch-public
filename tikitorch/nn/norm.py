"""Multiplier-free shift and power-of-two normalization modules."""
from __future__ import annotations

import torch
import torch.nn as nn

from tikitorch.functional import tropical_layer_norm, tropical_rms_norm

__all__ = [
    "TropicalBatchShift", "BatchShift",
    "TropicalLayerNorm", "TropicalRMSNorm", "TropicalLayerNorm2d",
]


def _pow2_normalize(c: torch.Tensor, dim: int, eps: float = 1e-5) -> torch.Tensor:
    """Scale ``c`` by a *power-of-two* chosen from its mean-abs (L1) along ``dim``.

    ``scale = mean(|c|)`` (sum + a constant divide-by-d, i.e. a fixed shift);
    ``shift = round(log2 scale)``; return ``c * 2^-shift`` -- an arithmetic shift
    on hardware (zero DSP), not a data-dependent float multiply. Mean-abs (rather
    than max-abs) normalizes the *average* magnitude to ~1, an RMS-like scale
    that keeps activations bounded across residual depth (max-abs only pins the
    single peak and under-normalizes the variance, which destabilized training).
    The shift is computed under ``no_grad`` and treated as a per-row constant
    (straight-through), so the backward sees the true scale and the forward stays
    multiplier-free.
    """
    with torch.no_grad():
        scale = c.abs().mean(dim=dim, keepdim=True).clamp_min(eps)
        # Clamp the shift so the norm can never amplify near-zero activations by a
        # runaway factor (the cause of late-training blow-up): bound to +-8 bits.
        shift = torch.round(torch.log2(scale)).clamp_(-8.0, 8.0)
        factor = torch.exp2(-shift)             # exact power of two in [2^-8, 2^8]
    return c * factor


class TropicalBatchShift(nn.Module):
    """Tropical-native normalization: subtract batch mean per feature.

    The eager reference uses ``mean`` and subtraction. A fixed-size,
    power-of-two reduction can lower its constant division to a shift, but this
    module alone is not a hardware-closure or zero-DSP certificate.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - x.mean(dim=0, keepdim=True)


class TropicalLayerNorm(nn.Module):
    """Subtract-mean normalization with a power-of-two mean-absolute rescale.

    Replaces ``nn.LayerNorm`` (mean / variance / ``1/sqrt(var)`` / affine ``gamma``
    -- all multiplies/divides) with: subtract the feature mean (``/d`` folds to a
    constant shift since ``d`` is fixed), then rescale by the nearest power of two
    to the **mean-abs** (an RMS-like scale, a barrel-shift bounded to +-8 bits,
    straight-through). The only learnable affine is an additive ``beta`` bias
    (add, no multiply); ``gamma`` scaling is dropped (it is the multiply).

    .. note::
       **Stability cost (known limitation).** Without true
       variance scaling this norm is less stable than ``nn.LayerNorm`` in DEEP +
       annealed-to-hard models: shallow nets are fine (the closure-faithful-CE
       char-LM recovery holds), but a 2-layer MorphSSM on sMNIST trains to ~0.21
       vs ~0.32 with ``nn.LayerNorm`` and shows late-training noise. It is the
       default so models are closed out of the box; pass ``norm_type="layernorm"``
       for the stable (DSP-boundary) fallback when depth/stability matters.
    """

    def __init__(self, normalized_shape: int, bias: bool = True, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.beta = nn.Parameter(torch.zeros(normalized_shape)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tropical_layer_norm(x, self.beta, self.eps)


class TropicalRMSNorm(nn.Module):
    """Power-of-two mean-absolute rescale without mean subtraction.

    The cheapest closed norm -- just ``x * 2^-round(log2 mean|x|)`` (a shift, with
    the exponent clamped to +-8) plus an optional additive bias. Uses mean-abs
    (L1), an RMS-like scale, via :func:`tikitorch.functional.tropical_rms_norm`.
    """

    def __init__(self, normalized_shape: int, bias: bool = False, eps: float = 1e-5):
        super().__init__()
        self.normalized_shape = normalized_shape
        self.eps = eps
        self.beta = nn.Parameter(torch.zeros(normalized_shape)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tropical_rms_norm(x, self.beta, self.eps)


class TropicalLayerNorm2d(nn.Module):
    """Channel-wise :class:`TropicalLayerNorm` for images ``(B, C, H, W)``."""

    def __init__(self, num_channels: int, bias: bool = True, eps: float = 1e-5):
        super().__init__()
        self.num_channels = num_channels
        self.eps = eps
        self.beta = nn.Parameter(torch.zeros(num_channels)) if bias else None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return tropical_layer_norm(
            x.permute(0, 2, 3, 1), self.beta, self.eps
        ).permute(0, 3, 1, 2)


def _make_norm(norm_type: str, d_model: int):
    """Build a normalization module by name.

    ``"tropical"`` is :class:`TropicalLayerNorm` (subtract-mean plus a
    power-of-two-oriented mean-absolute rescale). ``"layernorm"`` keeps standard
    ``nn.LayerNorm`` as a declared dense arithmetic boundary;
    ``"tropical_rms"``/``"tropical_shift"`` are lower-complexity variants. A norm
    choice alone does not close a recipe. (Names resolve at call time, so classes
    defined later in this module are visible.)
    """
    if norm_type in ("tropical", "tropical_layernorm"):
        return TropicalLayerNorm(d_model)
    if norm_type == "tropical_rms":
        return TropicalRMSNorm(d_model)
    if norm_type == "tropical_shift":
        return TropicalBatchShift()
    if norm_type == "layernorm":
        return nn.LayerNorm(d_model)
    raise ValueError(f"unknown norm_type {norm_type!r}; expected 'tropical' "
                     "(or 'tropical_layernorm'), 'tropical_rms', 'tropical_shift', "
                     "or 'layernorm'")

BatchShift = TropicalBatchShift
