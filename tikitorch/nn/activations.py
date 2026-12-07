"""Tropical activation, closure-clean dropout, scale, and loss modules."""
from __future__ import annotations

import torch
import torch.nn as nn

from tikitorch.functional import (
    tropical_cross_entropy,
    tropical_dropout,
    tropical_hardtanh,
    tropical_leaky_relu,
    tropical_perceptron_loss,
    tropical_relu,
)

__all__ = [
    "TropicalReLU", "TropicalLeakyReLU", "TropicalHardtanh",
    "TropicalDropout", "TropicalCrossEntropyLoss", "TropicalPerceptronLoss",
    "TropicalScale",
]


class TropicalReLU(nn.Module):
    """ReLU = ``max(x, 0)`` as a Module — multiplier-free (tropical max-with-0)."""

    def forward(self, x):
        return tropical_relu(x)

    def set_tau(self, tau):
        pass


class TropicalLeakyReLU(nn.Module):
    """Leaky ReLU with a POWER-OF-2 negative slope: ``max(x, x >> shift)`` (slope 2**-shift).

    Unlike ``nn.LeakyReLU(0.01)`` (a non-pow2 ``x*0.01`` multiply), the slope is an
    arithmetic right-shift — multiplier-free / zero-DSP.
    """

    def __init__(self, shift: int = 3):
        super().__init__()
        self.shift = int(shift)

    def forward(self, x):
        return tropical_leaky_relu(x, shift=self.shift)

    def set_tau(self, tau):
        pass

    def extra_repr(self):
        return f"slope=2**-{self.shift}"


class TropicalHardtanh(nn.Module):
    """Hard tanh = ``clamp(x, lo, hi)`` = ``min(max(x, lo), hi)``. Pure compare, no multiply."""

    def __init__(self, lo: float = -1.0, hi: float = 1.0):
        super().__init__()
        self.lo, self.hi = lo, hi

    def forward(self, x):
        return tropical_hardtanh(x, self.lo, self.hi)

    def set_tau(self, tau):
        pass

    def extra_repr(self):
        return f"lo={self.lo}, hi={self.hi}"


class TropicalDropout(nn.Module):
    """Closure-clean dropout: a ``{0,1}`` GATE, with NO ``1/(1-p)`` survivor rescale.

    Standard ``nn.Dropout`` scales survivors by ``1/(1-p)`` — a non-power-of-2 real
    multiply that silently breaks *training* closure (``assert_training_closed`` flags
    it). ``TropicalDropout`` drops by masking to zero only (gating = a mux/AND, which the
    closure audit treats as a shift, not a DSP multiply); at ``eval()`` it is the
    identity. The (small) train/eval activation-scale shift this trades away is the
    price of a zero-DSP training step.
    """

    def __init__(self, p: float = 0.5):
        super().__init__()
        if not 0.0 <= p < 1.0:
            raise ValueError(f"dropout p must be in [0, 1), got {p}")
        self.p = float(p)

    def forward(self, x):
        return tropical_dropout(x, p=self.p, training=self.training)

    def set_tau(self, tau):
        pass

    def extra_repr(self):
        return f"p={self.p}"


class TropicalCrossEntropyLoss(nn.Module):
    """Configurable tropical cross-entropy wrapper (cf. ``nn.CrossEntropyLoss``).

    Wraps :func:`tikitorch.functional.tropical_cross_entropy`. The CE gradient is
    ``softmax(logits) - onehot(target)``; ``softmax="exact"`` conditions it with a
    host softmax (the silicon-validated path) while ``softmax="lut"`` computes the
    softmax from a subtract-max + power-of-two-addressed lookup + shift-normalize.
    That choice does not by itself establish whole-loop or physical closure. Extra
    keyword args (``lut_size``,
    ``z_range``, ``normalize``) pass through to
    :func:`tikitorch.functional.shift_softmax`.

    Args:
        softmax: ``"exact"`` (default) or ``"lut"`` (lookup/shift-oriented).
        **lut_kwargs (Any): forwarded to ``shift_softmax`` when
            ``softmax="lut"``.
    """

    def __init__(self, softmax: str = "exact", **lut_kwargs):
        super().__init__()
        self.softmax = softmax
        self.lut_kwargs = lut_kwargs

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return tropical_cross_entropy(logits, target, softmax=self.softmax, **self.lut_kwargs)

    def set_tau(self, tau):
        pass

    def extra_repr(self) -> str:
        extra = "".join(f", {k}={v}" for k, v in self.lut_kwargs.items())
        return f"softmax={self.softmax!r}{extra}"


class TropicalPerceptronLoss(nn.Module):
    """Sign-only perceptron loss, as a Module (cf. ``nn.MultiMarginLoss``).

    Wraps :func:`tikitorch.functional.tropical_perceptron_loss`: the gradient is a
    2-hot ``+/-1`` vector (push the target logit up, the argmax distractor down), so
    it is multiplier-free without any softmax. It is the cheapest closed loss but
    also the single biggest accuracy cost in the closure penalty (~-17pp on a hard
    char-LM vs cross-entropy); prefer :class:`TropicalCrossEntropyLoss` unless you
    specifically want the silicon perceptron baseline.
    """

    def forward(self, logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return tropical_perceptron_loss(logits, target)

    def set_tau(self, tau):
        pass


class TropicalScale(nn.Module):
    """Learnable per-channel POWER-OF-2 scale: y = x * 2^round(s).

    A bit-shift on hardware (zero DSP), straight-through on the rounding so the
    learnable exponent ``s`` still receives gradient. Inserting this between
    morphological layers breaks the Theorem-3.2 gradient collapse while staying
    multiplier-free. Scales dimension ``dim`` (size ``channels``).
    """

    def __init__(self, channels: int, dim: int = -1):
        super().__init__()
        self.dim = dim
        self.log2_scale = nn.Parameter(torch.zeros(channels))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s = self.log2_scale
        s_ste = s + (torch.round(s) - s).detach()        # forward=round(s), grad->s
        factor = torch.exp2(s_ste)                        # exact power of two
        if self.dim == -1 or self.dim == x.dim() - 1:
            return x * factor
        shape = [1] * x.dim()
        shape[self.dim] = factor.numel()
        return x * factor.view(shape)
