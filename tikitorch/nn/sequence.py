"""Quantized input embeddings and tropical recurrent layers."""
from __future__ import annotations

import torch
import torch.nn as nn

from tikitorch.functional import _validate_temperature
from .linear import TropicalDilationModule, TropicalLinearModule

__all__ = ["TropicalQuantizedEmbed", "TropicalRNNCell", "TropicalRNN"]


class TropicalQuantizedEmbed(nn.Module):
    """Closed input embedding for continuous features: quantize -> gather -> sum.

    A tropical (add-only) linear projection of a low-dimensional *continuous*
    input is rank-degenerate -- it can shift a scalar but not scale it, so every
    output channel is the same value plus a bias, which stalls training. The
    multiplier-free fix is to **quantize** each feature into ``n_bins`` and look
    up a learned per-bin vector from an ``nn.Embedding`` (a pure gather, hence
    closed and ``assert_closed``-clean), summing across input features.

    Forward: ``x:(..., in_dim)`` in ``[lo, hi]`` -> ``(..., out_dim)``. The bin
    index ``floor((x-lo)/step)`` uses a constant ``step=(hi-lo)/n_bins`` (a fixed
    scale, not a data-dependent multiply). Features are offset into one shared
    table so each feature has its own ``n_bins`` rows.
    """

    def __init__(self, in_dim: int, out_dim: int, n_bins: int = 32,
                 lo: float = 0.0, hi: float = 1.0):
        super().__init__()
        self.in_dim = in_dim
        # nn.Linear-compatible aliases so model code that reshapes on
        # ``embed.in_features`` / ``out_features`` keeps working.
        self.in_features = in_dim
        self.out_features = out_dim
        self.n_bins = n_bins
        self.lo = lo
        self.step = (hi - lo) / n_bins
        self.embed = nn.Embedding(in_dim * n_bins, out_dim)
        self.register_buffer("offsets", torch.arange(in_dim) * n_bins)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        idx = torch.clamp(((x - self.lo) / self.step).long(), 0, self.n_bins - 1)
        idx = idx + self.offsets                       # per-feature bin offset
        return self.embed(idx).sum(dim=-2)             # gather + sum over features

    def set_tau(self, tau: float) -> None:             # no soft path; here for API parity
        pass


class TropicalRNNCell(nn.Module):
    """Multiplier-free recurrent cell: tropical state update.

    ``h_t = (min|max)( tropical_linear(x_t, W_x), tropical_linear(h_{t-1}, W_h) ) + b``

    The two projections are tropical (min-plus erosion or max-plus dilation), and
    the state combine is the tropical addition (elementwise min/max). Every op is
    add/compare only — no multiply, no sigmoid/tanh gate. Supports a soft (tau>0)
    warmup that hardens at tau=0, like the rest of the library.
    """

    def __init__(self, input_size: int, hidden_size: int, mode: str = "min",
                 tau: float = 0.0):
        super().__init__()
        if mode not in ("min", "max"):
            raise ValueError(f"mode must be 'min' or 'max', got {mode!r}")
        self.input_size = input_size
        self.hidden_size = hidden_size
        self.mode = mode
        self.tau = _validate_temperature(tau, allow_zero=True)
        if mode == "min":
            self.x2h = TropicalLinearModule(input_size, hidden_size, use_softmin=(tau > 0), tau=tau)
            self.h2h = TropicalLinearModule(hidden_size, hidden_size, use_softmin=(tau > 0), tau=tau)
        else:
            self.x2h = TropicalDilationModule(input_size, hidden_size, use_softmax=(tau > 0), tau=tau)
            self.h2h = TropicalDilationModule(hidden_size, hidden_size, use_softmax=(tau > 0), tau=tau)
        self.bias = nn.Parameter(torch.zeros(hidden_size))

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.x2h.set_tau(self.tau)
        self.h2h.set_tau(self.tau)

    def forward(self, x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        a, b = self.x2h(x_t), self.h2h(h)
        combined = torch.minimum(a, b) if self.mode == "min" else torch.maximum(a, b)
        return combined + self.bias


class TropicalRNN(nn.Module):
    """Unrolled :class:`TropicalRNNCell` over time, with a streaming ``.step()``.

    ``forward(x:(B,T,input)) -> (outputs:(B,T,hidden), h_final:(B,hidden))``.
    Multiplier-free recurrence for the RNN taxonomy row.
    """

    def __init__(self, input_size: int, hidden_size: int, mode: str = "min",
                 tau: float = 0.0):
        super().__init__()
        self.hidden_size = hidden_size
        self.cell = TropicalRNNCell(input_size, hidden_size, mode=mode, tau=tau)

    def set_tau(self, tau: float) -> None:
        self.cell.set_tau(tau)

    def step(self, x_t: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """One streaming step: (x_t:(B,input), h:(B,hidden)) -> h':(B,hidden)."""
        return self.cell(x_t, h)

    def forward(self, x: torch.Tensor, h=None):
        B, T, _ = x.shape
        if h is None:
            h = torch.zeros(B, self.hidden_size, device=x.device, dtype=x.dtype)
        outs = []
        for t in range(T):
            h = self.cell(x[:, t], h)
            outs.append(h)
        return torch.stack(outs, dim=1), h
