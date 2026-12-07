"""Tropical (min-plus / max-plus), top-k, dyadic, and adder linear layers."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from tikitorch.functional import (
    _hard_tropical_linear_forward,
    _validate_temperature,
    _validate_tropical_linear_inputs,
    adder_linear,
    tropical_softmax,
    tropical_softmin,
    tropical_topk,
)
from .activations import TropicalScale
from ._dispatch import (
    _MAXPLUS_CHUNK_ELEMS,
    _chunked_linear,
    _dispatch_tropical_op,
    _uses_reference_tropical_op,
)

__all__ = [
    "TropicalSoftMin", "TropicalSoftMax",
    "TropicalDilationModule", "TropicalDilation",
    "TropicalLinearModule", "TropicalLinear",
    "CompositionalTropicalProjection", "TropicalProjection",
    "TropicalTopKModule", "TropicalTopK",
    "dyadic_quantize", "DyadicLinear", "DyadicTropicalProjection",
    "MaxPlusMin", "DilationErosionPerceptron", "AdderLinear",
]


class TropicalSoftMin(nn.Module):
    """Tropical linear relaxation that hardens at ``tau=0``."""

    def __init__(self, tau: float = 1.0):
        super().__init__()
        self.tau = _validate_temperature(tau, allow_zero=True)

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``x: (..., in)``, ``weight: (out, in) -> (..., out)``."""
        bias = weight.new_zeros(weight.shape[0])
        if self.tau == 0:
            return _chunked_linear(
                "tropical_linear", x, weight, bias,
                logical_device=getattr(self, "_tt_device", None),
            )
        return _chunked_linear(
            "tropical_softmin", x, weight, bias, tau=self.tau,
            logical_device=getattr(self, "_tt_device", None),
        )


class TropicalSoftMax(nn.Module):
    """Tropical dilation relaxation that hardens at ``tau=0``."""

    def __init__(self, tau: float = 1.0):
        super().__init__()
        self.tau = _validate_temperature(tau, allow_zero=True)

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)

    def forward(self, x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """``x: (..., in)``, ``weight: (out, in) -> (..., out)``."""
        bias = weight.new_zeros(weight.shape[0])
        if self.tau == 0:
            return _chunked_linear(
                "tropical_dilation", x, weight, bias,
                logical_device=getattr(self, "_tt_device", None),
            )
        return _chunked_linear(
            "tropical_softmax", x, weight, bias, tau=self.tau,
            logical_device=getattr(self, "_tt_device", None),
        )


class TropicalDilationModule(nn.Module):
    """Max-plus linear layer: y_j = max_i(W[j,i] + x[i]) + b_j.

    Dual of TropicalLinearModule (which computes min-plus / erosion).
    Supports both hard (custom autograd) and soft-max mode.
    """

    def __init__(self, in_features: int, out_features: int,
                 use_softmax: bool = False, tau: float = 1.0,
                 init_identity: bool = False):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_softmax = bool(use_softmax and self.tau > 0)
        # init_identity seeds the dilation as the identity map (W[j,j]=0,
        # W[j,i!=j]=-big), so y_j = max_i(W[j,i]+x[i]) ~= x_j at init. A plain
        # uniform init makes a single dilation collapse the value signal (one
        # input coord wins the max for many outputs, so per-dim diversity is
        # lost) -- fatal when a dilation is used as an attention Q/K/V projection
        # feeding per-dim max-plus aggregation. Identity init preserves per-dim
        # signal and lets training move away from it. Square layers only.
        self.init_identity = init_identity and (in_features == out_features)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self._softmax = TropicalSoftMax(tau=self.tau)
        self.reset_parameters()

    def reset_parameters(self):
        if self.init_identity:
            with torch.no_grad():
                self.weight.fill_(-30.0)
                self.weight.fill_diagonal_(0.0)
        else:
            nn.init.uniform_(self.weight, -0.5, 0.5)
        nn.init.zeros_(self.bias)

    def set_tau(self, tau: float):
        # Flip into the soft (logsumexp) path for tau>0 and the hard (argmax)
        # path at tau==0 -- otherwise a module built use_softmax=False stays hard
        # through the whole soft->hard curriculum (the soft-anneal-freeze bug).
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_softmax = self.tau > 0
        self._softmax.set_tau(self.tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _chunked_linear(
            "tropical_softmax" if self.use_softmax else "tropical_dilation",
            x,
            self.weight,
            self.bias,
            tau=self.tau if self.use_softmax else None,
            logical_device=getattr(self, "_tt_device", None),
        )

    @torch.no_grad()
    def forward_with_indices(self, x: torch.Tensor):
        """Forward pass that also returns argmax indices for routing.

        Unlike the standard forward, this does NOT use custom autograd —
        it's intended for MoTE routing where we need the argmax pattern
        but don't need gradients through the routing decision.

        Args:
            x: (..., in_features)
        Returns:
            out: (..., out_features) — max-plus output + bias
            indices: (..., out_features) — argmax index per output unit
        """
        if not _uses_reference_tropical_op(
            "tropical_dilation", getattr(self, "_tt_device", None), tensor=x
        ):
            raise RuntimeError(
                "forward_with_indices requires the registered PyTorch reference; "
                "the selected backend supplies values without a paired route contract"
            )
        out, indices = _hard_tropical_linear_forward(x, self.weight, largest=True)
        return out + self.bias, indices

    @torch.no_grad()
    def forward_with_routing(self, x: torch.Tensor):
        """Forward returning the FROZEN routing for a PC cascade sweep.

        Hard path (``use_softmax=False`` / tau==0): returns ``(y, indices)`` with
        ``indices`` the (batch, out) argmax winners — the cacheable routing whose
        adjoint is a pure scatter (zero multiplies). Soft path (tau>0): returns
        ``(y, None)`` — the softmax routing weights are (batch, out, in) and are
        deliberately NOT materialized (600MB-class at d=256, B·T≈2k rows); the PC
        engine recomputes them chunk-wise from the cached input during the sweep.
        Tiled over output features like ``_chunked_linear`` so the transient stays
        bounded. Matches ``forward`` bit-exactly on both paths.
        """
        if self.use_softmax:
            return self.forward(x), None
        if not _uses_reference_tropical_op(
            "tropical_dilation", getattr(self, "_tt_device", None), tensor=x
        ):
            raise RuntimeError(
                "forward_with_routing requires the registered PyTorch reference; "
                "the selected backend supplies values without a paired route contract"
            )
        y, route = _hard_tropical_linear_forward(x, self.weight, largest=True)
        return y + self.bias, route

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"use_softmax={self.use_softmax}, tau={self.tau}"
        )


class TropicalLinearModule(nn.Module):
    """Min-plus linear layer (erosion): y_j = min_i(W[j,i] + x[i]) + b_j.

    Wraps TropicalLinearFn as a standard nn.Module.
    Supports both hard tropical (custom autograd) and soft-min mode.
    """

    def __init__(self, in_features: int, out_features: int, use_softmin: bool = False, tau: float = 1.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_softmin = bool(use_softmin and self.tau > 0)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self._softmin = TropicalSoftMin(tau=self.tau)
        self.reset_parameters()

    def reset_parameters(self):
        # Initialize near zero so min-plus sums stay bounded
        nn.init.uniform_(self.weight, -0.5, 0.5)
        nn.init.zeros_(self.bias)

    def set_tau(self, tau: float):
        """Update temperature for softmin annealing (and flip into/out of soft)."""
        # tau>0 -> soft (logsumexp) path; tau==0 -> hard (argmin). Without this
        # flip a module built use_softmin=False never softens (soft-anneal freeze).
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_softmin = self.tau > 0
        self._softmin.set_tau(self.tau)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _chunked_linear(
            "tropical_softmin" if self.use_softmin else "tropical_linear",
            x,
            self.weight,
            self.bias,
            tau=self.tau if self.use_softmin else None,
            logical_device=getattr(self, "_tt_device", None),
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"use_softmin={self.use_softmin}, tau={self.tau}"
        )


class CompositionalTropicalProjection(nn.Module):
    """Dilation (max-plus) -> Erosion (min-plus) projection.

    y = min_k(W2[j,k] + max_i(W1[k,i] + x[i]) + b1[k]) + b2[j]

    in_features -> d_intermediate (max-plus) -> out_features (min-plus).
    """

    def __init__(self, in_features: int, out_features: int,
                 d_intermediate=None, tau: float = 0.0):
        super().__init__()
        if d_intermediate is None:
            d_intermediate = max(in_features, out_features) * 2
        self.in_features = in_features
        self.out_features = out_features
        self.d_intermediate = d_intermediate
        self.tau = _validate_temperature(tau, allow_zero=True)

        # First layer: Dilation (max-plus): in_features -> d_intermediate
        self.W1 = nn.Parameter(torch.empty(d_intermediate, in_features))
        self.b1 = nn.Parameter(torch.zeros(d_intermediate))
        # Second layer: Erosion (min-plus): d_intermediate -> out_features
        self.W2 = nn.Parameter(torch.empty(out_features, d_intermediate))
        self.b2 = nn.Parameter(torch.zeros(out_features))

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.W1, -0.5, 0.5)
        nn.init.uniform_(self.W2, -0.5, 0.5)
        nn.init.zeros_(self.b1)
        nn.init.zeros_(self.b2)

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        logical_device = getattr(self, "_tt_device", None)
        h = _chunked_linear(
            "tropical_softmax" if self.tau > 0 else "tropical_dilation",
            x,
            self.W1,
            self.b1,
            tau=self.tau if self.tau > 0 else None,
            logical_device=logical_device,
        )
        return _chunked_linear(
            "tropical_softmin" if self.tau > 0 else "tropical_linear",
            h,
            self.W2,
            self.b2,
            tau=self.tau if self.tau > 0 else None,
            logical_device=logical_device,
        )

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, "
            f"d_intermediate={self.d_intermediate}, "
            f"out_features={self.out_features}, tau={self.tau}"
        )


class TropicalTopKModule(nn.Module):
    """Top-K max-plus aggregation: y_j = sum_{i in topK}(W[j,i] + x[i]) + b_j.

    Closure: top-K is purely comparison-based (selection); sum of K is
    K-1 additions; bias is one more addition. Pure tropical operations.
    """

    def __init__(self, in_features: int, out_features: int,
                 k: int = 4, tau: float = 0.0):
        super().__init__()
        if in_features < 1:
            raise ValueError(f"in_features must be positive, got {in_features}")
        if out_features < 0:
            raise ValueError(f"out_features must be nonnegative, got {out_features}")
        if isinstance(k, bool) or not isinstance(k, int) or k < 1:
            raise ValueError(f"k must be a positive integer, got {k!r}")
        self.in_features = in_features
        self.out_features = out_features
        self.k = min(k, in_features)
        # Accepted for API compatibility; selection itself remains hard.
        self.tau = _validate_temperature(tau, allow_zero=True)

        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.uniform_(self.weight, -0.5, 0.5)
        nn.init.zeros_(self.bias)

    def set_tau(self, tau: float) -> None:
        # Accepted for symmetry with other tropical projections; the top-K
        # selection itself does not have a meaningful soft analogue here.
        self.tau = _validate_temperature(tau, allow_zero=True)

    def _forward_and_route(self, x: torch.Tensor):
        rows, out_features, in_features = _validate_tropical_linear_inputs(
            x, self.weight
        )
        output_shape = (*x.shape[:-1], out_features)
        route_shape = (*output_shape, self.k)
        flat_x = x.reshape(rows, in_features)
        if out_features == 0:
            expanded = flat_x[:, None, :] + self.weight[None, :, :]
            selector = _dispatch_tropical_op(
                "stable_topk", getattr(self, "_tt_device", None), tensor=expanded
            )
            selected, route = selector(expanded, self.k, dim=-1)
            return (
                (selected.sum(dim=-1) + self.bias).reshape(output_shape),
                route.reshape(route_shape),
            )
        chunk = min(
            out_features,
            max(1, _MAXPLUS_CHUNK_ELEMS // max(1, rows * in_features)),
        )
        outputs, routes = [], []
        for start in range(0, out_features, chunk):
            stop = min(start + chunk, out_features)
            expanded = flat_x[:, None, :] + self.weight[None, start:stop, :]
            selector = _dispatch_tropical_op(
                "stable_topk", getattr(self, "_tt_device", None), tensor=expanded
            )
            selected, route = selector(expanded, self.k, dim=-1)
            outputs.append(selected.sum(dim=-1) + self.bias[start:stop])
            routes.append(route)
        return (
            torch.cat(outputs, dim=-1).reshape(output_shape),
            torch.cat(routes, dim=-2).reshape(route_shape),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if _uses_reference_tropical_op("stable_topk", getattr(self, "_tt_device", None), tensor=x):
            return tropical_topk(x, self.weight, self.bias, self.k)
        return self._forward_and_route(x)[0]

    @torch.no_grad()
    def forward_with_routing(self, x: torch.Tensor):
        """Return ``(output, route)`` with stable lowest-index top-k ties.

        ``route`` has shape ``(..., out_features, k)`` and exactly describes the
        selected subgradient used by :meth:`forward`.
        """

        return self._forward_and_route(x)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"k={self.k}, tau={self.tau}"
        )


def dyadic_quantize(w: torch.Tensor) -> torch.Tensor:
    """Round each weight to the nearest SIGNED power of two (straight-through).

    forward:  ``w -> sign(w) * 2^round(log2|w|)`` (a bit-shift on fabric);
    backward: identity (STE through the round). The exponents freeze to a fixed
    shift schedule at export. Verify the schedule and the compiled build before
    making a physical multiplier claim.
    """
    mag = w.abs().clamp_min(1e-12)
    q = torch.sign(w) * torch.exp2(torch.log2(mag).round())
    return w + (q - w).detach()


class DyadicLinear(nn.Linear):
    """``nn.Linear`` with weights constrained to signed powers of two.

    ``w_ij = +/- 2^{k_ij}`` so ``W x`` admits a shift-add export schedule.
    Parameters and shapes match ``nn.Linear``; the eager reference applies the
    dyadic constraint in ``forward`` via a straight-through estimator.

    ``_zero_dsp_layer = True`` marks this as a declared zero-DSP layer so the
    *structural* :func:`tikitorch.audit.assert_closed` does not flag it as a
    multiply (it is an ``nn.Linear`` subclass, but its deployed weights are pure
    powers of two — a shift, not a DSP multiply). The authoritative numeric check
    that the weights really are powers of two is
    :func:`tikitorch.fpga.dyadic_export.verify_schedule` (integer exponents); the
    runtime op-tracer still sees the float-sim matmul + STE. The static check
    establishes the exported weight-value schedule, not physical DSP utilization.

    SCOPE: the marker is **forward only**. The exported ``W·x`` schedule can use
    shift-add operations. The
    autograd *backward* is NOT: the input-gradient ``Wᵀ·dL/dy`` is shift+add, but
    the weight-gradient ``dL/dy ⊗ x`` multiplies two arbitrary tensors — a real
    multiply that :func:`tikitorch.audit.find_training_multiplies` reports. A
    backward-zero-DSP training step needs a sign-only rule
    (``sign(dL/dW)=sign(dL/dy)⊕sign(x)``, then a SignSGD update in the (sign,
    exponent) domain so weights stay powers of two); that is the on-fabric training
    kernel; validate it with a full-step audit and build evidence, never infer it
    from this marker.
    """

    _zero_dsp_layer = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.linear(x, dyadic_quantize(self.weight), self.bias)


class DyadicTropicalProjection(nn.Module):
    """Dyadic projection: signed-power-of-two map, ReLU, then another map.

    A drop-in alternative to :class:`CompositionalTropicalProjection` for the
    components that must represent oblique/smooth surfaces (value readout,
    representation). ``in_features -> d_intermediate`` (dyadic, oblique normals)
    -> ReLU (``= max(.,0)``, the tropical non-convexity) -> ``d_intermediate ->
    out_features`` (dyadic). Its exported hard schedule is shift/add/compare
    oriented; physical resources remain build-specific. ``tau`` is accepted for interface parity with the max-plus
    projections but is inert (the dyadic forward deploys as-is).
    """

    def __init__(self, in_features: int, out_features: int,
                 d_intermediate=None, tau: float = 0.0):
        super().__init__()
        if d_intermediate is None:
            d_intermediate = max(in_features, out_features) * 2
        self.in_features = in_features
        self.out_features = out_features
        self.d_intermediate = d_intermediate
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.lin1 = DyadicLinear(in_features, d_intermediate)
        self.lin2 = DyadicLinear(d_intermediate, out_features)

    def set_tau(self, tau: float) -> None:
        # Inert in the forward path, but shares the public temperature contract.
        self.tau = _validate_temperature(tau, allow_zero=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.lin2(torch.relu(self.lin1(x)))

    def extra_repr(self) -> str:
        return (f"in_features={self.in_features}, d_intermediate={self.d_intermediate}, "
                f"out_features={self.out_features} (dyadic)")


TropicalLinear = TropicalLinearModule


TropicalDilation = TropicalDilationModule


TropicalProjection = CompositionalTropicalProjection


TropicalTopK = TropicalTopKModule


class MaxPlusMin(nn.Module):
    """Max-Plus-Min layer (universal approximator; arXiv:2505.09710 Thm 3.4).

    Shared weights for dilation and erosion with separate biases, then a closed
    per-channel scale::

        dil = max_j(x_j + W[o,j]);  ero = min_j(x_j + W[o,j])
        y_o = scale_o * [ max(w0_o, dil) + min(m0_o, ero) ]

    All ops are add/compare/shift -- multiplier-free. ``use_soft``/``tau`` switch
    the max/min to the logsumexp relaxation for a dense-gradient warmup
    (``set_tau(0)`` hardens). N-D capable.
    """

    def __init__(self, in_features: int, out_features: int,
                 use_soft: bool = False, tau: float = 0.0):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = bool(use_soft and self.tau > 0)
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.w0 = nn.Parameter(torch.zeros(out_features))   # dilation bias
        self.m0 = nn.Parameter(torch.zeros(out_features))   # erosion bias
        self.scale = TropicalScale(out_features)
        nn.init.uniform_(self.weight, -0.1, 0.1)

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = self.tau > 0

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        expanded = x.unsqueeze(-2) + self.weight           # (..., out, in)
        if self.use_soft and self.tau > 0:
            dil = tropical_softmax(expanded, tau=self.tau, dim=-1)
            ero = tropical_softmin(expanded, tau=self.tau, dim=-1)
        else:
            dil = expanded.max(dim=-1).values
            ero = expanded.min(dim=-1).values
        y = torch.maximum(self.w0, dil) + torch.minimum(self.m0, ero)
        return self.scale(y)


class DilationErosionPerceptron(nn.Module):
    """Dilation-Erosion Perceptron (DEP): a shift-add convex combo of dil + ero.

    ``y_o = lam * max_j(x_j + Wd[o,j]) + (1-lam) * min_j(x_j + We[o,j]) + b_o``,
    separate weights for dilation/erosion. ``lam`` is restricted to the quarter-grid
    values 0.25, 0.5, and 0.75; quarter and half scales are shifts and 0.75 is composed
    as ``0.5*x + 0.25*x``. N-D capable; ``use_soft``/``tau`` give the logsumexp warmup.
    (Charisopoulos & Maragos; the morphological DEP.)
    """

    def __init__(self, in_features: int, out_features: int, lam: float = 0.5,
                 use_soft: bool = False, tau: float = 0.0):
        super().__init__()
        if lam not in (0.25, 0.5, 0.75):
            raise ValueError(
                "lam must be 0.25, 0.5, or 0.75 so both mixture weights "
                "have an explicit shift-add implementation"
            )
        self.in_features = in_features
        self.out_features = out_features
        self.lam = lam
        self._dilation_quarters = int(round(float(lam) * 4))
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = bool(use_soft and self.tau > 0)
        self.Wd = nn.Parameter(torch.empty(out_features, in_features))
        self.We = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.uniform_(self.Wd, -0.1, 0.1)
        nn.init.uniform_(self.We, -0.1, 0.1)

    def set_tau(self, tau: float) -> None:
        self.tau = _validate_temperature(tau, allow_zero=True)
        self.use_soft = self.tau > 0

    @staticmethod
    def _scale_quarters(value: torch.Tensor, quarters: int) -> torch.Tensor:
        """Scale by 1/4, 1/2, or 3/4 using shifts and addition only."""
        if quarters == 1:
            return value * 0.25
        if quarters == 2:
            return value * 0.5
        if quarters == 3:
            return value * 0.5 + value * 0.25
        raise ValueError(f"quarters must be 1, 2, or 3, got {quarters}")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        ed = x.unsqueeze(-2) + self.Wd
        ee = x.unsqueeze(-2) + self.We
        if self.use_soft and self.tau > 0:
            dil = tropical_softmax(ed, tau=self.tau, dim=-1)
            ero = tropical_softmin(ee, tau=self.tau, dim=-1)
        else:
            dil = ed.max(dim=-1).values
            ero = ee.min(dim=-1).values
        return (
            self._scale_quarters(dil, self._dilation_quarters)
            + self._scale_quarters(ero, 4 - self._dilation_quarters)
            + self.bias
        )


class AdderLinear(nn.Module):
    """AdderNet l1-distance layer: y[o] = -sum_i |x_i - W[o,i]| + b_o (multiply-free).

    Adjacent to the tropical family (``|x| = max(x, -x)``); included so TikiTorch
    spans the multiply-free taxonomy and offers an AdderNet baseline.
    """

    def __init__(self, in_features: int, out_features: int):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.weight = nn.Parameter(torch.empty(out_features, in_features))
        self.bias = nn.Parameter(torch.zeros(out_features))
        nn.init.uniform_(self.weight, -0.5, 0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return adder_linear(x, self.weight) + self.bias
