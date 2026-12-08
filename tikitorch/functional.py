"""tikitorch.functional — tropical-semiring ops and autograd Functions.

This module is the analogue of ``torch.nn.functional`` for the tropical
(max-plus / min-plus) semiring. It holds the *stateless* building blocks:

  * pure tensor ops (``tropical_matmul``, ``tropical_softmin``, ``tropical_softmax``),
  * the custom ``torch.autograd.Function`` definitions whose backward passes
    route gradients only through the winning argmin/argmax index
    (``TropicalLinearFn``, ``TropicalDilationFn``, the attention primitives),
  * convenience ``*_apply`` aliases (``tropical_linear``, ``tropical_dilation``,
    ``tropical_dot_product``, ``tropical_l_inf_score``, ``tropical_value_pull``)
    and their soft (logsumexp) relaxations.

The ``nn.Module`` wrappers that bundle parameters around these ops live in
:mod:`tikitorch.nn`.

The tropical semiring replaces (sum, product) with (min, plus) [erosion] or
(max, plus) [dilation]:

  * Tropical addition:        a (+) b = min(a, b)   (or max for the dual)
  * Tropical multiplication:  a (*) b = a + b       (standard addition)

This eliminates hardware multipliers from both the forward and the backward
pass — the basis of the algebraic-closure result the library is built around.
"""

from __future__ import annotations

import math
import numbers

import torch

from tikitorch.autodiff.route_mode import (
    compact_index_dtype,
    decode_route,
    decode_signed_route,
    encode_route,
    encode_signed_route,
    get_gumbel_hard_value,
    get_gumbel_tau,
    get_route_storage,
    maybe_record_route,
    next_gumbel_op_seed,
    philox_gumbel_3d,
    sample_centered_gumbel,
)


def _cpp_mod():
    from tikitorch.backend import cpp_backend
    return cpp_backend


def _triton_mod():
    from tikitorch.backend import triton_backend
    return triton_backend

__all__ = [
    # min-plus (erosion) linear
    "TropicalLinearFn",
    "tropical_linear",
    # max-plus (dilation) linear
    "TropicalDilationFn",
    "tropical_dilation",
    # top-k max-plus linear (route-sufficient)
    "TropicalTopKFn",
    "tropical_topk",
    # causal morphological 1D convolution (route-sufficient)
    "DepthwiseMorphConv1dFn",
    "depthwise_morph_conv1d",
    # power-of-two route-sufficient normalizations & dropout
    "TropicalLayerNormFn",
    "tropical_layer_norm",
    "TropicalRMSNormFn",
    "tropical_rms_norm",
    "TropicalDropoutFn",
    "tropical_dropout",
    # soft relaxations
    "tropical_softmin",
    "tropical_softmax",
    # deterministic selection
    "stable_topk",
    # tropical matmul
    "tropical_matmul",
    # attention: dot-product scoring
    "TropicalDotProductFn",
    "tropical_dot_product",
    "tropical_softmax_dot_product",
    # attention: L_inf scoring
    "TropicalLInfScoreFn",
    "tropical_l_inf_score",
    "tropical_softmax_l_inf_score",
    # attention: Hilbert / tropical projective metric scoring
    "TropicalHilbertScoreFn",
    "tropical_hilbert_score",
    "tropical_softmax_hilbert_score",
    "tropical_asym_score",
    "tropical_softmax_asym_score",
    # l1 / AdderNet (multiply-free, tropical-adjacent)
    "adder_linear",
    "tropical_l1_score",
    # attention: value pull
    "TropicalValuePullFn",
    "tropical_value_pull",
    "tropical_softmax_value_pull",
    # attention: argmax-gather (deploy-pure limit of softmax attention)
    "tropical_value_gather",
    "tropical_softmax_value_gather",
    # attention: top-k softened value pull
    "TropicalValuePullTopKFn",
    "tropical_value_pull_topk",
    "TropicalValuePullIterTopKFn",
    "tropical_value_pull_iter_topk",
    "tropical_softmax_value_pull_iter_topk",
    "tropical_value_pull_min",
    "tropical_softmax_value_pull_min",
    # morphological 2D convolution & pooling (route-sufficient)
    "TropicalConv2dFn",
    "tropical_conv2d",
    "TropicalMaxPool2dFn",
    "tropical_max_pool2d",
    "TropicalAdaptiveMaxPool2dFn",
    "tropical_adaptive_max_pool2d",
    "TropicalGlobalMaxPoolFn",
    "tropical_global_max_pool",
    # tropical activations (route-sufficient 1-bit masks)
    "TropicalReLUFn",
    "tropical_relu",
    "TropicalLeakyReLUFn",
    "tropical_leaky_relu",
    "TropicalHardtanhFn",
    "tropical_hardtanh",
    # loss conditioning (perceptron baseline + closure-faithful cross-entropy)
    "shift_softmax",
    "exp2_lut_table",
    "TropicalPerceptronLossFn",
    "tropical_perceptron_loss",
    "TropicalCrossEntropyFn",
    "tropical_cross_entropy",
    "continuous_cross_entropy_ref",
]


# ---------------------------------------------------------------------------
# Custom autograd: hard tropical linear (min-plus / erosion)
# ---------------------------------------------------------------------------


# Bound the largest temporary used by the eager PyTorch reference.  The hard
# linears only need to retain one value and one route per output, so allocating
# the complete ``rows * out_features * in_features`` candidate tensor is
# avoidable.  Backends remain free to replace these references with fused
# kernels through ``tikitorch.backend``.
_TROPICAL_LINEAR_CHUNK_ELEMS = 8_000_000
_TROPICAL_LINEAR_FEATURE_TILE = 64


def _validate_temperature(tau: float, *, allow_zero: bool, name: str = "tau") -> float:
    """Return a finite scalar temperature with the requested zero policy."""

    if isinstance(tau, bool) or not isinstance(tau, numbers.Real):
        raise TypeError(f"{name} must be a real scalar, got {type(tau).__name__}")
    value = float(tau)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {tau!r}")
    if value < 0 or (value == 0 and not allow_zero):
        relation = "nonnegative" if allow_zero else "strictly positive"
        raise ValueError(f"{name} must be {relation}, got {tau!r}")
    return value


def _validate_tropical_linear_inputs(x: torch.Tensor, weight: torch.Tensor) -> tuple[int, int, int]:
    if x.ndim < 1:
        raise ValueError("x must have shape (..., in_features)")
    if weight.ndim != 2:
        raise ValueError("weight must have shape (out_features, in_features)")
    out_features, in_features = weight.shape
    if in_features == 0:
        raise ValueError("tropical linear reduction requires at least one input feature")
    if x.shape[-1] != in_features:
        raise ValueError(
            f"x has {x.shape[-1]} input features but weight expects {in_features}"
        )
    if x.device != weight.device:
        raise RuntimeError(
            f"x and weight must be on the same device, got {x.device} and {weight.device}"
        )
    if x.dtype != weight.dtype:
        raise RuntimeError(
            f"x and weight must have the same dtype, got {x.dtype} and {weight.dtype}"
        )
    rows = x.numel() // in_features
    return rows, out_features, in_features


def _hard_tropical_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    largest: bool,
    gumbel_tau: float = 0.0,
    gumbel_seed: int = 0,
    gumbel_hard_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Memory-bounded additive extreme and its deterministic first route.

    Candidate features are processed in ascending tiles.  A later tile replaces
    the running result only on a *strictly* better value, so exact ties always
    retain the lowest input-feature index, including across tile boundaries.
    """

    rows, out_features, in_features = _validate_tropical_linear_inputs(x, weight)
    output_shape = (*x.shape[:-1], out_features)
    if rows == 0 or out_features == 0:
        out = x.new_empty(output_shape)
        route = torch.empty(output_shape, dtype=torch.long, device=x.device)
        return out, route

    flat_x = x.reshape(rows, in_features)
    # Balance all three candidate axes. This keeps each dense temporary at or
    # below the configured bound even when ``rows * out_features`` alone exceeds
    # it (the output and route themselves are necessarily that large).
    target_features = min(in_features, _TROPICAL_LINEAR_FEATURE_TILE)
    row_chunk = min(
        rows,
        max(
            1,
            _TROPICAL_LINEAR_CHUNK_ELEMS
            // max(1, min(out_features, _TROPICAL_LINEAR_CHUNK_ELEMS) * target_features),
        ),
    )
    row_outputs = []
    row_routes = []
    for row_start in range(0, rows, row_chunk):
        row_stop = min(row_start + row_chunk, rows)
        tile_rows = row_stop - row_start
        output_chunk = min(
            out_features,
            max(1, _TROPICAL_LINEAR_CHUNK_ELEMS // max(1, tile_rows * target_features)),
        )
        output_tiles = []
        route_tiles = []
        for out_start in range(0, out_features, output_chunk):
            out_stop = min(out_start + output_chunk, out_features)
            tile_outputs = out_stop - out_start
            feature_chunk = min(
                in_features,
                max(
                    1,
                    _TROPICAL_LINEAR_CHUNK_ELEMS
                    // max(1, tile_rows * tile_outputs),
                ),
            )
            best = None
            best_clean = None
            best_route = None
            for feature_start in range(0, in_features, feature_chunk):
                feature_stop = min(feature_start + feature_chunk, in_features)
                raw_candidates = (
                    flat_x[row_start:row_stop, None, feature_start:feature_stop]
                    + weight[None, out_start:out_stop, feature_start:feature_stop]
                )
                candidates = raw_candidates
                if gumbel_tau > 0.0:
                    signed_tau = gumbel_tau if largest else -gumbel_tau
                    noise = philox_gumbel_3d(
                        tile_rows,
                        tile_outputs,
                        feature_stop - feature_start,
                        gumbel_seed,
                        op_tag=0,
                        row_offset=row_start,
                        col_offset=out_start,
                        feat_offset=feature_start,
                        device=x.device,
                        dtype=x.dtype,
                    )
                    candidates = raw_candidates + signed_tau * noise
                if largest:
                    tile_best = candidates.amax(dim=-1)
                else:
                    tile_best = candidates.amin(dim=-1)
                # Do not rely on a fused argmax/argmin index kernel here. Some
                # Inductor CPU vector paths have rounded 16-wide indices down to
                # SIMD-lane boundaries even while returning the correct value.
                # Explicit equality + lowest matching position is portable and
                # pins the selected subgradient to the documented first winner.
                tile_positions = torch.arange(
                    feature_stop - feature_start, device=x.device
                )
                local_route = torch.where(
                    (candidates == tile_best.unsqueeze(-1)) | torch.isnan(candidates),
                    tile_positions,
                    feature_stop - feature_start,
                ).amin(dim=-1)
                tile_clean = (
                    raw_candidates.gather(-1, local_route.unsqueeze(-1)).squeeze(-1)
                    if (gumbel_tau > 0.0 and gumbel_hard_value)
                    else tile_best
                )
                tile_route = local_route + feature_start
                if best is None:
                    best, best_clean, best_route = tile_best, tile_clean, tile_route
                    continue
                replace = tile_best > best if largest else tile_best < best
                # torch min/max propagate NaNs and select the first NaN. Preserve
                # that behavior when the first NaN appears in a later feature tile.
                replace = replace | (torch.isnan(tile_best) & ~torch.isnan(best))
                best = torch.where(replace, tile_best, best)
                best_clean = torch.where(replace, tile_clean, best_clean)
                best_route = torch.where(replace, tile_route, best_route)
            output_tiles.append(best_clean if (gumbel_tau > 0.0 and gumbel_hard_value) else best)
            route_tiles.append(best_route)
        row_outputs.append(
            output_tiles[0] if len(output_tiles) == 1 else torch.cat(output_tiles, dim=1)
        )
        row_routes.append(
            route_tiles[0] if len(route_tiles) == 1 else torch.cat(route_tiles, dim=1)
        )

    out = row_outputs[0] if len(row_outputs) == 1 else torch.cat(row_outputs, dim=0)
    route = row_routes[0] if len(row_routes) == 1 else torch.cat(row_routes, dim=0)
    return out.reshape(output_shape), route.reshape(output_shape)


def _dispatch_hard_tropical_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    largest: bool,
    mode: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select native C++/Triton or reference forward and return ``(out, stored_route)``."""
    _validate_tropical_linear_inputs(x, weight)
    in_features = weight.shape[1]
    direct_dtype = compact_index_dtype(in_features) if mode == "compact" else torch.int64
    g_tau = get_gumbel_tau()
    g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
    g_seed = next_gumbel_op_seed() if g_tau > 0.0 else 0

    cpp = _cpp_mod()
    if cpp.can_use_cpp_cpu(x, weight):
        out, raw_route = cpp.cpp_tropical_linear_forward(
            x,
            weight,
            largest=largest,
            route_dtype=direct_dtype,
            gumbel_tau=g_tau,
            gumbel_seed=g_seed,
            gumbel_hard_value=g_hard,
        )
        stored = encode_route(raw_route, in_features, "packed") if mode == "packed" else raw_route
        return out, stored

    if (
        x.device.type == "cuda"
        and x.dtype == torch.float32
        and not cpp._bypass_native()
    ):
        triton_b = _triton_mod()
        if triton_b.triton_available():
            out, raw_route = triton_b.triton_tropical_linear_forward(
                x,
                weight,
                largest=largest,
                route_dtype=direct_dtype,
                gumbel_tau=g_tau,
                gumbel_seed=g_seed,
                gumbel_hard_value=g_hard,
            )
            stored = encode_route(raw_route, in_features, "packed") if mode == "packed" else raw_route
            return out, stored

    out, indices = _hard_tropical_linear_forward(
        x,
        weight,
        largest=largest,
        gumbel_tau=g_tau,
        gumbel_seed=g_seed,
        gumbel_hard_value=g_hard,
    )
    stored = encode_route(indices, in_features, mode)
    return out, stored


def _hard_tropical_linear_backward(
    ctx,
    grad_output: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    (stored_route,) = ctx.saved_tensors
    rows = ctx.rows
    need_x = ctx.needs_input_grad[0]
    need_w = ctx.needs_input_grad[1]

    cpp = _cpp_mod()
    if cpp.can_use_cpp_cpu(grad_output):
        route_for_cpp = (
            decode_route(stored_route, ctx.in_features, ctx.route_shape, "packed")
            if ctx.route_mode == "packed"
            else stored_route
        )
        grad_x, grad_weight = cpp.cpp_tropical_linear_backward(
            grad_output, route_for_cpp, ctx.in_features, need_x=need_x, need_w=need_w
        )
        if grad_x is not None:
            grad_x = grad_x.reshape(ctx.input_shape)
        return grad_x, grad_weight

    route = decode_route(stored_route, ctx.in_features, ctx.route_shape, ctx.route_mode)
    grad = grad_output.reshape(rows, ctx.out_features)
    flat_route = route.reshape(rows, ctx.out_features)

    grad_x = None
    if need_x:
        grad_x = torch.zeros(
            rows,
            ctx.in_features,
            dtype=grad.dtype,
            device=grad.device,
        )
        grad_x.scatter_add_(1, flat_route, grad)
        grad_x = grad_x.reshape(ctx.input_shape)

    grad_weight = None
    if need_w:
        output_offsets = torch.arange(
            0,
            ctx.out_features * ctx.in_features,
            ctx.in_features,
            device=grad.device,
        ).view(1, -1)
        parameter_route = output_offsets + flat_route
        grad_weight = torch.zeros(
            ctx.out_features * ctx.in_features,
            dtype=grad.dtype,
            device=grad.device,
        )
        grad_weight.index_add_(0, parameter_route.reshape(-1), grad.reshape(-1))
        grad_weight = grad_weight.reshape(ctx.out_features, ctx.in_features)

    return grad_x, grad_weight


class TropicalLinearFn(torch.autograd.Function):
    """Tropical linear: y_j = min_i(W[j,i] + x[i]).

    Custom route-sufficient autograd storing only compact/packed winner routes.
    Gradient: dL/dx_i = sum_j (dL/dy_j * 1{i == argmin_i(W[j,:]+x[:])})
              dL/dW[j,i] = dL/dy_j * 1{i == argmin}
    """

    @staticmethod
    def forward(ctx, x, weight):
        mode = get_route_storage()
        out, stored = _dispatch_hard_tropical_linear_forward(
            x, weight, largest=False, mode=mode
        )
        in_features = weight.shape[1]
        maybe_record_route("min_plus", out.shape, in_features, stored, mode)
        ctx.save_for_backward(stored)
        ctx.input_shape = x.shape
        ctx.route_shape = out.shape
        ctx.route_mode = mode
        ctx.out_features, ctx.in_features = weight.shape
        ctx.rows = x.numel() // ctx.in_features
        return out

    @staticmethod
    def backward(ctx, grad_output):
        return _hard_tropical_linear_backward(ctx, grad_output)


tropical_linear = TropicalLinearFn.apply


# ---------------------------------------------------------------------------
# Soft-min relaxation
# ---------------------------------------------------------------------------


def tropical_softmin(z: torch.Tensor, tau: float = 1.0, dim: int = -1) -> torch.Tensor:
    """Differentiable relaxation of min using softmin.

    softmin(z, tau) = -tau * logsumexp(-z / tau)

    Approaches hard min as tau -> 0. ``tau`` must be finite and strictly
    positive; use :func:`tropical_linear` or ``Tensor.min`` at exactly zero.
    """
    tau = _validate_temperature(tau, allow_zero=False)
    return -tau * torch.logsumexp(-z / tau, dim=dim)


# ---------------------------------------------------------------------------
# Tropical matrix multiply
# ---------------------------------------------------------------------------


def tropical_matmul(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """Tropical matrix multiply: C[i,j] = min_k(A[i,k] + B[k,j]).

    A: (..., m, k), B: (..., k, n) -> C: (..., m, n)
    """
    # A[..., :, :, None] + B[..., None, :, :] -> (..., m, k, n)
    expanded = A.unsqueeze(-1) + B.unsqueeze(-3)
    return expanded.min(dim=-2).values


# ---------------------------------------------------------------------------
# Custom autograd: hard tropical dilation (max-plus)
# ---------------------------------------------------------------------------


class TropicalDilationFn(torch.autograd.Function):
    """Tropical dilation: y_j = max_i(W[j,i] + x[i]).

    Max-plus dual of TropicalLinearFn.  Stores only compact/packed winner routes
    so backward computes both input and weight gradients without activations.
    """

    @staticmethod
    def forward(ctx, x, weight):
        mode = get_route_storage()
        out, stored = _dispatch_hard_tropical_linear_forward(
            x, weight, largest=True, mode=mode
        )
        in_features = weight.shape[1]
        maybe_record_route("max_plus", out.shape, in_features, stored, mode)
        ctx.save_for_backward(stored)
        ctx.input_shape = x.shape
        ctx.route_shape = out.shape
        ctx.route_mode = mode
        ctx.out_features, ctx.in_features = weight.shape
        ctx.rows = x.numel() // ctx.in_features
        return out

    @staticmethod
    def backward(ctx, grad_output):
        return _hard_tropical_linear_backward(ctx, grad_output)


tropical_dilation = TropicalDilationFn.apply


# ---------------------------------------------------------------------------
# Soft-max relaxation (dual of soft-min)
# ---------------------------------------------------------------------------


def tropical_softmax(z: torch.Tensor, tau: float = 1.0, dim: int = -1) -> torch.Tensor:
    """Differentiable relaxation of max using softmax.

    softmax(z, tau) = tau * logsumexp(z / tau)

    Approaches hard max as tau -> 0. ``tau`` must be finite and strictly
    positive; use :func:`tropical_dilation` or ``Tensor.max`` at exactly zero.
    """
    tau = _validate_temperature(tau, allow_zero=False)
    return tau * torch.logsumexp(z / tau, dim=dim)


def stable_topk(
    values: torch.Tensor,
    k: int,
    *,
    largest: bool = True,
    dim: int = -1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select top-k values with lowest candidate indices winning exact ties.

    Stability is defined in the tensor's represented dtype: values that round
    to an exact tie retain ascending order along ``dim``. The returned values
    are gathered through the returned route so their autograd subgradient and
    the recorded route are identical.
    """

    if values.ndim == 0:
        raise ValueError("stable_topk requires a candidate dimension")
    if isinstance(k, bool) or not isinstance(k, int):
        raise TypeError(f"k must be an integer, got {type(k).__name__}")
    if isinstance(dim, bool) or not isinstance(dim, int):
        raise TypeError(f"dim must be an integer, got {type(dim).__name__}")
    if not -values.ndim <= dim < values.ndim:
        raise IndexError(
            f"dim {dim} is out of range for a tensor with {values.ndim} dimensions"
        )
    dim = dim % values.ndim
    candidates = values.shape[dim]
    if not 1 <= k <= candidates:
        raise ValueError(f"k must lie in [1, {candidates}], got {k}")
    order = torch.argsort(values, dim=dim, descending=largest, stable=True)
    route = order.narrow(dim, 0, k)
    return values.gather(dim, route), route


# ---------------------------------------------------------------------------
# Route-sufficient top-k additive linear, causal 1D morph conv, norm, dropout
# ---------------------------------------------------------------------------


def _first_extreme_last_dim(
    candidates: torch.Tensor,
    *,
    largest: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic lowest-index winner along the last dimension (Inductor-safe)."""
    best = candidates.amax(dim=-1) if largest else candidates.amin(dim=-1)
    size = candidates.shape[-1]
    positions = torch.arange(size, device=candidates.device)
    route = torch.where(
        (candidates == best.unsqueeze(-1)) | torch.isnan(candidates),
        positions,
        size,
    ).amin(dim=-1)
    return best, route


def _hard_topk_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    k: int,
    *,
    largest: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    rows, out_features, in_features = _validate_tropical_linear_inputs(x, weight)
    if isinstance(k, bool) or not isinstance(k, int) or not 1 <= k <= in_features:
        raise ValueError(f"k must lie in [1, {in_features}], got {k!r}")
    if bias is not None and bias.shape != (out_features,):
        raise ValueError(f"bias must have shape {(out_features,)}, got {tuple(bias.shape)}")
    output_shape = (*x.shape[:-1], out_features)
    route_shape = (*output_shape, k)
    if rows == 0 or out_features == 0:
        out = x.new_empty(output_shape)
        route = torch.empty(route_shape, dtype=torch.long, device=x.device)
        return out, route

    flat_x = x.reshape(rows, in_features)
    g_tau = get_gumbel_tau()
    g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
    g_seed = next_gumbel_op_seed() if g_tau > 0.0 else 0
    signed_tau = g_tau if largest else -g_tau
    chunk = min(
        out_features,
        max(1, _TROPICAL_LINEAR_CHUNK_ELEMS // max(1, rows * in_features)),
    )
    outputs, routes = [], []
    for start in range(0, out_features, chunk):
        stop = min(start + chunk, out_features)
        raw_expanded = flat_x[:, None, :] + weight[None, start:stop, :]
        expanded = raw_expanded
        if g_tau > 0.0:
            noise = philox_gumbel_3d(
                rows,
                stop - start,
                in_features,
                g_seed,
                op_tag=0,
                col_offset=start,
                device=x.device,
                dtype=x.dtype,
            )
            expanded = raw_expanded + signed_tau * noise
        selected, route = stable_topk(expanded, k, largest=largest, dim=-1)
        if g_tau > 0.0 and g_hard:
            selected = raw_expanded.gather(-1, route)
        out_tile = selected.sum(dim=-1)
        if bias is not None:
            out_tile = out_tile + bias[start:stop]
        outputs.append(out_tile)
        routes.append(route)
    out = outputs[0] if len(outputs) == 1 else torch.cat(outputs, dim=-1)
    route = routes[0] if len(routes) == 1 else torch.cat(routes, dim=-2)
    return out.reshape(output_shape), route.reshape(route_shape)


class TropicalTopKFn(torch.autograd.Function):
    """Route-sufficient top-k max-plus sum: y_j = sum_{i in topK}(x_i + W[j,i]) + b_j.

    Retains only the compact/packed ``(..., out_features, k)`` winner indices,
    never the 3-D ``(rows, out_features, in_features)`` candidate tensor.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, k):
        out, route = _hard_topk_forward(x, weight, bias, k, largest=True)
        mode = get_route_storage()
        in_features = weight.shape[1]
        stored = encode_route(route, in_features, mode)
        maybe_record_route("topk_max_plus", route.shape, in_features, stored, mode)
        ctx.save_for_backward(stored)
        ctx.input_shape = x.shape
        ctx.route_shape = route.shape
        ctx.route_mode = mode
        ctx.out_features, ctx.in_features = weight.shape
        ctx.rows = x.numel() // ctx.in_features
        ctx.k = k
        ctx.has_bias = bias is not None
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (stored_route,) = ctx.saved_tensors
        rows = ctx.rows
        out_features = ctx.out_features
        in_features = ctx.in_features
        k = ctx.k
        route = decode_route(stored_route, in_features, ctx.route_shape, ctx.route_mode)
        grad = grad_output.reshape(rows, out_features)
        flat_route = route.reshape(rows, out_features, k)
        routed_grad = grad.unsqueeze(-1).expand(rows, out_features, k)

        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.zeros(rows, in_features, dtype=grad.dtype, device=grad.device)
            grad_x.scatter_add_(1, flat_route.reshape(rows, out_features * k), routed_grad.reshape(rows, out_features * k))
            grad_x = grad_x.reshape(ctx.input_shape)

        grad_weight = None
        if ctx.needs_input_grad[1]:
            offsets = torch.arange(
                0, out_features * in_features, in_features, device=grad.device
            ).view(1, out_features, 1)
            param_route = offsets + flat_route
            grad_weight = torch.zeros(out_features * in_features, dtype=grad.dtype, device=grad.device)
            grad_weight.index_add_(0, param_route.reshape(-1), routed_grad.reshape(-1))
            grad_weight = grad_weight.reshape(out_features, in_features)

        grad_bias = grad.sum(dim=0) if (ctx.has_bias and ctx.needs_input_grad[2]) else None
        return grad_x, grad_weight, grad_bias, None


def tropical_topk(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    k: int = 4,
) -> torch.Tensor:
    """Route-sufficient top-k max-plus linear projection."""
    return TropicalTopKFn.apply(x, weight, bias, k)


class DepthwiseMorphConv1dFn(torch.autograd.Function):
    """Route-sufficient causal 1D morphological convolution (dilation / erosion).

    Retains only the compact/packed winning tap index per output position
    (1 byte/elem in ``compact`` or ``ceil(log2(G*K))`` bits in ``packed``),
    never the 4-D ``(B, C, L, K)`` sliding-window activation tensor.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, dilation, conv_mode, group_size):
        B, C, L = x.shape
        G = int(group_size)
        d = int(dilation)
        if conv_mode not in ("dilation", "erosion"):
            raise ValueError(f"mode must be 'dilation' or 'erosion', got {conv_mode!r}")
        largest = conv_mode == "dilation"
        if G == 1:
            K = weight.shape[1]
        else:
            if C % G != 0:
                raise ValueError(f"channels ({C}) must be divisible by group_size ({G})")
            K = weight.shape[1] // G
        taps = G * K
        r_mode = get_route_storage()
        g_tau = get_gumbel_tau()
        g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
        g_seed = next_gumbel_op_seed() if g_tau > 0.0 else 0

        cpp = _cpp_mod()
        if G == 1 and cpp.can_use_cpp_cpu(x, weight) and (bias is None or (bias.device == x.device and bias.dtype == x.dtype)):
            direct_dtype = compact_index_dtype(taps) if r_mode == "compact" else torch.int64
            y, raw_route = cpp.cpp_morph_conv1d_forward(
                x,
                weight,
                bias,
                dilation=d,
                largest=largest,
                route_dtype=direct_dtype,
                gumbel_tau=g_tau,
                gumbel_seed=g_seed,
                gumbel_hard_value=g_hard,
            )
            route_shape = (B, C, L)
            stored = encode_route(raw_route, taps, "packed") if r_mode == "packed" else raw_route
        else:
            pad = (K - 1) * d
            x_pad = torch.nn.functional.pad(x, (pad, 0))
            indices = (
                torch.arange(L, device=x.device).unsqueeze(1)
                + torch.arange(K - 1, -1, -1, device=x.device).unsqueeze(0) * d
            )
            windows = x_pad[:, :, indices]  # (B, C, L, K)
            signed_tau = g_tau if largest else -g_tau

            if G == 1:
                raw_combined = windows + weight.unsqueeze(0).unsqueeze(2)
                combined = raw_combined
                if g_tau > 0.0:
                    noise = philox_gumbel_3d(
                        B * C, L, K, g_seed, op_tag=1, device=x.device, dtype=x.dtype
                    ).reshape(B, C, L, K)
                    combined = raw_combined + signed_tau * noise
                y, route = _first_extreme_last_dim(combined, largest=largest)
                if g_tau > 0.0 and g_hard:
                    y = torch.where(
                        torch.isnan(y),
                        y,
                        raw_combined.gather(-1, route.unsqueeze(-1)).squeeze(-1),
                    )
                route_shape = (B, C, L)
            else:
                n_groups = C // G
                windows_grouped = (
                    windows.reshape(B, n_groups, G, L, K)
                    .permute(0, 1, 3, 2, 4)
                    .reshape(B, n_groups, L, taps)
                )
                raw_combined = windows_grouped + weight.unsqueeze(0).unsqueeze(2)
                combined = raw_combined
                if g_tau > 0.0:
                    noise = philox_gumbel_3d(
                        B * n_groups, L, taps, g_seed, op_tag=1, device=x.device, dtype=x.dtype
                    ).reshape(B, n_groups, L, taps)
                    combined = raw_combined + signed_tau * noise
                y_grp, route = _first_extreme_last_dim(combined, largest=largest)
                if g_tau > 0.0 and g_hard:
                    y_grp = torch.where(
                        torch.isnan(y_grp),
                        y_grp,
                        raw_combined.gather(-1, route.unsqueeze(-1)).squeeze(-1),
                    )
                route_shape = (B, n_groups, L)
                y = y_grp.unsqueeze(2).expand(-1, -1, G, -1).reshape(B, C, L)

            if bias is not None:
                y = y + bias.unsqueeze(0).unsqueeze(-1)
            stored = encode_route(route, taps, r_mode)

        maybe_record_route("morph_conv1d", route_shape, taps, stored, r_mode)
        ctx.save_for_backward(stored)
        ctx.x_shape = (B, C, L)
        ctx.route_shape = route_shape
        ctx.route_mode = r_mode
        ctx.params = (K, d, G, taps)
        ctx.has_bias = bias is not None
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (stored_route,) = ctx.saved_tensors
        B, C, L = ctx.x_shape
        K, d, G, taps = ctx.params
        need_x = ctx.needs_input_grad[0]
        need_w = ctx.needs_input_grad[1]
        grad_bias = (
            grad_output.sum(dim=(0, 2))
            if (ctx.has_bias and ctx.needs_input_grad[2])
            else None
        )

        cpp = _cpp_mod()
        if G == 1 and cpp.can_use_cpp_cpu(grad_output):
            route_for_cpp = (
                decode_route(stored_route, taps, ctx.route_shape, "packed")
                if ctx.route_mode == "packed"
                else stored_route
            )
            grad_x, grad_weight = cpp.cpp_morph_conv1d_backward(
                grad_output, route_for_cpp, K, dilation=d, need_x=need_x, need_w=need_w
            )
            return grad_x, grad_weight, grad_bias, None, None, None

        route = decode_route(stored_route, taps, ctx.route_shape, ctx.route_mode)
        zero = torch.zeros((), dtype=grad_output.dtype, device=grad_output.device)

        grad_x = None
        grad_weight = None
        if G == 1:
            if need_x:
                grad_x = torch.zeros(B, C, L, dtype=grad_output.dtype, device=grad_output.device)
            if need_w:
                grad_weight = torch.zeros(C, K, dtype=grad_output.dtype, device=grad_output.device)
            if need_x or need_w:
                for j in range(K):
                    contrib = torch.where(route == j, grad_output, zero)
                    if need_w:
                        grad_weight[:, j] = contrib.sum(dim=(0, 2))
                    if need_x and j * d < L:
                        grad_x[:, :, :L - j * d] += contrib[:, :, j * d:]
        else:
            n_groups = C // G
            g_grp = grad_output.reshape(B, n_groups, G, L).sum(dim=2)
            if need_x:
                gx_grp = torch.zeros(
                    B, n_groups, G, L, dtype=grad_output.dtype, device=grad_output.device
                )
            if need_w:
                grad_weight = torch.zeros(
                    n_groups, taps, dtype=grad_output.dtype, device=grad_output.device
                )
            if need_x or need_w:
                for s in range(taps):
                    ch = s // K
                    j = s % K
                    contrib = torch.where(route == s, g_grp, zero)
                    if need_w:
                        grad_weight[:, s] = contrib.sum(dim=(0, 2))
                    if need_x and j * d < L:
                        gx_grp[:, :, ch, :L - j * d] += contrib[:, :, j * d:]
            if need_x:
                grad_x = gx_grp.reshape(B, C, L)

        return grad_x, grad_weight, grad_bias, None, None, None


def depthwise_morph_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    dilation: int = 1,
    mode: str = "dilation",
    group_size: int = 1,
) -> torch.Tensor:
    """Route-sufficient causal 1D morphological convolution."""
    return DepthwiseMorphConv1dFn.apply(x, weight, bias, dilation, mode, group_size)


class TropicalLayerNormFn(torch.autograd.Function):
    """Route-sufficient power-of-two LayerNorm (retains only the 5-bit/int8 shift)."""

    @staticmethod
    def forward(ctx, x, beta, eps):
        c = x - x.mean(dim=-1, keepdim=True)
        with torch.no_grad():
            scale = c.abs().mean(dim=-1, keepdim=True).clamp_min(eps)
            shift_f = torch.round(torch.log2(scale)).clamp_(-8.0, 8.0)
            factor = torch.exp2(-shift_f)
            shift_int = shift_f.to(torch.int64)
        y = c * factor
        if beta is not None:
            y = y + beta

        mode = get_route_storage()
        stored = encode_signed_route(shift_int, -8, 8, mode)
        maybe_record_route("pow2_norm_shift", shift_int.shape, 17, stored, mode, value_offset=-8)
        ctx.save_for_backward(stored)
        ctx.shift_shape = shift_int.shape
        ctx.route_mode = mode
        ctx.has_beta = beta is not None
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (stored_shift,) = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            shift = decode_signed_route(stored_shift, -8, 8, ctx.shift_shape, ctx.route_mode)
            factor = torch.exp2(torch.round((-shift).to(grad_output.dtype)))
            grad_x = (grad_output - grad_output.mean(dim=-1, keepdim=True)) * factor
        grad_beta = None
        if ctx.has_beta and ctx.needs_input_grad[1]:
            reduce_dims = tuple(range(grad_output.ndim - 1))
            grad_beta = grad_output.sum(dim=reduce_dims) if reduce_dims else grad_output.clone()
        return grad_x, grad_beta, None


def tropical_layer_norm(
    x: torch.Tensor,
    beta: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Route-sufficient subtract-mean power-of-two normalization."""
    return TropicalLayerNormFn.apply(x, beta, eps)


class TropicalRMSNormFn(torch.autograd.Function):
    """Route-sufficient power-of-two RMSNorm (retains only the 5-bit/int8 shift)."""

    @staticmethod
    def forward(ctx, x, beta, eps):
        with torch.no_grad():
            scale = x.abs().mean(dim=-1, keepdim=True).clamp_min(eps)
            shift_f = torch.round(torch.log2(scale)).clamp_(-8.0, 8.0)
            factor = torch.exp2(-shift_f)
            shift_int = shift_f.to(torch.int64)
        y = x * factor
        if beta is not None:
            y = y + beta

        mode = get_route_storage()
        stored = encode_signed_route(shift_int, -8, 8, mode)
        maybe_record_route("pow2_norm_shift", shift_int.shape, 17, stored, mode, value_offset=-8)
        ctx.save_for_backward(stored)
        ctx.shift_shape = shift_int.shape
        ctx.route_mode = mode
        ctx.has_beta = beta is not None
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (stored_shift,) = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            shift = decode_signed_route(stored_shift, -8, 8, ctx.shift_shape, ctx.route_mode)
            factor = torch.exp2(torch.round((-shift).to(grad_output.dtype)))
            grad_x = grad_output * factor
        grad_beta = None
        if ctx.has_beta and ctx.needs_input_grad[1]:
            reduce_dims = tuple(range(grad_output.ndim - 1))
            grad_beta = grad_output.sum(dim=reduce_dims) if reduce_dims else grad_output.clone()
        return grad_x, grad_beta, None


def tropical_rms_norm(
    x: torch.Tensor,
    beta: torch.Tensor | None = None,
    eps: float = 1e-5,
) -> torch.Tensor:
    """Route-sufficient power-of-two mean-absolute rescale normalization."""
    return TropicalRMSNormFn.apply(x, beta, eps)


class TropicalDropoutFn(torch.autograd.Function):
    """Route-sufficient ``{0, 1}`` dropout gate (retains bool or 1-bit packed mask)."""

    @staticmethod
    def forward(ctx, x, p):
        gate = torch.rand_like(x) >= p
        y = x * gate.to(x.dtype)
        mode = get_route_storage()
        if mode == "packed":
            stored = encode_route(gate.to(torch.int64), 2, "packed")
        elif mode == "compact":
            stored = gate
        else:
            stored = gate.to(torch.int64)
        maybe_record_route("drop_gate", x.shape, 2, stored, mode)
        ctx.save_for_backward(stored)
        ctx.gate_shape = x.shape
        ctx.route_mode = mode
        return y

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        if ctx.route_mode == "packed":
            gate = decode_route(stored, 2, ctx.gate_shape, "packed") != 0
        elif ctx.route_mode == "compact":
            gate = stored
        else:
            gate = stored != 0
        return grad_output * gate.to(grad_output.dtype), None


def tropical_dropout(x: torch.Tensor, p: float = 0.5, training: bool = True) -> torch.Tensor:
    """Route-sufficient closure-clean dropout without ``1/(1-p)`` rescaling."""
    if not training or p == 0.0:
        return x
    return TropicalDropoutFn.apply(x, float(p))


# ---------------------------------------------------------------------------
# Tropical attention primitives
# ---------------------------------------------------------------------------
#
# Two stateless ops that compose into a non-degenerate tropical attention:
#   scores = tropical_dot_product(Q, K)           # max_d (Q + K)
#   out    = tropical_value_pull(V, scores)       # per-dim max_j (V + scores)
#
# Q, K, V carry interaction information through the d-dim argmax (preserves Q-K
# coupling) and the j-dim argmax (per-output-dim key selection).
#
# Soft (tau > 0) variants apply tropical_softmax (logsumexp) and rely on
# standard autograd; hard variants use custom autograd that routes gradients
# only through the argmax positions — the FPGA-mappable form.


class TropicalDotProductFn(torch.autograd.Function):
    """Hard tropical inner product: scores[..., i, j] = max_d(Q[..., i, d] + K[..., j, d]).

    Q: (..., L_q, D), K: (..., L_k, D) -> scores: (..., L_q, L_k).

    Backward routes gradient only through the d-argmax: for each (i, j),
    grad_score flows to Q[..., i, d*] and K[..., j, d*] where d* = argmax.
    """

    @staticmethod
    def forward(ctx, Q, K):
        # expanded[..., i, j, d] = Q[..., i, d] + K[..., j, d]
        raw_expanded = Q.unsqueeze(-2) + K.unsqueeze(-3)  # (..., L_q, L_k, D)
        expanded = raw_expanded
        g_tau = get_gumbel_tau()
        g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
        if g_tau > 0.0:
            expanded = raw_expanded + g_tau * sample_centered_gumbel(
                tuple(expanded.shape), next_gumbel_op_seed(), device=Q.device, dtype=Q.dtype
            )
        scores, indices = expanded.max(dim=-1)         # (..., L_q, L_k)
        if g_tau > 0.0 and g_hard:
            scores = raw_expanded.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        mode = get_route_storage()
        dim_d = Q.shape[-1]
        stored = encode_route(indices, dim_d, mode)
        maybe_record_route("dot_product", scores.shape, dim_d, stored, mode)
        ctx.save_for_backward(stored)
        ctx.q_shape = Q.shape
        ctx.k_shape = K.shape
        ctx.route_shape = scores.shape
        ctx.route_mode = mode
        return scores

    @staticmethod
    def backward(ctx, grad_scores):
        (stored,) = ctx.saved_tensors
        indices = decode_route(stored, ctx.q_shape[-1], ctx.route_shape, ctx.route_mode)

        grad_Q = torch.zeros(ctx.q_shape, device=grad_scores.device, dtype=grad_scores.dtype)
        grad_Q.scatter_add_(-1, indices, grad_scores)

        grad_K = torch.zeros(ctx.k_shape, device=grad_scores.device, dtype=grad_scores.dtype)
        grad_K.scatter_add_(-1, indices.transpose(-2, -1), grad_scores.transpose(-2, -1))

        return grad_Q, grad_K


tropical_dot_product = TropicalDotProductFn.apply


def tropical_softmax_dot_product(Q: torch.Tensor, K: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Soft tropical inner product: dense gradient version, approaches hard as tau -> 0.

    scores[..., i, j] = tau * logsumexp((Q[..., i, d] + K[..., j, d]) / tau, dim=d)
    """
    expanded = Q.unsqueeze(-2) + K.unsqueeze(-3)  # (..., L_q, L_k, D)
    return tropical_softmax(expanded, tau=tau, dim=-1)


# ---------------------------------------------------------------------------
# Variant (c): L_infinity distance scoring (genuinely symmetric in Q and K).
#
# scores[i, j] = -max_d |Q[i, d] - K[j, d]|
#
# The dot-product variant `max_d(Q+K)` is mathematically non-degenerate but
# K-dominated in practice — the K with the single largest coordinate wins
# for almost any Q. The L_inf distance is symmetric: high score (near zero)
# only when Q ~ K dimension-by-dimension. abs(x) = max(x, -x) is tropical
# (negation + comparison), so closure is preserved.
# ---------------------------------------------------------------------------


class TropicalLInfScoreFn(torch.autograd.Function):
    """Hard L_inf-distance scoring: scores[i, j] = -max_d |Q[i, d] - K[j, d]|.

    Backward routes gradient through the (d-argmax, sign) winner.
    """

    @staticmethod
    def forward(ctx, Q, K):
        diff = Q.unsqueeze(-2) - K.unsqueeze(-3)         # (..., L_q, L_k, D)
        raw_abs = diff.abs()
        abs_diff = raw_abs
        g_tau = get_gumbel_tau()
        g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
        if g_tau > 0.0:
            abs_diff = raw_abs + g_tau * sample_centered_gumbel(
                tuple(abs_diff.shape), next_gumbel_op_seed(), device=Q.device, dtype=Q.dtype
            )
        max_abs, indices = abs_diff.max(dim=-1)          # (..., L_q, L_k)
        if g_tau > 0.0 and g_hard:
            max_abs = raw_abs.gather(-1, indices.unsqueeze(-1)).squeeze(-1)
        # Sign of the winning diff: +1 if Q > K at d*, else -1.
        gathered = torch.gather(diff, -1, indices.unsqueeze(-1)).squeeze(-1)
        sign = torch.sign(gathered).to(torch.int64)
        mode = get_route_storage()
        dim_d = Q.shape[-1]
        stored_idx = encode_route(indices, dim_d, mode)
        stored_sign = encode_signed_route(sign, -1, 1, mode)
        maybe_record_route("l_inf_index", max_abs.shape, dim_d, stored_idx, mode)
        maybe_record_route("l_inf_sign", max_abs.shape, 3, stored_sign, mode, value_offset=-1)
        ctx.save_for_backward(stored_idx, stored_sign)
        ctx.q_shape = Q.shape
        ctx.k_shape = K.shape
        ctx.route_shape = max_abs.shape
        ctx.route_mode = mode
        return -max_abs

    @staticmethod
    def backward(ctx, grad_scores):
        # d/dQ[i, d*] of -|Q[i,d*] - K[j,d*]| = -sign(Q-K) at d*.
        # d/dK[j, d*] of -|Q[i,d*] - K[j,d*]| =  sign(Q-K) at d*.
        stored_idx, stored_sign = ctx.saved_tensors
        indices = decode_route(stored_idx, ctx.q_shape[-1], ctx.route_shape, ctx.route_mode)
        sign_int = decode_signed_route(stored_sign, -1, 1, ctx.route_shape, ctx.route_mode)
        sign = torch.sign(sign_int.to(grad_scores.dtype))

        grad_Q = torch.zeros(ctx.q_shape, device=grad_scores.device, dtype=grad_scores.dtype)
        grad_Q.scatter_add_(-1, indices, -grad_scores * sign)

        grad_K = torch.zeros(ctx.k_shape, device=grad_scores.device, dtype=grad_scores.dtype)
        grad_K.scatter_add_(-1,
                             indices.transpose(-2, -1),
                             (grad_scores * sign).transpose(-2, -1))
        return grad_Q, grad_K


tropical_l_inf_score = TropicalLInfScoreFn.apply


def tropical_softmax_l_inf_score(Q: torch.Tensor, K: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Soft (dense-gradient) L_inf scoring: -tau * logsumexp(|Q-K|/tau, dim=d).

    Approaches the hard L_inf score as tau -> 0.
    """
    abs_diff = (Q.unsqueeze(-2) - K.unsqueeze(-3)).abs()  # (..., L_q, L_k, D)
    return -tropical_softmax(abs_diff, tau=tau, dim=-1)


# ---------------------------------------------------------------------------
# Variant (d): Hilbert / tropical projective metric scoring.
#
# From "Tropical Attention: Neural Algorithmic Reasoning for Combinatorial
# Algorithms" (Hashemi et al., NeurIPS 2025; github.com/Baran-phys/Tropical-Attention).
# The tropical (Hilbert projective) distance between Q_i and K_j is the *range* of
# their coordinate-wise difference:
#
#   d_trop(Q_i, K_j) = max_d (Q_i[d] - K_j[d]) - min_d (Q_i[d] - K_j[d])
#   score[i, j]      = - d_trop(Q_i, K_j)
#
# Unlike the dot-product variant (K-dominated) and the L_inf variant, this is
# *projective*: adding any constant to Q_i or K_j leaves the difference range
# unchanged, so the metric is translation/scale-invariant and preserves sharp
# polyhedral decision boundaries (the property that makes tropical attention
# strong on combinatorial/algorithmic reasoning). Multiplier-free: subtract,
# max, min only. abs(x)=max(x,-x) so the L_inf variant is a special case;
# the Hilbert range is the genuinely projective one.
# ---------------------------------------------------------------------------


class TropicalHilbertScoreFn(torch.autograd.Function):
    """Hard Hilbert/projective tropical scoring: score[i,j] = -(max_d - min_d)(Q_i - K_j).

    Backward routes gradient through the per-(i,j) argmax_d and argmin_d winners
    (a 2-index sparse scatter), like the L_inf variant but with both extremes.
    """

    @staticmethod
    def forward(ctx, Q, K):
        diff = Q.unsqueeze(-2) - K.unsqueeze(-3)          # (..., L_q, L_k, D)
        g_tau = get_gumbel_tau()
        g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
        if g_tau > 0.0:
            diff_max = diff + g_tau * sample_centered_gumbel(
                tuple(diff.shape), next_gumbel_op_seed(), device=Q.device, dtype=Q.dtype
            )
            diff_min = diff - g_tau * sample_centered_gumbel(
                tuple(diff.shape), next_gumbel_op_seed(), device=Q.device, dtype=Q.dtype
            )
            max_diff, amax = diff_max.max(dim=-1)
            min_diff, amin = diff_min.min(dim=-1)
            if g_hard:
                max_diff = diff.gather(-1, amax.unsqueeze(-1)).squeeze(-1)
                min_diff = diff.gather(-1, amin.unsqueeze(-1)).squeeze(-1)
        else:
            max_diff, amax = diff.max(dim=-1)             # (..., L_q, L_k)
            min_diff, amin = diff.min(dim=-1)
        mode = get_route_storage()
        dim_d = Q.shape[-1]
        stored_max = encode_route(amax, dim_d, mode)
        stored_min = encode_route(amin, dim_d, mode)
        maybe_record_route("hilbert_amax", amax.shape, dim_d, stored_max, mode)
        maybe_record_route("hilbert_amin", amin.shape, dim_d, stored_min, mode)
        ctx.save_for_backward(stored_max, stored_min)
        ctx.q_shape = Q.shape
        ctx.k_shape = K.shape
        ctx.route_shape = amax.shape
        ctx.route_mode = mode
        return min_diff - max_diff                        # = -(max - min)

    @staticmethod
    def backward(ctx, grad_scores):
        stored_max, stored_min = ctx.saved_tensors
        amax = decode_route(stored_max, ctx.q_shape[-1], ctx.route_shape, ctx.route_mode)
        amin = decode_route(stored_min, ctx.q_shape[-1], ctx.route_shape, ctx.route_mode)
        g = grad_scores
        # d(score)/dQ: +g at argmin_d, -g at argmax_d (diff = Q - K, dQ = +1).
        grad_Q = torch.zeros(ctx.q_shape, device=g.device, dtype=g.dtype)
        grad_Q.scatter_add_(-1, amin, g)
        grad_Q.scatter_add_(-1, amax, -g)
        # d(score)/dK: -g at argmin_d, +g at argmax_d (dK = -1).
        grad_K = torch.zeros(ctx.k_shape, device=g.device, dtype=g.dtype)
        grad_K.scatter_add_(-1, amin.transpose(-2, -1), (-g).transpose(-2, -1))
        grad_K.scatter_add_(-1, amax.transpose(-2, -1), g.transpose(-2, -1))
        return grad_Q, grad_K


tropical_hilbert_score = TropicalHilbertScoreFn.apply


def tropical_softmax_hilbert_score(Q: torch.Tensor, K: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Soft (dense-gradient) Hilbert scoring; approaches the hard projective metric as tau -> 0.

    score[i,j] = -tau*logsumexp(diff/tau, d) - tau*logsumexp(-diff/tau, d)
               = softmin_d(diff) - softmax_d(diff)   (-> min - max as tau -> 0)
    """
    diff = Q.unsqueeze(-2) - K.unsqueeze(-3)              # (..., L_q, L_k, D)
    return tropical_softmin(diff, tau=tau, dim=-1) - tropical_softmax(diff, tau=tau, dim=-1)


def tropical_asym_score(Q: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """Asymmetric tropical (one-sided projective) score (Hashemi et al., 2025).

    score[i,j] = -(sum_d(Q_i - K_j) - D * min_d(Q_i - K_j)) = -sum_d(diff - min_d diff).

    The one-sided variant of the Hilbert metric: it measures how far each
    coordinate is above the per-pair minimum. Translation-invariant in Q
    (subtracting the row min), multiplier-free (subtract, min, sum). Standard
    autograd through min/sum suffices.
    """
    diff = Q.unsqueeze(-2) - K.unsqueeze(-3)              # (..., L_q, L_k, D)
    return -(diff - diff.min(dim=-1, keepdim=True).values).sum(dim=-1)


def tropical_softmax_asym_score(Q: torch.Tensor, K: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Soft asymmetric score: uses softmin for the per-pair minimum (-> hard as tau->0)."""
    diff = Q.unsqueeze(-2) - K.unsqueeze(-3)
    m = tropical_softmin(diff, tau=tau, dim=-1).unsqueeze(-1)
    return -(diff - m).sum(dim=-1)


# ---------------------------------------------------------------------------
# l1 / AdderNet-style distance projection (multiply-free; |x| = max(x,-x))
# ---------------------------------------------------------------------------
#
# AdderNet (Chen et al., 2020) replaces the matmul with a negative l1 distance,
# y_o = -sum_i |x_i - W[o,i]|, using only subtraction, abs, and addition -- a
# multiply-free op adjacent to the tropical family (abs(x) = max(x, -x) is
# tropical). Included so TikiTorch spans the multiply-free taxonomy and offers a
# strong baseline; assert_closed-clean.


def adder_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """AdderNet l1 layer: y[..., o] = -sum_i |x[..., i] - weight[o, i]|.

    ``x: (..., in)``, ``weight: (out, in)`` -> ``(..., out)``. Multiply-free.
    """
    return -(x.unsqueeze(-2) - weight).abs().sum(dim=-1)


# ---------------------------------------------------------------------------
# l1 attention SCORE: scores[i, j] = -sum_d |Q[i, d] - K[j, d]|  (sum over ALL
# dims, the AdderNet/many-to-many analogue of the dot product). Multiplier-free
# (subtract, abs=max(x,-x), sum). UNLIKE the l_inf score (-max_d|.|, one-dim,
# sparse gradient) this accumulates over every dimension, so its gradient is
# DENSE -- measured to be the most robust multiplier-free score for content
# routing (induction probe, 2026-06-16: l1 matches dot attention at the ceiling).
# Already smooth (sum, not max), so there is no separate soft relaxation: the
# hard score IS dense-gradient. Pairs with the argmax-GATHER aggregation.
# ---------------------------------------------------------------------------


def tropical_l1_score(Q: torch.Tensor, K: torch.Tensor) -> torch.Tensor:
    """l1-distance attention score: ``scores[..., i, j] = -sum_d |Q[i,d] - K[j,d]|``.

    ``Q: (..., L_q, D)``, ``K: (..., L_k, D)`` -> ``(..., L_q, L_k)``. Multiply-free
    (subtract + abs + sum); dense gradient over all D dims (cf. the one-dim l_inf).
    """
    return -(Q.unsqueeze(-2) - K.unsqueeze(-3)).abs().sum(dim=-1)


class TropicalValuePullFn(torch.autograd.Function):
    """Hard tropical value pull: out[..., i, d] = max_j(V[..., j, d] + scores[..., i, j]).

    V: (..., L_v, D), scores: (..., L_q, L_v) -> out: (..., L_q, D).

    Per-dim aggregation: each output dimension picks its own argmax_j.
    Backward routes gradient only through that j*: grad_out[..., i, d] flows
    to V[..., j*, d] and scores[..., i, j*].
    """

    @staticmethod
    def forward(ctx, V, scores):
        # expanded[..., i, j, d] = V[..., j, d] + scores[..., i, j]
        raw_expanded = V.unsqueeze(-3) + scores.unsqueeze(-1)  # (..., L_q, L_v, D)
        expanded = raw_expanded
        g_tau = get_gumbel_tau()
        g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
        if g_tau > 0.0:
            expanded = raw_expanded + g_tau * sample_centered_gumbel(
                tuple(expanded.shape), next_gumbel_op_seed(), device=V.device, dtype=V.dtype
            )
        out, indices = expanded.max(dim=-2)                 # (..., L_q, D)
        if g_tau > 0.0 and g_hard:
            out = raw_expanded.gather(-2, indices.unsqueeze(-2)).squeeze(-2)
        mode = get_route_storage()
        lv = V.shape[-2]
        stored = encode_route(indices, lv, mode)
        maybe_record_route("value_pull", out.shape, lv, stored, mode)
        ctx.save_for_backward(stored)
        ctx.v_shape = V.shape
        ctx.scores_shape = scores.shape
        ctx.route_shape = out.shape
        ctx.route_mode = mode
        return out

    @staticmethod
    def backward(ctx, grad_out):
        (stored,) = ctx.saved_tensors
        indices = decode_route(stored, ctx.v_shape[-2], ctx.route_shape, ctx.route_mode)

        # grad_V[..., j*, d] += grad_out[..., i, d] where j* = indices[..., i, d]
        grad_V = torch.zeros(ctx.v_shape, device=grad_out.device, dtype=grad_out.dtype)
        grad_V.scatter_add_(-2, indices, grad_out)

        # grad_scores[..., i, j*] += grad_out[..., i, d] where j* = indices[..., i, d]
        grad_scores = torch.zeros(ctx.scores_shape, device=grad_out.device, dtype=grad_out.dtype)
        grad_scores.scatter_add_(-1, indices, grad_out)

        return grad_V, grad_scores


tropical_value_pull = TropicalValuePullFn.apply


def tropical_softmax_value_pull(V: torch.Tensor, scores: torch.Tensor, tau: float = 1.0) -> torch.Tensor:
    """Soft tropical value pull: dense gradient version, approaches hard as tau -> 0.

    out[..., i, d] = tau * logsumexp((V[..., j, d] + scores[..., i, j]) / tau, dim=j)
    """
    expanded = V.unsqueeze(-3) + scores.unsqueeze(-1)  # (..., L_q, L_v, D)
    return tropical_softmax(expanded, tau=tau, dim=-2)


# --- MIN-plus (erosion) value pull: the (min,+) twin of the max-plus pull ------
# Min-plus DPs (shortest path, min-coin-change, ...) aggregate keys by MIN, not
# MAX: out[i,d] = min_j (V[j,d] + scores[i,j]). We get it for free from the
# validated max-plus autograd via min_j x = -max_j(-x), so gradient routing,
# masking (-inf), and ties are identical and already gradchecked. Negation is a
# sign flip (aten.neg) -- still add/compare only, so closure is preserved.

def tropical_value_pull_min(V: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Hard min-plus value pull: ``out[..., i, d] = min_j (V[..., j, d] + scores[..., i, j])``."""
    return -tropical_value_pull(-V, -scores)


def tropical_softmax_value_pull_min(V: torch.Tensor, scores: torch.Tensor,
                                    tau: float = 1.0) -> torch.Tensor:
    """Soft min-plus value pull; approaches the hard min as ``tau -> 0``."""
    return -tropical_softmax_value_pull(-V, -scores, tau=tau)


# --- argmax-GATHER aggregation: the deploy-pure limit of softmax ATTENTION -----
# This is DIFFERENT from tropical_value_pull (the max-plus matmul, which picks a
# separate argmax_j PER output dim d -> a per-dimension mixture / "chimera").
# Gather picks ONE key j* per query (shared across all dims) and copies its whole
# value vector -- i.e. "attend to one position, copy it", the genuine tau->0 hard
# limit of softmax(scores)@V. Measured (induction probe, 2026-06-16): the max-plus
# matmul collapses a soft-trained attention to chance, while argmax-gather is
# LOSSLESS (soft acc == gather acc == softmax ceiling). So gather is the correct
# multiplier-free deploy op for content routing; the matmul is a different operator.
#
#   train (tau>0): out = softmax(scores/tau) @ V   (dense gradient; the @V is the
#                  only train-time multiply -- deleted at deploy, north-star OK)
#   deploy (tau=0): out[..., i, :] = V[..., argmax_j scores[..., i, j], :]
#                  (argmax + gather: ZERO multiply)

def tropical_value_gather(V: torch.Tensor, scores: torch.Tensor) -> torch.Tensor:
    """Hard argmax-gather: ``out[..., i, :] = V[..., argmax_j scores[..., i, j], :]``.

    ``V: (..., L_v, D)``, ``scores: (..., L_q, L_v)`` -> ``(..., L_q, D)``. One key
    per query (shared across dims). Multiply-free (argmax + gather). The grad w.r.t.
    scores is zero (argmax non-differentiable) -- train via the soft variant.
    """
    jstar = scores.argmax(dim=-1)                                  # (..., L_q)
    idx = jstar.unsqueeze(-1).expand(*jstar.shape, V.shape[-1])    # (..., L_q, D)
    return torch.gather(V, -2, idx)


def tropical_softmax_value_gather(V: torch.Tensor, scores: torch.Tensor,
                                  tau: float = 1.0) -> torch.Tensor:
    """Soft attention readout (train-time relaxation of :func:`tropical_value_gather`):
    ``out[..., i, :] = sum_j softmax(scores[..., i, :] / tau)[j] * V[..., j, :]``.

    Convex combination with weights SHARED across output dims (unlike the per-dim
    softmax value pull). As ``tau -> 0`` the softmax -> one-hot at ``argmax_j`` so
    this -> :func:`tropical_value_gather`. Contains a multiply (weights @ V): a
    training-only relaxation, removed at deploy.
    """
    tau = _validate_temperature(tau, allow_zero=False)
    w = torch.softmax(scores / tau, dim=-1)                        # (..., L_q, L_v)
    return torch.einsum("...ij,...jd->...id", w, V)


# ---------------------------------------------------------------------------
# Top-k softened value pull (hard, multiplier-free; an alternative to tau>0)
# ---------------------------------------------------------------------------
#
# The hard value pull (k=1) routes each output (i, d) through a SINGLE key j*,
# so the backward is a one-index scatter. That single-winner sparsity is part of
# the hard-tropical accuracy cost. Top-k softening averages the k largest keys
# per (i, d), so the gradient flows to k keys instead of one -- a DENSER gradient
# with a DENSER gradient (the k>1 mean introduces a divide by the data-dependent
# winner count under masking -- see the note in TropicalValuePullTopKFn -- but the
# reduction itself is add/compare; for a strictly multiply-free hard path use k=1)
# while staying add/compare for the reduction (no logsumexp, unlike the
# tau>0 soft path). Whether this *helps* accuracy is an empirical, task-dependent
# question (it can hurt: it shifts the forward toward an average), so treat it as
# an ablation knob, not a guaranteed lift.


class TropicalValuePullTopKFn(torch.autograd.Function):
    """Top-k tropical value pull: mean of the k largest keys per (query, dim).

    ``out[..., i, d] = mean over the k largest j of (V[..., j, d] + scores[..., i, j])``.

    Ties resolve to the lower key index (stable descending sort), matching the
    silicon kernel's serial first-wins scan. Non-finite entries (e.g. a causal
    ``-inf`` mask, or fewer than k valid keys) are excluded from both the average
    and the gradient. ``k == 1`` reduces exactly to :func:`tropical_value_pull`.

    Backward routes ``grad_out / (#finite winners)`` to each finite winner,
    accumulating with ``scatter_add_`` across BOTH the k ranks and the output
    dims ``d`` (a key that wins for several dims sums their contributions).
    """

    @staticmethod
    def forward(ctx, V, scores, k):
        Lv = V.shape[-2]
        kk = max(1, min(int(k), Lv))
        expanded = V.unsqueeze(-3) + scores.unsqueeze(-1)          # (...,Lq,Lv,D)
        order = torch.argsort(expanded, dim=-2, descending=True, stable=True)
        topidx = order.narrow(-2, 0, kk)                          # (...,Lq,kk,D)
        topvals = torch.gather(expanded, -2, topidx)              # (...,Lq,kk,D)
        finite = torch.isfinite(topvals)
        any_finite = finite.any(dim=-2)                          # (...,Lq,D)
        cnt = finite.sum(dim=-2).clamp(min=1)                     # (...,Lq,D)
        out = torch.where(finite, topvals, torch.zeros_like(topvals)).sum(dim=-2) / cnt
        # A7: a fully-masked row (no finite key) must propagate -inf, like the
        # hard/soft value pulls -- not a deceptively-valid 0.0.
        out = torch.where(any_finite, out, torch.full_like(out, float("-inf")))
        ctx.save_for_backward(topidx, finite, cnt)
        ctx.v_shape = V.shape
        ctx.scores_shape = scores.shape
        return out

    @staticmethod
    def backward(ctx, grad_out):
        topidx, finite, cnt = ctx.saved_tensors                  # topidx (...,Lq,kk,D)
        g = (grad_out / cnt).unsqueeze(-2)                        # (...,Lq,1,D)
        g_full = torch.where(finite, g.expand(finite.shape),
                             torch.zeros((), dtype=grad_out.dtype, device=grad_out.device))

        # grad_V (...,Lv,D): scatter over keys (dim=-2), flattening (Lq, kk) -> M,
        # so contributions accumulate across queries i AND the k ranks.
        D = topidx.shape[-1]
        idx_v = topidx.reshape(*topidx.shape[:-3], -1, D)
        src_v = g_full.reshape(*g_full.shape[:-3], -1, D)
        grad_V = torch.zeros(ctx.v_shape, dtype=grad_out.dtype, device=grad_out.device)
        grad_V.scatter_add_(-2, idx_v, src_v)

        # grad_scores (...,Lq,Lv): scatter over keys (dim=-1), flattening (kk, D)
        # so contributions accumulate across the k ranks AND the output dims d.
        idx_s = topidx.reshape(*topidx.shape[:-2], -1)
        src_s = g_full.reshape(*g_full.shape[:-2], -1)
        grad_scores = torch.zeros(ctx.scores_shape, dtype=grad_out.dtype, device=grad_out.device)
        grad_scores.scatter_add_(-1, idx_s, src_s)

        return grad_V, grad_scores, None


def tropical_value_pull_topk(V: torch.Tensor, scores: torch.Tensor, k: int = 2) -> torch.Tensor:
    """Top-k softened tropical value pull (see :class:`TropicalValuePullTopKFn`)."""
    return TropicalValuePullTopKFn.apply(V, scores, k)


# ---------------------------------------------------------------------------
# Iterative-argmax (winner-exclusion) top-k value pull  — STRICTLY closed
# ---------------------------------------------------------------------------
#
# "Iterative argmax, leaving out the last winner k times": pick the best key,
# exclude it, pick the next, ... k times, then COMBINE BY SUM (with an optional
# learnable per-rank additive offset). Unlike the mean-combine top-k above, the
# sum has NO data-dependent divide, so the hard path is add/compare only -- a
# strictly multiplier-free, FPGA-mappable selective attention that gives denser
# gradients than top-1 argmax and matches the silicon serial-comparator scan.
# k == 1 reduces exactly to tropical_value_pull (the single argmax = sum of top-1).


class TropicalValuePullIterTopKFn(torch.autograd.Function):
    """Iterative-argmax top-k value pull, combined by SUM (multiplier-free).

    ``out[..., i, d] = sum over the k largest j of (V[..., j, d] + scores[..., i, j] + b_r)``
    where ``b_r`` is an optional additive per-rank bias (``b_0`` typically 0). The
    sum-combine keeps lower ranks contributing (a plain max over the top-k would
    degenerate to top-1). Non-finite entries (causal ``-inf`` mask / fewer than k
    valid keys) are excluded; a fully-masked row yields ``-inf``. Backward routes
    ``grad_out`` UNSCALED (coefficient 1) to each winner of ``V`` and ``scores``,
    and sums it per rank into ``rank_bias`` -- all add/scatter, no divide.
    """

    @staticmethod
    def forward(ctx, V, scores, k, rank_bias):
        Lv = V.shape[-2]
        kk = max(1, min(int(k), Lv))
        raw_expanded = V.unsqueeze(-3) + scores.unsqueeze(-1)          # (...,Lq,Lv,D)
        expanded = raw_expanded
        g_tau = get_gumbel_tau()
        g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
        if g_tau > 0.0:
            expanded = raw_expanded + g_tau * sample_centered_gumbel(
                tuple(expanded.shape), next_gumbel_op_seed(), device=V.device, dtype=V.dtype
            )
        order = torch.argsort(expanded, dim=-2, descending=True, stable=True)
        topidx = order.narrow(-2, 0, kk)                          # (...,Lq,kk,D)
        topvals = torch.gather(raw_expanded if (g_tau > 0.0 and g_hard) else expanded, -2, topidx)
        finite = torch.isfinite(topvals)
        contrib = topvals
        if rank_bias is not None:
            # Lv can clip kk below k (e.g. a 1-token generation prompt); only the
            # first kk rank biases participate.
            rb = rank_bias[:kk].reshape(*([1] * (topvals.dim() - 2)), kk, 1)
            contrib = contrib + rb
        contrib = torch.where(finite, contrib, torch.zeros_like(contrib))
        out = contrib.sum(dim=-2)                                 # SUM-combine, no divide
        any_finite = finite.any(dim=-2)
        out = torch.where(any_finite, out, torch.full_like(out, float("-inf")))
        mode = get_route_storage()
        stored_idx = encode_route(topidx, Lv, mode)
        maybe_record_route("value_pull_iter_topk", topidx.shape, Lv, stored_idx, mode)
        ctx.save_for_backward(stored_idx, finite)
        ctx.v_shape = V.shape
        ctx.scores_shape = scores.shape
        ctx.route_shape = topidx.shape
        ctx.route_mode = mode
        ctx.has_bias = rank_bias is not None
        ctx.bias_len = rank_bias.shape[0] if rank_bias is not None else 0
        ctx.kk = kk
        return out

    @staticmethod
    def backward(ctx, grad_out):
        stored_idx, finite = ctx.saved_tensors
        topidx = decode_route(stored_idx, ctx.v_shape[-2], ctx.route_shape, ctx.route_mode)
        g = grad_out.unsqueeze(-2)                                # (...,Lq,1,D)
        g_full = torch.where(finite, g.expand(finite.shape),
                             torch.zeros((), dtype=grad_out.dtype, device=grad_out.device))
        D = topidx.shape[-1]
        # grad_V (...,Lv,D): scatter grad to each winner key, accumulate over (i, rank).
        idx_v = topidx.reshape(*topidx.shape[:-3], -1, D)
        src_v = g_full.reshape(*g_full.shape[:-3], -1, D)
        grad_V = torch.zeros(ctx.v_shape, dtype=grad_out.dtype, device=grad_out.device)
        grad_V.scatter_add_(-2, idx_v, src_v)
        # grad_scores (...,Lq,Lv): accumulate over (rank, dim d).
        idx_s = topidx.reshape(*topidx.shape[:-2], -1)
        src_s = g_full.reshape(*g_full.shape[:-2], -1)
        grad_scores = torch.zeros(ctx.scores_shape, dtype=grad_out.dtype, device=grad_out.device)
        grad_scores.scatter_add_(-1, idx_s, src_s)
        # grad_rank_bias (kk,): sum grad over everything but the rank dim (-2).
        grad_bias = None
        if ctx.has_bias:
            reduce_dims = tuple(d for d in range(g_full.dim()) if d != g_full.dim() - 2)
            grad_bias = g_full.sum(dim=reduce_dims)
            if grad_bias.shape[0] < ctx.bias_len:   # kk was clipped by Lv < k
                grad_bias = torch.cat(
                    [grad_bias, grad_bias.new_zeros(ctx.bias_len - grad_bias.shape[0])])
        return grad_V, grad_scores, None, grad_bias


def tropical_value_pull_iter_topk(V: torch.Tensor, scores: torch.Tensor, k: int = 2,
                                  rank_bias: torch.Tensor = None) -> torch.Tensor:
    """Iterative-argmax winner-exclusion top-k value pull, SUM-combined (closed).

    See :class:`TropicalValuePullIterTopKFn`. ``rank_bias`` is an optional ``(k,)``
    additive per-rank offset (a closed, learnable parameter).
    """
    return TropicalValuePullIterTopKFn.apply(V, scores, k, rank_bias)


def tropical_softmax_value_pull_iter_topk(V: torch.Tensor, scores: torch.Tensor,
                                          k: int = 2, tau: float = 1.0,
                                          rank_bias: torch.Tensor = None) -> torch.Tensor:
    """Soft (trainable) iterative top-k value pull; anneals to the hard sum as tau->0.

    Literally mirrors argmax / remove-winner / repeat with soft operators: each
    rank is a logsumexp soft-max over keys, and the winner is softly removed by
    subtracting ``~inf`` (``tau*log1p(-w)``) at its soft-argmax location before the
    next rank. As ``tau -> 0`` this converges to
    :func:`tropical_value_pull_iter_topk`. Training-only (uses exp); the deployed
    ``tau==0`` path uses the hard, multiplier-free function.
    """
    tau = _validate_temperature(tau, allow_zero=False)
    eps = 1e-6
    m = V.unsqueeze(-3) + scores.unsqueeze(-1)                   # (...,Lq,Lv,D)
    Lv = m.shape[-2]
    kk = max(1, min(int(k), Lv))
    total = None
    for r in range(kk):
        s_r = tropical_softmax(m, tau=tau, dim=-2)               # (...,Lq,D)
        if rank_bias is not None:
            s_r = s_r + rank_bias[r]
        total = s_r if total is None else total + s_r
        if r + 1 < kk:
            w = torch.softmax(m / tau, dim=-2)                  # soft one-hot winner
            # softly remove the winner: add log(1-w) (NOT scaled by tau -- scaling
            # by tau would make the removal vanish as tau->0 and the next rank would
            # re-pick the same key). w~1 at the winner -> ~ -inf there, ~0 elsewhere.
            m = m + torch.log1p(-w.clamp(max=1.0 - eps))
    return total


# ---------------------------------------------------------------------------
# Morphological 2D convolution (max-plus dilation / min-plus erosion)
# ---------------------------------------------------------------------------
#
# The tropical analogue of a 2D convolution is exactly a grayscale
# *morphological* operation: dilation (max-plus) or erosion (min-plus) of the
# image by a learned structuring element. It is a direct 4-D lift of
# ``TropicalLinearFn`` -- patches are extracted by ``unfold`` (pure gather, no
# arithmetic), the structuring element is ADDED, and a single max/min reduces
# over the (Cin x Kh x Kw) taps. The backward routes the upstream gradient only
# through the winning tap per output (sparse one-hot scatter, then ``fold`` to
# scatter back into image space) -- no multiply anywhere.


class TropicalConv2dFn(torch.autograd.Function):
    """Morphological 2D convolution: y = (min|max) over taps of (weight + patch).

    ``x:(B,Cin,H,W)``, ``weight:(Cout,Cin,Kh,Kw)`` -> ``(B,Cout,Hout,Wout)``.

      dilation (max-plus): y[b,co,p] = max_{ci,kh,kw} (w[co,ci,kh,kw] + x_patch)
      erosion  (min-plus): y[b,co,p] = min_{ci,kh,kw} (w[co,ci,kh,kw] + x_patch)

    Multiplier-free: ``unfold``/``fold`` are gather/scatter (no arithmetic), the
    combine is an add, the reduce is a compare. Backward scatters grad_output to
    the single winning (ci,kh,kw) tap per output (one-hot), exactly like
    :class:`TropicalLinearFn` lifted to 4-D.
    """

    @staticmethod
    def forward(ctx, x, weight, stride, padding, dilation, mode):
        B, Cin, H, W = x.shape
        Cout, Cin_w, Kh, Kw = weight.shape
        if Cin != Cin_w:
            raise ValueError(
                f"in_channels mismatch: x has {Cin}, weight has {Cin_w}"
            )
        s, p, d = stride, padding, dilation
        Hout = (H + 2 * p - d * (Kh - 1) - 1) // s + 1
        Wout = (W + 2 * p - d * (Kw - 1) - 1) // s + 1
        P = Cin * Kh * Kw

        patches = torch.nn.functional.unfold(
            x, (Kh, Kw), dilation=d, padding=p, stride=s)            # (B, P, L)
        wflat = weight.reshape(Cout, P)                              # (Cout, P)
        # combined[b, co, t, l] = patches[b, t, l] + wflat[co, t]
        raw_combined = patches.unsqueeze(1) + wflat.unsqueeze(0).unsqueeze(-1)  # (B,Cout,P,L)
        combined = raw_combined
        g_tau = get_gumbel_tau()
        g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
        if mode == "dilation":
            if g_tau > 0.0:
                combined = raw_combined + g_tau * sample_centered_gumbel(
                    tuple(combined.shape), next_gumbel_op_seed(), device=x.device, dtype=x.dtype
                )
            y, idx = combined.max(dim=2)                            # (B,Cout,L)
        elif mode == "erosion":
            if g_tau > 0.0:
                combined = raw_combined - g_tau * sample_centered_gumbel(
                    tuple(combined.shape), next_gumbel_op_seed(), device=x.device, dtype=x.dtype
                )
            y, idx = combined.min(dim=2)
        else:
            raise ValueError(f"mode must be 'dilation' or 'erosion', got {mode!r}")
        if g_tau > 0.0 and g_hard:
            y = raw_combined.gather(2, idx.unsqueeze(2)).squeeze(2)

        r_mode = get_route_storage()
        stored = encode_route(idx, P, r_mode)
        maybe_record_route("morph_conv2d", idx.shape, P, stored, r_mode)
        ctx.save_for_backward(stored)
        ctx.x_shape = x.shape
        ctx.w_shape = weight.shape
        ctx.route_shape = idx.shape
        ctx.route_mode = r_mode
        ctx.params = (s, p, d, Kh, Kw, P, Cout, Hout, Wout)
        return y.reshape(B, Cout, Hout, Wout)

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        B, Cin, H, W = ctx.x_shape
        Cout, Cin_w, Kh, Kw = ctx.w_shape
        s, p, d, Kh, Kw, P, Cout, Hout, Wout = ctx.params
        idx = decode_route(stored, P, ctx.route_shape, ctx.route_mode)
        L = Hout * Wout
        g = grad_output.reshape(B, Cout, L)                         # (B,Cout,L)

        # grad_weight: accumulate over (b, l) at the winning tap per (co).
        g_co = g.permute(1, 0, 2).reshape(Cout, B * L)
        idx_co = idx.permute(1, 0, 2).reshape(Cout, B * L)
        grad_wflat = torch.zeros(Cout, P, dtype=grad_output.dtype, device=grad_output.device)
        grad_wflat.scatter_add_(1, idx_co, g_co)
        grad_weight = grad_wflat.reshape(Cout, Cin, Kh, Kw)

        # grad_patches: accumulate over co at the winning tap per (b, l), then
        # fold back into image space (fold sums overlapping patches -- the exact
        # transpose of unfold, gather/scatter only).
        grad_patches = torch.zeros(B, P, L, dtype=grad_output.dtype, device=grad_output.device)
        grad_patches.scatter_add_(1, idx, g)
        grad_x = torch.nn.functional.fold(
            grad_patches, (H, W), (Kh, Kw), dilation=d, padding=p, stride=s)

        return grad_x, grad_weight, None, None, None, None


def tropical_conv2d(x: torch.Tensor, weight: torch.Tensor, stride: int = 1,
                    padding: int = 0, dilation: int = 1, mode: str = "dilation") -> torch.Tensor:
    """Morphological 2D conv (see :class:`TropicalConv2dFn`). Multiplier-free."""
    return TropicalConv2dFn.apply(x, weight, stride, padding, dilation, mode)


class TropicalMaxPool2dFn(torch.autograd.Function):
    """Route-sufficient 2D max pooling (saves only compact/packed winner indices, never input)."""

    @staticmethod
    def forward(ctx, x, kernel_size, stride, padding):
        B, C, H, W = x.shape
        out, indices = torch.nn.functional.max_pool2d_with_indices(
            x, kernel_size, stride=stride, padding=padding
        )
        mode = get_route_storage()
        spatial = H * W
        stored = encode_route(indices, spatial, mode)
        maybe_record_route("max_pool2d", indices.shape, spatial, stored, mode)
        ctx.save_for_backward(stored)
        ctx.x_shape = (B, C, H, W)
        ctx.route_shape = indices.shape
        ctx.route_mode = mode
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        B, C, H, W = ctx.x_shape
        indices = decode_route(stored, H * W, ctx.route_shape, ctx.route_mode)
        grad_x = torch.zeros(B, C, H * W, dtype=grad_output.dtype, device=grad_output.device)
        grad_x.scatter_add_(2, indices.reshape(B, C, -1), grad_output.reshape(B, C, -1))
        return grad_x.reshape(B, C, H, W), None, None, None


def tropical_max_pool2d(
    x: torch.Tensor, kernel_size, stride=None, padding: int = 0
) -> torch.Tensor:
    """Route-sufficient 2D max pooling without saving input activations."""
    return TropicalMaxPool2dFn.apply(x, kernel_size, stride, padding)


class TropicalAdaptiveMaxPool2dFn(torch.autograd.Function):
    """Route-sufficient adaptive 2D max pooling (saves only compact/packed indices)."""

    @staticmethod
    def forward(ctx, x, output_size):
        B, C, H, W = x.shape
        out, indices = torch.nn.functional.adaptive_max_pool2d_with_indices(
            x, output_size
        )
        mode = get_route_storage()
        spatial = H * W
        stored = encode_route(indices, spatial, mode)
        maybe_record_route("adaptive_max_pool2d", indices.shape, spatial, stored, mode)
        ctx.save_for_backward(stored)
        ctx.x_shape = (B, C, H, W)
        ctx.route_shape = indices.shape
        ctx.route_mode = mode
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        B, C, H, W = ctx.x_shape
        indices = decode_route(stored, H * W, ctx.route_shape, ctx.route_mode)
        grad_x = torch.zeros(B, C, H * W, dtype=grad_output.dtype, device=grad_output.device)
        grad_x.scatter_add_(2, indices.reshape(B, C, -1), grad_output.reshape(B, C, -1))
        return grad_x.reshape(B, C, H, W), None


def tropical_adaptive_max_pool2d(x: torch.Tensor, output_size) -> torch.Tensor:
    """Route-sufficient adaptive 2D max pooling without saving input activations."""
    return TropicalAdaptiveMaxPool2dFn.apply(x, output_size)


class TropicalGlobalMaxPoolFn(torch.autograd.Function):
    """Route-sufficient global 2D max pooling ``(B, C, H, W) -> (B, C)``."""

    @staticmethod
    def forward(ctx, x):
        B, C, H, W = x.shape
        spatial = H * W
        out, route = _first_extreme_last_dim(x.reshape(B, C, spatial), largest=True)
        mode = get_route_storage()
        stored = encode_route(route, spatial, mode)
        maybe_record_route("global_max_pool", route.shape, spatial, stored, mode)
        ctx.save_for_backward(stored)
        ctx.x_shape = (B, C, H, W)
        ctx.route_shape = route.shape
        ctx.route_mode = mode
        return out

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        B, C, H, W = ctx.x_shape
        route = decode_route(stored, H * W, ctx.route_shape, ctx.route_mode)
        grad_x = torch.zeros(B, C, H * W, dtype=grad_output.dtype, device=grad_output.device)
        grad_x.scatter_add_(2, route.unsqueeze(-1), grad_output.unsqueeze(-1))
        return grad_x.reshape(B, C, H, W)


def tropical_global_max_pool(x: torch.Tensor) -> torch.Tensor:
    """Route-sufficient global max pooling over ``(H, W)``."""
    return TropicalGlobalMaxPoolFn.apply(x)


# ---------------------------------------------------------------------------
# Tropical activations (route-sufficient 1-bit masks — zero float retention)
# ---------------------------------------------------------------------------


def _encode_bool_route(mask: torch.Tensor, op: str) -> tuple[torch.Tensor, str]:
    mode = get_route_storage()
    if mode == "packed":
        stored = encode_route(mask.to(torch.int64), 2, "packed")
    elif mode == "compact":
        stored = mask
    else:
        stored = mask.to(torch.int64)
    maybe_record_route(op, mask.shape, 2, stored, mode)
    return stored, mode


def _decode_bool_route(stored: torch.Tensor, shape: tuple[int, ...], mode: str) -> torch.Tensor:
    if mode == "packed":
        return decode_route(stored, 2, shape, "packed") != 0
    if mode == "compact":
        return stored
    return stored != 0


class TropicalReLUFn(torch.autograd.Function):
    """Route-sufficient ReLU: retains a 1-bit sign mask instead of float activations."""

    @staticmethod
    def forward(ctx, x):
        gate = x > 0
        stored, mode = _encode_bool_route(gate, "relu_gate")
        ctx.save_for_backward(stored)
        ctx.gate_shape = x.shape
        ctx.route_mode = mode
        return torch.clamp_min(x, 0.0)

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        gate = _decode_bool_route(stored, ctx.gate_shape, ctx.route_mode)
        return grad_output * gate.to(grad_output.dtype)


def tropical_relu(x: torch.Tensor) -> torch.Tensor:
    """ReLU = max(x, 0). Route-sufficient: stores only a 1-bit/bool gate mask."""
    return TropicalReLUFn.apply(x)


class TropicalLeakyReLUFn(torch.autograd.Function):
    """Route-sufficient dyadic leaky ReLU: ``max(x, x * 2^-shift)`` (1-bit mask)."""

    @staticmethod
    def forward(ctx, x, shift):
        slope = 2.0 ** -shift
        pos = x >= 0
        stored, mode = _encode_bool_route(pos, "leaky_relu_gate")
        ctx.save_for_backward(stored)
        ctx.gate_shape = x.shape
        ctx.route_mode = mode
        ctx.shift = shift
        return torch.where(pos, x, x * slope)

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        pos = _decode_bool_route(stored, ctx.gate_shape, ctx.route_mode)
        slope = 2.0 ** -ctx.shift
        return torch.where(pos, grad_output, grad_output * slope), None


def tropical_leaky_relu(x: torch.Tensor, shift: int = 3) -> torch.Tensor:
    """Leaky ReLU with a power-of-2 negative slope: ``max(x, x >> shift)``.

    Slope = ``2^-shift`` (e.g. ``shift=3 -> 0.125``). Route-sufficient: stores
    only the 1-bit/bool sign mask instead of both input branches.
    """
    return TropicalLeakyReLUFn.apply(x, int(shift))


class TropicalHardtanhFn(torch.autograd.Function):
    """Route-sufficient hardtanh: retains a 1-bit in-range mask."""

    @staticmethod
    def forward(ctx, x, lo, hi):
        in_range = (x >= lo) & (x <= hi)
        stored, mode = _encode_bool_route(in_range, "hardtanh_gate")
        ctx.save_for_backward(stored)
        ctx.gate_shape = x.shape
        ctx.route_mode = mode
        return torch.clamp(x, lo, hi)

    @staticmethod
    def backward(ctx, grad_output):
        (stored,) = ctx.saved_tensors
        in_range = _decode_bool_route(stored, ctx.gate_shape, ctx.route_mode)
        return grad_output * in_range.to(grad_output.dtype), None, None


def tropical_hardtanh(x: torch.Tensor, lo: float = -1.0, hi: float = 1.0) -> torch.Tensor:
    """Hard tanh = clamp(x, lo, hi) = min(max(x, lo), hi). Route-sufficient 1-bit mask."""
    return TropicalHardtanhFn.apply(x, float(lo), float(hi))


# ---------------------------------------------------------------------------
# Loss conditioning: the perceptron baseline and closure-faithful cross-entropy
# ---------------------------------------------------------------------------
#
# The tropical forward/backward above remove multipliers from the *network*.
# The loss that conditions the gradient is the last place a multiply can hide,
# and historically it did: every model here computes ``F.cross_entropy`` (a real
# softmax, with exp + divide + multiply). The zero-DSP silicon kernel cannot do
# that, so on chip the loop has used a *perceptron* gradient instead — a 2-hot
# vector, +1 at the argmax (predicted) logit and -1 at the target logit, zero
# when they coincide (see ``forge_train_step.cpp`` lines 268-277). That is
# strictly sign-valued (multiplier-free) but it is the single largest accuracy
# cost in the closure waterfall (~-17.5pp on Shakespeare char-LM) because it
# throws away all probability-mass information.
#
# ``tropical_cross_entropy`` closes that gap *without* a hardware multiply. The
# cross-entropy gradient w.r.t. the logits is exactly ``softmax(logits) -
# onehot(target)``; the only non-trivial piece is the softmax, and
# ``shift_softmax`` computes it from a subtract-max, a power-of-2-addressed exp
# lookup table, additions, and a shift-normalize — no multiply, no exp unit, no
# float divide on the shift-normalized path. Two backends:
#
#   * ``softmax="exact"`` — torch softmax. This is the HOST-CONDITIONED path:
#     the zero-DSP kernel stays multiplier-free and a tiny V-way softmax runs on
#     the host. It is the shipped, silicon-validated path (+3.2pp over the
#     perceptron baseline at the prototype's D=128/V=128 scale).
#   * ``softmax="lut"`` — ``shift_softmax``: a fully multiplier-free softmax, the
#     on-chip conditioning path, so the *entire* loop (loss included) is
#     multiplier-free at the cost of a small quantization approximation.
#
# The autograd contract (important): each loss Function returns the SCALAR loss
# from ``forward`` (a continuous value, for a readable loss curve) and the
# per-logit gradient from ``backward``. The continuous forward value and the
# custom backward gradient are intentionally decoupled (a straight-through
# pattern): the *gradient* is what conditions training and what the silicon
# emits, so it is the object we make multiplier-free. ``gradcheck`` therefore
# does NOT apply to these Functions (their forward is piecewise-constant in the
# LUT/argmax); use ``continuous_cross_entropy_ref`` for gradient checking and
# ``shift_softmax`` vs ``torch.softmax`` for the fixed-point softmax check.


def exp2_lut_table(lut_size: int = 4096, z_range: float = 16.0,
                   dtype: torch.dtype = torch.float32,
                   device=None) -> torch.Tensor:
    """Exp lookup table for :func:`shift_softmax`.

    ``table[i] = exp(-z_i)`` (natural base) for ``z_i = i * step`` with
    ``step = z_range / lut_size``, a uniform grid of non-negative magnitudes. The
    "2" in the name refers to the **power-of-two-stepped addressing** (with the
    default ``lut_size=4096, z_range=16`` the step is exactly ``2^-8``), NOT a
    base-2 exponent. On FPGA these are stored as fixed-point integers in a BRAM
    and addressed by a shifted logit (``(-z) >> z_shift``); here they are float
    for the CPU reference, but :func:`shift_softmax` addresses them by the same
    floor-of-shift index so the reference faithfully models the on-chip lookup.
    """
    step = z_range / lut_size
    i = torch.arange(lut_size, dtype=dtype, device=device)
    return torch.exp(-i * step)


def shift_softmax(logits: torch.Tensor, lut_size: int = 4096,
                  z_range: float = 16.0, normalize: str = "exact") -> torch.Tensor:
    """Multiplier-free softmax: subtract-max, exp LUT, shift-normalize.

    All ops map to comparators, adders, a BRAM exp LUT, and bit-shifts -- there
    is no multiplier and (on the ``normalize="shift"`` path) no float divide::

        z   = logits - max(logits)                 # <= 0, subtract only
        idx = clamp(round((-z) / step), 0, N-1)    # on chip: (-z) >> z_shift
        e   = exp_lut[idx]                          # BRAM lookup
        p   = e / sum(e)        (normalize="exact", host reciprocal)
            | e >> ceil(log2 sum(e))   (normalize="shift", on-chip power-of-2)

    ``step = z_range / lut_size`` is a genuine power of two with the default args
    (``2^-8``), so ``idx = floor((-z)/step)`` is exactly the shift-addressed index
    ``(-z) >> z_shift`` the hardware uses (floor, not round). The ``"exact"``
    normalization uses a true reciprocal (the cheap host-conditioned path);
    ``"shift"`` divides by the nearest power of two >= the sum, an arithmetic
    right-shift, so the whole softmax is multiplier-free at the cost of a per-row
    scale within [0.5, 1].

    Returns probabilities with the same shape as ``logits`` (softmax over dim=-1).
    """
    work = logits.float()
    z = work - work.max(dim=-1, keepdim=True).values        # <= 0
    step = z_range / lut_size
    idx = torch.clamp(((-z) / step).floor().long(), 0, lut_size - 1)
    lut = exp2_lut_table(lut_size, z_range, dtype=torch.float32, device=work.device)
    e = lut[idx]                                            # (..., V)
    s = e.sum(dim=-1, keepdim=True).clamp_min(1e-30)
    if normalize == "exact":
        p = e / s
    elif normalize == "shift":
        shift = torch.ceil(torch.log2(s))
        p = e * torch.exp2(-shift)                          # models e >> shift
    else:
        raise ValueError(f"normalize must be 'exact' or 'shift', got {normalize!r}")
    return p.to(logits.dtype)


def _flatten_logits_target(logits: torch.Tensor, target: torch.Tensor):
    """Collapse (N, ..., V)/(N, ...) to (M, V)/(M,) like ``F.cross_entropy``."""
    if logits.dim() > 2:
        logits = logits.reshape(-1, logits.size(-1))
        target = target.reshape(-1)
    return logits, target


class TropicalPerceptronLossFn(torch.autograd.Function):
    """Multiclass perceptron loss — the multiplier-free silicon baseline.

    ``forward`` returns the scalar margin ``mean(logit[argmax] - logit[target])``
    (>= 0, zero when the prediction is correct). ``backward`` returns the 2-hot
    gradient ``onehot(argmax) - onehot(target)`` averaged over the batch — the
    exact gradient the F2 kernel emits (``forge_train_step.cpp`` lines 268-277).
    Sign-valued, no multiply.
    """

    @staticmethod
    def forward(ctx, logits, target):
        logits2, target2 = _flatten_logits_target(logits, target)
        m = logits2.size(0)
        pred = logits2.argmax(dim=-1)
        rows = torch.arange(m, device=logits2.device)
        grad = torch.zeros_like(logits2)
        grad[rows, pred] += 1.0
        grad[rows, target2] -= 1.0          # +1 and -1 cancel to 0 when pred == target
        grad = grad / m
        ctx.save_for_backward(grad)
        ctx.in_shape = logits.shape
        margin = logits2[rows, pred] - logits2[rows, target2]
        return margin.mean()

    @staticmethod
    def backward(ctx, grad_output):
        (grad,) = ctx.saved_tensors
        return (grad_output * grad).reshape(ctx.in_shape), None


def tropical_perceptron_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Scalar multiclass perceptron loss with the 2-hot silicon gradient."""
    return TropicalPerceptronLossFn.apply(logits, target)


class TropicalCrossEntropyFn(torch.autograd.Function):
    """Closure-faithful cross-entropy: softmax conditioning, no hardware multiply.

    ``forward`` returns the scalar continuous cross-entropy (for a readable loss
    curve); ``backward`` returns ``(softmax(logits) - onehot(target)) / M`` where
    the softmax is either exact (host-conditioned) or :func:`shift_softmax` (fully
    multiplier-free, on-chip). The gradient -- not the forward value -- is the
    object that conditions training and that the kernel realizes.
    """

    @staticmethod
    def forward(ctx, logits, target, softmax, lut_kwargs):
        logits2, target2 = _flatten_logits_target(logits, target)
        m = logits2.size(0)
        if softmax == "exact":
            p = torch.softmax(logits2, dim=-1)
        elif softmax == "lut":
            p = shift_softmax(logits2, **(lut_kwargs or {}))
        else:
            raise ValueError(f"softmax must be 'exact' or 'lut', got {softmax!r}")
        onehot = torch.zeros_like(p)
        # Scatter the ROW SUM of p (not 1.0) at the target: sum(grad) == 0 per
        # row for ANY normalization. With exact softmax s == 1 (unchanged); with
        # shift_softmax(normalize="shift") s is in [0.5, 1] and an unbalanced
        # (p - onehot) gradient carries a systematic per-row bias that sign-based
        # optimizers integrate into a drift -> constant-predictor collapse
        # (measured: MorphSSM char-LM dies by step ~900). Placing the precomputed
        # s at the target index is a scatter, not a multiply -- closure-clean.
        onehot.scatter_(1, target2.view(-1, 1), p.sum(dim=-1, keepdim=True))
        grad = (p - onehot) / m
        ctx.save_for_backward(grad)
        ctx.in_shape = logits.shape
        log_z = torch.logsumexp(logits2, dim=-1)
        ce = (log_z - logits2.gather(1, target2.view(-1, 1)).squeeze(1)).mean()
        return ce

    @staticmethod
    def backward(ctx, grad_output):
        (grad,) = ctx.saved_tensors
        return (grad_output * grad).reshape(ctx.in_shape), None, None, None


def tropical_cross_entropy(logits: torch.Tensor, target: torch.Tensor,
                           softmax: str = "exact", **lut_kwargs) -> torch.Tensor:
    """Cross-entropy value with a configurable custom gradient conditioner.

    ``softmax="exact"`` host-conditions with a true softmax (the silicon-validated
    path); ``softmax="lut"`` uses :func:`shift_softmax` for a lookup/shift-oriented
    conditioner. Neither option alone establishes closure of the surrounding
    backward, optimizer, or physical build. Extra keyword args (``lut_size``,
    ``z_range``, ``normalize``) pass through to :func:`shift_softmax`.
    """
    return TropicalCrossEntropyFn.apply(logits, target, softmax, lut_kwargs)


def continuous_cross_entropy_ref(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Continuous cross-entropy (``logsumexp(logits) - logits[target]``), mean-reduced.

    Standard-autograd reference whose analytic gradient is ``softmax - onehot``.
    Use this (not the custom Functions, which are piecewise-constant) for
    ``torch.autograd.gradcheck``.
    """
    logits2, target2 = _flatten_logits_target(logits, target)
    log_z = torch.logsumexp(logits2, dim=-1)
    return (log_z - logits2.gather(1, target2.view(-1, 1)).squeeze(1)).mean()
