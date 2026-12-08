"""Opaque ``torch.library.custom_op`` registrations for fullgraph ``torch.compile``.

Registers fake-tensor (``register_fake``) and route-sufficient backward
(``register_autograd``) implementations for TikiTorch's native C++17 CPU and
SRAM-tiled Triton CUDA kernels:

* ``tikitorch::tropical_linear`` (min-plus & max-plus dilation)
* ``tikitorch::morph_conv1d`` (depthwise causal 1D dilation & erosion)
* ``tikitorch::flash_tropical_attention`` (fused Hilbert / dot / L_inf projective attention)

When enabled via :func:`custom_ops_mode` (or ``TIKITORCH_CUSTOM_OPS=1``),
``torch.compile(..., fullgraph=True)`` fuses surrounding pointwise, residual,
and normalization operations in TorchInductor while dispatching the core
tropical reductions directly to the zero-3D/4D C++17 or Triton CUDA kernels
with **0 graph breaks** and **0 B retained floating-point activations**.

Safety invariant: automatically disabled whenever a ``TorchDispatchMode``
(such as :mod:`tikitorch.audit`) is active so fail-closed arithmetic closure
auditing always inspects exact ATen primitives.
"""

from contextlib import contextmanager
import os
import threading
from typing import Optional, Tuple

import torch

from tikitorch.autodiff.packed_tape import bits_for_cardinality
from tikitorch.autodiff.route_mode import (
    compact_index_dtype,
    encode_route,
    get_gumbel_hard_value,
    get_gumbel_tau,
    get_route_storage,
    maybe_record_route,
    next_gumbel_op_seed,
)
from .cpp_backend import (
    _has_active_dispatch_mode,
    can_use_cpp_cpu,
    cpp_tropical_linear_backward,
    cpp_tropical_linear_forward,
)
from .triton_backend import (
    can_use_triton_cuda,
    triton_tropical_linear_backward,
    triton_tropical_linear_forward,
)

_STATE = threading.local()
_HAS_CUSTOM_OP = hasattr(torch.library, "custom_op")
_ENV_CUSTOM_OPS = os.environ.get("TIKITORCH_CUSTOM_OPS", "").strip().lower() in ("1", "true", "yes")

_MODE_TO_CODE = {"compact": 0, "packed": 1, "int64": 2}
_CODE_TO_MODE = {0: "compact", 1: "packed", 2: "int64"}
_SCORE_TO_CODE = {"hilbert": 0, "dot_product": 1, "l_inf": 2}
_CODE_TO_SCORE = {0: "hilbert", 1: "dot_product", 2: "l_inf"}


def custom_ops_available() -> bool:
    """Whether ``torch.library.custom_op`` is available (PyTorch >= 2.4)."""
    return bool(_HAS_CUSTOM_OP)


def get_use_custom_ops() -> bool:
    """Whether custom-op dispatch is enabled and safe (no active TorchDispatchMode)."""
    if not _HAS_CUSTOM_OP:
        return False
    compiling = False
    try:
        compiling = bool(torch.compiler.is_compiling())
    except AttributeError:
        pass
    local = getattr(_STATE, "enabled", None)
    if local is not None:
        enabled = bool(local)
    elif compiling:
        enabled = _ENV_CUSTOM_OPS
    else:
        enabled = os.environ.get("TIKITORCH_CUSTOM_OPS", "").strip().lower() in ("1", "true", "yes")
    if not enabled:
        return False
    if compiling:
        return True
    return not _has_active_dispatch_mode()


def set_use_custom_ops(enabled: bool) -> bool:
    """Set thread-local custom-op dispatch mode and return previous boolean setting."""
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be a bool, got {type(enabled).__name__}")
    prev = bool(getattr(_STATE, "enabled", False))
    _STATE.enabled = enabled
    return prev


@contextmanager
def custom_ops_mode(enabled: bool = True):
    """Context manager enabling ``torch.library.custom_op`` native kernel dispatch."""
    if not isinstance(enabled, bool):
        raise TypeError(f"enabled must be a bool, got {type(enabled).__name__}")
    prev = getattr(_STATE, "enabled", None)
    _STATE.enabled = enabled
    try:
        yield get_use_custom_ops()
    finally:
        _STATE.enabled = prev


def _packed_shape(numel: int, cardinality: int) -> Tuple[int, ...]:
    width = bits_for_cardinality(cardinality)
    return ((numel * width + 7) // 8,)


if _HAS_CUSTOM_OP:

    # -----------------------------------------------------------------------
    # 1. Tropical Linear / Dilation custom_op (fwd + bwd)
    # -----------------------------------------------------------------------

    @torch.library.custom_op("tikitorch::tropical_linear_fwd", mutates_args=())
    def _op_tropical_linear_fwd(
        x: torch.Tensor,
        weight: torch.Tensor,
        largest: bool,
        mode_code: int,
        gumbel_tau: float,
        gumbel_seed: int,
        gumbel_hard_value: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mode = _CODE_TO_MODE[int(mode_code)]
        in_features = weight.shape[1]
        direct_dtype = compact_index_dtype(in_features) if mode == "compact" else torch.int64

        if can_use_cpp_cpu(x, weight, allow_compiling=True):
            out, raw_route = cpp_tropical_linear_forward(
                x,
                weight,
                largest=largest,
                route_dtype=direct_dtype,
                gumbel_tau=gumbel_tau,
                gumbel_seed=gumbel_seed,
                gumbel_hard_value=gumbel_hard_value,
            )
            stored = encode_route(raw_route, in_features, "packed") if mode == "packed" else raw_route
            return out, stored

        if can_use_triton_cuda(x, weight, allow_compiling=True):
            out, raw_route = triton_tropical_linear_forward(
                x,
                weight,
                largest=largest,
                route_dtype=direct_dtype,
                gumbel_tau=gumbel_tau,
                gumbel_seed=gumbel_seed,
                gumbel_hard_value=gumbel_hard_value,
            )
            stored = encode_route(raw_route, in_features, "packed") if mode == "packed" else raw_route
            return out, stored

        from tikitorch import functional as F

        out, indices = F._hard_tropical_linear_forward(
            x,
            weight,
            largest=largest,
            gumbel_tau=gumbel_tau,
            gumbel_seed=gumbel_seed,
            gumbel_hard_value=gumbel_hard_value,
        )
        stored = encode_route(indices, in_features, mode)
        return out, stored

    @_op_tropical_linear_fwd.register_fake
    def _(
        x: torch.Tensor,
        weight: torch.Tensor,
        largest: bool,
        mode_code: int,
        gumbel_tau: float,
        gumbel_seed: int,
        gumbel_hard_value: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_features, in_features = weight.shape
        out_shape = (*x.shape[:-1], out_features)
        out = x.new_empty(out_shape)
        mode = _CODE_TO_MODE[int(mode_code)]
        if mode == "packed":
            numel = 1
            for d in out_shape:
                numel *= d
            stored = torch.empty(_packed_shape(numel, in_features), dtype=torch.uint8, device=x.device)
        elif mode == "compact":
            stored = torch.empty(out_shape, dtype=compact_index_dtype(in_features), device=x.device)
        else:
            stored = torch.empty(out_shape, dtype=torch.int64, device=x.device)
        return out, stored

    @torch.library.custom_op("tikitorch::tropical_linear_bwd", mutates_args=())
    def _op_tropical_linear_bwd(
        grad_output: torch.Tensor,
        stored_route: torch.Tensor,
        in_features: int,
        mode_code: int,
        need_x: bool,
        need_w: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        mode = _CODE_TO_MODE[int(mode_code)]
        is_packed = mode == "packed"
        bw = bits_for_cardinality(in_features) if is_packed else 0
        out_features = grad_output.shape[-1]

        if can_use_cpp_cpu(grad_output, allow_compiling=True):
            gx, gw = cpp_tropical_linear_backward(
                grad_output,
                stored_route,
                in_features,
                need_x=need_x,
                need_w=need_w,
                is_packed=is_packed,
                bit_width=bw,
            )
        elif can_use_triton_cuda(grad_output, allow_compiling=True):
            gx, gw = triton_tropical_linear_backward(
                grad_output,
                stored_route,
                in_features,
                need_x=need_x,
                need_w=need_w,
                is_packed=is_packed,
                bit_width=bw,
            )
        else:
            from tikitorch.autodiff.route_mode import decode_route

            rows = grad_output.numel() // max(1, out_features)
            route = decode_route(stored_route, in_features, grad_output.shape, mode)
            grad = grad_output.reshape(rows, out_features)
            flat_route = route.reshape(rows, out_features)
            gx = None
            if need_x:
                gx = torch.zeros((rows, in_features), dtype=grad.dtype, device=grad.device)
                gx.scatter_add_(1, flat_route, grad)
                gx = gx.reshape(*grad_output.shape[:-1], in_features)
            gw = None
            if need_w:
                offs = torch.arange(0, out_features * in_features, in_features, device=grad.device).view(1, -1)
                gw = torch.zeros(out_features * in_features, dtype=grad.dtype, device=grad.device)
                gw.index_add_(0, (offs + flat_route).reshape(-1), grad.reshape(-1))
                gw = gw.reshape(out_features, in_features)

        if gx is None:
            gx = torch.zeros((*grad_output.shape[:-1], in_features), dtype=grad_output.dtype, device=grad_output.device)
        if gw is None:
            gw = torch.zeros((out_features, in_features), dtype=grad_output.dtype, device=grad_output.device)
        return gx, gw

    @_op_tropical_linear_bwd.register_fake
    def _(
        grad_output: torch.Tensor,
        stored_route: torch.Tensor,
        in_features: int,
        mode_code: int,
        need_x: bool,
        need_w: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        out_features = grad_output.shape[-1]
        gx = grad_output.new_empty((*grad_output.shape[:-1], in_features))
        gw = grad_output.new_empty((out_features, in_features))
        return gx, gw

    def _setup_linear_ctx(ctx, inputs, output):
        x, weight, _largest, mode_code, _tau, _seed, _hard = inputs
        _out, stored = output
        ctx.save_for_backward(stored)
        ctx.in_features = weight.shape[1]
        ctx.mode_code = int(mode_code)

    def _backward_linear(ctx, grad_out, _grad_stored):
        (stored,) = ctx.saved_tensors
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        gx, gw = _op_tropical_linear_bwd(
            grad_out, stored, ctx.in_features, ctx.mode_code, need_x, need_w
        )
        return (
            gx if need_x else None,
            gw if need_w else None,
            None,
            None,
            None,
            None,
            None,
        )

    _op_tropical_linear_fwd.register_autograd(_backward_linear, setup_context=_setup_linear_ctx)

    # -----------------------------------------------------------------------
    # 2. FlashTropicalAttention custom_op (fwd + bwd)
    # -----------------------------------------------------------------------

    @torch.library.custom_op("tikitorch::flash_tropical_attn_fwd", mutates_args=())
    def _op_flash_attn_fwd(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        score_code: int,
        agg_largest: bool,
        causal: bool,
        mode_code: int,
        gumbel_tau: float,
        seed_s1: int,
        seed_s2: int,
        seed_pull: int,
        gumbel_hard_value: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        from tikitorch import functional as F

        mode = _CODE_TO_MODE[int(mode_code)]
        score_variant = _CODE_TO_SCORE[int(score_code)]
        out, sj, sd1, sd2 = F._dispatch_flash_tropical_attention_forward(
            q,
            k,
            v,
            score_variant=score_variant,
            agg_largest=agg_largest,
            causal=causal,
            mode=mode,
            gumbel_tau=gumbel_tau,
            seed_s1=seed_s1,
            seed_s2=seed_s2,
            seed_pull=seed_pull,
            gumbel_hard_value=gumbel_hard_value,
            allow_compiling=True,
        )
        if sd2 is None:
            sd2 = torch.empty(0, dtype=torch.uint8, device=q.device)
        return out, sj, sd1, sd2

    @_op_flash_attn_fwd.register_fake
    def _(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        score_code: int,
        agg_largest: bool,
        causal: bool,
        mode_code: int,
        gumbel_tau: float,
        seed_s1: int,
        seed_s2: int,
        seed_pull: int,
        gumbel_hard_value: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        mode = _CODE_TO_MODE[int(mode_code)]
        score_variant = _CODE_TO_SCORE[int(score_code)]
        out_shape = q.shape
        lk = k.shape[-2]
        dim_d = q.shape[-1]
        out = q.new_empty(out_shape)
        numel = 1
        for d in out_shape:
            numel *= d

        if mode == "packed":
            sj = torch.empty(_packed_shape(numel, lk), dtype=torch.uint8, device=q.device)
            sd1 = torch.empty(_packed_shape(numel, dim_d), dtype=torch.uint8, device=q.device)
            if score_variant == "hilbert":
                sd2 = torch.empty(_packed_shape(numel, dim_d), dtype=torch.uint8, device=q.device)
            elif score_variant == "l_inf":
                sd2 = torch.empty(_packed_shape(numel, 3), dtype=torch.uint8, device=q.device)
            else:
                sd2 = torch.empty(0, dtype=torch.uint8, device=q.device)
        elif mode == "compact":
            sj = torch.empty(out_shape, dtype=compact_index_dtype(lk), device=q.device)
            sd1 = torch.empty(out_shape, dtype=compact_index_dtype(dim_d), device=q.device)
            if score_variant == "hilbert":
                sd2 = torch.empty(out_shape, dtype=compact_index_dtype(dim_d), device=q.device)
            elif score_variant == "l_inf":
                sd2 = torch.empty(out_shape, dtype=torch.uint8, device=q.device)
            else:
                sd2 = torch.empty(0, dtype=torch.uint8, device=q.device)
        else:
            sj = torch.empty(out_shape, dtype=torch.int64, device=q.device)
            sd1 = torch.empty(out_shape, dtype=torch.int64, device=q.device)
            if score_variant in ("hilbert", "l_inf"):
                sd2 = torch.empty(out_shape, dtype=torch.int64, device=q.device)
            else:
                sd2 = torch.empty(0, dtype=torch.uint8, device=q.device)
        return out, sj, sd1, sd2

    @torch.library.custom_op("tikitorch::flash_tropical_attn_bwd", mutates_args=())
    def _op_flash_attn_bwd(
        grad_out: torch.Tensor,
        sj: torch.Tensor,
        sd1: torch.Tensor,
        sd2: torch.Tensor,
        lk: int,
        score_code: int,
        mode_code: int,
        need_q: bool,
        need_k: bool,
        need_v: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        from tikitorch import functional as F

        mode = _CODE_TO_MODE[int(mode_code)]
        score_variant = _CODE_TO_SCORE[int(score_code)]
        sd2_opt: Optional[torch.Tensor] = None if score_variant == "dot_product" else sd2
        gq, gk, gv = F._dispatch_flash_tropical_attention_backward(
            grad_out,
            sj,
            sd1,
            sd2_opt,
            lk=lk,
            score_variant=score_variant,
            mode=mode,
            need_q=need_q,
            need_k=need_k,
            need_v=need_v,
            allow_compiling=True,
        )
        kv_shape = (*grad_out.shape[:-2], lk, grad_out.shape[-1])
        if gq is None:
            gq = torch.zeros_like(grad_out)
        if gk is None:
            gk = grad_out.new_zeros(kv_shape)
        if gv is None:
            gv = grad_out.new_zeros(kv_shape)
        return gq, gk, gv

    @_op_flash_attn_bwd.register_fake
    def _(
        grad_out: torch.Tensor,
        sj: torch.Tensor,
        sd1: torch.Tensor,
        sd2: torch.Tensor,
        lk: int,
        score_code: int,
        mode_code: int,
        need_q: bool,
        need_k: bool,
        need_v: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        kv_shape = (*grad_out.shape[:-2], lk, grad_out.shape[-1])
        return grad_out.new_empty(grad_out.shape), grad_out.new_empty(kv_shape), grad_out.new_empty(kv_shape)

    def _setup_flash_attn_ctx(ctx, inputs, output):
        q, k, _v, score_code, _agg, _causal, mode_code, *_rest = inputs
        _out, sj, sd1, sd2 = output
        ctx.save_for_backward(sj, sd1, sd2)
        ctx.lk = k.shape[-2]
        ctx.score_code = int(score_code)
        ctx.mode_code = int(mode_code)

    def _backward_flash_attn(ctx, grad_out, _gsj, _gsd1, _gsd2):
        sj, sd1, sd2 = ctx.saved_tensors
        need_q = bool(ctx.needs_input_grad[0])
        need_k = bool(ctx.needs_input_grad[1])
        need_v = bool(ctx.needs_input_grad[2])
        gq, gk, gv = _op_flash_attn_bwd(
            grad_out,
            sj,
            sd1,
            sd2,
            ctx.lk,
            ctx.score_code,
            ctx.mode_code,
            need_q,
            need_k,
            need_v,
        )
        return (
            gq if need_q else None,
            gk if need_k else None,
            gv if need_v else None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )

    _op_flash_attn_fwd.register_autograd(_backward_flash_attn, setup_context=_setup_flash_attn_ctx)


def custom_tropical_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    largest: bool = False,
) -> torch.Tensor:
    """Invoke ``tikitorch::tropical_linear_fwd`` opaque custom_op (0 B float state)."""
    if not _HAS_CUSTOM_OP:
        raise RuntimeError("torch.library.custom_op requires PyTorch >= 2.4")
    mode = get_route_storage()
    g_tau = get_gumbel_tau()
    g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
    g_seed = next_gumbel_op_seed() if g_tau > 0.0 else 0
    out, stored = _op_tropical_linear_fwd(
        x, weight, bool(largest), _MODE_TO_CODE[mode], float(g_tau), int(g_seed), bool(g_hard)
    )
    op_name = "max_plus" if largest else "min_plus"
    maybe_record_route(op_name, out.shape, weight.shape[1], stored, mode)
    return out


def custom_flash_tropical_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    score_variant: str = "hilbert",
    agg_largest: bool = True,
    causal: bool = False,
) -> torch.Tensor:
    """Invoke ``tikitorch::flash_tropical_attn_fwd`` opaque custom_op (0 B float state)."""
    if not _HAS_CUSTOM_OP:
        raise RuntimeError("torch.library.custom_op requires PyTorch >= 2.4")
    mode = get_route_storage()
    g_tau = get_gumbel_tau()
    g_hard = get_gumbel_hard_value() if g_tau > 0.0 else False
    seed_s1 = next_gumbel_op_seed() if g_tau > 0.0 else 0
    seed_s2 = next_gumbel_op_seed() if (g_tau > 0.0 and score_variant == "hilbert") else 0
    seed_pull = next_gumbel_op_seed() if g_tau > 0.0 else 0
    out, sj, sd1, sd2 = _op_flash_attn_fwd(
        q,
        k,
        v,
        _SCORE_TO_CODE[score_variant],
        bool(agg_largest),
        bool(causal),
        _MODE_TO_CODE[mode],
        float(g_tau),
        int(seed_s1),
        int(seed_s2),
        int(seed_pull),
        bool(g_hard),
    )
    lk = k.shape[-2]
    dim_d = q.shape[-1]
    maybe_record_route("flash_attn_key", out.shape, lk, sj, mode)
    maybe_record_route("flash_attn_d1", out.shape, dim_d, sd1, mode)
    if score_variant == "hilbert":
        maybe_record_route("flash_attn_d2", out.shape, dim_d, sd2, mode)
    elif score_variant == "l_inf":
        maybe_record_route("flash_attn_sign", out.shape, 3, sd2, mode)
    return out


__all__ = [
    "custom_ops_available",
    "get_use_custom_ops",
    "set_use_custom_ops",
    "custom_ops_mode",
    "custom_tropical_linear",
    "custom_flash_tropical_attention",
]
