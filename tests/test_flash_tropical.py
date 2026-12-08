"""Verification suite for FlashTropical backward, BF16/FP16, custom_ops, and FlashTropicalAttention.

Includes a deterministic tile-accurate Triton DSL interpreter (``_MockTriton`` /
``_MockTL``) that binds and executes the actual ``@triton.jit`` kernels in
:mod:`tikitorch.backend.triton_backend` tile-by-tile on CPU so every Triton
kernel path (FP32/BF16/FP16, compact & direct bit-packed routes, Philox Gumbel,
causal masking, ties, NaNs, and atomic scatter-adds) is verified in CI even on
machines without an attached CUDA GPU.
"""

from __future__ import annotations

from contextlib import contextmanager
import os
from typing import Any

import pytest
import torch

import tikitorch as tt
from tikitorch import functional as F
from tikitorch.autodiff import gumbel_route, measure_saved_tensors, record_routes, route_storage
from tikitorch.backend import (
    cpp_available,
    custom_ops_available,
    custom_ops_mode,
    triton_available,
)
from tikitorch.backend.triton_backend import (
    _define_triton_kernels,
    triton_flash_tropical_attention_backward,
    triton_flash_tropical_attention_forward,
    triton_morph_conv1d_backward,
    triton_morph_conv1d_forward,
    triton_pack_routes,
    triton_tropical_linear_backward,
    triton_tropical_linear_forward,
    triton_unpack_routes,
)
from tikitorch.nn.attention import _tropical_aggregate, _tropical_score


@contextmanager
def _disable_cpp():
    prev = os.environ.get("TIKITORCH_NO_CPP")
    os.environ["TIKITORCH_NO_CPP"] = "1"
    try:
        yield
    finally:
        if prev is None:
            os.environ.pop("TIKITORCH_NO_CPP", None)
        else:
            os.environ["TIKITORCH_NO_CPP"] = prev


requires_cpp = pytest.mark.skipif(not cpp_available(), reason="C++17 host compiler unavailable")
requires_triton = pytest.mark.skipif(not triton_available(), reason="CUDA + Triton unavailable")
requires_mps = pytest.mark.skipif(not torch.backends.mps.is_available(), reason="Apple MPS unavailable")


# ---------------------------------------------------------------------------
# Deterministic Tile-Accurate Triton Kernel Simulator (executes real @triton.jit AST)
# ---------------------------------------------------------------------------


class _SimVal:
    """Tensor/scalar wrapper emulating Triton ``tl.tensor`` semantics (incl. unsigned bitwise ops)."""

    def __init__(self, data: torch.Tensor, logical_dtype: str | None = None):
        self.t = data
        self.utype = logical_dtype  # "uint8", "uint32", "uint64", "int1", or None

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.t.shape)

    def to(self, target_dtype: Any) -> _SimVal:
        if isinstance(target_dtype, str):
            if target_dtype == "uint32":
                return _SimVal(self.t.to(torch.int64) & 0xFFFFFFFF, "uint32")
            if target_dtype == "uint64":
                if self.utype == "uint32":
                    return _SimVal(self.t.to(torch.int64) & 0xFFFFFFFF, "uint64")
                return _SimVal(self.t.to(torch.int64), "uint64")
            if target_dtype == "uint8":
                return _SimVal((self.t.to(torch.int64) & 0xFF).to(torch.uint8), "uint8")
            if target_dtype == "int1":
                return _SimVal(self.t.to(torch.bool), "int1")
        if self.utype in ("uint32", "uint64") and target_dtype in (
            torch.float32,
            torch.float16,
            torch.bfloat16,
        ):
            # Unsigned -> float conversion (safe for uint32 stored in positive int64)
            return _SimVal(self.t.to(torch.float64).to(target_dtype), None)
        return _SimVal(self.t.to(target_dtype), None)

    def _unwrap_other(self, other: Any) -> tuple[torch.Tensor, str | None]:
        if isinstance(other, _SimVal):
            return other.t, other.utype
        if isinstance(other, bool):
            return torch.tensor(other, dtype=torch.bool), "int1"
        if isinstance(other, int):
            if self.utype in ("uint32", "uint64"):
                return torch.tensor(other, dtype=torch.int64), self.utype
            return torch.tensor(other, dtype=torch.int64), None
        if isinstance(other, float):
            return torch.tensor(other, dtype=torch.float32), None
        return torch.as_tensor(other), None

    def _wrap_arith(self, res: torch.Tensor, o_utype: str | None) -> _SimVal:
        if "uint64" in (self.utype, o_utype):
            return _SimVal(res.to(torch.int64), "uint64")
        if "uint32" in (self.utype, o_utype):
            return _SimVal(res.to(torch.int64) & 0xFFFFFFFF, "uint32")
        return _SimVal(res, None)

    def __getitem__(self, idx: Any) -> _SimVal:
        return _SimVal(self.t[idx], self.utype)

    def __neg__(self) -> _SimVal:
        return _SimVal(-self.t, self.utype)

    def __invert__(self) -> _SimVal:
        return _SimVal(~self.t, self.utype)

    def __add__(self, other: Any) -> _SimVal:
        if isinstance(other, _SimPtr):
            return other + self
        ot, ou = self._unwrap_other(other)
        return self._wrap_arith(self.t + ot, ou)

    def __radd__(self, other: Any) -> _SimVal:
        return self.__add__(other)

    def __sub__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        return self._wrap_arith(self.t - ot, ou)

    def __rsub__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        return self._wrap_arith(ot - self.t, ou)

    def __mul__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        if "uint64" in (self.utype, ou):
            # Exact 64-bit unsigned low-64 product via 32-bit halves (avoids signed int64 overflow)
            a = self.t.to(torch.int64)
            b = ot.to(torch.int64)
            a_lo = a & 0xFFFFFFFF
            a_hi = (a >> 32) & 0xFFFFFFFF
            b_lo = b & 0xFFFFFFFF
            b_hi = (b >> 32) & 0xFFFFFFFF
            prod = a_lo * b_lo + (((a_lo * b_hi + a_hi * b_lo) & 0xFFFFFFFF) << 32)
            return _SimVal(prod, "uint64")
        return self._wrap_arith(self.t * ot, ou)

    def __rmul__(self, other: Any) -> _SimVal:
        return self.__mul__(other)

    def __truediv__(self, other: Any) -> _SimVal:
        ot, _ = self._unwrap_other(other)
        return _SimVal(self.t / ot, None)

    def __floordiv__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        return self._wrap_arith(torch.div(self.t, ot, rounding_mode="floor"), ou)

    def __mod__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        return self._wrap_arith(torch.remainder(self.t, ot), ou)

    def __lshift__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        res = self.t.to(torch.int64) << ot.to(torch.int64)
        return self._wrap_arith(res, ou)

    def __rshift__(self, other: Any) -> _SimVal:
        ot, _ = self._unwrap_other(other)
        sh = ot.to(torch.int64)
        if self.utype == "uint64":
            # Logical unsigned 64-bit right shift
            val = self.t.to(torch.int64)
            mask = torch.where(
                sh == 0,
                torch.tensor(-1, dtype=torch.int64),
                (torch.tensor(1, dtype=torch.int64) << (64 - sh).clamp(min=0, max=63)) - 1,
            )
            res = torch.where(sh >= 64, torch.zeros_like(val), (val >> sh.clamp(min=0, max=63)) & mask)
            return _SimVal(res, "uint64")
        if self.utype == "uint32":
            val = self.t.to(torch.int64) & 0xFFFFFFFF
            return _SimVal((val >> sh) & 0xFFFFFFFF, "uint32")
        return _SimVal(self.t >> sh, self.utype)

    def __and__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        if self.t.dtype == torch.bool and ot.dtype == torch.bool:
            return _SimVal(self.t & ot, "int1")
        return self._wrap_arith(self.t.to(torch.int64) & ot.to(torch.int64), ou)

    def __rand__(self, other: Any) -> _SimVal:
        return self.__and__(other)

    def __or__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        if self.t.dtype == torch.bool and ot.dtype == torch.bool:
            return _SimVal(self.t | ot, "int1")
        return self._wrap_arith(self.t.to(torch.int64) | ot.to(torch.int64), ou)

    def __ror__(self, other: Any) -> _SimVal:
        return self.__or__(other)

    def __xor__(self, other: Any) -> _SimVal:
        ot, ou = self._unwrap_other(other)
        return self._wrap_arith(self.t.to(torch.int64) ^ ot.to(torch.int64), ou)

    def __rxor__(self, other: Any) -> _SimVal:
        return self.__xor__(other)

    def __lt__(self, other: Any) -> _SimVal:
        ot, _ = self._unwrap_other(other)
        return _SimVal(self.t < ot, "int1")

    def __le__(self, other: Any) -> _SimVal:
        ot, _ = self._unwrap_other(other)
        return _SimVal(self.t <= ot, "int1")

    def __gt__(self, other: Any) -> _SimVal:
        ot, _ = self._unwrap_other(other)
        return _SimVal(self.t > ot, "int1")

    def __ge__(self, other: Any) -> _SimVal:
        ot, _ = self._unwrap_other(other)
        return _SimVal(self.t >= ot, "int1")

    def __eq__(self, other: Any) -> _SimVal:  # type: ignore[override]
        ot, _ = self._unwrap_other(other)
        return _SimVal(self.t == ot, "int1")

    def __ne__(self, other: Any) -> _SimVal:  # type: ignore[override]
        ot, _ = self._unwrap_other(other)
        return _SimVal(self.t != ot, "int1")


class _SimPtr:
    """Flat-storage pointer + tensor offset wrapper for tile-accurate load/store/atomic_add."""

    def __init__(self, base: torch.Tensor, offsets: torch.Tensor | int = 0):
        self.flat = base.reshape(-1)
        self.offs = offsets.to(torch.int64) if isinstance(offsets, torch.Tensor) else torch.tensor(int(offsets), dtype=torch.int64)

    def __add__(self, delta: Any) -> _SimPtr:
        d = delta.t.to(torch.int64) if isinstance(delta, _SimVal) else (
            delta.to(torch.int64) if isinstance(delta, torch.Tensor) else int(delta)
        )
        return _SimPtr(self.flat, self.offs + d)

    def __radd__(self, delta: Any) -> _SimPtr:
        return self.__add__(delta)


class _MockTL:
    constexpr = Any
    float32 = torch.float32
    float16 = torch.float16
    bfloat16 = torch.bfloat16
    int32 = torch.int32
    int64 = torch.int64
    uint8 = "uint8"
    uint32 = "uint32"
    uint64 = "uint64"
    int1 = "int1"

    _pids: tuple[int, ...] = (0, 0, 0)

    @classmethod
    def program_id(cls, axis: int) -> int:
        return cls._pids[axis]

    @staticmethod
    def arange(start: int, end: int) -> _SimVal:
        return _SimVal(torch.arange(start, end, dtype=torch.int32))

    @classmethod
    def full(cls, shape: tuple[int, ...], value: Any, dtype: Any) -> _SimVal:
        if dtype == "uint32":
            return _SimVal(torch.full(shape, int(value) & 0xFFFFFFFF, dtype=torch.int64), "uint32")
        if dtype == "uint64":
            return _SimVal(torch.full(shape, int(value), dtype=torch.int64), "uint64")
        if dtype == "uint8":
            return _SimVal(torch.full(shape, int(value) & 0xFF, dtype=torch.uint8), "uint8")
        if dtype == "int1":
            return _SimVal(torch.full(shape, bool(value), dtype=torch.bool), "int1")
        return _SimVal(torch.full(shape, value, dtype=dtype))

    @classmethod
    def zeros(cls, shape: tuple[int, ...], dtype: Any) -> _SimVal:
        return cls.full(shape, 0, dtype)

    @staticmethod
    def static_range(n: int):
        return range(n)

    @staticmethod
    def where(cond: Any, a: Any, b: Any) -> _SimVal:
        ct = cond.t.to(torch.bool) if isinstance(cond, _SimVal) else torch.as_tensor(cond, dtype=torch.bool)
        at = a.t if isinstance(a, _SimVal) else torch.as_tensor(a)
        bt = b.t if isinstance(b, _SimVal) else torch.as_tensor(b)
        ut = a.utype if isinstance(a, _SimVal) else (b.utype if isinstance(b, _SimVal) else None)
        if at.dtype != bt.dtype:
            if at.is_floating_point() or bt.is_floating_point():
                at, bt = at.to(torch.float32), bt.to(torch.float32)
            else:
                at, bt = at.to(torch.int64), bt.to(torch.int64)
        return _SimVal(torch.where(ct, at, bt), ut)

    @staticmethod
    def sum(x: _SimVal, axis: int = 0) -> _SimVal:
        return _SimVal(x.t.sum(dim=axis), x.utype)

    @staticmethod
    def max(x: _SimVal, axis: int = 0) -> _SimVal:
        return _SimVal(x.t.amax(dim=axis), x.utype)

    @staticmethod
    def min(x: _SimVal, axis: int = 0) -> _SimVal:
        return _SimVal(x.t.amin(dim=axis), x.utype)

    @staticmethod
    def maximum(a: Any, b: Any) -> Any:
        if not isinstance(a, _SimVal) and not isinstance(b, _SimVal):
            return max(a, b)
        at = a.t if isinstance(a, _SimVal) else torch.as_tensor(a)
        bt = b.t if isinstance(b, _SimVal) else torch.as_tensor(b)
        return _SimVal(torch.maximum(at, bt))

    @staticmethod
    def minimum(a: Any, b: Any) -> Any:
        if not isinstance(a, _SimVal) and not isinstance(b, _SimVal):
            return min(a, b)
        at = a.t if isinstance(a, _SimVal) else torch.as_tensor(a)
        bt = b.t if isinstance(b, _SimVal) else torch.as_tensor(b)
        return _SimVal(torch.minimum(at, bt))

    @staticmethod
    def log(x: _SimVal) -> _SimVal:
        return _SimVal(torch.log(x.t))

    @staticmethod
    def load(ptr: _SimPtr, mask: Any = None, other: Any = 0.0) -> _SimVal:
        offs = ptr.offs
        if mask is None:
            vals = ptr.flat[offs]
        else:
            mt = mask.t.to(torch.bool) if isinstance(mask, _SimVal) else torch.as_tensor(mask, dtype=torch.bool)
            offs_b, mt_b = torch.broadcast_tensors(offs, mt)
            safe_offs = torch.where(mt_b, offs_b, torch.zeros_like(offs_b))
            safe_offs = safe_offs.clamp(0, max(0, ptr.flat.numel() - 1))
            loaded = ptr.flat[safe_offs]
            ot = torch.as_tensor(other, dtype=loaded.dtype)
            vals = torch.where(mt_b, loaded, ot)
        ut = "uint8" if vals.dtype == torch.uint8 else None
        return _SimVal(vals, ut)

    @staticmethod
    def store(ptr: _SimPtr, val: Any, mask: Any = None) -> None:
        vt = val.t if isinstance(val, _SimVal) else torch.as_tensor(val)
        offs = ptr.offs
        if mask is None:
            offs_b, vt_b = torch.broadcast_tensors(offs, vt)
            ptr.flat[offs_b.reshape(-1)] = vt_b.to(ptr.flat.dtype).reshape(-1)
        else:
            mt = mask.t.to(torch.bool) if isinstance(mask, _SimVal) else torch.as_tensor(mask, dtype=torch.bool)
            offs_b, vt_b, mt_b = torch.broadcast_tensors(offs, vt, mt)
            sel = mt_b.reshape(-1)
            ptr.flat[offs_b.reshape(-1)[sel]] = vt_b.to(ptr.flat.dtype).reshape(-1)[sel]

    @staticmethod
    def atomic_add(ptr: _SimPtr, val: Any, mask: Any = None) -> None:
        vt = val.t if isinstance(val, _SimVal) else torch.as_tensor(val)
        offs = ptr.offs
        if mask is None:
            offs_b, vt_b = torch.broadcast_tensors(offs, vt)
            ptr.flat.index_add_(0, offs_b.reshape(-1), vt_b.to(ptr.flat.dtype).reshape(-1))
        else:
            mt = mask.t.to(torch.bool) if isinstance(mask, _SimVal) else torch.as_tensor(mask, dtype=torch.bool)
            offs_b, vt_b, mt_b = torch.broadcast_tensors(offs, vt, mt)
            sel = mt_b.reshape(-1)
            if sel.any():
                ptr.flat.index_add_(0, offs_b.reshape(-1)[sel], vt_b.to(ptr.flat.dtype).reshape(-1)[sel])


class _JitWrapper:
    def __init__(self, fn):
        self.fn = fn

    def __call__(self, *args, **kwargs):
        return self.fn(*args, **kwargs)

    def __getitem__(self, grid: tuple[int, ...]):
        dims = tuple(int(g) for g in grid)

        def launcher(*args, **kwargs):
            conv_args = [_SimPtr(a) if isinstance(a, torch.Tensor) else a for a in args]
            g0 = dims[0] if len(dims) >= 1 else 1
            g1 = dims[1] if len(dims) >= 2 else 1
            g2 = dims[2] if len(dims) >= 3 else 1
            for p0 in range(g0):
                for p1 in range(g1):
                    for p2 in range(g2):
                        _MockTL._pids = (p0, p1, p2)
                        self.fn(*conv_args, **kwargs)

        return launcher


class _MockTriton:
    @staticmethod
    def jit(fn):
        return _JitWrapper(fn)


_SIM_KERNELS = _define_triton_kernels(_MockTriton, _MockTL)


# ---------------------------------------------------------------------------
# 1. FP64 Finite-Difference Gradchecks on FlashTropicalAttention
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score_variant", ["hilbert", "dot_product", "l_inf"])
@pytest.mark.parametrize("agg_variant", ["argmax", "min", "maxmin"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("mode", ["compact", "packed"])
def test_flash_tropical_attention_gradcheck(score_variant, agg_variant, causal, mode):
    torch.manual_seed(31)
    # Perturb lightly to keep random points strictly away from nonsmooth tie hyperplanes
    q = (torch.randn(2, 4, 6, dtype=torch.float64) * 1.3 + torch.linspace(0.0, 0.7, 6)).requires_grad_(True)
    k = (torch.randn(2, 5, 6, dtype=torch.float64) * 1.1 - torch.linspace(0.0, 0.5, 6)).requires_grad_(True)
    v = (torch.randn(2, 5, 6, dtype=torch.float64) * 0.9 + torch.linspace(-0.2, 0.4, 6)).requires_grad_(True)

    with route_storage(mode):
        assert torch.autograd.gradcheck(
            lambda q_, k_, v_: F.flash_tropical_attention(
                q_, k_, v_, score_variant=score_variant, agg_variant=agg_variant, causal=causal
            ),
            (q, k, v),
            eps=1e-6,
            atol=1e-5,
            rtol=1e-4,
        )


# ---------------------------------------------------------------------------
# 2. Exact Parity vs. Unfused Two-Stage TropicalAttention + O(T) Route Scaling
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("score_variant", ["hilbert", "dot_product", "l_inf"])
@pytest.mark.parametrize("agg_variant", ["argmax", "min", "maxmin"])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("mode", ["compact", "packed", "int64"])
def test_flash_tropical_attention_matches_unfused_two_stage(score_variant, agg_variant, causal, mode):
    torch.manual_seed(77)
    # Cross 32-element tile boundaries with non-square Lq != Lk when non-causal
    B, H, Lq, Lk, D = 2, 3, 35, (35 if causal else 41), 16
    q_base = torch.randn(B, H, Lq, D)
    k_base = torch.randn(B, H, Lk, D)
    v_base = torch.randn(B, H, Lk, D)
    # Inject exact ties in head 0
    q_base[0, 0, 2, :4] = 1.5
    k_base[0, 0, 1, :4] = 0.5
    v_base[0, 0, :3, 0] = 2.0
    g_out = torch.randn(B, H, Lq, D)

    with route_storage(mode):
        # 1. Native C++17 FlashTropicalAttention
        q_f = q_base.clone().requires_grad_(True)
        k_f = k_base.clone().requires_grad_(True)
        v_f = v_base.clone().requires_grad_(True)
        out_f = F.flash_tropical_attention(
            q_f, k_f, v_f, score_variant=score_variant, agg_variant=agg_variant, causal=causal
        )
        out_f.backward(g_out)

        # 2. Chunked PyTorch Reference FlashTropicalAttention (TIKITORCH_NO_CPP=1)
        with _disable_cpp():
            q_py = q_base.clone().requires_grad_(True)
            k_py = k_base.clone().requires_grad_(True)
            v_py = v_base.clone().requires_grad_(True)
            out_py = F.flash_tropical_attention(
                q_py, k_py, v_py, score_variant=score_variant, agg_variant=agg_variant, causal=causal
            )
            out_py.backward(g_out)

        # 3. Unfused two-stage _tropical_score + _tropical_aggregate
        q_u = q_base.clone().requires_grad_(True)
        k_u = k_base.clone().requires_grad_(True)
        v_u = v_base.clone().requires_grad_(True)
        scores_u = _tropical_score(q_u, k_u, score_variant, tau=0.0)
        out_u = _tropical_aggregate(
            v_u, scores_u, agg_variant, tau=0.0, topk_k=1, rank_bias=None, value_topk_k=1, causal=causal
        )
        out_u.backward(g_out)

    assert torch.allclose(out_f, out_u, atol=1e-5, rtol=1e-5)
    assert torch.equal(out_f, out_py)
    assert torch.allclose(q_f.grad, q_u.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k_f.grad, k_u.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_f.grad, v_u.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_py.grad, q_u.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k_py.grad, k_u.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_py.grad, v_u.grad, atol=1e-5, rtol=1e-5)


def test_flash_tropical_attention_linear_in_t_route_memory_and_zero_floats():
    """Verify O(B*H*T*D) linear-in-T route memory vs. O(B*H*T^2) unfused routes."""
    torch.manual_seed(11)
    B, H, D = 2, 4, 16  # small D=16 highlights T^2 vs T*D crossover starkly

    core_unfused = {}
    core_flash = {}
    mod_unfused = {}
    mod_flash = {}
    for T in (64, 256):
        # 1. Pure attention operator route bytes (T^2 vs T*D)
        q = torch.randn(B, H, T, D, requires_grad=True)
        k = torch.randn(B, H, T, D, requires_grad=True)
        v = torch.randn(B, H, T, D, requires_grad=True)
        with record_routes("packed") as rec_u:
            su = F.tropical_hilbert_score(q, k)
            yu = F.tropical_value_pull(v, su)
            yu.sum().backward()
        with record_routes("packed") as rec_f:
            yf = F.flash_tropical_attention(q, k, v, score_variant="hilbert")
            yf.sum().backward()
        core_unfused[T] = rec_u.total_bytes
        core_flash[T] = rec_f.total_bytes

        # 2. Full projected attention module saved-tensor hooks (0 B float activations)
        x = torch.randn(B, T, H * D)
        unfused = tt.nn.TropicalAttention(H * D, H, score_variant="hilbert", use_flash=False, tau=0.0)
        flash = tt.nn.FlashTropicalAttention(H * D, H, score_variant="hilbert", tau=0.0)
        flash.load_state_dict(unfused.state_dict())

        with route_storage("packed"), measure_saved_tensors(unfused) as mem_u:
            y_u = unfused(x)
            y_u.sum().backward()
        with route_storage("packed"), measure_saved_tensors(flash) as mem_f:
            y_f = flash(x)
            y_f.sum().backward()

        assert mem_u["float_activation_bytes"] == 0
        assert mem_f["float_activation_bytes"] == 0
        assert torch.allclose(y_u, y_f, atol=1e-5, rtol=1e-5)
        mod_unfused[T] = mem_u["route_bytes"]
        mod_flash[T] = mem_f["route_bytes"]

    # Pure core at 4x sequence length (64 -> 256): unfused grows >14x (O(T^2)), flash grows <4.6x (O(T log T))
    assert core_flash[256] / core_flash[64] < 4.6
    assert core_unfused[256] / core_unfused[64] > 14.0
    assert core_flash[256] * 4 < core_unfused[256]
    # Full module (including 4 Q/K/V/O linear projections): flash still >2.4x smaller at T=256
    assert mod_flash[256] / mod_flash[64] < 4.3
    assert mod_unfused[256] / mod_unfused[64] > 10.0
    assert mod_flash[256] * 2 < mod_unfused[256]


@requires_cpp
@pytest.mark.parametrize("score_variant", ["hilbert", "dot_product", "l_inf"])
@pytest.mark.parametrize("hard_value", [False, True])
def test_flash_tropical_attention_gumbel_route_cpp_vs_ref_parity(score_variant, hard_value):
    torch.manual_seed(19)
    q_base = torch.randn(2, 2, 18, 12)
    k_base = torch.randn(2, 2, 21, 12)
    v_base = torch.randn(2, 2, 21, 12)
    g_out = torch.randn(2, 2, 18, 12)

    q_cpp = q_base.clone().requires_grad_(True)
    k_cpp = k_base.clone().requires_grad_(True)
    v_cpp = v_base.clone().requires_grad_(True)
    with route_storage("packed"), gumbel_route(tau=0.45, seed=9876, hard_value=hard_value):
        y_cpp = F.flash_tropical_attention(q_cpp, k_cpp, v_cpp, score_variant=score_variant, causal=True)
        y_cpp.backward(g_out)

    q_ref = q_base.clone().requires_grad_(True)
    k_ref = k_base.clone().requires_grad_(True)
    v_ref = v_base.clone().requires_grad_(True)
    with _disable_cpp(), route_storage("packed"), gumbel_route(tau=0.45, seed=9876, hard_value=hard_value):
        y_ref = F.flash_tropical_attention(q_ref, k_ref, v_ref, score_variant=score_variant, causal=True)
        y_ref.backward(g_out)

    assert torch.allclose(y_cpp, y_ref, atol=1e-5, rtol=1e-5)
    assert torch.allclose(q_cpp.grad, q_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(k_cpp.grad, k_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(v_cpp.grad, v_ref.grad, atol=1e-5, rtol=1e-5)


def test_flash_tropical_attention_passes_strict_closure_audit():
    """Verify FlashTropicalAttention passes strict-eager-v3 training closure (incl. non-pow2 D)."""
    torch.manual_seed(5)

    # 1. Standalone FlashTropicalAttention module with non-power-of-two d_head = 6 (d_model=12, H=2)
    attn_nonpow2 = tt.nn.FlashTropicalAttention(12, 2, score_variant="hilbert", tau=0.0)
    opt_a = tt.optim.PureTropicalSGD(attn_nonpow2.parameters())
    x_a = torch.rand(2, 7, 12)
    y_a = torch.zeros(2, dtype=torch.long)
    with route_storage("compact"):
        rep_a = tt.closure_report(attn_nonpow2, x_a, y_a, lambda out, _y: out.sum(), opt_a)
    assert rep_a["inference_closed"], rep_a
    assert rep_a["training_closed"], rep_a

    # 2. Full TropicalTransformer(use_flash=True) with power-of-two d_model=16 for dyadic LayerNorm
    model = tt.models.TropicalTransformer(
        d_model=16, n_heads=2, n_layers=1, d_ff=32, dropout=0.0, tau=0.0,
        score_variant="hilbert", use_flash=True, task_type="classification",
        input_dim=1, num_classes=4,
    )
    model.set_tau(0)
    opt = tt.optim.PureTropicalSGD(model.parameters())
    loss_fn = tt.nn.TropicalPerceptronLoss()
    x = torch.rand(2, 8, 1)
    y = torch.randint(0, 4, (2,))
    with route_storage("compact"):
        report = tt.closure_report(model, x, y, loss_fn, opt)
    assert report["inference_closed"], report
    assert report["training_closed"], report


# ---------------------------------------------------------------------------
# 3. BF16 & FP16 Native Parity, 0 B Float Activations, and MPS GPU Parity
# ---------------------------------------------------------------------------


@requires_cpp
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["compact", "packed"])
def test_bf16_fp16_cpp_matches_pytorch_reference_across_ops(dtype, mode):
    torch.manual_seed(404)
    tol = 2e-2 if dtype == torch.bfloat16 else 5e-3

    # 1. Tropical dilation with exact BF16/FP16 ties
    x_base = torch.randn(12, 24, dtype=dtype)
    w_base = torch.randn(16, 24, dtype=dtype)
    x_base[0, :4] = torch.tensor(1.25, dtype=dtype)
    w_base[0, :4] = torch.tensor(0.75, dtype=dtype)
    g_lin = torch.randn(12, 16, dtype=dtype)

    with route_storage(mode):
        x_c = x_base.clone().requires_grad_(True)
        w_c = w_base.clone().requires_grad_(True)
        y_c = F.tropical_dilation(x_c, w_c)
        y_c.backward(g_lin)

        with _disable_cpp():
            x_r = x_base.clone().requires_grad_(True)
            w_r = w_base.clone().requires_grad_(True)
            y_r = F.tropical_dilation(x_r, w_r)
            y_r.backward(g_lin)

    assert torch.equal(y_c, y_r)
    assert torch.allclose(x_c.grad, x_r.grad, atol=tol, rtol=tol)
    assert torch.allclose(w_c.grad, w_r.grad, atol=tol, rtol=tol)

    # 2. Depthwise causal 1D morph conv
    xc_base = torch.randn(2, 8, 17, dtype=dtype)
    wc_base = torch.randn(8, 5, dtype=dtype)
    bc_base = torch.randn(8, dtype=dtype)
    gc = torch.randn(2, 8, 17, dtype=dtype)

    with route_storage(mode):
        xc1 = xc_base.clone().requires_grad_(True)
        wc1 = wc_base.clone().requires_grad_(True)
        bc1 = bc_base.clone().requires_grad_(True)
        yc1 = F.depthwise_morph_conv1d(xc1, wc1, bc1, dilation=2, mode="dilation")
        yc1.backward(gc)

        with _disable_cpp():
            xc2 = xc_base.clone().requires_grad_(True)
            wc2 = wc_base.clone().requires_grad_(True)
            bc2 = bc_base.clone().requires_grad_(True)
            yc2 = F.depthwise_morph_conv1d(xc2, wc2, bc2, dilation=2, mode="dilation")
            yc2.backward(gc)

    assert torch.equal(yc1, yc2)
    assert torch.allclose(xc1.grad, xc2.grad, atol=tol, rtol=tol)
    assert torch.allclose(wc1.grad, wc2.grad, atol=tol, rtol=tol)

    # 3. FlashTropicalAttention
    q_base = torch.randn(2, 2, 13, 16, dtype=dtype)
    k_base = torch.randn(2, 2, 15, 16, dtype=dtype)
    v_base = torch.randn(2, 2, 15, 16, dtype=dtype)
    ga = torch.randn(2, 2, 13, 16, dtype=dtype)

    with route_storage(mode):
        q1 = q_base.clone().requires_grad_(True)
        k1 = k_base.clone().requires_grad_(True)
        v1 = v_base.clone().requires_grad_(True)
        ya1 = F.flash_tropical_attention(q1, k1, v1, score_variant="hilbert")
        ya1.backward(ga)

        with _disable_cpp():
            q2 = q_base.clone().requires_grad_(True)
            k2 = k_base.clone().requires_grad_(True)
            v2 = v_base.clone().requires_grad_(True)
            ya2 = F.flash_tropical_attention(q2, k2, v2, score_variant="hilbert")
            ya2.backward(ga)

    assert torch.equal(ya1, ya2)
    assert torch.allclose(q1.grad, q2.grad, atol=tol, rtol=tol)
    assert torch.allclose(k1.grad, k2.grad, atol=tol, rtol=tol)
    assert torch.allclose(v1.grad, v2.grad, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_bf16_fp16_full_models_retain_zero_float_activations(dtype):
    torch.manual_seed(12)
    morph = tt.models.MorphSSM(
        d_model=32, n_layers=2, kernel_size=5, vocab_size=16,
        task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
    ).to(dtype)
    morph.set_tau(0)
    xformer = tt.models.TropicalTransformer(
        d_model=32, n_heads=2, n_layers=2, d_ff=64, dropout=0.0, tau=0.0,
        score_variant="hilbert", use_flash=True, task_type="lm", vocab_size=16,
    ).to(dtype)
    xformer.set_tau(0)

    ids = torch.randint(0, 16, (2, 16))
    for model in (morph, xformer):
        with route_storage("packed"), measure_saved_tensors(model) as mem:
            out = model(ids)
            assert out.dtype == dtype
            out.float().sum().backward()
        assert mem["float_activation_bytes"] == 0
        assert mem["route_bytes"] > 0


@requires_mps
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_mps_gpu_flash_tropical_attention_parity_and_zero_floats(dtype):
    torch.manual_seed(88)
    tol = 1e-2 if dtype == torch.float16 else 1e-5
    model_cpu = tt.models.TropicalTransformer(
        d_model=32, n_heads=4, n_layers=2, d_ff=64, dropout=0.0, tau=0.0,
        score_variant="hilbert", use_flash=True, task_type="lm", vocab_size=20,
    ).to(dtype)
    model_cpu.set_tau(0)
    import copy
    model_mps = copy.deepcopy(model_cpu).to("mps")

    ids_cpu = torch.randint(0, 20, (2, 24))
    ids_mps = ids_cpu.to("mps")

    with route_storage("packed"), measure_saved_tensors(model_cpu) as mem_cpu:
        y_cpu = model_cpu(ids_cpu)
        y_cpu.float().sum().backward()

    with route_storage("packed"), measure_saved_tensors(model_mps) as mem_mps:
        y_mps = model_mps(ids_mps)
        y_mps.float().sum().backward()

    assert mem_mps["float_activation_bytes"] == 0
    assert mem_mps["route_bytes"] == mem_cpu["route_bytes"]
    assert torch.allclose(y_mps.cpu(), y_cpu, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# 4. torch.library.custom_op + torch.compile(fullgraph=True) Integration
# ---------------------------------------------------------------------------


@pytest.mark.skipif(not custom_ops_available(), reason="torch.library.custom_op unavailable")
@pytest.mark.parametrize("mode", ["compact", "packed"])
def test_custom_ops_fullgraph_compile_zero_breaks_and_exact_grads(mode):
    torch.manual_seed(61)

    class MiniFlashBlock(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.attn = tt.nn.FlashTropicalAttention(32, 4, score_variant="hilbert", tau=0.0)
            self.ffn1 = tt.nn.TropicalDilation(32, 48, use_softmax=False, tau=0.0)
            self.ffn2 = tt.nn.TropicalLinear(48, 32, use_softmin=False, tau=0.0)

        def forward(self, x):
            h = x + self.attn(x, causal_mask=True)
            B, L, D = h.shape
            f = self.ffn2(self.ffn1(h.reshape(B * L, D))).reshape(B, L, D)
            return h + f

    block_eager = MiniFlashBlock()
    import copy
    block_comp = copy.deepcopy(block_eager)
    x_base = torch.randn(2, 12, 32)
    g_out = torch.randn(2, 12, 32)

    with route_storage(mode):
        x_e = x_base.clone().requires_grad_(True)
        y_e = block_eager(x_e)
        y_e.backward(g_out)

        with custom_ops_mode(True):
            if mode == "compact":
                # Confirm closure_report automatically disables custom_ops when TorchDispatchMode runs
                rep = tt.closure_report(block_eager, x_base)
                assert rep["inference_closed"], rep

            compiled = torch.compile(block_comp, backend="aot_eager", fullgraph=True)
            x_c = x_base.clone().requires_grad_(True)
            with record_routes(mode) as rec:
                y_c = compiled(x_c)
                y_c.backward(g_out)
            assert len(rec) > 0

    assert torch.allclose(y_c, y_e, atol=1e-5, rtol=1e-5)
    assert torch.allclose(x_c.grad, x_e.grad, atol=1e-5, rtol=1e-5)
    for (n1, p1), (_n2, p2) in zip(block_eager.named_parameters(), block_comp.named_parameters()):
        assert p1.grad is not None and p2.grad is not None, n1
        assert torch.allclose(p1.grad, p2.grad, atol=1e-5, rtol=1e-5), n1


# ---------------------------------------------------------------------------
# 5. Tile-Accurate Triton Kernel Simulator Tests (runs all @triton.jit kernels on CPU)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("largest", [True, False])
@pytest.mark.parametrize("is_packed", [False, True])
def test_triton_sim_tropical_linear_fwd_bwd_and_gumbel(dtype, largest, is_packed):
    torch.manual_seed(101)
    tol = 2e-2 if dtype == torch.bfloat16 else (5e-3 if dtype == torch.float16 else 1e-5)
    rows, out_f, in_f = 19, 37, 41  # non-multiples of BLOCK_M/N/K=32
    x = torch.randn(rows, in_f, dtype=dtype)
    w = torch.randn(out_f, in_f, dtype=dtype)
    # Inject exact tie at (0, 0)
    x[0, :3] = torch.tensor(1.5, dtype=dtype)
    w[0, :3] = torch.tensor(0.5, dtype=dtype)
    g_out = torch.randn(rows, out_f, dtype=dtype)

    out_tri, route_tri = triton_tropical_linear_forward(
        x, w, largest=largest, route_dtype=torch.uint8,
        gumbel_tau=0.35, gumbel_seed=777, gumbel_hard_value=False,
        _kernels=_SIM_KERNELS,
    )
    out_ref, route_ref = F._hard_tropical_linear_forward(
        x, w, largest=largest, gumbel_tau=0.35, gumbel_seed=777, gumbel_hard_value=False,
    )
    assert torch.allclose(out_tri, out_ref, atol=tol, rtol=tol)
    assert torch.equal(route_tri.to(torch.int64), route_ref)

    bw = 6  # ceil(log2(41)) == 6
    if is_packed:
        stored = triton_pack_routes(route_tri, bw, _kernels=_SIM_KERNELS)
        assert stored is not None
        unpacked = triton_unpack_routes(stored, bw, route_tri.numel(), _kernels=_SIM_KERNELS)
        assert unpacked is not None
        assert torch.equal(unpacked.reshape_as(route_ref), route_ref)
    else:
        stored = route_tri

    gx_tri, gw_tri = triton_tropical_linear_backward(
        g_out, stored, in_f, need_x=True, need_w=True,
        is_packed=is_packed, bit_width=bw if is_packed else 0,
        _kernels=_SIM_KERNELS,
    )
    x_r = x.clone().requires_grad_(True)
    w_r = w.clone().requires_grad_(True)
    with _disable_cpp(), gumbel_route(tau=0.35, seed=None):
        # Compute reference scatter-add from route_ref directly
        gx_ref = torch.zeros_like(x_r)
        gx_ref.scatter_add_(1, route_ref, g_out)
        gw_ref = torch.zeros_like(w_r)
        for o in range(out_f):
            gw_ref[o].scatter_add_(0, route_ref[:, o], g_out[:, o])

    assert gx_tri is not None and gw_tri is not None
    assert torch.allclose(gx_tri, gx_ref, atol=tol, rtol=tol)
    assert torch.allclose(gw_tri, gw_ref, atol=tol, rtol=tol)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_packed", [False, True])
def test_triton_sim_morph_conv1d_fwd_and_bwd(dtype, is_packed):
    torch.manual_seed(202)
    tol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    B, C, L, K, dil = 2, 9, 35, 5, 2
    x = torch.randn(B, C, L, dtype=dtype)
    w = torch.randn(C, K, dtype=dtype)
    b = torch.randn(C, dtype=dtype)
    g_out = torch.randn(B, C, L, dtype=dtype)

    out_tri, route_tri = triton_morph_conv1d_forward(
        x, w, b, dilation=dil, largest=True, route_dtype=torch.uint8,
        _kernels=_SIM_KERNELS,
    )
    bw = 3  # ceil(log2(5)) == 3
    stored = triton_pack_routes(route_tri, bw, _kernels=_SIM_KERNELS) if is_packed else route_tri
    assert stored is not None
    gx_tri, gw_tri = triton_morph_conv1d_backward(
        g_out, stored, K, dilation=dil, need_x=True, need_w=True,
        is_packed=is_packed, bit_width=bw if is_packed else 0,
        _kernels=_SIM_KERNELS,
    )

    x_r = x.clone().requires_grad_(True)
    w_r = w.clone().requires_grad_(True)
    b_r = b.clone().requires_grad_(True)
    with _disable_cpp():
        out_ref = F.depthwise_morph_conv1d(x_r, w_r, b_r, dilation=dil, mode="dilation")
        out_ref.backward(g_out)

    assert torch.allclose(out_tri, out_ref, atol=tol, rtol=tol)
    assert gx_tri is not None and gw_tri is not None
    assert torch.allclose(gx_tri, x_r.grad, atol=tol, rtol=tol)
    assert torch.allclose(gw_tri, w_r.grad, atol=tol, rtol=tol)


@pytest.mark.parametrize("score_variant", ["hilbert", "dot_product", "l_inf"])
@pytest.mark.parametrize("agg_largest", [True, False])
@pytest.mark.parametrize("causal", [False, True])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("is_packed", [False, True])
def test_triton_sim_flash_tropical_attention_fwd_and_bwd(
    score_variant, agg_largest, causal, dtype, is_packed
):
    torch.manual_seed(303)
    tol = 3e-2 if dtype == torch.bfloat16 else 1e-5
    B, H, Lq, Lk, D = 2, 2, 19, (19 if causal else 23), 12  # non-pow2 D=12, non-tile Lq/Lk
    q = torch.randn(B, H, Lq, D, dtype=dtype)
    k = torch.randn(B, H, Lk, D, dtype=dtype)
    v = torch.randn(B, H, Lk, D, dtype=dtype)
    # Inject exact ties
    q[0, 0, 1, :3] = torch.tensor(1.0, dtype=dtype)
    k[0, 0, 0, :3] = torch.tensor(0.5, dtype=dtype)
    g_out = torch.randn(B, H, Lq, D, dtype=dtype)

    out_tri, rj, rd1, rd2 = triton_flash_tropical_attention_forward(
        q, k, v,
        score_variant=score_variant,
        agg_largest=agg_largest,
        causal=causal,
        route_j_dtype=torch.uint8,
        route_d1_dtype=torch.uint8,
        route_d2_dtype=torch.uint8,
        _kernels=_SIM_KERNELS,
    )

    bw_j = 5   # ceil(log2(23))
    bw_d1 = 4  # ceil(log2(12))
    bw_d2 = 4 if score_variant == "hilbert" else (2 if score_variant == "l_inf" else 0)
    if is_packed:
        sj = triton_pack_routes(rj, bw_j, _kernels=_SIM_KERNELS)
        sd1 = triton_pack_routes(rd1, bw_d1, _kernels=_SIM_KERNELS)
        sd2 = triton_pack_routes(rd2, bw_d2, _kernels=_SIM_KERNELS) if rd2 is not None else None
    else:
        sj, sd1, sd2 = rj, rd1, rd2
    assert sj is not None and sd1 is not None

    gq_tri, gk_tri, gv_tri = triton_flash_tropical_attention_backward(
        g_out, sj, sd1, sd2,
        lk=Lk,
        score_variant=score_variant,
        need_q=True, need_k=True, need_v=True,
        is_packed=is_packed,
        bit_width_j=bw_j if is_packed else 0,
        bit_width_d1=bw_d1 if is_packed else 0,
        bit_width_d2=bw_d2 if is_packed else 0,
        _kernels=_SIM_KERNELS,
    )

    q_r = q.clone().requires_grad_(True)
    k_r = k.clone().requires_grad_(True)
    v_r = v.clone().requires_grad_(True)
    agg_name = "argmax" if agg_largest else "min"
    out_ref = F.flash_tropical_attention(
        q_r, k_r, v_r, score_variant=score_variant, agg_variant=agg_name, causal=causal
    )
    out_ref.backward(g_out)

    assert torch.allclose(out_tri, out_ref, atol=tol, rtol=tol)
    assert gq_tri is not None and gk_tri is not None and gv_tri is not None
    assert torch.allclose(gq_tri, q_r.grad, atol=tol, rtol=tol)
    assert torch.allclose(gk_tri, k_r.grad, atol=tol, rtol=tol)
    assert torch.allclose(gv_tri, v_r.grad, atol=tol, rtol=tol)


# ---------------------------------------------------------------------------
# 6. Real CUDA + Triton Hardware Tests (run automatically on GPU runners)
# ---------------------------------------------------------------------------


@requires_triton
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("mode", ["compact", "packed"])
def test_cuda_triton_flash_tropical_end_to_end(dtype, mode):
    torch.manual_seed(909)
    tol = 3e-2 if dtype == torch.bfloat16 else (1e-2 if dtype == torch.float16 else 1e-5)
    q = torch.randn(2, 4, 64, 32, device="cuda", dtype=dtype, requires_grad=True)
    k = torch.randn(2, 4, 64, 32, device="cuda", dtype=dtype, requires_grad=True)
    v = torch.randn(2, 4, 64, 32, device="cuda", dtype=dtype, requires_grad=True)
    g = torch.randn(2, 4, 64, 32, device="cuda", dtype=dtype)

    with route_storage(mode):
        y = F.flash_tropical_attention(q, k, v, score_variant="hilbert", causal=True)
        y.backward(g)

    q_cpu = q.detach().cpu().requires_grad_(True)
    k_cpu = k.detach().cpu().requires_grad_(True)
    v_cpu = v.detach().cpu().requires_grad_(True)
    with route_storage(mode):
        y_cpu = F.flash_tropical_attention(q_cpu, k_cpu, v_cpu, score_variant="hilbert", causal=True)
        y_cpu.backward(g.cpu())

    assert torch.allclose(y.cpu(), y_cpu, atol=tol, rtol=tol)
    assert torch.allclose(q.grad.cpu(), q_cpu.grad, atol=tol, rtol=tol)
    assert torch.allclose(k.grad.cpu(), k_cpu.grad, atol=tol, rtol=tol)
    assert torch.allclose(v.grad.cpu(), v_cpu.grad, atol=tol, rtol=tol)


def test_flash_tropical_pareto_benchmark_smoke(tmp_path):
    from scripts.route_certificates.flash_tropical_pareto_benchmark import main

    out_json = tmp_path / "pareto_smoke.json"
    rc = main(["--device", "cpu", "--scale", "tiny", "--dtypes", "float32", "--warmup", "1", "--repeats", "1", "--output", str(out_json)])
    assert rc == 0
    assert out_json.is_file()
