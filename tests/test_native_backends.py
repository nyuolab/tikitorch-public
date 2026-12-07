"""Tests for the native C++17 CPU backend and optional Triton CUDA backend."""

from __future__ import annotations

import os
from contextlib import contextmanager

import pytest
import torch

import tikitorch as tt
from tikitorch import functional as F
from tikitorch.autodiff import route_storage
from tikitorch.autodiff.device_tape import pack_tensor, unpack_tensor
from tikitorch.backend.cpp_backend import cpp_available
from tikitorch.backend.triton_backend import (
    TritonBackend,
    triton_available,
    triton_pack_routes,
    triton_tropical_linear_forward,
    triton_unpack_routes,
)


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


# ---------------------------------------------------------------------------
# C++17 CPU kernel parity tests
# ---------------------------------------------------------------------------


@requires_cpp
@pytest.mark.parametrize("op_name", ["tropical_linear", "tropical_dilation"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("mode", ["compact", "packed", "int64"])
@pytest.mark.parametrize("shape", [(1, 17, 23), (32, 64, 48), (0, 8, 8), (4, 0, 8)])
def test_cpp_tropical_linear_matches_reference(op_name, dtype, mode, shape):
    rows, out_f, in_f = shape
    torch.manual_seed(17)
    x_base = torch.randn(rows, in_f, dtype=dtype)
    w_base = torch.randn(out_f, in_f, dtype=dtype)
    g_out = torch.randn(rows, out_f, dtype=dtype)
    fn = getattr(F, op_name)

    with route_storage(mode):
        x_cpp = x_base.clone().requires_grad_(True)
        w_cpp = w_base.clone().requires_grad_(True)
        y_cpp = fn(x_cpp, w_cpp)
        y_cpp.backward(g_out)

        with _disable_cpp():
            x_ref = x_base.clone().requires_grad_(True)
            w_ref = w_base.clone().requires_grad_(True)
            y_ref = fn(x_ref, w_ref)
            y_ref.backward(g_out)

    assert torch.equal(y_cpp, y_ref)
    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose(x_cpp.grad, x_ref.grad, atol=tol, rtol=tol)
    assert torch.allclose(w_cpp.grad, w_ref.grad, atol=tol, rtol=tol)


@requires_cpp
@pytest.mark.parametrize("op_name", ["tropical_linear", "tropical_dilation"])
def test_cpp_tropical_linear_exact_ties_and_nan_propagation(op_name):
    fn = getattr(F, op_name)
    # Exact multi-way ties: lowest candidate index must win.
    x = torch.tensor([[1.0, 2.0, 3.0, 4.0], [float("nan"), 1.0, 2.0, 3.0], [1.0, 2.0, float("nan"), 3.0]], requires_grad=True)
    w = torch.tensor([[4.0, 3.0, 2.0, 1.0], [0.0, 0.0, 0.0, 0.0]], requires_grad=True)
    g = torch.tensor([[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]])

    y_cpp = fn(x, w)
    y_cpp.backward(g)
    gx_cpp, gw_cpp = x.grad.clone(), w.grad.clone()

    x.grad = None
    w.grad = None
    with _disable_cpp():
        y_ref = fn(x, w)
        y_ref.backward(g)

    assert torch.equal(torch.isnan(y_cpp), torch.isnan(y_ref))
    finite = ~torch.isnan(y_ref)
    assert torch.equal(y_cpp[finite], y_ref[finite])
    assert torch.equal(gx_cpp, x.grad)
    assert torch.equal(gw_cpp, w.grad)


@requires_cpp
def test_cpp_tropical_linear_noncontiguous_inputs():
    torch.manual_seed(5)
    x_full = torch.randn(10, 40)
    w_full = torch.randn(24, 40)
    x_cpp = x_full[::2, ::2].requires_grad_(True)
    w_cpp = w_full[::2, ::2].requires_grad_(True)
    g = torch.randn(5, 12)

    y_cpp = F.tropical_dilation(x_cpp, w_cpp)
    y_cpp.backward(g)

    x_ref = x_full[::2, ::2].clone().requires_grad_(True)
    w_ref = w_full[::2, ::2].clone().requires_grad_(True)
    with _disable_cpp():
        y_ref = F.tropical_dilation(x_ref, w_ref)
        y_ref.backward(g)

    assert torch.equal(y_cpp, y_ref)
    assert torch.allclose(x_cpp.grad, x_ref.grad, atol=1e-5, rtol=1e-5)
    assert torch.allclose(w_cpp.grad, w_ref.grad, atol=1e-5, rtol=1e-5)


@requires_cpp
@pytest.mark.parametrize("conv_mode", ["dilation", "erosion"])
@pytest.mark.parametrize("dilation", [1, 2, 4])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("r_mode", ["compact", "packed", "int64"])
def test_cpp_morph_conv1d_matches_reference(conv_mode, dilation, dtype, r_mode):
    torch.manual_seed(23)
    B, C, L, K = 3, 12, 19, 5
    x_base = torch.randn(B, C, L, dtype=dtype)
    w_base = torch.randn(C, K, dtype=dtype)
    b_base = torch.randn(C, dtype=dtype)
    # Inject exact ties in channel 0
    w_base[0].fill_(0.0)
    x_base[0, 0].fill_(1.0)
    g_out = torch.randn(B, C, L, dtype=dtype)

    with route_storage(r_mode):
        x_cpp = x_base.clone().requires_grad_(True)
        w_cpp = w_base.clone().requires_grad_(True)
        b_cpp = b_base.clone().requires_grad_(True)
        y_cpp = F.depthwise_morph_conv1d(x_cpp, w_cpp, b_cpp, dilation=dilation, mode=conv_mode, group_size=1)
        y_cpp.backward(g_out)

        with _disable_cpp():
            x_ref = x_base.clone().requires_grad_(True)
            w_ref = w_base.clone().requires_grad_(True)
            b_ref = b_base.clone().requires_grad_(True)
            y_ref = F.depthwise_morph_conv1d(x_ref, w_ref, b_ref, dilation=dilation, mode=conv_mode, group_size=1)
            y_ref.backward(g_out)

    tol = 1e-12 if dtype == torch.float64 else 1e-5
    assert torch.allclose(y_cpp, y_ref, atol=tol, rtol=tol)
    assert torch.allclose(x_cpp.grad, x_ref.grad, atol=tol, rtol=tol)
    assert torch.allclose(w_cpp.grad, w_ref.grad, atol=tol, rtol=tol)
    assert torch.allclose(b_cpp.grad, b_ref.grad, atol=tol, rtol=tol)


@requires_cpp
@pytest.mark.parametrize("width", [0, 1, 2, 3, 5, 7, 8, 9, 13, 16, 20, 31, 57, 62])
@pytest.mark.parametrize("count", [0, 1, 7, 64, 1025])
def test_cpp_bitpack_unpack_exact_bit_parity(width, count):
    torch.manual_seed(width * 100 + count)
    if width == 0 or count == 0:
        values = torch.zeros(count, dtype=torch.int64)
    else:
        hi = min(1 << width, (1 << 62))
        values = torch.randint(0, hi, (count,), dtype=torch.int64)

    packed_cpp = pack_tensor(values, width)
    unpacked_cpp = unpack_tensor(packed_cpp, width, count)

    with _disable_cpp():
        packed_ref = pack_tensor(values, width)
        unpacked_ref = unpack_tensor(packed_ref, width, count)

    assert torch.equal(packed_cpp, packed_ref)
    assert torch.equal(unpacked_cpp, unpacked_ref)
    assert torch.equal(unpacked_cpp, values)


@requires_cpp
def test_cpp_bypasses_cleanly_under_audit_and_compile():
    torch.manual_seed(0)
    layer = tt.nn.TropicalDilation(16, 16, use_softmax=False, tau=0.0)
    x = torch.randn(4, 16, requires_grad=True)
    # 1. Audit must observe clean ATen ops (zero unknown-operation).
    report = tt.closure_report(layer, x)
    assert report["inference_closed"], report

    # 2. torch.compile(fullgraph=True) must trace cleanly with zero graph breaks.
    compiled = torch.compile(layer, fullgraph=True)
    y_c = compiled(x)
    y_c.sum().backward()
    assert x.grad is not None


# ---------------------------------------------------------------------------
# Triton CUDA backend registration & GPU parity tests
# ---------------------------------------------------------------------------


def test_triton_backend_registered_and_safe_without_cuda():
    assert "triton" in tt.backend.list_backends()
    backend = tt.backend.get_backend("triton")
    assert isinstance(backend, TritonBackend)
    assert backend.is_available() == triton_available()
    assert backend.capabilities().op_dispatch is True


@requires_triton
@pytest.mark.parametrize("largest", [True, False])
def test_triton_tropical_linear_matches_reference_cuda(largest):
    torch.manual_seed(42)
    x = torch.randn(64, 256, device="cuda", dtype=torch.float32)
    w = torch.randn(192, 256, device="cuda", dtype=torch.float32)
    # Force an exact tie at row 0
    x[0, 5] = 2.0
    w[0, 5] = 3.0
    x[0, 9] = 1.0
    w[0, 9] = 4.0

    out_tri, route_tri = triton_tropical_linear_forward(x, w, largest=largest, route_dtype=torch.int64)
    out_ref, route_ref = F._hard_tropical_linear_forward(x, w, largest=largest)
    assert torch.allclose(out_tri, out_ref, atol=1e-5, rtol=1e-5)
    assert torch.equal(route_tri, route_ref)


@requires_triton
@pytest.mark.parametrize("width", [1, 3, 5, 8, 9, 13])
def test_triton_bitpack_unpack_matches_reference_cuda(width):
    torch.manual_seed(width)
    count = 4099
    values = torch.randint(0, 1 << width, (count,), device="cuda", dtype=torch.int64)
    packed = triton_pack_routes(values, width)
    assert packed is not None
    unpacked = triton_unpack_routes(packed, width, count)
    assert unpacked is not None
    assert torch.equal(unpacked, values)
