"""Optional Triton CUDA backend for SRAM-tiled tropical ops and GPU bit-packing.

This backend eliminates 3-D ``(rows, out_features, in_features)`` candidate
materialization in GPU HBM by tiling candidate additions inside SRAM (analogous
to FlashAttention tiling) while preserving TikiTorch's exact first-index tie
convention and emitting compact (``uint8``/``int16``/``int32``) or bit-packed
winner routes directly.

On machines without CUDA or ``triton``, this module imports cleanly and
:func:`triton_available` returns ``False``; all ops fall back transparently to
the registered PyTorch reference implementation.
"""

from __future__ import annotations

from typing import Optional

import torch

from .registry import Backend, BackendCapabilities

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    triton = None  # type: ignore[assignment]
    tl = None  # type: ignore[assignment]
    _HAS_TRITON = False


def triton_available() -> bool:
    """Whether Triton and a CUDA device are available in this environment."""
    return bool(_HAS_TRITON and torch.cuda.is_available())


if _HAS_TRITON:

    @triton.jit
    def _philox_centered_gumbel_2d(
        seed_lo,
        seed_hi,
        offs_m,
        offs_n,
        k_idx,
    ):
        """Stateless 10-round Philox-4x32 centered Gumbel matching C++17 & Python."""
        c0 = offs_m[:, None].to(tl.uint32) + tl.zeros((1, 1), dtype=tl.uint32) * offs_n[None, :].to(tl.uint32)
        c1 = offs_n[None, :].to(tl.uint32) + tl.zeros((1, 1), dtype=tl.uint32) * offs_m[:, None].to(tl.uint32)
        c2 = tl.full(c0.shape, k_idx >> 2, dtype=tl.uint32)
        c3 = tl.zeros(c0.shape, dtype=tl.uint32)
        k0 = tl.full(c0.shape, seed_lo, dtype=tl.uint32)
        k1 = tl.full(c0.shape, seed_hi, dtype=tl.uint32)

        M0 = tl.full(c0.shape, 0xD2511F53, dtype=tl.uint64)
        M1 = tl.full(c0.shape, 0xCD9E8D57, dtype=tl.uint64)
        W0 = tl.full(c0.shape, 0x9E3779B9, dtype=tl.uint32)
        W1 = tl.full(c0.shape, 0xBB67AE85, dtype=tl.uint32)

        for r in tl.static_range(10):
            p0 = M0 * c0.to(tl.uint64)
            p1 = M1 * c2.to(tl.uint64)
            hi0 = (p0 >> 32).to(tl.uint32)
            lo0 = p0.to(tl.uint32)
            hi1 = (p1 >> 32).to(tl.uint32)
            lo1 = p1.to(tl.uint32)
            c0 = hi1 ^ c1 ^ k0
            c1 = lo1
            c2 = hi0 ^ c3 ^ k1
            c3 = lo0
            if r < 9:
                k0 = k0 + W0
                k1 = k1 + W1

        lane = k_idx & 3
        rnd = tl.where(lane == 0, c0, tl.where(lane == 1, c1, tl.where(lane == 2, c2, c3)))
        u = ((rnd >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)
        return -tl.log(-tl.log(u)) - 0.5772156649015329

    @triton.jit
    def _tropical_linear_fwd_kernel(
        x_ptr,
        w_ptr,
        out_ptr,
        route_ptr,
        rows,
        out_features,
        in_features,
        stride_xm,
        stride_xk,
        stride_wn,
        stride_wk,
        stride_om,
        stride_on,
        signed_tau,
        seed_lo,
        seed_hi,
        LARGEST: tl.constexpr,
        HAS_GUMBEL: tl.constexpr,
        HARD_VALUE: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_K: tl.constexpr,
    ):
        pid_m = tl.program_id(0)
        pid_n = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        mask_m = offs_m < rows
        mask_n = offs_n < out_features

        init_val = -float("inf") if LARGEST else float("inf")
        best_val = tl.full((BLOCK_M, BLOCK_N), init_val, dtype=tl.float32)
        best_clean = tl.full((BLOCK_M, BLOCK_N), init_val, dtype=tl.float32)
        best_idx = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
        has_nan = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int1)

        for k0 in range(0, in_features, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < in_features
            # Load x tile (BLOCK_M, BLOCK_K) and w tile (BLOCK_N, BLOCK_K).
            x_tile = tl.load(
                x_ptr + offs_m[:, None] * stride_xm + offs_k[None, :] * stride_xk,
                mask=mask_m[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)
            w_tile = tl.load(
                w_ptr + offs_n[:, None] * stride_wn + offs_k[None, :] * stride_wk,
                mask=mask_n[:, None] & mask_k[None, :],
                other=0.0,
            ).to(tl.float32)

            # Iterate across the K-tile in registers (zero 3-D HBM allocation).
            for kk in range(BLOCK_K):
                k_idx = k0 + kk
                if k_idx < in_features:
                    xk = tl.sum(
                        tl.where(tl.arange(0, BLOCK_K)[None, :] == kk, x_tile, 0.0), axis=1
                    )
                    wk = tl.sum(
                        tl.where(tl.arange(0, BLOCK_K)[None, :] == kk, w_tile, 0.0), axis=1
                    )
                    raw_cand = xk[:, None] + wk[None, :]
                    cand = raw_cand
                    if HAS_GUMBEL:
                        g = _philox_centered_gumbel_2d(seed_lo, seed_hi, offs_m, offs_n, k_idx)
                        cand = raw_cand + signed_tau * g
                    cand_is_nan = cand != cand
                    first_entry = k_idx == 0
                    if LARGEST:
                        better = cand > best_val
                    else:
                        better = cand < best_val
                    # Strict inequality keeps lowest index on exact ties; first NaN sticks.
                    take = (~has_nan) & (first_entry | cand_is_nan | better)
                    best_val = tl.where(take, cand, best_val)
                    best_clean = tl.where(take, raw_cand, best_clean)
                    best_idx = tl.where(take, k_idx, best_idx)
                    has_nan = has_nan | cand_is_nan

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        route_ptrs = route_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        mask_mn = mask_m[:, None] & mask_n[None, :]
        final_val = best_clean if (HAS_GUMBEL and HARD_VALUE) else best_val
        tl.store(out_ptrs, final_val, mask=mask_mn)
        tl.store(route_ptrs, best_idx, mask=mask_mn)

    @triton.jit
    def _pack_routes_kernel(
        src_ptr,
        dst_ptr,
        count,
        nbytes,
        WIDTH: tl.constexpr,
        BLOCK_B: tl.constexpr,
    ):
        pid = tl.program_id(0)
        byte_idx = pid * BLOCK_B + tl.arange(0, BLOCK_B)
        mask_b = byte_idx < nbytes
        base_bit = byte_idx * 8
        out_byte = tl.zeros((BLOCK_B,), dtype=tl.int32)
        for bit in range(8):
            pos = base_bit + bit
            elem = pos // WIDTH
            intra = pos % WIDTH
            valid = mask_b & (elem < count)
            code = tl.load(src_ptr + elem, mask=valid, other=0).to(tl.int64)
            bit_val = ((code >> intra) & 1).to(tl.int32)
            out_byte = out_byte | (tl.where(valid, bit_val, 0) << bit)
        tl.store(dst_ptr + byte_idx, out_byte.to(tl.uint8), mask=mask_b)

    @triton.jit
    def _unpack_routes_kernel(
        src_ptr,
        dst_ptr,
        count,
        WIDTH: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        pid = tl.program_id(0)
        elem = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        mask_e = elem < count
        start_bit = elem * WIDTH
        acc = tl.zeros((BLOCK_E,), dtype=tl.int64)
        for bit in range(WIDTH):
            pos = start_bit + bit
            byte_val = tl.load(src_ptr + (pos // 8), mask=mask_e, other=0).to(tl.int64)
            bit_val = (byte_val >> (pos % 8)) & 1
            acc = acc | (bit_val << bit)
        tl.store(dst_ptr + elem, acc, mask=mask_e)


def triton_tropical_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    largest: bool,
    route_dtype: torch.dtype = torch.int64,
    gumbel_tau: float = 0.0,
    gumbel_seed: int = 0,
    gumbel_hard_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SRAM-tiled Triton CUDA forward emitting ``(out, route)``."""
    if not triton_available():
        raise RuntimeError("Triton CUDA backend is unavailable on this machine")
    if x.device.type != "cuda" or weight.device.type != "cuda":
        raise ValueError("Triton backend requires CUDA tensors")
    if x.dtype != torch.float32 or weight.dtype != torch.float32:
        raise ValueError("Triton tropical linear currently targets float32 CUDA tensors")

    out_features, in_features = weight.shape
    rows = x.numel() // in_features
    output_shape = (*x.shape[:-1], out_features)
    if rows == 0 or out_features == 0:
        return (
            torch.empty(output_shape, dtype=x.dtype, device=x.device),
            torch.empty(output_shape, dtype=route_dtype, device=x.device),
        )

    xc = x.detach().reshape(rows, in_features).contiguous()
    wc = weight.detach().contiguous()
    out = torch.empty((rows, out_features), dtype=torch.float32, device=x.device)
    route_i32 = torch.empty((rows, out_features), dtype=torch.int32, device=x.device)

    has_gumbel = float(gumbel_tau) > 0.0
    signed_tau = float(gumbel_tau) if largest else -float(gumbel_tau)
    u64_seed = int(gumbel_seed) & 0xFFFFFFFFFFFFFFFF
    seed_lo = u64_seed & 0xFFFFFFFF
    seed_hi = (u64_seed >> 32) & 0xFFFFFFFF

    BLOCK_M = 32
    BLOCK_N = 32
    BLOCK_K = 32
    grid = (triton.cdiv(rows, BLOCK_M), triton.cdiv(out_features, BLOCK_N))
    _tropical_linear_fwd_kernel[grid](
        xc, wc, out, route_i32,
        rows, out_features, in_features,
        xc.stride(0), xc.stride(1),
        wc.stride(0), wc.stride(1),
        out.stride(0), out.stride(1),
        signed_tau, seed_lo, seed_hi,
        LARGEST=bool(largest),
        HAS_GUMBEL=has_gumbel,
        HARD_VALUE=bool(gumbel_hard_value),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    route = route_i32 if route_dtype == torch.int32 else route_i32.to(route_dtype)
    return out.reshape(output_shape), route.reshape(output_shape)


def triton_pack_routes(values: torch.Tensor, width: int) -> Optional[torch.Tensor]:
    """Single-launch Triton GPU LSB-first bit packing, or ``None`` if unavailable."""
    if not triton_available() or values.device.type != "cuda":
        return None
    flat = values.detach().reshape(-1).to(torch.int64).contiguous()
    count = flat.numel()
    nbytes = (count * width + 7) // 8
    if nbytes == 0 or width == 0:
        return torch.empty(0, dtype=torch.uint8, device=values.device)
    dst = torch.empty(nbytes, dtype=torch.uint8, device=values.device)
    BLOCK_B = 256
    grid = (triton.cdiv(nbytes, BLOCK_B),)
    _pack_routes_kernel[grid](flat, dst, count, nbytes, WIDTH=int(width), BLOCK_B=BLOCK_B)
    return dst


def triton_unpack_routes(payload: torch.Tensor, width: int, count: int) -> Optional[torch.Tensor]:
    """Single-launch Triton GPU LSB-first bit unpacking, or ``None`` if unavailable."""
    if not triton_available() or payload.device.type != "cuda":
        return None
    if width == 0 or count == 0:
        return torch.zeros(count, dtype=torch.int64, device=payload.device)
    src = payload.detach().contiguous()
    dst = torch.empty(count, dtype=torch.int64, device=payload.device)
    BLOCK_E = 256
    grid = (triton.cdiv(count, BLOCK_E),)
    _unpack_routes_kernel[grid](src, dst, count, WIDTH=int(width), BLOCK_E=BLOCK_E)
    return dst


class TritonBackend(Backend):
    """Pluggable CUDA/Triton backend for SRAM-tiled tropical ops."""

    name = "triton"

    def is_available(self) -> bool:
        return triton_available()

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            op_dispatch=True,
            model_binding=False,
            on_device_training=False,
            integer_only=False,
            notes="SRAM-tiled Triton CUDA kernels for hard tropical linear and GPU bit-packing.",
        )

    def ops(self) -> dict:
        if not self.is_available():
            return {}
        from tikitorch import functional as F

        return {
            "tropical_linear": F.tropical_linear,
            "tropical_dilation": F.tropical_dilation,
        }


__all__ = [
    "TritonBackend",
    "triton_available",
    "triton_tropical_linear_forward",
    "triton_pack_routes",
    "triton_unpack_routes",
]
