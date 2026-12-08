"""Optional Triton CUDA backend for SRAM-tiled tropical ops, fused backward, and FlashTropicalAttention.

Eliminates 3-D ``(rows, out_features, in_features)`` and 4-D ``(B, H, L_q, L_k, D)``
candidate materialization in GPU HBM by tiling candidate additions inside SRAM
while preserving TikiTorch's exact first-index tie convention, IEEE NaN
propagation, and stateless counter-based Philox-4x32 Gumbel-Route perturbation.

Supported CUDA dtypes: ``torch.float32``, ``torch.bfloat16``, ``torch.float16``.
Fused backward kernels decode both compact (``uint8``/``int16``/``int32``/``int64``)
and LSB-first bit-packed (``uint8``) routes directly in SRAM without allocating
global ``int64`` unpack buffers.

On machines without CUDA or ``triton``, this module imports cleanly and
:func:`triton_available` returns ``False``; all ops fall back transparently to
the native C++17 CPU backend or chunked PyTorch reference implementation.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Optional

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

_SUPPORTED_TRITON_DTYPES = (torch.float32, torch.bfloat16, torch.float16)
_SCORE_CODES = {
    "hilbert": 0,
    "dot_product": 1,
    "l_inf": 2,
}


def triton_available() -> bool:
    """Whether Triton and a CUDA device are available in this environment."""
    return bool(_HAS_TRITON and torch.cuda.is_available())


def _cdiv(a: int, b: int) -> int:
    return (a + b - 1) // b


def _next_pow2(n: int) -> int:
    p = 1
    while p < n:
        p <<= 1
    return p


def _define_triton_kernels(triton_mod: Any, tl_mod: Any) -> SimpleNamespace:
    """Bind all ``@triton.jit`` kernels against ``(triton_mod, tl_mod)``.

    Factored so real CUDA execution binds ``(triton, triton.language)`` while
    CPU-only CI tests can bind a deterministic vector tile emulator to execute
    and verify every line of kernel logic without an attached GPU.
    """
    tl = tl_mod

    @triton_mod.jit
    def _round_storage(
        val,
        COMPUTE_BF16: tl.constexpr,
        COMPUTE_FP16: tl.constexpr,
    ):
        if COMPUTE_BF16:
            return val.to(tl.bfloat16).to(tl.float32)
        elif COMPUTE_FP16:
            return val.to(tl.float16).to(tl.float32)
        else:
            return val

    @triton_mod.jit
    def _load_route_1d(
        route_ptr,
        offs,
        mask,
        nbytes,
        IS_PACKED: tl.constexpr,
        BIT_WIDTH: tl.constexpr,
    ):
        """Decode compact integer or LSB-first bit-packed uint8 routes in registers."""
        if not IS_PACKED:
            return tl.load(route_ptr + offs, mask=mask, other=0).to(tl.int32)
        if BIT_WIDTH == 0:
            return tl.zeros(offs.shape, dtype=tl.int32)
        start_bit = offs.to(tl.int64) * BIT_WIDTH
        byte_idx = start_bit >> 3
        shift = (start_bit & 7).to(tl.uint64)
        acc = tl.zeros(offs.shape, dtype=tl.uint64)
        for b in tl.static_range(5):
            b_idx = byte_idx + b
            valid_b = mask & (b_idx < nbytes)
            b_val = tl.load(route_ptr + b_idx, mask=valid_b, other=0).to(tl.uint64)
            acc = acc | (b_val << (b * 8))
        bit_mask = (1 << BIT_WIDTH) - 1
        return ((acc >> shift) & bit_mask).to(tl.int32)

    @triton_mod.jit
    def _philox_centered_gumbel_2d(
        seed_lo,
        seed_hi,
        offs_m,
        offs_n,
        k_idx,
        OP_TAG: tl.constexpr,
    ):
        """Stateless 10-round Philox-4x32 centered Gumbel over ``(BLOCK_M, BLOCK_N)``."""
        c0 = offs_m[:, None].to(tl.uint32) + tl.zeros((1, 1), dtype=tl.uint32) * offs_n[None, :].to(tl.uint32)
        c1 = offs_n[None, :].to(tl.uint32) + tl.zeros((1, 1), dtype=tl.uint32) * offs_m[:, None].to(tl.uint32)
        c2 = tl.full(c0.shape, k_idx >> 2, dtype=tl.uint32)
        c3 = tl.full(c0.shape, OP_TAG, dtype=tl.uint32)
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

    @triton_mod.jit
    def _philox_centered_gumbel_md(
        seed_lo,
        seed_hi,
        row_ids,
        col_id,
        offs_d,
        OP_TAG: tl.constexpr,
    ):
        """Vectorized 10-round Philox-4x32 centered Gumbel over ``(BLOCK_M, BLOCK_D)``."""
        c0 = row_ids[:, None].to(tl.uint32) + tl.zeros((1, 1), dtype=tl.uint32) * offs_d[None, :].to(tl.uint32)
        c1 = tl.full(c0.shape, col_id, dtype=tl.uint32)
        c2 = (offs_d[None, :] >> 2).to(tl.uint32) + tl.zeros((1, 1), dtype=tl.uint32) * row_ids[:, None].to(tl.uint32)
        c3 = tl.full(c0.shape, OP_TAG, dtype=tl.uint32)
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

        lane = (offs_d[None, :] & 3).to(tl.int32)
        rnd = tl.where(lane == 0, c0, tl.where(lane == 1, c1, tl.where(lane == 2, c2, c3)))
        u = ((rnd >> 9).to(tl.float32) + 0.5) * (1.0 / 8388608.0)
        return -tl.log(-tl.log(u)) - 0.5772156649015329

    @triton_mod.jit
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
        COMPUTE_BF16: tl.constexpr,
        COMPUTE_FP16: tl.constexpr,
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

            for kk in range(BLOCK_K):
                k_idx = k0 + kk
                if k_idx < in_features:
                    xk = tl.sum(
                        tl.where(tl.arange(0, BLOCK_K)[None, :] == kk, x_tile, 0.0), axis=1
                    )
                    wk = tl.sum(
                        tl.where(tl.arange(0, BLOCK_K)[None, :] == kk, w_tile, 0.0), axis=1
                    )
                    raw_cand = _round_storage(xk[:, None] + wk[None, :], COMPUTE_BF16, COMPUTE_FP16)
                    cand = raw_cand
                    if HAS_GUMBEL:
                        g = _round_storage(
                            _philox_centered_gumbel_2d(seed_lo, seed_hi, offs_m, offs_n, k_idx, 0),
                            COMPUTE_BF16,
                            COMPUTE_FP16,
                        )
                        scaled_g = _round_storage(signed_tau * g, COMPUTE_BF16, COMPUTE_FP16)
                        cand = _round_storage(raw_cand + scaled_g, COMPUTE_BF16, COMPUTE_FP16)
                    cand_is_nan = cand != cand
                    first_entry = k_idx == 0
                    if LARGEST:
                        better = cand > best_val
                    else:
                        better = cand < best_val
                    take = (~has_nan) & (first_entry | cand_is_nan | better)
                    best_val = tl.where(take, cand, best_val)
                    best_clean = tl.where(take, raw_cand, best_clean)
                    best_idx = tl.where(take, k_idx, best_idx)
                    has_nan = has_nan | cand_is_nan

        out_ptrs = out_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        route_ptrs = route_ptr + offs_m[:, None] * stride_om + offs_n[None, :] * stride_on
        mask_mn = mask_m[:, None] & mask_n[None, :]
        final_val = tl.where(~has_nan, best_clean, best_val) if (HAS_GUMBEL and HARD_VALUE) else best_val
        tl.store(out_ptrs, final_val, mask=mask_mn)
        tl.store(route_ptrs, best_idx, mask=mask_mn)

    @triton_mod.jit
    def _tropical_linear_bwd_kernel(
        grad_out_ptr,
        route_ptr,
        grad_x_ptr,
        grad_w_ptr,
        rows,
        out_features,
        in_features,
        packed_nbytes,
        NEED_X: tl.constexpr,
        NEED_W: tl.constexpr,
        IS_PACKED: tl.constexpr,
        BIT_WIDTH: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Fused scatter-add backward decoding compact or bit-packed routes directly in SRAM."""
        pid = tl.program_id(0)
        total = rows * out_features
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < total

        r_idx = offs // out_features
        o_idx = offs % out_features
        win_i = _load_route_1d(route_ptr, offs, mask, packed_nbytes, IS_PACKED, BIT_WIDTH)
        g = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        if NEED_X:
            tl.atomic_add(grad_x_ptr + r_idx * in_features + win_i, g, mask=mask)
        if NEED_W:
            tl.atomic_add(grad_w_ptr + o_idx * in_features + win_i, g, mask=mask)

    @triton_mod.jit
    def _morph_conv1d_fwd_kernel(
        x_ptr,
        w_ptr,
        bias_ptr,
        out_ptr,
        route_ptr,
        BC,
        C,
        L,
        K,
        dilation,
        signed_tau,
        seed_lo,
        seed_hi,
        HAS_BIAS: tl.constexpr,
        LARGEST: tl.constexpr,
        HAS_GUMBEL: tl.constexpr,
        HARD_VALUE: tl.constexpr,
        COMPUTE_BF16: tl.constexpr,
        COMPUTE_FP16: tl.constexpr,
        BLOCK_BC: tl.constexpr,
        BLOCK_L: tl.constexpr,
    ):
        """SRAM-tiled causal 1D morphological convolution forward (zero 4D window allocation)."""
        pid_bc = tl.program_id(0)
        pid_l = tl.program_id(1)
        offs_bc = pid_bc * BLOCK_BC + tl.arange(0, BLOCK_BC)
        offs_l = pid_l * BLOCK_L + tl.arange(0, BLOCK_L)
        mask_bc = offs_bc < BC
        mask_l = offs_l < L
        mask_bcl = mask_bc[:, None] & mask_l[None, :]
        offs_c = offs_bc % C

        init_val = -float("inf") if LARGEST else float("inf")
        best_val = tl.full((BLOCK_BC, BLOCK_L), init_val, dtype=tl.float32)
        best_clean = tl.full((BLOCK_BC, BLOCK_L), init_val, dtype=tl.float32)
        best_j = tl.zeros((BLOCK_BC, BLOCK_L), dtype=tl.int32)
        has_nan = tl.zeros((BLOCK_BC, BLOCK_L), dtype=tl.int1)

        for j in range(0, K):
            src_t = offs_l[None, :] - j * dilation
            in_bounds = src_t >= 0
            x_ptrs = x_ptr + offs_bc[:, None] * L + tl.maximum(src_t, 0)
            xv = tl.load(x_ptrs, mask=mask_bcl & in_bounds, other=0.0).to(tl.float32)
            wj = tl.load(w_ptr + offs_c * K + j, mask=mask_bc, other=0.0).to(tl.float32)
            raw_cand = _round_storage(xv + wj[:, None], COMPUTE_BF16, COMPUTE_FP16)
            cand = raw_cand
            if HAS_GUMBEL:
                g = _round_storage(
                    _philox_centered_gumbel_2d(seed_lo, seed_hi, offs_bc, offs_l, j, 1),
                    COMPUTE_BF16,
                    COMPUTE_FP16,
                )
                scaled_g = _round_storage(signed_tau * g, COMPUTE_BF16, COMPUTE_FP16)
                cand = _round_storage(raw_cand + scaled_g, COMPUTE_BF16, COMPUTE_FP16)
            cand_is_nan = cand != cand
            if LARGEST:
                better = cand > best_val
            else:
                better = cand < best_val
            take = (~has_nan) & ((j == 0) | cand_is_nan | better)
            best_val = tl.where(take, cand, best_val)
            best_clean = tl.where(take, raw_cand, best_clean)
            best_j = tl.where(take, j, best_j)
            has_nan = has_nan | cand_is_nan

        final_val = tl.where(~has_nan, best_clean, best_val) if (HAS_GUMBEL and HARD_VALUE) else best_val
        if HAS_BIAS:
            bval = tl.load(bias_ptr + offs_c, mask=mask_bc, other=0.0).to(tl.float32)
            final_val = _round_storage(final_val + bval[:, None], COMPUTE_BF16, COMPUTE_FP16)

        out_ptrs = out_ptr + offs_bc[:, None] * L + offs_l[None, :]
        route_ptrs = route_ptr + offs_bc[:, None] * L + offs_l[None, :]
        tl.store(out_ptrs, final_val, mask=mask_bcl)
        tl.store(route_ptrs, best_j, mask=mask_bcl)

    @triton_mod.jit
    def _morph_conv1d_bwd_kernel(
        grad_out_ptr,
        route_ptr,
        grad_x_ptr,
        grad_w_ptr,
        BC,
        C,
        L,
        K,
        dilation,
        packed_nbytes,
        NEED_X: tl.constexpr,
        NEED_W: tl.constexpr,
        IS_PACKED: tl.constexpr,
        BIT_WIDTH: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Fused causal 1D morph conv backward from compact or bit-packed routes."""
        pid = tl.program_id(0)
        total = BC * L
        offs = pid * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < total

        bc_idx = offs // L
        t_idx = offs % L
        c_idx = bc_idx % C
        j_win = _load_route_1d(route_ptr, offs, mask, packed_nbytes, IS_PACKED, BIT_WIDTH)
        g = tl.load(grad_out_ptr + offs, mask=mask, other=0.0).to(tl.float32)

        if NEED_X:
            src_t = t_idx - j_win * dilation
            valid_x = mask & (src_t >= 0)
            tl.atomic_add(grad_x_ptr + bc_idx * L + tl.maximum(src_t, 0), g, mask=valid_x)
        if NEED_W:
            tl.atomic_add(grad_w_ptr + c_idx * K + j_win, g, mask=mask)

    @triton_mod.jit
    def _flash_tropical_attn_fwd_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        out_ptr,
        rj_ptr,
        rd1_ptr,
        rd2_ptr,
        Lq,
        Lk,
        D,
        tau_val,
        pull_signed_tau,
        s1_lo,
        s1_hi,
        s2_lo,
        s2_hi,
        sp_lo,
        sp_hi,
        SCORE_CODE: tl.constexpr,
        AGG_LARGEST: tl.constexpr,
        CAUSAL: tl.constexpr,
        HAS_GUMBEL: tl.constexpr,
        HARD_VALUE: tl.constexpr,
        COMPUTE_BF16: tl.constexpr,
        COMPUTE_FP16: tl.constexpr,
        BLOCK_M: tl.constexpr,
        BLOCK_N: tl.constexpr,
        BLOCK_D: tl.constexpr,
    ):
        """SRAM-tiled FlashTropicalAttention forward.

        Tiles ``Q`` ``(BLOCK_M, BLOCK_D)`` in SRAM and streams ``(K, V)`` blocks
        ``(BLOCK_N, BLOCK_D)`` without materializing either the ``(Lq, Lk, D)``
        4D difference tensor or the ``(Lq, Lk)`` 2D score matrix in HBM.
        Emits strictly linear-in-T discrete routes ``(j*, d1*, d2*)`` of shape
        ``(BH, Lq, D)`` and zero floating-point backward state.
        """
        pid_bh = tl.program_id(0)
        pid_m = tl.program_id(1)
        offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        offs_d = tl.arange(0, BLOCK_D)
        mask_m = offs_m < Lq
        mask_d = offs_d < D
        mask_md = mask_m[:, None] & mask_d[None, :]

        q_base = pid_bh * Lq * D
        kv_base = pid_bh * Lk * D
        row_uids = pid_bh * Lq + offs_m

        q_tile = tl.load(
            q_ptr + q_base + offs_m[:, None] * D + offs_d[None, :],
            mask=mask_md,
            other=0.0,
        ).to(tl.float32)

        init_val = -float("inf") if AGG_LARGEST else float("inf")
        best_val = tl.full((BLOCK_M, BLOCK_D), init_val, dtype=tl.float32)
        best_clean = tl.full((BLOCK_M, BLOCK_D), init_val, dtype=tl.float32)
        best_j = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.int32)
        best_d1 = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.int32)
        best_d2 = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.int32)
        has_nan = tl.zeros((BLOCK_M, BLOCK_D), dtype=tl.int1)

        max_q_block = pid_m * BLOCK_M + BLOCK_M
        j_limit = tl.minimum(Lk, max_q_block) if CAUSAL else Lk

        for j0 in range(0, j_limit, BLOCK_N):
            offs_n = j0 + tl.arange(0, BLOCK_N)
            mask_n = offs_n < j_limit
            mask_nd = mask_n[:, None] & mask_d[None, :]
            k_tile = tl.load(
                k_ptr + kv_base + offs_n[:, None] * D + offs_d[None, :],
                mask=mask_nd,
                other=0.0,
            ).to(tl.float32)
            v_tile = tl.load(
                v_ptr + kv_base + offs_n[:, None] * D + offs_d[None, :],
                mask=mask_nd,
                other=0.0,
            ).to(tl.float32)

            for jj in range(BLOCK_N):
                j_idx = j0 + jj
                if j_idx < j_limit:
                    sel_n = tl.arange(0, BLOCK_N)[:, None] == jj
                    kj = tl.sum(tl.where(sel_n, k_tile, 0.0), axis=0)
                    vj = tl.sum(tl.where(sel_n, v_tile, 0.0), axis=0)
                    valid_qj = (mask_m & (j_idx <= offs_m)) if CAUSAL else mask_m

                    if SCORE_CODE == 0:
                        # Hilbert projective metric: min_d(Q - K) - max_d(Q - K)
                        diff = _round_storage(q_tile - kj[None, :], COMPUTE_BF16, COMPUTE_FP16)
                        diff_max = diff
                        diff_min = diff
                        if HAS_GUMBEL:
                            g1 = _round_storage(
                                _philox_centered_gumbel_md(s1_lo, s1_hi, row_uids, j_idx, offs_d, 2),
                                COMPUTE_BF16,
                                COMPUTE_FP16,
                            )
                            g2 = _round_storage(
                                _philox_centered_gumbel_md(s2_lo, s2_hi, row_uids, j_idx, offs_d, 3),
                                COMPUTE_BF16,
                                COMPUTE_FP16,
                            )
                            diff_max = _round_storage(
                                diff + _round_storage(tau_val * g1, COMPUTE_BF16, COMPUTE_FP16),
                                COMPUTE_BF16,
                                COMPUTE_FP16,
                            )
                            diff_min = _round_storage(
                                diff - _round_storage(tau_val * g2, COMPUTE_BF16, COMPUTE_FP16),
                                COMPUTE_BF16,
                                COMPUTE_FP16,
                            )

                        nan_max = mask_d[None, :] & (diff_max != diff_max)
                        any_nan_max = tl.max(nan_max.to(tl.int32), axis=1) > 0
                        first_nan_max = tl.min(tl.where(nan_max, offs_d[None, :], BLOCK_D), axis=1)
                        c_max = tl.where(mask_d[None, :] & (~nan_max), diff_max, -float("inf"))
                        row_max = tl.max(c_max, axis=1)
                        amax_fin = tl.min(
                            tl.where(mask_d[None, :] & (c_max == row_max[:, None]), offs_d[None, :], BLOCK_D),
                            axis=1,
                        )
                        d1_row = tl.where(any_nan_max, first_nan_max, amax_fin).to(tl.int32)
                        max_val = tl.where(any_nan_max, float("nan"), row_max)

                        nan_min = mask_d[None, :] & (diff_min != diff_min)
                        any_nan_min = tl.max(nan_min.to(tl.int32), axis=1) > 0
                        first_nan_min = tl.min(tl.where(nan_min, offs_d[None, :], BLOCK_D), axis=1)
                        c_min = tl.where(mask_d[None, :] & (~nan_min), diff_min, float("inf"))
                        row_min = tl.min(c_min, axis=1)
                        amin_fin = tl.min(
                            tl.where(mask_d[None, :] & (c_min == row_min[:, None]), offs_d[None, :], BLOCK_D),
                            axis=1,
                        )
                        d2_row = tl.where(any_nan_min, first_nan_min, amin_fin).to(tl.int32)
                        min_val = tl.where(any_nan_min, float("nan"), row_min)

                        if HAS_GUMBEL and HARD_VALUE:
                            max_clean = tl.sum(tl.where(offs_d[None, :] == d1_row[:, None], diff, 0.0), axis=1)
                            min_clean = tl.sum(tl.where(offs_d[None, :] == d2_row[:, None], diff, 0.0), axis=1)
                            s_val = tl.where(
                                any_nan_max | any_nan_min,
                                float("nan"),
                                _round_storage(min_clean - max_clean, COMPUTE_BF16, COMPUTE_FP16),
                            )
                        else:
                            s_val = _round_storage(min_val - max_val, COMPUTE_BF16, COMPUTE_FP16)

                    elif SCORE_CODE == 1:
                        # Max-plus dot product: max_d(Q + K)
                        sums = _round_storage(q_tile + kj[None, :], COMPUTE_BF16, COMPUTE_FP16)
                        sums_p = sums
                        if HAS_GUMBEL:
                            g1 = _round_storage(
                                _philox_centered_gumbel_md(s1_lo, s1_hi, row_uids, j_idx, offs_d, 2),
                                COMPUTE_BF16,
                                COMPUTE_FP16,
                            )
                            sums_p = _round_storage(
                                sums + _round_storage(tau_val * g1, COMPUTE_BF16, COMPUTE_FP16),
                                COMPUTE_BF16,
                                COMPUTE_FP16,
                            )
                        nan_s = mask_d[None, :] & (sums_p != sums_p)
                        any_nan_s = tl.max(nan_s.to(tl.int32), axis=1) > 0
                        first_nan_s = tl.min(tl.where(nan_s, offs_d[None, :], BLOCK_D), axis=1)
                        c_s = tl.where(mask_d[None, :] & (~nan_s), sums_p, -float("inf"))
                        row_s = tl.max(c_s, axis=1)
                        amax_s = tl.min(
                            tl.where(mask_d[None, :] & (c_s == row_s[:, None]), offs_d[None, :], BLOCK_D),
                            axis=1,
                        )
                        d1_row = tl.where(any_nan_s, first_nan_s, amax_s).to(tl.int32)
                        d2_row = tl.zeros((BLOCK_M,), dtype=tl.int32)
                        if HAS_GUMBEL and HARD_VALUE:
                            s_clean = tl.sum(tl.where(offs_d[None, :] == d1_row[:, None], sums, 0.0), axis=1)
                            s_val = tl.where(any_nan_s, float("nan"), s_clean)
                        else:
                            s_val = tl.where(any_nan_s, float("nan"), row_s)

                    else:
                        # L_inf distance: -max_d |Q - K|
                        diff = _round_storage(q_tile - kj[None, :], COMPUTE_BF16, COMPUTE_FP16)
                        abs_d = tl.where(diff < 0.0, -diff, diff)
                        abs_p = abs_d
                        if HAS_GUMBEL:
                            g1 = _round_storage(
                                _philox_centered_gumbel_md(s1_lo, s1_hi, row_uids, j_idx, offs_d, 2),
                                COMPUTE_BF16,
                                COMPUTE_FP16,
                            )
                            abs_p = _round_storage(
                                abs_d + _round_storage(tau_val * g1, COMPUTE_BF16, COMPUTE_FP16),
                                COMPUTE_BF16,
                                COMPUTE_FP16,
                            )
                        nan_a = mask_d[None, :] & (abs_p != abs_p)
                        any_nan_a = tl.max(nan_a.to(tl.int32), axis=1) > 0
                        first_nan_a = tl.min(tl.where(nan_a, offs_d[None, :], BLOCK_D), axis=1)
                        c_a = tl.where(mask_d[None, :] & (~nan_a), abs_p, -float("inf"))
                        row_a = tl.max(c_a, axis=1)
                        amax_a = tl.min(
                            tl.where(mask_d[None, :] & (c_a == row_a[:, None]), offs_d[None, :], BLOCK_D),
                            axis=1,
                        )
                        d1_row = tl.where(any_nan_a, first_nan_a, amax_a).to(tl.int32)
                        win_diff = tl.sum(tl.where(offs_d[None, :] == d1_row[:, None], diff, 0.0), axis=1)
                        d2_row = tl.where(win_diff > 0.0, 2, tl.where(win_diff < 0.0, 0, 1)).to(tl.int32)
                        if HAS_GUMBEL and HARD_VALUE:
                            a_clean = tl.sum(tl.where(offs_d[None, :] == d1_row[:, None], abs_d, 0.0), axis=1)
                            s_val = tl.where(any_nan_a, float("nan"), -a_clean)
                        else:
                            s_val = tl.where(any_nan_a, float("nan"), -row_a)

                    raw_cand = _round_storage(vj[None, :] + s_val[:, None], COMPUTE_BF16, COMPUTE_FP16)
                    cand = raw_cand
                    if HAS_GUMBEL:
                        gp = _round_storage(
                            _philox_centered_gumbel_md(sp_lo, sp_hi, row_uids, j_idx, offs_d, 4),
                            COMPUTE_BF16,
                            COMPUTE_FP16,
                        )
                        cand = _round_storage(
                            raw_cand + _round_storage(pull_signed_tau * gp, COMPUTE_BF16, COMPUTE_FP16),
                            COMPUTE_BF16,
                            COMPUTE_FP16,
                        )
                    cand_is_nan = cand != cand
                    if AGG_LARGEST:
                        better = cand > best_val
                    else:
                        better = cand < best_val
                    active = valid_qj[:, None] & mask_d[None, :]
                    take = active & (~has_nan) & ((j_idx == 0) | cand_is_nan | better)
                    best_val = tl.where(take, cand, best_val)
                    best_clean = tl.where(take, raw_cand, best_clean)
                    best_j = tl.where(take, j_idx, best_j)
                    best_d1 = tl.where(take, d1_row[:, None], best_d1)
                    best_d2 = tl.where(take, d2_row[:, None], best_d2)
                    has_nan = has_nan | (active & cand_is_nan)

        out_off = q_base + offs_m[:, None] * D + offs_d[None, :]
        final_val = tl.where(~has_nan, best_clean, best_val) if (HAS_GUMBEL and HARD_VALUE) else best_val
        tl.store(out_ptr + out_off, final_val, mask=mask_md)
        tl.store(rj_ptr + out_off, best_j, mask=mask_md)
        tl.store(rd1_ptr + out_off, best_d1, mask=mask_md)
        if SCORE_CODE != 1:
            tl.store(rd2_ptr + out_off, best_d2, mask=mask_md)

    @triton_mod.jit
    def _flash_tropical_attn_bwd_kernel(
        grad_out_ptr,
        rj_ptr,
        rd1_ptr,
        rd2_ptr,
        grad_q_ptr,
        grad_k_ptr,
        grad_v_ptr,
        Lq,
        Lk,
        D,
        nbytes_j,
        nbytes_d1,
        nbytes_d2,
        SCORE_CODE: tl.constexpr,
        NEED_Q: tl.constexpr,
        NEED_K: tl.constexpr,
        NEED_V: tl.constexpr,
        IS_PACKED: tl.constexpr,
        BW_J: tl.constexpr,
        BW_D1: tl.constexpr,
        BW_D2: tl.constexpr,
        BLOCK_E: tl.constexpr,
    ):
        """Linear-time O(B*H*Lq*D) recomputation-free FlashTropicalAttention backward."""
        pid_bh = tl.program_id(0)
        pid_e = tl.program_id(1)
        head_elems = Lq * D
        offs = pid_e * BLOCK_E + tl.arange(0, BLOCK_E)
        mask = offs < head_elems

        i_idx = offs // D
        d_idx = offs % D
        global_pos = pid_bh * head_elems + offs

        j_win = _load_route_1d(rj_ptr, global_pos, mask, nbytes_j, IS_PACKED, BW_J)
        d1 = _load_route_1d(rd1_ptr, global_pos, mask, nbytes_d1, IS_PACKED, BW_D1)
        g = tl.load(grad_out_ptr + global_pos, mask=mask, other=0.0).to(tl.float32)

        q_head_base = pid_bh * (Lq * D)
        kv_head_base = pid_bh * (Lk * D)

        if NEED_V:
            tl.atomic_add(grad_v_ptr + kv_head_base + j_win * D + d_idx, g, mask=mask)

        if NEED_Q or NEED_K:
            if SCORE_CODE == 0:
                d2 = _load_route_1d(rd2_ptr, global_pos, mask, nbytes_d2, IS_PACKED, BW_D2)
                if NEED_Q:
                    tl.atomic_add(grad_q_ptr + q_head_base + i_idx * D + d2, g, mask=mask)
                    tl.atomic_add(grad_q_ptr + q_head_base + i_idx * D + d1, -g, mask=mask)
                if NEED_K:
                    tl.atomic_add(grad_k_ptr + kv_head_base + j_win * D + d2, -g, mask=mask)
                    tl.atomic_add(grad_k_ptr + kv_head_base + j_win * D + d1, g, mask=mask)
            elif SCORE_CODE == 1:
                if NEED_Q:
                    tl.atomic_add(grad_q_ptr + q_head_base + i_idx * D + d1, g, mask=mask)
                if NEED_K:
                    tl.atomic_add(grad_k_ptr + kv_head_base + j_win * D + d1, g, mask=mask)
            else:
                s_code = _load_route_1d(rd2_ptr, global_pos, mask, nbytes_d2, IS_PACKED, BW_D2)
                gs = g * (s_code - 1).to(tl.float32)
                if NEED_Q:
                    tl.atomic_add(grad_q_ptr + q_head_base + i_idx * D + d1, -gs, mask=mask)
                if NEED_K:
                    tl.atomic_add(grad_k_ptr + kv_head_base + j_win * D + d1, gs, mask=mask)

    @triton_mod.jit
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

    @triton_mod.jit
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

    return SimpleNamespace(
        _round_storage=_round_storage,
        _load_route_1d=_load_route_1d,
        _philox_centered_gumbel_2d=_philox_centered_gumbel_2d,
        _philox_centered_gumbel_md=_philox_centered_gumbel_md,
        _tropical_linear_fwd_kernel=_tropical_linear_fwd_kernel,
        _tropical_linear_bwd_kernel=_tropical_linear_bwd_kernel,
        _morph_conv1d_fwd_kernel=_morph_conv1d_fwd_kernel,
        _morph_conv1d_bwd_kernel=_morph_conv1d_bwd_kernel,
        _flash_tropical_attn_fwd_kernel=_flash_tropical_attn_fwd_kernel,
        _flash_tropical_attn_bwd_kernel=_flash_tropical_attn_bwd_kernel,
        _pack_routes_kernel=_pack_routes_kernel,
        _unpack_routes_kernel=_unpack_routes_kernel,
    )


_KERNELS: Optional[SimpleNamespace] = _define_triton_kernels(triton, tl) if _HAS_TRITON else None


def can_use_triton_cuda(*tensors: torch.Tensor, allow_compiling: bool = False) -> bool:
    """True if Triton + CUDA are active and all tensors share a supported CUDA float dtype."""
    if not triton_available() or not tensors:
        return False
    from .cpp_backend import _bypass_native

    if _bypass_native(allow_compiling=allow_compiling):
        return False
    first_dt = tensors[0].dtype
    if first_dt not in _SUPPORTED_TRITON_DTYPES:
        return False
    for t in tensors:
        if t.device.type != "cuda" or t.dtype != first_dt:
            return False
    return True


def _validate_cuda_inputs(*tensors: torch.Tensor, allow_cpu_for_kernels: bool = False) -> None:
    if not allow_cpu_for_kernels:
        if not triton_available():
            raise RuntimeError("Triton CUDA backend is unavailable on this machine")
        for t in tensors:
            if t.device.type != "cuda":
                raise ValueError("Triton backend requires CUDA tensors")
    first_dt = tensors[0].dtype
    if first_dt not in _SUPPORTED_TRITON_DTYPES:
        raise ValueError(f"Triton backend supports {_SUPPORTED_TRITON_DTYPES}, got {first_dt}")
    for t in tensors[1:]:
        if t.dtype != first_dt:
            raise ValueError(f"Triton tensor dtype mismatch: {first_dt} vs {t.dtype}")


def triton_tropical_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    largest: bool,
    route_dtype: torch.dtype = torch.int64,
    gumbel_tau: float = 0.0,
    gumbel_seed: int = 0,
    gumbel_hard_value: bool = False,
    _kernels: Optional[SimpleNamespace] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SRAM-tiled Triton CUDA forward emitting ``(out, route)`` across FP32/BF16/FP16."""
    kern = _kernels if _kernels is not None else _KERNELS
    _validate_cuda_inputs(x, weight, allow_cpu_for_kernels=_kernels is not None)
    assert kern is not None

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
    out = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
    route_buf = torch.empty(
        (rows, out_features),
        dtype=route_dtype if route_dtype in (torch.uint8, torch.int16, torch.int32, torch.int64) else torch.int32,
        device=x.device,
    )

    has_gumbel = float(gumbel_tau) > 0.0
    signed_tau = float(gumbel_tau) if largest else -float(gumbel_tau)
    u64_seed = int(gumbel_seed) & 0xFFFFFFFFFFFFFFFF
    seed_lo = u64_seed & 0xFFFFFFFF
    seed_hi = (u64_seed >> 32) & 0xFFFFFFFF

    BLOCK_M = 32
    BLOCK_N = 32
    BLOCK_K = 32
    grid = (_cdiv(rows, BLOCK_M), _cdiv(out_features, BLOCK_N))
    kern._tropical_linear_fwd_kernel[grid](
        xc, wc, out, route_buf,
        rows, out_features, in_features,
        xc.stride(0), xc.stride(1),
        wc.stride(0), wc.stride(1),
        out.stride(0), out.stride(1),
        signed_tau, seed_lo, seed_hi,
        LARGEST=bool(largest),
        HAS_GUMBEL=has_gumbel,
        HARD_VALUE=bool(gumbel_hard_value),
        COMPUTE_BF16=(x.dtype == torch.bfloat16),
        COMPUTE_FP16=(x.dtype == torch.float16),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
    )
    route = route_buf if route_buf.dtype == route_dtype else route_buf.to(route_dtype)
    return out.reshape(output_shape), route.reshape(output_shape)


def triton_tropical_linear_backward(
    grad_output: torch.Tensor,
    route: torch.Tensor,
    in_features: int,
    *,
    need_x: bool = True,
    need_w: bool = True,
    is_packed: bool = False,
    bit_width: int = 0,
    _kernels: Optional[SimpleNamespace] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused Triton CUDA scatter-add backward from compact or bit-packed routes."""
    kern = _kernels if _kernels is not None else _KERNELS
    _validate_cuda_inputs(grad_output, allow_cpu_for_kernels=_kernels is not None)
    assert kern is not None

    out_features = grad_output.shape[-1]
    rows = 1
    for dim in grad_output.shape[:-1]:
        rows *= dim
    if rows == 0 or out_features == 0:
        gx = torch.zeros((*grad_output.shape[:-1], in_features), dtype=grad_output.dtype, device=grad_output.device) if need_x else None
        gw = torch.zeros((out_features, in_features), dtype=grad_output.dtype, device=grad_output.device) if need_w else None
        return gx, gw

    gc = grad_output.detach().reshape(-1).contiguous()
    rc = route.detach().reshape(-1).contiguous()
    packed_nbytes = rc.numel() if is_packed else 0

    gx_f32 = torch.zeros((rows, in_features), dtype=torch.float32, device=grad_output.device) if need_x else torch.empty(1, dtype=torch.float32, device=grad_output.device)
    gw_f32 = torch.zeros((out_features, in_features), dtype=torch.float32, device=grad_output.device) if need_w else torch.empty(1, dtype=torch.float32, device=grad_output.device)

    BLOCK_E = 256
    grid = (_cdiv(rows * out_features, BLOCK_E),)
    kern._tropical_linear_bwd_kernel[grid](
        gc, rc, gx_f32, gw_f32,
        rows, out_features, int(in_features), packed_nbytes,
        NEED_X=bool(need_x),
        NEED_W=bool(need_w),
        IS_PACKED=bool(is_packed),
        BIT_WIDTH=int(bit_width),
        BLOCK_E=BLOCK_E,
    )
    grad_x = gx_f32.to(grad_output.dtype).reshape(*grad_output.shape[:-1], in_features) if need_x else None
    grad_w = gw_f32.to(grad_output.dtype) if need_w else None
    return grad_x, grad_w


def triton_morph_conv1d_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: Optional[torch.Tensor],
    *,
    dilation: int,
    largest: bool,
    route_dtype: torch.dtype = torch.uint8,
    gumbel_tau: float = 0.0,
    gumbel_seed: int = 0,
    gumbel_hard_value: bool = False,
    _kernels: Optional[SimpleNamespace] = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """SRAM-tiled Triton CUDA depthwise causal 1D morph conv forward (zero 4D windows)."""
    kern = _kernels if _kernels is not None else _KERNELS
    if bias is not None:
        _validate_cuda_inputs(x, weight, bias, allow_cpu_for_kernels=_kernels is not None)
    else:
        _validate_cuda_inputs(x, weight, allow_cpu_for_kernels=_kernels is not None)
    assert kern is not None

    B, C, L = x.shape
    K = weight.shape[1]
    if B == 0 or C == 0 or L == 0 or K == 0:
        return (
            torch.empty((B, C, L), dtype=x.dtype, device=x.device),
            torch.empty((B, C, L), dtype=route_dtype, device=x.device),
        )

    xc = x.detach().contiguous()
    wc = weight.detach().contiguous()
    bc = bias.detach().contiguous() if bias is not None else torch.empty(1, dtype=x.dtype, device=x.device)
    out = torch.empty((B, C, L), dtype=x.dtype, device=x.device)
    route_buf = torch.empty((B, C, L), dtype=route_dtype, device=x.device)

    has_gumbel = float(gumbel_tau) > 0.0
    signed_tau = float(gumbel_tau) if largest else -float(gumbel_tau)
    u64_seed = int(gumbel_seed) & 0xFFFFFFFFFFFFFFFF
    seed_lo = u64_seed & 0xFFFFFFFF
    seed_hi = (u64_seed >> 32) & 0xFFFFFFFF

    BC = B * C
    BLOCK_BC = 16
    BLOCK_L = 64
    grid = (_cdiv(BC, BLOCK_BC), _cdiv(L, BLOCK_L))
    kern._morph_conv1d_fwd_kernel[grid](
        xc, wc, bc, out, route_buf,
        BC, C, L, K, int(dilation),
        signed_tau, seed_lo, seed_hi,
        HAS_BIAS=(bias is not None),
        LARGEST=bool(largest),
        HAS_GUMBEL=has_gumbel,
        HARD_VALUE=bool(gumbel_hard_value),
        COMPUTE_BF16=(x.dtype == torch.bfloat16),
        COMPUTE_FP16=(x.dtype == torch.float16),
        BLOCK_BC=BLOCK_BC,
        BLOCK_L=BLOCK_L,
    )
    return out, route_buf


def triton_morph_conv1d_backward(
    grad_output: torch.Tensor,
    route: torch.Tensor,
    kernel_size: int,
    *,
    dilation: int,
    need_x: bool = True,
    need_w: bool = True,
    is_packed: bool = False,
    bit_width: int = 0,
    _kernels: Optional[SimpleNamespace] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Fused Triton CUDA causal 1D morph conv backward from compact or packed routes."""
    kern = _kernels if _kernels is not None else _KERNELS
    _validate_cuda_inputs(grad_output, allow_cpu_for_kernels=_kernels is not None)
    assert kern is not None

    B, C, L = grad_output.shape
    K = int(kernel_size)
    if B == 0 or C == 0 or L == 0 or K == 0:
        gx = torch.zeros((B, C, L), dtype=grad_output.dtype, device=grad_output.device) if need_x else None
        gw = torch.zeros((C, K), dtype=grad_output.dtype, device=grad_output.device) if need_w else None
        return gx, gw

    BC = B * C
    gc = grad_output.detach().reshape(-1).contiguous()
    rc = route.detach().reshape(-1).contiguous()
    packed_nbytes = rc.numel() if is_packed else 0

    gx_f32 = torch.zeros((B, C, L), dtype=torch.float32, device=grad_output.device) if need_x else torch.empty(1, dtype=torch.float32, device=grad_output.device)
    gw_f32 = torch.zeros((C, K), dtype=torch.float32, device=grad_output.device) if need_w else torch.empty(1, dtype=torch.float32, device=grad_output.device)

    BLOCK_E = 256
    grid = (_cdiv(BC * L, BLOCK_E),)
    kern._morph_conv1d_bwd_kernel[grid](
        gc, rc, gx_f32, gw_f32,
        BC, C, L, K, int(dilation), packed_nbytes,
        NEED_X=bool(need_x),
        NEED_W=bool(need_w),
        IS_PACKED=bool(is_packed),
        BIT_WIDTH=int(bit_width),
        BLOCK_E=BLOCK_E,
    )
    grad_x = gx_f32.to(grad_output.dtype) if need_x else None
    grad_w = gw_f32.to(grad_output.dtype) if need_w else None
    return grad_x, grad_w


def triton_flash_tropical_attention_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    score_variant: str = "hilbert",
    agg_largest: bool = True,
    causal: bool = False,
    route_j_dtype: torch.dtype = torch.int32,
    route_d1_dtype: torch.dtype = torch.uint8,
    route_d2_dtype: Optional[torch.dtype] = torch.uint8,
    gumbel_tau: float = 0.0,
    seed_s1: int = 0,
    seed_s2: int = 0,
    seed_pull: int = 0,
    gumbel_hard_value: bool = False,
    _kernels: Optional[SimpleNamespace] = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """SRAM-tiled Triton CUDA FlashTropicalAttention forward (0 B float state, O(T*D) routes)."""
    kern = _kernels if _kernels is not None else _KERNELS
    _validate_cuda_inputs(q, k, v, allow_cpu_for_kernels=_kernels is not None)
    assert kern is not None

    leading = q.shape[:-2]
    Lq, D = q.shape[-2], q.shape[-1]
    Lk = k.shape[-2]
    if D > 256:
        raise ValueError(f"Triton FlashTropicalAttention supports head_dim D <= 256, got {D}")
    BH = 1
    for dim in leading:
        BH *= dim
    out_shape = (*leading, Lq, D)
    need_d2 = score_variant in ("hilbert", "l_inf")
    rd2_dt = route_d2_dtype if route_d2_dtype is not None else torch.uint8

    if BH == 0 or Lq == 0 or Lk == 0 or D == 0:
        return (
            torch.empty(out_shape, dtype=q.dtype, device=q.device),
            torch.empty(out_shape, dtype=route_j_dtype, device=q.device),
            torch.empty(out_shape, dtype=route_d1_dtype, device=q.device),
            torch.empty(out_shape, dtype=rd2_dt, device=q.device) if need_d2 else None,
        )

    qc = q.detach().reshape(BH, Lq, D).contiguous()
    kc = k.detach().reshape(BH, Lk, D).contiguous()
    vc = v.detach().reshape(BH, Lk, D).contiguous()

    out = torch.empty((BH, Lq, D), dtype=q.dtype, device=q.device)
    rj = torch.empty((BH, Lq, D), dtype=route_j_dtype, device=q.device)
    rd1 = torch.empty((BH, Lq, D), dtype=route_d1_dtype, device=q.device)
    rd2 = (
        torch.empty((BH, Lq, D), dtype=rd2_dt, device=q.device)
        if need_d2
        else torch.empty(1, dtype=torch.uint8, device=q.device)
    )

    has_gumbel = float(gumbel_tau) > 0.0
    tau_val = float(gumbel_tau)
    pull_signed_tau = tau_val if agg_largest else -tau_val
    u_s1 = int(seed_s1) & 0xFFFFFFFFFFFFFFFF
    u_s2 = int(seed_s2) & 0xFFFFFFFFFFFFFFFF
    u_sp = int(seed_pull) & 0xFFFFFFFFFFFFFFFF

    BLOCK_D = _next_pow2(max(16, D))
    BLOCK_M = 16 if BLOCK_D >= 128 else 32
    BLOCK_N = 32
    grid = (BH, _cdiv(Lq, BLOCK_M))
    kern._flash_tropical_attn_fwd_kernel[grid](
        qc, kc, vc, out, rj, rd1, rd2,
        Lq, Lk, D,
        tau_val, pull_signed_tau,
        u_s1 & 0xFFFFFFFF, (u_s1 >> 32) & 0xFFFFFFFF,
        u_s2 & 0xFFFFFFFF, (u_s2 >> 32) & 0xFFFFFFFF,
        u_sp & 0xFFFFFFFF, (u_sp >> 32) & 0xFFFFFFFF,
        SCORE_CODE=_SCORE_CODES[score_variant],
        AGG_LARGEST=bool(agg_largest),
        CAUSAL=bool(causal),
        HAS_GUMBEL=has_gumbel,
        HARD_VALUE=bool(gumbel_hard_value),
        COMPUTE_BF16=(q.dtype == torch.bfloat16),
        COMPUTE_FP16=(q.dtype == torch.float16),
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        BLOCK_D=BLOCK_D,
    )
    return (
        out.reshape(out_shape),
        rj.reshape(out_shape),
        rd1.reshape(out_shape),
        rd2.reshape(out_shape) if need_d2 else None,
    )


def triton_flash_tropical_attention_backward(
    grad_output: torch.Tensor,
    route_j: torch.Tensor,
    route_d1: torch.Tensor,
    route_d2: Optional[torch.Tensor],
    *,
    lk: int,
    score_variant: str = "hilbert",
    need_q: bool = True,
    need_k: bool = True,
    need_v: bool = True,
    is_packed: bool = False,
    bit_width_j: int = 0,
    bit_width_d1: int = 0,
    bit_width_d2: int = 0,
    _kernels: Optional[SimpleNamespace] = None,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Linear-time O(B*H*Lq*D) Triton CUDA FlashTropicalAttention backward."""
    kern = _kernels if _kernels is not None else _KERNELS
    _validate_cuda_inputs(grad_output, allow_cpu_for_kernels=_kernels is not None)
    assert kern is not None

    leading = grad_output.shape[:-2]
    Lq, D = grad_output.shape[-2], grad_output.shape[-1]
    Lk = int(lk)
    BH = 1
    for dim in leading:
        BH *= dim
    q_shape = (*leading, Lq, D)
    kv_shape = (*leading, Lk, D)

    if BH == 0 or Lq == 0 or Lk == 0 or D == 0:
        gq = torch.zeros(q_shape, dtype=grad_output.dtype, device=grad_output.device) if need_q else None
        gk = torch.zeros(kv_shape, dtype=grad_output.dtype, device=grad_output.device) if need_k else None
        gv = torch.zeros(kv_shape, dtype=grad_output.dtype, device=grad_output.device) if need_v else None
        return gq, gk, gv

    gc = grad_output.detach().reshape(-1).contiguous()
    rjc = route_j.detach().reshape(-1).contiguous()
    rd1c = route_d1.detach().reshape(-1).contiguous()
    rd2c = (
        route_d2.detach().reshape(-1).contiguous()
        if route_d2 is not None
        else torch.empty(1, dtype=torch.uint8, device=grad_output.device)
    )

    nbytes_j = rjc.numel() if is_packed else 0
    nbytes_d1 = rd1c.numel() if is_packed else 0
    nbytes_d2 = rd2c.numel() if (is_packed and route_d2 is not None) else 0

    gq_f32 = torch.zeros((BH, Lq, D), dtype=torch.float32, device=grad_output.device) if need_q else torch.empty(1, dtype=torch.float32, device=grad_output.device)
    gk_f32 = torch.zeros((BH, Lk, D), dtype=torch.float32, device=grad_output.device) if need_k else torch.empty(1, dtype=torch.float32, device=grad_output.device)
    gv_f32 = torch.zeros((BH, Lk, D), dtype=torch.float32, device=grad_output.device) if need_v else torch.empty(1, dtype=torch.float32, device=grad_output.device)

    BLOCK_E = 256
    grid = (BH, _cdiv(Lq * D, BLOCK_E))
    kern._flash_tropical_attn_bwd_kernel[grid](
        gc, rjc, rd1c, rd2c,
        gq_f32, gk_f32, gv_f32,
        Lq, Lk, D,
        nbytes_j, nbytes_d1, nbytes_d2,
        SCORE_CODE=_SCORE_CODES[score_variant],
        NEED_Q=bool(need_q),
        NEED_K=bool(need_k),
        NEED_V=bool(need_v),
        IS_PACKED=bool(is_packed),
        BW_J=int(bit_width_j),
        BW_D1=int(bit_width_d1),
        BW_D2=int(bit_width_d2),
        BLOCK_E=BLOCK_E,
    )
    grad_q = gq_f32.to(grad_output.dtype).reshape(q_shape) if need_q else None
    grad_k = gk_f32.to(grad_output.dtype).reshape(kv_shape) if need_k else None
    grad_v = gv_f32.to(grad_output.dtype).reshape(kv_shape) if need_v else None
    return grad_q, grad_k, grad_v


def triton_pack_routes(
    values: torch.Tensor,
    width: int,
    *,
    _kernels: Optional[SimpleNamespace] = None,
) -> Optional[torch.Tensor]:
    """Single-launch Triton GPU LSB-first bit packing, or ``None`` if unavailable."""
    if _kernels is None and (not triton_available() or values.device.type != "cuda"):
        return None
    kern = _kernels if _kernels is not None else _KERNELS
    assert kern is not None
    flat = values.detach().reshape(-1).to(torch.int64).contiguous()
    count = flat.numel()
    nbytes = (count * width + 7) // 8
    if nbytes == 0 or width == 0:
        return torch.empty(0, dtype=torch.uint8, device=values.device)
    dst = torch.empty(nbytes, dtype=torch.uint8, device=values.device)
    BLOCK_B = 256
    grid = (_cdiv(nbytes, BLOCK_B),)
    kern._pack_routes_kernel[grid](flat, dst, count, nbytes, WIDTH=int(width), BLOCK_B=BLOCK_B)
    return dst


def triton_unpack_routes(
    payload: torch.Tensor,
    width: int,
    count: int,
    *,
    _kernels: Optional[SimpleNamespace] = None,
) -> Optional[torch.Tensor]:
    """Single-launch Triton GPU LSB-first bit unpacking, or ``None`` if unavailable."""
    if _kernels is None and (not triton_available() or payload.device.type != "cuda"):
        return None
    kern = _kernels if _kernels is not None else _KERNELS
    assert kern is not None
    if width == 0 or count == 0:
        return torch.zeros(count, dtype=torch.int64, device=payload.device)
    src = payload.detach().contiguous()
    dst = torch.empty(count, dtype=torch.int64, device=payload.device)
    BLOCK_E = 256
    grid = (_cdiv(count, BLOCK_E),)
    kern._unpack_routes_kernel[grid](src, dst, count, WIDTH=int(width), BLOCK_E=BLOCK_E)
    return dst


class TritonBackend(Backend):
    """Pluggable CUDA/Triton backend for SRAM-tiled tropical ops and FlashTropicalAttention."""

    name = "triton"

    def is_available(self) -> bool:
        return triton_available()

    def capabilities(self) -> BackendCapabilities:
        return BackendCapabilities(
            op_dispatch=True,
            model_binding=False,
            on_device_training=True,
            integer_only=False,
            notes=(
                "SRAM-tiled Triton CUDA forward+backward kernels for hard tropical linear, "
                "causal 1D morph conv, FlashTropicalAttention (FP32/BF16/FP16), and GPU bit-packing."
            ),
        )

    def ops(self) -> dict:
        if not self.is_available():
            return {}
        from tikitorch import functional as F

        return {
            "tropical_linear": F.tropical_linear,
            "tropical_dilation": F.tropical_dilation,
            "depthwise_morph_conv1d": F.depthwise_morph_conv1d,
            "flash_tropical_attention": F.flash_tropical_attention,
        }


__all__ = [
    "TritonBackend",
    "_define_triton_kernels",
    "can_use_triton_cuda",
    "triton_available",
    "triton_tropical_linear_forward",
    "triton_tropical_linear_backward",
    "triton_morph_conv1d_forward",
    "triton_morph_conv1d_backward",
    "triton_flash_tropical_attention_forward",
    "triton_flash_tropical_attention_backward",
    "triton_pack_routes",
    "triton_unpack_routes",
]
