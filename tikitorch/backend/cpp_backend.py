"""Optional native C++17 CPU backend (zero-copy via ctypes, zero 3-D/4-D temp memory).

Compiles :file:`_cpp_kernels.cpp` once into a content-hashed cache directory
using the host C++17 compiler (``clang++`` / ``g++``).  No ``ninja`` or
``libtorch`` C++ ABI binding is required, so the same kernel works cleanly
across PyTorch 2.0-2.10 and Python 3.9-3.12 across FP32, FP64, BF16, and FP16.

Safety invariants:

* Automatically bypasses native C++ when ``torch.compile`` (Dynamo) is tracing
  (unless routed via :mod:`tikitorch.backend.custom_ops`) or when any
  ``TorchDispatchMode`` (such as :mod:`tikitorch.audit`) is active, so fullgraph
  compilation and fail-closed arithmetic auditing always observe exact ATen ops.
* Set ``TIKITORCH_NO_CPP=1`` to disable native CPU kernels completely.
* If no C++17 compiler is available, silently falls back to the PyTorch path.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import threading
from typing import Optional

import torch

_SRC_PATH = Path(__file__).resolve().with_name("_cpp_kernels.cpp")
_LOCK = threading.Lock()
_LIB_LOADED = False
_LIB: Optional[ctypes.CDLL] = None
_BUILD_ERROR: Optional[str] = None

_DTYPE_CODES = {
    torch.uint8: 0,
    torch.int16: 1,
    torch.int32: 2,
    torch.int64: 3,
}
_DTYPE_CODE_PACKED = 4

_FLOAT_SUFFIXES = {
    torch.float32: "f32",
    torch.float64: "f64",
    torch.bfloat16: "bf16",
    torch.float16: "fp16",
}

_SCORE_CODES = {
    "hilbert": 0,
    "dot_product": 1,
    "l_inf": 2,
}


def _find_compiler() -> Optional[str]:
    env_cxx = os.environ.get("CXX")
    if env_cxx and shutil.which(env_cxx):
        return env_cxx
    for name in ("clang++", "g++", "c++"):
        path = shutil.which(name)
        if path:
            return path
    return None


def _cache_dir() -> Path:
    base = os.environ.get("TIKITORCH_CACHE_DIR")
    if base:
        root = Path(base)
    else:
        root = Path(tempfile.gettempdir()) / "tikitorch_cpp_cache"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _configure_signatures(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    i64 = ctypes.c_int64
    u64 = ctypes.c_uint64
    i32 = ctypes.c_int
    f64 = ctypes.c_double

    for suffix in ("f32", "f64", "bf16", "fp16"):
        getattr(lib, f"tt_tropical_linear_fwd_{suffix}").argtypes = [
            vp, vp, vp, vp, i32, i64, i64, i64, i32, i32, f64, u64, i32
        ]
        getattr(lib, f"tt_tropical_linear_fwd_{suffix}").restype = None

        getattr(lib, f"tt_tropical_linear_bwd_{suffix}").argtypes = [
            vp, vp, i32, i32, vp, vp, i64, i64, i64, i32, i32, i32
        ]
        getattr(lib, f"tt_tropical_linear_bwd_{suffix}").restype = None

        getattr(lib, f"tt_morph_conv1d_fwd_{suffix}").argtypes = [
            vp, vp, vp, vp, vp, i32, i64, i64, i64, i64, i64, i32, i32, f64, u64, i32
        ]
        getattr(lib, f"tt_morph_conv1d_fwd_{suffix}").restype = None

        getattr(lib, f"tt_morph_conv1d_bwd_{suffix}").argtypes = [
            vp, vp, i32, i32, vp, vp, i64, i64, i64, i64, i64, i32, i32, i32
        ]
        getattr(lib, f"tt_morph_conv1d_bwd_{suffix}").restype = None

        getattr(lib, f"tt_flash_tropical_attn_fwd_{suffix}").argtypes = [
            vp, vp, vp, vp,
            vp, i32, vp, i32, vp, i32,
            i64, i64, i64, i64,
            i32, i32, i32, i32,
            f64, u64, u64, u64, i32,
        ]
        getattr(lib, f"tt_flash_tropical_attn_fwd_{suffix}").restype = None

        getattr(lib, f"tt_flash_tropical_attn_bwd_{suffix}").argtypes = [
            vp,
            vp, i32, i32,
            vp, i32, i32,
            vp, i32, i32,
            vp, vp, vp,
            i64, i64, i64, i64,
            i32, i32, i32, i32, i32,
        ]
        getattr(lib, f"tt_flash_tropical_attn_bwd_{suffix}").restype = None

    lib.tt_pack_routes_u8.argtypes = [vp, vp, i64, i32]
    lib.tt_pack_routes_u8.restype = None
    lib.tt_unpack_routes_u8.argtypes = [vp, vp, i64, i32]
    lib.tt_unpack_routes_u8.restype = None


def load_cpp_library() -> Optional[ctypes.CDLL]:
    """Return the compiled C++ kernel library, or ``None`` if unavailable."""
    global _LIB_LOADED, _LIB, _BUILD_ERROR
    if os.environ.get("TIKITORCH_NO_CPP", "").strip() in ("1", "true", "yes"):
        return None
    if _LIB_LOADED:
        return _LIB
    with _LOCK:
        if _LIB_LOADED:
            return _LIB
        _LIB_LOADED = True
        if not _SRC_PATH.is_file():
            _BUILD_ERROR = f"missing kernel source {_SRC_PATH}"
            return None
        cxx = _find_compiler()
        if cxx is None:
            _BUILD_ERROR = "no C++17 compiler found"
            return None

        src_bytes = _SRC_PATH.read_bytes()
        digest = hashlib.sha256(src_bytes).hexdigest()[:16]
        ext = ".dylib" if sys.platform == "darwin" else (".dll" if os.name == "nt" else ".so")
        target = _cache_dir() / f"libtikitorch_cpu_{digest}{ext}"

        if not target.is_file():
            tmp = target.with_name(f"{target.stem}.{os.getpid()}.tmp{ext}")
            cmd = [
                cxx,
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(_SRC_PATH),
                "-o",
                str(tmp),
            ]
            if sys.platform != "darwin" and os.name != "nt":
                cmd.append("-pthread")
            try:
                subprocess.run(cmd, check=True, capture_output=True, text=True, timeout=60)
                os.replace(tmp, target)
            except Exception as exc:  # noqa: BLE001 — clean fallback
                _BUILD_ERROR = str(exc)
                if tmp.exists():
                    try:
                        tmp.unlink()
                    except OSError:
                        pass
                return None

        try:
            lib = ctypes.CDLL(str(target))
            _configure_signatures(lib)
            _LIB = lib
        except OSError as exc:
            _BUILD_ERROR = str(exc)
            _LIB = None
        return _LIB


def cpp_available() -> bool:
    """Whether the native C++17 CPU extension is compiled and usable."""
    return load_cpp_library() is not None


def cpp_build_error() -> Optional[str]:
    """Return the last C++ build/load error string, if any."""
    return _BUILD_ERROR


def _has_active_dispatch_mode() -> bool:
    try:
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        return _get_current_dispatch_mode() is not None
    except Exception:  # noqa: BLE001
        return False


def _bypass_native(*, allow_compiling: bool = False) -> bool:
    """True when Dynamo tracing or a TorchDispatchMode (e.g., audit) is active."""
    if not allow_compiling:
        try:
            if torch.compiler.is_compiling():
                return True
        except AttributeError:
            pass
    if os.environ.get("TIKITORCH_NO_CPP", "").strip() in ("1", "true", "yes"):
        return True
    if _has_active_dispatch_mode():
        return True
    return False


def can_use_cpp_cpu(*tensors: torch.Tensor, allow_compiling: bool = False) -> bool:
    """True if all tensors are CPU FP32/FP64/BF16/FP16 of matching dtype and bypass is off."""
    if _bypass_native(allow_compiling=allow_compiling):
        return False
    if not tensors:
        return False
    first_dt = tensors[0].dtype
    if first_dt not in _FLOAT_SUFFIXES:
        return False
    for t in tensors:
        if t.device.type != "cpu" or t.dtype != first_dt:
            return False
    return load_cpp_library() is not None


def cpp_tropical_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    largest: bool,
    route_dtype: torch.dtype = torch.int64,
    gumbel_tau: float = 0.0,
    gumbel_seed: int = 0,
    gumbel_hard_value: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-3D-temp tropical linear forward emitting ``(out, route)``."""
    lib = load_cpp_library()
    assert lib is not None
    out_features, in_features = weight.shape
    rows = x.numel() // in_features
    output_shape = (*x.shape[:-1], out_features)
    out = torch.empty((rows, out_features), dtype=x.dtype, device=x.device)
    route = torch.empty((rows, out_features), dtype=route_dtype, device=x.device)
    if rows == 0 or out_features == 0:
        return out.reshape(output_shape), route.reshape(output_shape)

    xc = x.detach().reshape(rows, in_features).contiguous()
    wc = weight.detach().contiguous()
    suffix = _FLOAT_SUFFIXES[x.dtype]
    fn = getattr(lib, f"tt_tropical_linear_fwd_{suffix}")
    fn(
        xc.data_ptr(),
        wc.data_ptr(),
        out.data_ptr(),
        route.data_ptr(),
        _DTYPE_CODES[route_dtype],
        rows,
        out_features,
        in_features,
        1 if largest else 0,
        torch.get_num_threads(),
        float(gumbel_tau),
        int(gumbel_seed) & 0xFFFFFFFFFFFFFFFF,
        1 if gumbel_hard_value else 0,
    )
    return out.reshape(output_shape), route.reshape(output_shape)


def cpp_tropical_linear_backward(
    grad_output: torch.Tensor,
    route: torch.Tensor,
    in_features: int,
    *,
    need_x: bool,
    need_w: bool,
    is_packed: bool = False,
    bit_width: int = 0,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Lock-free parallel scatter-add backward directly from compact or packed routes."""
    lib = load_cpp_library()
    assert lib is not None
    out_features = grad_output.shape[-1]
    rows = 1
    for dim in grad_output.shape[:-1]:
        rows *= dim
    gc = grad_output.detach().reshape(rows, out_features).contiguous()
    rc = route.detach().contiguous() if is_packed else route.detach().reshape(rows, out_features).contiguous()
    dt_code = _DTYPE_CODE_PACKED if is_packed else _DTYPE_CODES[rc.dtype]

    grad_x = torch.empty((rows, in_features), dtype=gc.dtype, device=gc.device) if need_x else None
    grad_w = torch.empty((out_features, in_features), dtype=gc.dtype, device=gc.device) if need_w else None
    if rows == 0 or out_features == 0:
        if grad_x is not None:
            grad_x.zero_()
        if grad_w is not None:
            grad_w.zero_()
        return (
            grad_x.reshape(*grad_output.shape[:-1], in_features) if grad_x is not None else None,
            grad_w,
        )

    suffix = _FLOAT_SUFFIXES[gc.dtype]
    fn = getattr(lib, f"tt_tropical_linear_bwd_{suffix}")
    fn(
        gc.data_ptr(),
        rc.data_ptr(),
        dt_code,
        int(bit_width),
        grad_x.data_ptr() if grad_x is not None else 0,
        grad_w.data_ptr() if grad_w is not None else 0,
        rows,
        out_features,
        in_features,
        1 if need_x else 0,
        1 if need_w else 0,
        torch.get_num_threads(),
    )
    return (
        grad_x.reshape(*grad_output.shape[:-1], in_features) if grad_x is not None else None,
        grad_w,
    )


def cpp_morph_conv1d_forward(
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
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused zero-4D-temp depthwise causal 1D morphological convolution forward."""
    lib = load_cpp_library()
    assert lib is not None
    B, C, L = x.shape
    K = weight.shape[1]
    xc = x.detach().contiguous()
    wc = weight.detach().contiguous()
    bc = bias.detach().contiguous() if bias is not None else None
    out = torch.empty((B, C, L), dtype=xc.dtype, device=xc.device)
    route = torch.empty((B, C, L), dtype=route_dtype, device=xc.device)
    suffix = _FLOAT_SUFFIXES[xc.dtype]
    fn = getattr(lib, f"tt_morph_conv1d_fwd_{suffix}")
    fn(
        xc.data_ptr(),
        wc.data_ptr(),
        bc.data_ptr() if bc is not None else 0,
        out.data_ptr(),
        route.data_ptr(),
        _DTYPE_CODES[route_dtype],
        B, C, L, K, int(dilation),
        1 if largest else 0,
        torch.get_num_threads(),
        float(gumbel_tau),
        int(gumbel_seed) & 0xFFFFFFFFFFFFFFFF,
        1 if gumbel_hard_value else 0,
    )
    return out, route


def cpp_morph_conv1d_backward(
    grad_output: torch.Tensor,
    route: torch.Tensor,
    kernel_size: int,
    *,
    dilation: int,
    need_x: bool,
    need_w: bool,
    is_packed: bool = False,
    bit_width: int = 0,
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Lock-free parallel backward for depthwise causal 1D morph conv."""
    lib = load_cpp_library()
    assert lib is not None
    B, C, L = grad_output.shape
    gc = grad_output.detach().contiguous()
    rc = route.detach().contiguous()
    dt_code = _DTYPE_CODE_PACKED if is_packed else _DTYPE_CODES[rc.dtype]
    grad_x = torch.empty((B, C, L), dtype=gc.dtype, device=gc.device) if need_x else None
    grad_w = torch.empty((C, kernel_size), dtype=gc.dtype, device=gc.device) if need_w else None
    suffix = _FLOAT_SUFFIXES[gc.dtype]
    fn = getattr(lib, f"tt_morph_conv1d_bwd_{suffix}")
    fn(
        gc.data_ptr(),
        rc.data_ptr(),
        dt_code,
        int(bit_width),
        grad_x.data_ptr() if grad_x is not None else 0,
        grad_w.data_ptr() if grad_w is not None else 0,
        B, C, L, int(kernel_size), int(dilation),
        1 if need_x else 0,
        1 if need_w else 0,
        torch.get_num_threads(),
    )
    return grad_x, grad_w


def cpp_flash_tropical_attention_forward(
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
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
    """Register-tiled zero-4D/zero-score-matrix FlashTropicalAttention forward on CPU."""
    lib = load_cpp_library()
    assert lib is not None
    leading = q.shape[:-2]
    Lq, D = q.shape[-2], q.shape[-1]
    Lk = k.shape[-2]
    BH = 1
    for dim in leading:
        BH *= dim
    out_shape = (*leading, Lq, D)
    out = torch.empty((BH, Lq, D), dtype=q.dtype, device=q.device)
    rj = torch.empty((BH, Lq, D), dtype=route_j_dtype, device=q.device)
    rd1 = torch.empty((BH, Lq, D), dtype=route_d1_dtype, device=q.device)
    need_d2 = score_variant in ("hilbert", "l_inf")
    rd2_dt = route_d2_dtype if route_d2_dtype is not None else torch.uint8
    rd2 = torch.empty((BH, Lq, D), dtype=rd2_dt, device=q.device) if need_d2 else None
    if BH == 0 or Lq == 0 or Lk == 0 or D == 0:
        return (
            out.reshape(out_shape),
            rj.reshape(out_shape),
            rd1.reshape(out_shape),
            rd2.reshape(out_shape) if rd2 is not None else None,
        )

    qc = q.detach().reshape(BH, Lq, D).contiguous()
    kc = k.detach().reshape(BH, Lk, D).contiguous()
    vc = v.detach().reshape(BH, Lk, D).contiguous()
    suffix = _FLOAT_SUFFIXES[q.dtype]
    fn = getattr(lib, f"tt_flash_tropical_attn_fwd_{suffix}")
    fn(
        qc.data_ptr(),
        kc.data_ptr(),
        vc.data_ptr(),
        out.data_ptr(),
        rj.data_ptr(),
        _DTYPE_CODES[route_j_dtype],
        rd1.data_ptr(),
        _DTYPE_CODES[route_d1_dtype],
        rd2.data_ptr() if rd2 is not None else 0,
        _DTYPE_CODES[rd2_dt],
        BH, Lq, Lk, D,
        _SCORE_CODES[score_variant],
        1 if agg_largest else 0,
        1 if causal else 0,
        torch.get_num_threads(),
        float(gumbel_tau),
        int(seed_s1) & 0xFFFFFFFFFFFFFFFF,
        int(seed_s2) & 0xFFFFFFFFFFFFFFFF,
        int(seed_pull) & 0xFFFFFFFFFFFFFFFF,
        1 if gumbel_hard_value else 0,
    )
    return (
        out.reshape(out_shape),
        rj.reshape(out_shape),
        rd1.reshape(out_shape),
        rd2.reshape(out_shape) if rd2 is not None else None,
    )


def cpp_flash_tropical_attention_backward(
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
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Linear-time O(B*H*Lq*D) recomputation-free FlashTropicalAttention backward on CPU."""
    lib = load_cpp_library()
    assert lib is not None
    leading = grad_output.shape[:-2]
    Lq, D = grad_output.shape[-2], grad_output.shape[-1]
    Lk = int(lk)
    BH = 1
    for dim in leading:
        BH *= dim
    q_shape = (*leading, Lq, D)
    kv_shape = (*leading, Lk, D)

    gc = grad_output.detach().reshape(BH, Lq, D).contiguous()
    rjc = route_j.detach().contiguous()
    rd1c = route_d1.detach().contiguous()
    rd2c = route_d2.detach().contiguous() if route_d2 is not None else None

    rj_code = _DTYPE_CODE_PACKED if is_packed else _DTYPE_CODES[rjc.dtype]
    rd1_code = _DTYPE_CODE_PACKED if is_packed else _DTYPE_CODES[rd1c.dtype]
    rd2_code = (_DTYPE_CODE_PACKED if is_packed else _DTYPE_CODES[rd2c.dtype]) if rd2c is not None else 0

    grad_q = torch.empty((BH, Lq, D), dtype=gc.dtype, device=gc.device) if need_q else None
    grad_k = torch.empty((BH, Lk, D), dtype=gc.dtype, device=gc.device) if need_k else None
    grad_v = torch.empty((BH, Lk, D), dtype=gc.dtype, device=gc.device) if need_v else None
    if BH == 0 or Lq == 0 or Lk == 0 or D == 0:
        if grad_q is not None:
            grad_q.zero_()
        if grad_k is not None:
            grad_k.zero_()
        if grad_v is not None:
            grad_v.zero_()
        return (
            grad_q.reshape(q_shape) if grad_q is not None else None,
            grad_k.reshape(kv_shape) if grad_k is not None else None,
            grad_v.reshape(kv_shape) if grad_v is not None else None,
        )

    suffix = _FLOAT_SUFFIXES[gc.dtype]
    fn = getattr(lib, f"tt_flash_tropical_attn_bwd_{suffix}")
    fn(
        gc.data_ptr(),
        rjc.data_ptr(), rj_code, int(bit_width_j),
        rd1c.data_ptr(), rd1_code, int(bit_width_d1),
        rd2c.data_ptr() if rd2c is not None else 0, rd2_code, int(bit_width_d2),
        grad_q.data_ptr() if grad_q is not None else 0,
        grad_k.data_ptr() if grad_k is not None else 0,
        grad_v.data_ptr() if grad_v is not None else 0,
        BH, Lq, Lk, D,
        _SCORE_CODES[score_variant],
        1 if need_q else 0,
        1 if need_k else 0,
        1 if need_v else 0,
        torch.get_num_threads(),
    )
    return (
        grad_q.reshape(q_shape) if grad_q is not None else None,
        grad_k.reshape(kv_shape) if grad_k is not None else None,
        grad_v.reshape(kv_shape) if grad_v is not None else None,
    )


def cpp_pack_routes(values: torch.Tensor, width: int) -> Optional[torch.Tensor]:
    """Single-pass C++ LSB-first bit packing on CPU, or ``None`` if bypassed."""
    if values.device.type != "cpu" or _bypass_native():
        return None
    lib = load_cpp_library()
    if lib is None:
        return None
    flat = values.detach().reshape(-1).to(torch.int64).contiguous()
    count = flat.numel()
    nbytes = (count * width + 7) // 8
    if nbytes == 0:
        return torch.empty(0, dtype=torch.uint8, device=values.device)
    out = torch.empty(nbytes, dtype=torch.uint8, device=values.device)
    lib.tt_pack_routes_u8(flat.data_ptr(), out.data_ptr(), count, int(width))
    return out


def cpp_unpack_routes(payload: torch.Tensor, width: int, count: int) -> Optional[torch.Tensor]:
    """Single-pass C++ LSB-first bit unpacking on CPU, or ``None`` if bypassed."""
    if payload.device.type != "cpu" or _bypass_native():
        return None
    lib = load_cpp_library()
    if lib is None:
        return None
    if width == 0 or count == 0:
        return torch.zeros(count, dtype=torch.int64, device=payload.device)
    src = payload.detach().contiguous()
    out = torch.empty(count, dtype=torch.int64, device=payload.device)
    lib.tt_unpack_routes_u8(src.data_ptr(), out.data_ptr(), int(count), int(width))
    return out


__all__ = [
    "cpp_available",
    "cpp_build_error",
    "load_cpp_library",
    "can_use_cpp_cpu",
    "cpp_tropical_linear_forward",
    "cpp_tropical_linear_backward",
    "cpp_morph_conv1d_forward",
    "cpp_morph_conv1d_backward",
    "cpp_flash_tropical_attention_forward",
    "cpp_flash_tropical_attention_backward",
    "cpp_pack_routes",
    "cpp_unpack_routes",
]
