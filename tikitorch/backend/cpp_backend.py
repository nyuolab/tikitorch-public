"""Optional native C++17 CPU backend (zero-copy via ctypes, zero 3-D temp memory).

Compiles :file:`_cpp_kernels.cpp` once into a content-hashed cache directory
using the host C++17 compiler (``clang++`` / ``g++``).  No ``ninja`` or
``libtorch`` C++ ABI binding is required, so the same kernel works cleanly
across PyTorch 2.0-2.10 and Python 3.9-3.12.

Safety invariants:

* Automatically bypasses native C++ when ``torch.compile`` (Dynamo) is tracing
  or when any ``TorchDispatchMode`` (such as :mod:`tikitorch.audit`) is active,
  so fullgraph compilation and fail-closed arithmetic auditing always observe
  exact ATen reference ops.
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

    for suffix in ("f32", "f64"):
        getattr(lib, f"tt_tropical_linear_fwd_{suffix}").argtypes = [
            vp, vp, vp, vp, i32, i64, i64, i64, i32, i32, f64, u64, i32
        ]
        getattr(lib, f"tt_tropical_linear_fwd_{suffix}").restype = None

        getattr(lib, f"tt_tropical_linear_bwd_{suffix}").argtypes = [
            vp, vp, i32, vp, vp, i64, i64, i64, i32, i32, i32
        ]
        getattr(lib, f"tt_tropical_linear_bwd_{suffix}").restype = None

        getattr(lib, f"tt_morph_conv1d_fwd_{suffix}").argtypes = [
            vp, vp, vp, vp, vp, i32, i64, i64, i64, i64, i64, i32, i32, f64, u64, i32
        ]
        getattr(lib, f"tt_morph_conv1d_fwd_{suffix}").restype = None

        getattr(lib, f"tt_morph_conv1d_bwd_{suffix}").argtypes = [
            vp, vp, i32, vp, vp, i64, i64, i64, i64, i64, i32, i32, i32
        ]
        getattr(lib, f"tt_morph_conv1d_bwd_{suffix}").restype = None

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


def _bypass_native() -> bool:
    """True when Dynamo tracing or a TorchDispatchMode (e.g., audit) is active."""
    try:
        if torch.compiler.is_compiling():
            return True
    except AttributeError:
        pass
    if os.environ.get("TIKITORCH_NO_CPP", "").strip() in ("1", "true", "yes"):
        return True
    try:
        from torch.utils._python_dispatch import _get_current_dispatch_mode
        if _get_current_dispatch_mode() is not None:
            return True
    except Exception:  # noqa: BLE001
        pass
    return False


def can_use_cpp_cpu(*tensors: torch.Tensor) -> bool:
    """True if all tensors are CPU float32/float64 and native bypass is off."""
    if _bypass_native():
        return False
    for t in tensors:
        if t.device.type != "cpu" or t.dtype not in (torch.float32, torch.float64):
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
    fn = lib.tt_tropical_linear_fwd_f32 if x.dtype == torch.float32 else lib.tt_tropical_linear_fwd_f64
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
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Lock-free parallel scatter-add backward directly from compact routes."""
    lib = load_cpp_library()
    assert lib is not None
    out_features = grad_output.shape[-1]
    rows = 1
    for dim in grad_output.shape[:-1]:
        rows *= dim
    gc = grad_output.detach().reshape(rows, out_features).contiguous()
    rc = route.detach().reshape(rows, out_features).contiguous()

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

    fn = lib.tt_tropical_linear_bwd_f32 if gc.dtype == torch.float32 else lib.tt_tropical_linear_bwd_f64
    fn(
        gc.data_ptr(),
        rc.data_ptr(),
        _DTYPE_CODES[rc.dtype],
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
    fn = lib.tt_morph_conv1d_fwd_f32 if xc.dtype == torch.float32 else lib.tt_morph_conv1d_fwd_f64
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
) -> tuple[Optional[torch.Tensor], Optional[torch.Tensor]]:
    """Lock-free parallel backward for depthwise causal 1D morph conv."""
    lib = load_cpp_library()
    assert lib is not None
    B, C, L = grad_output.shape
    gc = grad_output.detach().contiguous()
    rc = route.detach().contiguous()
    grad_x = torch.empty((B, C, L), dtype=gc.dtype, device=gc.device) if need_x else None
    grad_w = torch.empty((C, kernel_size), dtype=gc.dtype, device=gc.device) if need_w else None
    fn = lib.tt_morph_conv1d_bwd_f32 if gc.dtype == torch.float32 else lib.tt_morph_conv1d_bwd_f64
    fn(
        gc.data_ptr(),
        rc.data_ptr(),
        _DTYPE_CODES[rc.dtype],
        grad_x.data_ptr() if grad_x is not None else 0,
        grad_w.data_ptr() if grad_w is not None else 0,
        B, C, L, int(kernel_size), int(dilation),
        1 if need_x else 0,
        1 if need_w else 0,
        torch.get_num_threads(),
    )
    return grad_x, grad_w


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
    "cpp_pack_routes",
    "cpp_unpack_routes",
]
