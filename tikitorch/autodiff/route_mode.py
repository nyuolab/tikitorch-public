"""Composable route-sufficient autograd storage policies and tape recording.

This module generalizes TikiTorch's route-sufficient backward contract from a
single hardcoded model adapter to any PyTorch ``nn.Module`` DAG composed from
registered hard tropical operators.

Three storage modes control how hard operators retain forward routes for
``loss.backward()``:

* ``"compact"`` (default): stores each discrete route in the narrowest integer
  dtype that fits its cardinality (``uint8`` for <= 256, ``int16`` for <= 32768,
  ``int32`` for <= 2**31, otherwise ``int64``).  Zero bit-unpacking overhead,
  immediately 2-4x smaller than FP32 activations and 4-8x smaller than ``int64``
  indices.
* ``"packed"``: bit-packs routes on-device to ``ceil(log2(cardinality))`` bits
  per winner (via :mod:`tikitorch.autodiff.device_tape`), achieving the
  fixed-width coding bound for any operator in the graph.
* ``"int64"``: uncompressed 64-bit integer routes (unpacked reference baseline).

Wrap any forward pass in :func:`record_routes` to capture an inspectable
:class:`RouteRecorder` of every route-sufficient operator that executed, or in
:func:`measure_saved_tensors` to account for actual bytes saved on the PyTorch
autograd graph (route tensors versus non-route float boundaries).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass
import math
import threading
from typing import Any, Literal

import torch

from .device_tape import DeviceRouteTape, pack_tensor, unpack_tensor
from .packed_tape import PackedRouteTape, bits_for_cardinality

RouteStorageMode = Literal["compact", "packed", "int64"]
_VALID_MODES = ("compact", "packed", "int64")

EULER_MASCHERONI: float = 0.5772156649015329
_PHILOX_M0: int = 0xD2511F53
_PHILOX_M1: int = 0xCD9E8D57
_PHILOX_W0: int = 0x9E3779B9
_PHILOX_W1: int = 0xBB67AE85

_STATE = threading.local()


def get_route_storage() -> RouteStorageMode:
    """Return the active route-storage mode for hard tropical autograd ops."""
    return getattr(_STATE, "mode", "compact")


def set_route_storage(mode: RouteStorageMode) -> RouteStorageMode:
    """Set the thread-local route-storage mode and return the previous mode."""
    if mode not in _VALID_MODES:
        raise ValueError(f"route storage mode must be one of {_VALID_MODES}, got {mode!r}")
    prev = get_route_storage()
    _STATE.mode = mode
    return prev


@contextmanager
def route_storage(mode: RouteStorageMode):
    """Temporarily select how hard tropical autograd ops store forward routes."""
    prev = set_route_storage(mode)
    try:
        yield mode
    finally:
        _STATE.mode = prev


def compact_index_dtype(cardinality: int) -> torch.dtype:
    """Narrowest PyTorch integer dtype representing ``[0, cardinality - 1]``."""
    if isinstance(cardinality, bool) or not isinstance(cardinality, int) or cardinality <= 0:
        raise ValueError(f"cardinality must be a positive integer, got {cardinality!r}")
    if cardinality <= 256:
        return torch.uint8
    if cardinality <= 32768:
        return torch.int16
    if cardinality <= (1 << 31):
        return torch.int32
    return torch.int64


def encode_route(
    route: torch.Tensor,
    cardinality: int,
    mode: RouteStorageMode | None = None,
) -> torch.Tensor:
    """Encode a nonnegative integer route tensor under ``mode``."""
    active_mode = get_route_storage() if mode is None else mode
    if active_mode == "int64":
        return route.to(torch.int64)
    if active_mode == "compact":
        return route.to(compact_index_dtype(cardinality))
    if active_mode == "packed":
        width = bits_for_cardinality(cardinality)
        return pack_tensor(route.to(torch.int64), width)
    raise ValueError(f"unknown route storage mode: {active_mode!r}")


def decode_route(
    stored: torch.Tensor,
    cardinality: int,
    shape: tuple[int, ...],
    mode: RouteStorageMode,
) -> torch.Tensor:
    """Decode a stored route back to ``torch.int64`` with ``shape``."""
    if mode == "int64":
        return stored.reshape(shape) if stored.shape != shape else stored
    if mode == "compact":
        return stored.to(torch.int64).reshape(shape)
    if mode == "packed":
        width = bits_for_cardinality(cardinality)
        count = 1
        for dim in shape:
            count *= dim
        return unpack_tensor(stored, width, count).reshape(shape)
    raise ValueError(f"unknown route storage mode: {mode!r}")


def encode_signed_route(
    values: torch.Tensor,
    lo: int,
    hi: int,
    mode: RouteStorageMode | None = None,
) -> torch.Tensor:
    """Encode bounded signed integers in ``[lo, hi]`` under ``mode``."""
    active_mode = get_route_storage() if mode is None else mode
    if active_mode == "packed":
        cardinality = hi - lo + 1
        return encode_route(values.to(torch.int64) - lo, cardinality, mode="packed")
    if active_mode == "compact":
        if -128 <= lo and hi <= 127:
            return values.to(torch.int8)
        if -32768 <= lo and hi <= 32767:
            return values.to(torch.int16)
        return values.to(torch.int32)
    if active_mode == "int64":
        return values.to(torch.int64)
    raise ValueError(f"unknown route storage mode: {active_mode!r}")


def decode_signed_route(
    stored: torch.Tensor,
    lo: int,
    hi: int,
    shape: tuple[int, ...],
    mode: RouteStorageMode,
) -> torch.Tensor:
    """Decode bounded signed integers in ``[lo, hi]`` back to ``torch.int64``."""
    if mode == "packed":
        cardinality = hi - lo + 1
        return decode_route(stored, cardinality, shape, mode="packed") + lo
    return stored.to(torch.int64).reshape(shape)


# ---------------------------------------------------------------------------
# Composable route recorder for arbitrary PyTorch DAGs
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordedRoute:
    """Metadata and stored payload for one route-sufficient operator call."""

    name: str
    op: str
    shape: tuple[int, ...]
    cardinality: int
    mode: RouteStorageMode
    storage: torch.Tensor
    value_offset: int = 0

    @property
    def numel(self) -> int:
        n = 1
        for d in self.shape:
            n *= d
        return n

    @property
    def bit_width(self) -> int:
        return bits_for_cardinality(self.cardinality)

    @property
    def logical_bits(self) -> int:
        return self.numel * self.bit_width

    @property
    def stored_bytes(self) -> int:
        return self.storage.numel() * self.storage.element_size()

    def decode(self) -> torch.Tensor:
        if self.value_offset:
            lo = self.value_offset
            hi = lo + self.cardinality - 1
            return decode_signed_route(self.storage, lo, hi, self.shape, self.mode)
        return decode_route(self.storage, self.cardinality, self.shape, self.mode)


class RouteRecorder:
    """Collects route records emitted by any hard tropical op inside a forward."""

    def __init__(self, mode: RouteStorageMode = "packed") -> None:
        if mode not in _VALID_MODES:
            raise ValueError(f"mode must be one of {_VALID_MODES}, got {mode!r}")
        self.mode: RouteStorageMode = mode
        self._records: list[RecordedRoute] = []
        self._counts: dict[str, int] = {}

    @property
    def records(self) -> tuple[RecordedRoute, ...]:
        return tuple(self._records)

    def __len__(self) -> int:
        return len(self._records)

    @property
    def total_bytes(self) -> int:
        return sum(r.stored_bytes for r in self._records)

    @property
    def logical_bits(self) -> int:
        return sum(r.logical_bits for r in self._records)

    @property
    def logical_bytes(self) -> int:
        return (self.logical_bits + 7) // 8

    def record(
        self,
        op: str,
        shape: tuple[int, ...],
        cardinality: int,
        storage: torch.Tensor,
        mode: RouteStorageMode,
        *,
        value_offset: int = 0,
    ) -> RecordedRoute:
        idx = self._counts.get(op, 0)
        self._counts[op] = idx + 1
        name = f"{op}.{idx}"
        entry = RecordedRoute(
            name=name,
            op=op,
            shape=tuple(int(d) for d in shape),
            cardinality=int(cardinality),
            mode=mode,
            storage=storage.detach(),
            value_offset=int(value_offset),
        )
        self._records.append(entry)
        return entry

    def summary(self) -> dict[str, Any]:
        """Structured byte/bit accounting across all recorded route fields."""
        by_op: dict[str, dict[str, int]] = {}
        for r in self._records:
            bucket = by_op.setdefault(r.op, {"calls": 0, "stored_bytes": 0, "logical_bits": 0})
            bucket["calls"] += 1
            bucket["stored_bytes"] += r.stored_bytes
            bucket["logical_bits"] += r.logical_bits
        return {
            "mode": self.mode,
            "num_fields": len(self._records),
            "total_stored_bytes": self.total_bytes,
            "total_logical_bits": self.logical_bits,
            "total_logical_bytes": self.logical_bytes,
            "by_op": by_op,
        }

    def to_device_tape(self, *, packed: bool | None = None) -> DeviceRouteTape:
        """Convert recorded fields into a :class:`DeviceRouteTape`."""
        use_packed = (self.mode == "packed") if packed is None else bool(packed)
        device = self._records[0].storage.device if self._records else torch.device("cpu")
        tape = DeviceRouteTape(device=device, packed=use_packed, validate=False)
        for r in self._records:
            decoded = r.decode()
            if r.value_offset:
                lo = r.value_offset
                hi = lo + r.cardinality - 1
                tape.append_signed(r.name, decoded, lo=lo, hi=hi)
            else:
                tape.append(r.name, decoded, cardinality=r.cardinality)
        return tape

    def to_portable_tape(self) -> PackedRouteTape:
        """Export recorded fields into a portable bit-packed :class:`PackedRouteTape`."""
        tape = PackedRouteTape()
        for r in self._records:
            decoded = r.decode()
            if r.value_offset:
                lo = r.value_offset
                hi = lo + r.cardinality - 1
                tape.append_signed(r.name, decoded, lo=lo, hi=hi)
            else:
                tape.append(r.name, decoded, cardinality=r.cardinality)
        return tape


def _active_recorder() -> RouteRecorder | None:
    return getattr(_STATE, "recorder", None)


def maybe_record_route(
    op: str,
    shape: tuple[int, ...],
    cardinality: int,
    storage: torch.Tensor,
    mode: RouteStorageMode,
    *,
    value_offset: int = 0,
) -> None:
    """Record a route tensor if a :func:`record_routes` context is active."""
    rec = _active_recorder()
    if rec is not None:
        rec.record(op, shape, cardinality, storage, mode, value_offset=value_offset)


@contextmanager
def record_routes(mode: RouteStorageMode = "packed"):
    """Execute any PyTorch model while setting ``mode`` and capturing its route tape.

    Example::

        with tt.autodiff.record_routes("packed") as tape:
            out = model(x)
            out.sum().backward()
        print(tape.summary())
    """
    recorder = RouteRecorder(mode=mode)
    prev_mode = set_route_storage(mode)
    prev_rec = _active_recorder()
    _STATE.recorder = recorder
    try:
        yield recorder
    finally:
        _STATE.recorder = prev_rec
        _STATE.mode = prev_mode


@contextmanager
def measure_saved_tensors(model: torch.nn.Module | None = None):
    """Inspect exact tensors saved on the PyTorch autograd graph during forward.

    Separates parameter tensors, integer/bool route tensors, and floating-point
    saved activations so memory comparisons account for real autograd retention
    (not only analytical estimates).
    """
    param_ptrs: set[int] = set()
    if model is not None:
        for p in model.parameters():
            param_ptrs.add(p.untyped_storage().data_ptr())
        for b in model.buffers():
            param_ptrs.add(b.untyped_storage().data_ptr())

    live_ptrs: dict[int, int] = {}
    stats: dict[str, Any] = {
        "total_saved_bytes": 0,
        "unique_saved_bytes": 0,
        "route_bytes": 0,
        "float_activation_bytes": 0,
        "parameter_bytes": 0,
        "tensors": [],
    }

    class _PackedSavedRef:
        __slots__ = ("ptr", "tensor")

        def __init__(self, ptr: int, tensor: torch.Tensor) -> None:
            self.ptr = ptr
            self.tensor: torch.Tensor | None = tensor
            live_ptrs[ptr] = live_ptrs.get(ptr, 0) + 1

        def __del__(self) -> None:
            count = live_ptrs.get(self.ptr, 0)
            if count <= 1:
                live_ptrs.pop(self.ptr, None)
            else:
                live_ptrs[self.ptr] = count - 1
            self.tensor = None

    def pack_hook(tensor: torch.Tensor):
        nbytes = tensor.numel() * tensor.element_size()
        ptr = tensor.untyped_storage().data_ptr()
        is_param = ptr in param_ptrs
        is_route = (not is_param) and (not tensor.is_floating_point()) and (not tensor.is_complex())
        stats["total_saved_bytes"] += nbytes
        if ptr not in live_ptrs:
            stats["unique_saved_bytes"] += nbytes
            if is_param:
                stats["parameter_bytes"] += nbytes
            elif is_route:
                stats["route_bytes"] += nbytes
            else:
                stats["float_activation_bytes"] += nbytes
        stats["tensors"].append({
            "shape": tuple(tensor.shape),
            "dtype": str(tensor.dtype),
            "nbytes": nbytes,
            "kind": "parameter" if is_param else ("route" if is_route else "float_activation"),
        })
        return _PackedSavedRef(ptr, tensor)

    def unpack_hook(packed: _PackedSavedRef) -> torch.Tensor:
        assert packed.tensor is not None
        return packed.tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        yield stats


# ---------------------------------------------------------------------------
# Stateless Philox-4x32-10 Gumbel-Route (Perturb-and-Route) training mode
# ---------------------------------------------------------------------------


def _splitmix64(state: int) -> tuple[int, int]:
    """Advance a 64-bit SplitMix64 state and return ``(next_state, output_u64)``."""
    nxt = (state + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
    z = nxt
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
    z = (z ^ (z >> 31)) & 0xFFFFFFFFFFFFFFFF
    return nxt, z


def _validate_gumbel_tau(tau: float) -> float:
    if isinstance(tau, bool) or not isinstance(tau, (int, float)):
        raise TypeError(f"gumbel_route tau must be a real number, got {type(tau).__name__}")
    val = float(tau)
    if not math.isfinite(val) or val < 0.0:
        raise ValueError(f"gumbel_route tau must be finite and >= 0, got {tau!r}")
    return val


def get_gumbel_tau() -> float:
    """Return the active Gumbel-Route perturbation temperature ``tau`` (0.0 = off)."""
    return float(getattr(_STATE, "gumbel_tau", 0.0))


def get_gumbel_hard_value() -> bool:
    """Whether active Gumbel-Route forwards emit clean unperturbed values (straight-through)."""
    return bool(getattr(_STATE, "gumbel_hard_value", False))


def next_gumbel_op_seed() -> int:
    """Draw the next deterministic 64-bit per-operator Philox seed from thread state."""
    state = getattr(_STATE, "gumbel_state", None)
    if state is None:
        state = int(torch.randint(0, (1 << 63) - 1, (1,)).item())
    nxt, out = _splitmix64(int(state))
    _STATE.gumbel_state = nxt
    return out


def set_gumbel_route(
    tau: float,
    seed: int | None = None,
    *,
    hard_value: bool = False,
) -> tuple[float, int | None, bool]:
    """Set thread-local Gumbel-Route temperature, seed, and clean-value policy.

    Returns ``(prev_tau, prev_state, prev_hard_value)`` so callers can restore prior state.
    """
    if not isinstance(hard_value, bool):
        raise TypeError(f"hard_value must be a bool, got {type(hard_value).__name__}")
    clean_tau = _validate_gumbel_tau(tau)
    prev_tau = get_gumbel_tau()
    prev_state = getattr(_STATE, "gumbel_state", None)
    prev_hard = get_gumbel_hard_value()
    _STATE.gumbel_tau = clean_tau
    _STATE.gumbel_hard_value = hard_value if clean_tau > 0.0 else False
    if clean_tau > 0.0:
        if seed is None:
            base = int(torch.randint(0, (1 << 63) - 1, (1,)).item())
        else:
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise TypeError(f"seed must be an integer or None, got {type(seed).__name__}")
            base = seed & 0xFFFFFFFFFFFFFFFF
        _STATE.gumbel_state = base
    else:
        _STATE.gumbel_state = None
    return prev_tau, prev_state, prev_hard


@contextmanager
def gumbel_route(
    tau: float,
    seed: int | None = None,
    *,
    hard_value: bool = False,
):
    """Enable stateless Gumbel-Route (Perturb-and-Route) smoothing inside a forward pass.

    For ``tau > 0``, hard additive operators perturb each candidate score in registers
    by centered Gumbel noise ``± tau * (-log(-log U) - gamma_EM)`` (``+`` for max-plus,
    ``-`` for min-plus) generated on-the-fly from a stateless counter-based Philox PRNG.
    By the Gumbel-Max identity:

    * When ``hard_value=False`` (default), the forward output includes the winning
      perturbed score so its expectation equals the exact soft-tropical log-sum-exp
      relaxation with variance ``(pi^2 / 6) * tau^2``.
    * When ``hard_value=True`` (straight-through Perturb-and-Select), the winner index
      ``r`` is still drawn from the exact ``softmax(s / tau)`` Gibbs distribution,
      while the forward output emits the uncorrupted selected score ``s_r`` (eliminating
      multi-layer ``+tau * log(I)`` forward shift when hardening to ``tau = 0``).
    * Because the additive Gumbel draw has zero derivative wrt ``(x, w)``, **both**
      modes produce the exact same unbiased local scatter-add VJP while retaining
      **0 B floating-point activations** and **0 B saved RNG noise**.
    """
    prev_tau, prev_state, prev_hard = set_gumbel_route(
        tau, seed=seed, hard_value=hard_value
    )
    try:
        yield get_gumbel_tau()
    finally:
        _STATE.gumbel_tau = prev_tau
        _STATE.gumbel_state = prev_state
        _STATE.gumbel_hard_value = prev_hard


class GumbelRouteScheduler:
    """Anneals Gumbel-Route temperature ``tau`` across training steps.

    Supports ``"cosine"``, ``"exponential"``, and ``"linear"`` schedules from
    ``tau_start`` down to ``tau_end`` over ``total_steps`` updates, while keeping
    saved autograd state strictly at 0 B floating-point activations throughout training.
    """

    def __init__(
        self,
        tau_start: float = 1.0,
        tau_end: float = 0.05,
        total_steps: int = 1000,
        *,
        schedule: Literal["cosine", "exponential", "linear"] = "cosine",
        base_seed: int | None = None,
        hard_value: bool = False,
    ) -> None:
        if not isinstance(hard_value, bool):
            raise TypeError(f"hard_value must be a bool, got {type(hard_value).__name__}")
        self.tau_start = _validate_gumbel_tau(tau_start)
        self.tau_end = _validate_gumbel_tau(tau_end)
        if self.tau_start <= 0.0 or self.tau_end < 0.0:
            raise ValueError("tau_start must be > 0 and tau_end >= 0")
        if total_steps <= 0:
            raise ValueError(f"total_steps must be positive, got {total_steps!r}")
        if schedule not in ("cosine", "exponential", "linear"):
            raise ValueError(f"unknown schedule {schedule!r}")
        if schedule == "exponential" and self.tau_end == 0.0:
            raise ValueError("exponential schedule requires tau_end > 0")
        self.total_steps = int(total_steps)
        self.schedule = schedule
        self.hard_value = hard_value
        self.step_count = 0
        self._seed_state = None if base_seed is None else (int(base_seed) & 0xFFFFFFFFFFFFFFFF)

    @property
    def tau(self) -> float:
        progress = min(1.0, max(0.0, self.step_count / float(self.total_steps)))
        if self.schedule == "linear":
            return self.tau_start + (self.tau_end - self.tau_start) * progress
        if self.schedule == "exponential":
            ratio = self.tau_end / self.tau_start
            return self.tau_start * (ratio ** progress)
        # cosine
        cosine = 0.5 * (1.0 + math.cos(math.pi * progress))
        return self.tau_end + (self.tau_start - self.tau_end) * cosine

    def step(self) -> float:
        """Advance step counter by 1 and return the new ``tau``."""
        self.step_count += 1
        return self.tau

    @contextmanager
    def context(self, *, advance: bool = False):
        """Context manager activating the current ``tau`` (optionally advancing on exit)."""
        step_seed = None
        if self._seed_state is not None:
            self._seed_state, step_seed = _splitmix64(self._seed_state)
        with gumbel_route(self.tau, seed=step_seed, hard_value=self.hard_value) as active_tau:
            yield active_tau
        if advance:
            self.step()


def philox4x32_10(
    seed: int,
    c0: torch.Tensor,
    c1: torch.Tensor,
    c2: torch.Tensor,
    c3: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized 10-round Philox-4x32 bijection matching the C++17 and Triton kernels.

    Inputs ``c0..c3`` are integer tensors (broadcastable) treated as unsigned 32-bit
    counters; returns four ``int64`` tensors holding unsigned 32-bit outputs in
    ``[0, 2**32 - 1]``.
    """
    mask32 = 0xFFFFFFFF
    x0 = c0.to(torch.int64) & mask32
    x1 = c1.to(torch.int64) & mask32
    x2 = c2.to(torch.int64) & mask32
    x3 = c3.to(torch.int64) & mask32
    k0 = int(seed) & mask32
    k1 = (int(seed) >> 32) & mask32

    for r in range(10):
        p0 = _PHILOX_M0 * x0
        p1 = _PHILOX_M1 * x2
        hi0 = (p0 >> 32) & mask32
        lo0 = p0 & mask32
        hi1 = (p1 >> 32) & mask32
        lo1 = p1 & mask32
        x0 = hi1 ^ x1 ^ k0
        x1 = lo1
        x2 = hi0 ^ x3 ^ k1
        x3 = lo0
        if r < 9:
            k0 = (k0 + _PHILOX_W0) & mask32
            k1 = (k1 + _PHILOX_W1) & mask32
    return x0, x1, x2, x3


def u32_to_centered_gumbel(u32: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Map unsigned 32-bit integers to centered Gumbel(0, 1) variates via 23-bit midpoints.

    Uses ``u = ((u32 >> 9) + 0.5) * 2^-23``, which is exact in IEEE binary32/binary64
    and strictly bounded in ``[2^-24, 1 - 2^-24]`` (never 0 or 1).
    """
    work_dtype = torch.float64 if dtype == torch.float64 else torch.float32
    u = ((u32 >> 9).to(work_dtype) + 0.5) * (1.0 / 8388608.0)
    g = -torch.log(-torch.log(u)) - EULER_MASCHERONI
    return g.to(dtype)


def philox_gumbel_3d(
    d0: int,
    d1: int,
    d2: int,
    seed: int,
    *,
    op_tag: int = 0,
    row_offset: int = 0,
    col_offset: int = 0,
    feat_offset: int = 0,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Generate ``(d0, d1, d2)`` centered Gumbel variates matching C++17/Triton layout.

    Packs 4 consecutive ``d2`` indices per Philox-4x32-10 evaluation with counters
    ``(row_offset + r, col_offset + o, (feat_offset + i) >> 2, op_tag)``.
    """
    if d0 == 0 or d1 == 0 or d2 == 0:
        return torch.empty((d0, d1, d2), device=device, dtype=dtype)
    q_start = feat_offset >> 2
    q_stop = (feat_offset + d2 + 3) >> 2
    c0 = torch.arange(row_offset, row_offset + d0, device=device, dtype=torch.int64)[:, None, None]
    c1 = torch.arange(col_offset, col_offset + d1, device=device, dtype=torch.int64)[None, :, None]
    c2 = torch.arange(q_start, q_stop, device=device, dtype=torch.int64)[None, None, :]
    c3 = torch.full((1, 1, 1), int(op_tag), device=device, dtype=torch.int64)
    r0, r1, r2, r3 = philox4x32_10(seed, c0, c1, c2, c3)
    quads = torch.stack((r0, r1, r2, r3), dim=-1).reshape(d0, d1, (q_stop - q_start) * 4)
    local_start = feat_offset - (q_start << 2)
    u32 = quads[:, :, local_start:local_start + d2]
    return u32_to_centered_gumbel(u32, dtype=dtype)


def sample_centered_gumbel(
    shape: tuple[int, ...],
    seed: int,
    *,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Draw deterministic centered Gumbel noise of arbitrary ``shape`` from ``seed``."""
    numel = 1
    for d in shape:
        numel *= d
    if numel == 0:
        return torch.empty(shape, device=device, dtype=dtype)
    n_quads = (numel + 3) >> 2
    idx = torch.arange(n_quads, device=device, dtype=torch.int64)
    c0 = idx & 0xFFFFFFFF
    c1 = (idx >> 32) & 0xFFFFFFFF
    z = torch.zeros_like(c0)
    t = torch.full_like(c0, 2)
    r0, r1, r2, r3 = philox4x32_10(seed, c0, c1, z, t)
    u32 = torch.stack((r0, r1, r2, r3), dim=-1).reshape(-1)[:numel].reshape(shape)
    return u32_to_centered_gumbel(u32, dtype=dtype)


__all__ = [
    "EULER_MASCHERONI",
    "GumbelRouteScheduler",
    "RouteStorageMode",
    "RouteRecorder",
    "RecordedRoute",
    "compact_index_dtype",
    "get_route_storage",
    "set_route_storage",
    "route_storage",
    "get_gumbel_tau",
    "get_gumbel_hard_value",
    "set_gumbel_route",
    "gumbel_route",
    "next_gumbel_op_seed",
    "philox4x32_10",
    "u32_to_centered_gumbel",
    "philox_gumbel_3d",
    "sample_centered_gumbel",
    "encode_route",
    "decode_route",
    "encode_signed_route",
    "decode_signed_route",
    "maybe_record_route",
    "record_routes",
    "measure_saved_tensors",
]
