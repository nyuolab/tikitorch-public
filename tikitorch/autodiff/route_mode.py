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
import threading
from typing import Any, Literal

import torch

from .device_tape import DeviceRouteTape, pack_tensor, unpack_tensor
from .packed_tape import PackedRouteTape, bits_for_cardinality

RouteStorageMode = Literal["compact", "packed", "int64"]
_VALID_MODES = ("compact", "packed", "int64")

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

    seen_ptrs: set[int] = set()
    stats: dict[str, Any] = {
        "total_saved_bytes": 0,
        "unique_saved_bytes": 0,
        "route_bytes": 0,
        "float_activation_bytes": 0,
        "parameter_bytes": 0,
        "tensors": [],
    }

    def pack_hook(tensor: torch.Tensor):
        nbytes = tensor.numel() * tensor.element_size()
        ptr = tensor.untyped_storage().data_ptr()
        is_param = ptr in param_ptrs
        is_route = (not is_param) and (not tensor.is_floating_point()) and (not tensor.is_complex())
        stats["total_saved_bytes"] += nbytes
        if ptr not in seen_ptrs:
            seen_ptrs.add(ptr)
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
        return tensor

    def unpack_hook(tensor: torch.Tensor):
        return tensor

    with torch.autograd.graph.saved_tensors_hooks(pack_hook, unpack_hook):
        yield stats


__all__ = [
    "RouteStorageMode",
    "RouteRecorder",
    "RecordedRoute",
    "compact_index_dtype",
    "get_route_storage",
    "set_route_storage",
    "route_storage",
    "encode_route",
    "decode_route",
    "encode_signed_route",
    "decode_signed_route",
    "maybe_record_route",
    "record_routes",
    "measure_saved_tensors",
]
