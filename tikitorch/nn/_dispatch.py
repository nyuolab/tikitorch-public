"""Internal tropical-operator dispatch and chunking helpers."""
from __future__ import annotations

import torch

from tikitorch.functional import (
    _validate_temperature,
    _validate_tropical_linear_inputs,
)

_MAXPLUS_CHUNK_ELEMS = 32_000_000   # (batch*out*in) above this -> tile over out


def _tropical_dispatch_device(op_name: str, logical_device=None, *, tensor=None):
    """Resolve binding/default/tensor precedence to one logical dispatch device."""

    from tikitorch.backend import get_default_device, is_op_supported

    selected = logical_device
    inferred_tensor_device = False
    if selected is None:
        selected = get_default_device()
        if selected.is_cpu and tensor is not None and tensor.device.type != "cpu":
            selected = tensor.device.type
            inferred_tensor_device = True
    if inferred_tensor_device and not is_op_supported(op_name, selected):
        # A native torch CUDA/MPS tensor is not an explicit request for a logical
        # extension backend. Use the generic PyTorch reference silently; it keeps
        # storage on the tensor's device and remains fullgraph compilable.
        return "cpu"
    return selected


def _dispatch_tropical_op(op_name: str, logical_device=None, *, tensor=None):
    """Resolve a public op from binding, logical default, then tensor device."""

    from tikitorch.backend import dispatch

    selected = _tropical_dispatch_device(
        op_name, logical_device, tensor=tensor
    )
    return dispatch(op_name, selected)


def _uses_reference_tropical_op(op_name: str, logical_device=None, *, tensor=None) -> bool:
    from tikitorch.backend import dispatch, is_reference_dispatch

    selected = _tropical_dispatch_device(
        op_name, logical_device, tensor=tensor
    )
    # Resolve through the ordinary dispatch boundary first so an unavailable
    # explicitly selected backend retains the same warning/error contract as
    # ``forward``.  Callable identity is deliberately not inspected here: the
    # registry's reference metadata is safe for Dynamo to guard below.
    dispatch(op_name, selected)
    return is_reference_dispatch(op_name, selected)


def _chunked_linear(op_name, x, weight, bias, *, tau=None, logical_device=None):
    """Execute a hard additive linear or a bounded soft reduction.

    ``x`` is ``(..., in)`` and the result is ``(..., out)``. Hard reference ops
    perform their own input-feature tiling; a registered backend receives the
    complete public operation. Soft reducers receive bounded output-row slices.
    """

    rows, out_features, in_features = _validate_tropical_linear_inputs(x, weight)
    if bias.shape != (out_features,):
        raise ValueError(f"bias must have shape {(out_features,)}, got {tuple(bias.shape)}")
    op = _dispatch_tropical_op(op_name, logical_device, tensor=x)
    if tau is None:
        return op(x, weight) + bias

    tau = _validate_temperature(tau, allow_zero=False)
    output_shape = (*x.shape[:-1], out_features)
    flat_x = x.reshape(rows, in_features)
    if out_features == 0:
        expanded = flat_x[:, None, :] + weight[None, :, :]
        return op(expanded, tau=tau, dim=-1).reshape(output_shape) + bias
    chunk = min(
        out_features,
        max(1, _MAXPLUS_CHUNK_ELEMS // max(1, rows * in_features)),
    )
    outputs = []
    for start in range(0, out_features, chunk):
        stop = min(start + chunk, out_features)
        expanded = flat_x[:, None, :] + weight[None, start:stop, :]
        outputs.append(op(expanded, tau=tau, dim=-1) + bias[start:stop])
    return torch.cat(outputs, dim=-1).reshape(output_shape)
