# `tikitorch.autodiff`

Composable route-sufficient autograd, device-resident packed route tapes, and exact
selected-VJP replay for hard additive tropical operators.

## Composable route storage for any PyTorch model

Every hard tropical operator in `tikitorch.functional` (`tropical_linear`,
`tropical_dilation`, `tropical_topk`, `depthwise_morph_conv1d`, `tropical_conv2d`,
`tropical_layer_norm`, `tropical_rms_norm`, `tropical_dropout`, pooling, activations,
and tropical attention primitives) retains **only discrete winner indices or 1-bit/shift
routes** on the PyTorch autograd graph—zero floating-point activations are needed for
either input or additive-parameter gradients.

Control how those routes are stored across any `nn.Module` DAG with `route_storage`:

* `"compact"` *(default)*: narrowest integer dtype fitting each operator's cardinality
  (`uint8` for $\le 256$, `int16` for $\le 32768$, `int32` otherwise), avoiding
  bit-unpacking overhead while reducing route state 4–8× versus `int64` and 2–4× versus FP32.
* `"packed"`: on-device LSB-first bit-packing to $\lceil \log_2 I \rceil$ bits per winner
  (accelerated by single-pass C++17 on CPU and Triton on CUDA).
* `"int64"`: uncompressed 64-bit integer reference baseline.

```python
import torch
import tikitorch as tt

model = tt.models.TropicalMLP(d_model=256, n_layers=4, input_dim=64, num_classes=10, use_softmin=False)
x = torch.rand(16, 64)

with tt.autodiff.record_routes("packed") as recorder, tt.autodiff.measure_saved_tensors(model) as mem:
    model(x).sum().backward()

print(mem["float_activation_bytes"], mem["route_bytes"], recorder.summary())
```

## Stateless Gumbel-Route (Perturb-and-Route) smoothing

Use `gumbel_route(tau, seed=None, *, hard_value=False)` or `GumbelRouteScheduler` to
perturb additive candidate reductions in registers via stateless 10-round Philox-4x32
centered Gumbel noise during training warmup while keeping retained autograd state at
**0 B floating-point activations** and **0 B saved RNG noise**:

```python
with tt.autodiff.route_storage("packed"), tt.autodiff.gumbel_route(tau=0.4, seed=0):
    out = model(x)
    out.sum().backward()
```

## Explicit route tapes and portable certificates

`DeviceRouteTape` keeps per-field packed byte tensors on the execution device;
`PackedRouteTape` is the portable bit-contiguous serialized format. Both preserve
configuration fingerprints across clones and serialization.

For manual or custom-loss MorphSSM replay, `morphssm_forward_tape(model, ids)`,
`morphssm_vjp(tape, model, output_cotangent)`, and `route_logits(model, ids)` remain
available. See the [route-training guide](../guide/route-training.md) for contracts,
tie rules, and full-step benchmarks.

::: tikitorch.autodiff
