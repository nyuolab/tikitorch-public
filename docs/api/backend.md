# `tikitorch.backend`

Logical device selection, native C++17 CPU kernels, optional SRAM-tiled Triton CUDA
kernels, and pluggable backend dispatch.

## Automatic native acceleration

* **C++17 CPU backend** (`tikitorch.backend.cpp_backend`, `cpp_available()`): compiles
  a zero-dependency shared library once into a content-hashed cache using the host C++17
  compiler. Eliminates 3-D/4-D temporary candidate tensors in `tropical_linear`,
  `tropical_dilation`, and `depthwise_morph_conv1d`, executes lock-free multi-threaded
  scatter-add backward directly from compact routes, and performs single-pass 64-bit
  LSB-first bit-packing/unpacking. Automatically bypasses under `torch.compile` and
  `tikitorch.audit` (`TorchDispatchMode`) so compilation and arithmetic auditing observe
  exact ATen reference ops. Set `TIKITORCH_NO_CPP=1` to force the pure-PyTorch reference.
* **Triton CUDA backend** (`tikitorch.backend.triton_backend`, `triton_available()`):
  registers the `"triton"` backend with SRAM-tiled tropical forward kernels (zero 3-D HBM
  materialization, exact first-index ties and IEEE NaN propagation) and single-launch
  GPU bit-packing/unpacking when CUDA and `triton` are available.

## Custom backend dispatch

Public tropical linear, dilation, soft-linear, and top-k modules consult the operation
registry. Resolution order is an explicit module-tree binding made with `tt.to`, then a
non-CPU `backend.default_device(...)`, then the input tensor's native PyTorch device.

```python
with tt.backend.default_device("my_accelerator"):
    output = tt.nn.TropicalLinear(32, 64)(x)

layer = tt.to(tt.nn.TropicalLinear(32, 64), "my_accelerator")
output = layer(x)
```

A backend that returns operations must declare `BackendCapabilities(op_dispatch=True)`.
Re-registering a backend name atomically replaces its exact operation set, so removed
operations cannot remain stale.

::: tikitorch.backend
