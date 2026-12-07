# TikiTorch

TikiTorch is an open-source PyTorch library for **composable route-sufficient tropical
automatic differentiation** and hard-routed morphological deep learning. It provides
familiar `nn`, `optim`, `functional`, and `models` namespaces while reusing PyTorch
tensors, autograd, modules, devices, and training-loop conventions. “PyTorch-shaped”
describes that interoperability, not affiliation or endorsement by the PyTorch project.

```python
import torch
import tikitorch as tt

model = tt.models.MorphSSM(
    d_model=128, n_layers=4, kernel_size=7, vocab_size=38,
    task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
)
ids = torch.randint(0, 38, (4, 96))

with (
    tt.autodiff.record_routes("packed") as tape,
    tt.autodiff.measure_saved_tensors(model) as mem,
):
    logits = model(ids)
    logits.sum().backward()

assert mem["float_activation_bytes"] == 0  # zero floating-point activations retained
print(mem["route_bytes"], tape.summary()["num_fields"])  # 353,136 B, 18 fields
```

The [quickstart](get-started/quickstart.md) continues from that layer API to
TikiTorch's audit and replay workflow (runnable as `python -m examples.closure_workflow`),
and [Training with route autodiff](guide/route-training.md) covers `route_storage`,
`record_routes`, `measure_saved_tensors`, and the native C++17 / Triton backends.

The distinguishing feature is the combination rather than any single layer:

| PyTorch provides | TikiTorch adds |
| --- | --- |
| General tensors, autograd, modules, optimizers, and CPU/GPU execution | Hard and relaxed max-plus, min-plus, morphological, dyadic, and routed models |
| Ordinary saved floating-point activations on the autograd graph | Composable route-sufficient autodiff (`compact` / `packed`) retaining 0 B float activations across arbitrary DAGs |
| Pure-PyTorch eager tensor execution | Zero-dependency C++17 CPU kernels and optional SRAM-tiled Triton CUDA kernels avoiding 3D/4D candidate allocations |
| A mature general-purpose training workflow | Fail-closed structural, executed-forward, and full-training-step arithmetic closure audits |

This lets a study connect tropical algebra, activation-free selected backpropagation,
native kernel performance, and arithmetic closure boundaries while continuing to use
standard PyTorch losses, optimizers, and `loss.backward()`.

TikiTorch is currently research software at version 0.2.0. CPU correctness, saved-tensor
compression, and native C++17 speedups are verified locally and in CI; CUDA/Triton peak
VRAM and multi-seed task benchmarks are tracked as the next GPU validation milestone.

## Choose a path

| Goal | Start here |
| --- | --- |
| Install and run a first model | [Installation](get-started/installation.md) → [Quickstart](get-started/quickstart.md) |
| Train with compact/packed routes | [Route-sufficient training](guide/route-training.md) |
| Port a familiar PyTorch loop | [Migrating from PyTorch](guide/migration.md) |
| Learn the algebra | [Tropical algebra](guide/foundations.md) |
| Evaluate the opportunities and trade-offs | [Why tropical for ML/DL?](guide/why-tropical-ml.md) |
| Select a model, loss, and optimizer | [Choosing a recipe](guide/choosing-a-model.md) |
| Check a multiplier-free claim | [Auditing closure](guide/closure.md) |
| Look up a class or function | [API reference](api/index.md) |
| Reproduce experiments and manuscripts | [Research scope and evidence](research/index.md) |
| Manuscripts & reproducibility guide | [Manuscripts](https://github.com/nyuolab/tikitorch-public/blob/main/manuscript/README.md) |

## What is in the library?

- Composable route-sufficient custom `autograd.Function`s across all core hard tropical operators (`compact`, `packed`, `int64`).
- Native zero-dependency C++17 CPU backend (`cpp_backend`) and optional SRAM-tiled Triton CUDA backend (`triton_backend`).
- Max-plus and min-plus tensor operations, layers, and models (`MorphSSM`, `TropicalMLP`, `TropicalCNN`, `TropicalTransformer`, `TropicalForwardForward`).
- Sign-, shift-, and counter-oriented optimizers alongside standard PyTorch optimizer interoperability.
- Three-level fail-closed arithmetic closure auditing (`assert_closed`, `assert_closed_runtime`, `assert_training_closed`).
- Explicit route-tape recording (`RouteRecorder`, `DeviceRouteTape`, `PackedRouteTape`) and live saved-tensor accounting (`measure_saved_tensors`).
- Experimental Forward-Forward, predictive-coding, serialization, profiling, and opt-in HLS/FPGA codegen paths.

The [quickstart](get-started/quickstart.md) demonstrates the normal library workflow.
The [research section](research/index.md) separately tracks measured results, draft
claims, limitations, paper workspaces, and reproduction artifacts.
