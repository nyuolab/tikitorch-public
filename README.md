# TikiTorch

[![CI](https://github.com/nyuolab/tikitorch-public/actions/workflows/ci.yml/badge.svg)](https://github.com/nyuolab/tikitorch-public/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20--%203.12-blue.svg)](https://github.com/nyuolab/tikitorch-public/blob/main/pyproject.toml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/nyuolab/tikitorch-public/blob/main/LICENSE)

**Composable route-sufficient tropical autodiff and optimized morphological deep learning in PyTorch.**

In an additive tropical (max-plus or min-plus) layer, $y_j = \max_i(x_i + w_{ji})$, knowing the winning candidate index $r_j \in \{0,\dots,I-1\}$ determines **both** the input gradient and the weight gradient by routing and accumulating the incoming cotangent—no forward activation values need to be saved.

TikiTorch makes that property directly usable across any PyTorch `nn.Module` DAG:

* **Zero float-activation retention across core hard models:** Every core tropical operator (`TropicalLinear`, `TropicalDilation`, `TropicalTopK`, `DepthwiseMorphConv1d`, `TropicalConv2d`, `TropicalLayerNorm`, `TropicalRMSNorm`, `TropicalDropout`, pooling, activations, and tropical attention) stores only compact integer (`uint8`/`int16`, 4–8× smaller than `int64`) or on-device bit-packed ($\lceil\log_2 I\rceil$ bits/winner) routes on the PyTorch autograd graph.
* **Native C++17 CPU & Triton CUDA kernels:** A zero-dependency C++17 CPU backend eliminates 3D/4D temporary candidate tensors, runs lock-free multi-threaded scatter-add backward passes, and performs single-pass bit-packing (**12–87×** micro-kernel speedups; **3.4–4.6×** faster full training steps on CPU). An optional SRAM-tiled Triton CUDA backend accelerates GPU execution and bit-packing with transparent fallback.
* **Fail-closed arithmetic closure auditing:** Three-level software audits (`assert_closed`, `assert_closed_runtime`, `assert_training_closed`) trace executed ATen ops with `strict-eager-v3` semantics to verify whether a concrete training or inference recipe stays multiplier-free.

> “PyTorch-shaped” describes namespace familiarity and interoperability (`tt.nn`, `tt.functional`, `tt.models`, `tt.optim`, `tt.autodiff`); TikiTorch is an independent companion library and is not affiliated with or endorsed by the PyTorch Foundation.

## Quickstart

```python
import torch
import tikitorch as tt

model = tt.models.MorphSSM(
    d_model=128, n_layers=4, kernel_size=7,
    vocab_size=38, task_type="lm", dropout=0.0, tau=0.0, use_soft=False,
)
ids = torch.randint(0, 38, (4, 96))

# Ordinary loss.backward() with on-device bit-packed routes & live saved-tensor audit:
with tt.autodiff.record_routes("packed") as tape, tt.autodiff.measure_saved_tensors(model) as mem:
    logits = model(ids)
    logits.sum().backward()

assert mem["float_activation_bytes"] == 0               # zero float activations saved
print(mem["route_bytes"], tape.summary()["num_fields"])  # 353,136 B, 18 fields

# Audit a concrete recipe for multiplier-free closure:
report = tt.closure_report(model, ids)
assert report["inference_closed"]
```

Switch route storage modes cleanly around any model or custom `nn.Sequential` / residual DAG:

```python
with tt.autodiff.route_storage("compact"):  # default: uint8/int16, zero bit-unpack overhead
    out = model(x)
with tt.autodiff.route_storage("packed"):   # minimal bit-packed uint8 buffers on-device
    out = model(x)
```

Run the checked onboarding workflow with `python -m examples.closure_workflow`.

## Measured CPU Performance & Saved State

Reproduce with `python -m scripts.route_certificates.composable_benchmark --device cpu`:

| Architecture | Float Act. Saved | `int64` → `compact` → `packed` Routes | Step Latency: PyTorch `int64` / `packed` → C++ `compact` / `packed` |
| --- | ---: | --- | --- |
| `MorphSSM(D=128, L=4, B=4, T=96)` | **0 B** | `4.11 MB` → `516 KB` (8.0×) → `353 KB` (11.6×) | `95.0 / 176.4 ms` → **`20.6 / 22.1 ms`** (4.6× / 8.0×) |
| `TropicalMLP(D=256, L=4, B=32)` | **0 B** | `545 KB` → `68.1 KB` (8.0×) → `37.4 KB` (14.6×) | `11.9 / 16.7 ms` → **`2.80 / 3.05 ms`** (4.3× / 5.5×) |
| `TropicalCNN(C=16/32, B=8, 16×16)` | **0 B** | `943 KB` → `118.5 KB` (8.0×) → `54.5 KB` (17.3×) | `4.70 / 13.8 ms` → **`5.00 / 5.50 ms`** (2.5× vs ref packed) |
| `TropicalTransformer(D=64, L=2, B=2, T=32)` | **0 B** | `818 KB` → `106.3 KB` (7.7×) → `76.7 KB` (10.7×) | `21.6 / 48.1 ms` → **`5.65 / 6.31 ms`** (3.8× / 7.6×) |

*Measured on Apple Silicon (`arm64`), Python 3.11.5, PyTorch 2.10.0, FP32, full forward + cross-entropy + backward + SGD step. CUDA/Triton peak-memory and latency benchmarks are ready to run via `--device cuda`.*

## Install

```bash
git clone https://github.com/nyuolab/tikitorch-public.git
cd tikitorch-public
python -m pip install -e ".[dev]"
```

TikiTorch supports Python 3.9–3.12 (`>=3.9,<3.13`), PyTorch `>=2.4`, and NumPy `>=1.24`, licensed under **GPL-3.0-or-later**. A host C++17 compiler (`clang++` or `g++`) enables automatic native CPU acceleration (no `ninja` or `libtorch` headers required; set `TIKITORCH_NO_CPP=1` to force the pure-PyTorch reference). Optional CUDA acceleration activates automatically when `triton` and a CUDA GPU are present.

## Library Map

| Namespace | Role |
| --- | --- |
| `tikitorch.autodiff` | Composable `route_storage` (`compact`/`packed`/`int64`), `record_routes`, `measure_saved_tensors`, `DeviceRouteTape`, `PackedRouteTape`, exact VJP primitives |
| `tikitorch.functional` | Route-sufficient max-plus, min-plus, top-$k$, 1D/2D morphological conv, norm, dropout, pooling, activation, and tropical attention autograd ops |
| `tikitorch.nn` | Modular layers (`linear`, `conv`, `attention`, `norm`, `activations`, `sequence`, `predictive_coding`) |
| `tikitorch.models` | Composed architectures (`MorphSSM`, `TropicalMLP`, `MorphMLP`, `TropicalCNN`, `TropicalTransformer`, `MoTE`, `TropicalForwardForward`) |
| `tikitorch.optim` | Sign-, shift-, counter-, adaptive-, and checked fixed-point error-feedback optimizers |
| `tikitorch.backend` | Logical device dispatch, native C++17 CPU backend (`cpp_backend`), optional Triton CUDA backend (`triton_backend`) |
| `tikitorch.audit` | Static (`assert_closed`), executed-forward (`assert_closed_runtime`), and full-step (`assert_training_closed`) closure auditing |
| `tikitorch.serialization`, `profile`, `prune`, `geometry`, `classical`, `algorithmic`, `fpga` | Bundle I/O, hardware-cost profiling, tropical pruning/geometry, algorithmic zoo, and fail-closed FPGA wrapper seam |

## Documentation & Manuscripts

* **Manuscripts & Reproducibility:**
  * [ICML Conference Manuscript Draft (`manuscript/icml/TikiTorch_ICML.pdf`)](manuscript/icml/TikiTorch_ICML.pdf) ([LaTeX source](manuscript/icml/icml_paper.tex))
  * [Extended Technical Report (`manuscript/TikiTorch.pdf`)](manuscript/TikiTorch.pdf) ([LaTeX source](manuscript/source/main.tex))
  * [Manuscripts & Reproducibility Guide (`manuscript/README.md`)](manuscript/README.md)
  * [Roadmap (`ROADMAP.md`)](ROADMAP.md) and [Research Claim Ledger (`docs/research/CLAIM_LEDGER.md`)](docs/research/CLAIM_LEDGER.md)
* **User & API Docs:** Build locally with `pip install -e ".[docs]" && mkdocs build --strict`.

## High-Yield Next Steps & Open Research Directions

The core library, composable route-sufficient autodiff engine, C++17 CPU backend, and mathematical foundations are complete and tested. High-yield next directions for extending the system and completing a top-venue empirical evaluation include:

1. **Triton CUDA Backward Kernels & Autotuning (`tikitorch/backend/triton_backend.py`):**
   Validate the SRAM-tiled Triton forward and GPU bit-pack/unpack kernels on CUDA (`pytest tests/test_native_backends.py`), profile full-step forward/backward with `torch.profiler`, autotune tile sizes (`BLOCK_M`, `BLOCK_N`, `BLOCK_K`), and add fused Triton backward scatter-add kernels reading compact `uint8`/`int16` routes directly if `index_add_`/`scatter_add_` dominates GPU step time.
2. **CUDA Peak-VRAM vs. Checkpointing Pareto Study:**
   Run `scripts/route_certificates/composable_benchmark.py --device cuda` and the six-arm `scripts/route_certificates/training_benchmark.py --device cuda` across batch sizes and sequence lengths ($T \in \{128, 512, 1024, 2048\}$) to establish measured `torch.cuda.max_memory_allocated()`, max feasible context before OOM, and wall-clock latency against eager, `torch.compile`, and layer/grouped/selective activation checkpointing.
3. **Domain-Aligned Multi-Seed Benchmarks & Gradient Coverage Studies:**
   Evaluate hard-routed models (`MorphSSM`, `TropicalCNN`, `TropicalTransformer`) across $\ge 3$ seeds on workloads aligned with morphological/tropical inductive biases—such as ECG/physiological waveform classification, algorithmic dynamic programming (`tikitorch.algorithmic`), phylogenetic/metric distance modeling, or sequential MNIST/CIFAR—measuring gradient density, active-weight coverage, route churn, soft-to-hard $\tau$ annealing schedules, and matched-budget dense/morphological baselines.
4. **Mixed-Precision (BF16/FP16) & `torch.compile` Custom-Op Registration:**
   Register `cpp_backend` and `triton_backend` operators via `torch.library.custom_op` with meta/fake-tensor kernels so Inductor can fuse surrounding pointwise ops with native tiled tropical kernels without graph breaks, and benchmark BF16/FP16 route-sufficient training.
5. **Hybrid & Structured-Route Architectures:**
   Explore combining route-sufficient morphological trunks with conventional attention/readout boundaries, structured top-$k$ / max-min mixing layers to improve gradient coverage and expressivity in deep stacks, and hardware-targeted quantization/compilation pipelines.

## Development & Verification

```bash
python -m ruff check .
python -m pytest -q
python -m examples.closure_workflow
python scripts/check_release_provenance.py --inventory-only
```
