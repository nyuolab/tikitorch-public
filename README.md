# TikiTorch

[![CI](https://github.com/nyuolab/tikitorch-public/actions/workflows/ci.yml/badge.svg)](https://github.com/nyuolab/tikitorch-public/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.9%20--%203.12-blue.svg)](https://github.com/nyuolab/tikitorch-public/blob/main/pyproject.toml)
[![License: GPL v3](https://img.shields.io/badge/License-GPLv3-blue.svg)](https://github.com/nyuolab/tikitorch-public/blob/main/LICENSE)

**Composable route-sufficient tropical autodiff and optimized morphological deep learning in PyTorch.**

In an additive tropical (max-plus or min-plus) layer, $y_j = \max_i(x_i + w_{ji})$, knowing the winning candidate index $r_j \in \{0,\dots,I-1\}$ determines **both** the input gradient and the weight gradient by routing and accumulating the incoming cotangent—no forward activation values need to be saved.

TikiTorch makes that property directly usable across any PyTorch `nn.Module` DAG:

* **Zero float-activation retention across core hard models (FP32 / BF16 / FP16):** Every core tropical operator (`TropicalLinear`, `TropicalDilation`, `TropicalTopK`, `DepthwiseMorphConv1d`, `TropicalConv2d`, `TropicalLayerNorm`, `TropicalRMSNorm`, `TropicalDropout`, pooling, activations, and `FlashTropicalAttention`) stores only compact integer (`uint8`/`int16`, 4–8× smaller than `int64`) or on-device bit-packed ($\lceil\log_2 I\rceil$ bits/winner) routes on the PyTorch autograd graph.
* **SRAM/register-tiled `FlashTropicalAttention` ($O(T)$ route memory, linear-time backward):** `tt.functional.flash_tropical_attention` and `tt.nn.FlashTropicalAttention` fuse Hilbert-projective (Hashemi et al., NeurIPS 2025), max-plus dot-product, and $L_\infty$ scoring with online key-block value aggregation—eliminating both $O(B H T^2 D)$ 4D difference tensors and $O(B H T^2)$ score matrices to retain **0 B float activations** and strictly linear-in-$T$ $O(B H T D \log(T D^2))$ routes (**1,690×–11,916×** smaller backward state at $T=1024\text{--}4096$, with $O(B H T D)$ recomputation-free backward).
* **Stateless Philox Gumbel-Route (Perturb-and-Route) smoothing:** `tt.autodiff.gumbel_route(tau)` and `GumbelRouteScheduler` perturb candidate scores in registers via a stateless 10-round Philox-4x32 PRNG—yielding exact soft-tropical (`logsumexp`) forward expectations and unbiased pathwise local VJPs while retaining **0 B floating-point activations** and **0 B saved RNG noise**.
* **Native C++17 CPU & SRAM-tiled Triton CUDA forward+backward kernels:** Zero-dependency C++17 CPU and SRAM-tiled Triton CUDA backends execute FP32/BF16/FP16 forward reductions, fuse Philox Gumbel noise in registers, decode compact and bit-packed routes directly in registers/SRAM during backward (zero `int64` unpack buffers), and register opaque `torch.library.custom_op` bindings (`tt.backend.custom_ops_mode`) for fullgraph `torch.compile`.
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
with tt.autodiff.route_storage("packed"), tt.autodiff.gumbel_route(tau=0.4, seed=0):
    out = model(x)                          # Perturb-and-Route warmup: still 0 B float acts!
```

Run the checked onboarding workflow with `python -m examples.closure_workflow`, or reproduce the 5-seed bits-vs.-trainability Gumbel-Route ablation with `python -m scripts.route_certificates.gumbel_route_ablation --device cpu`.

## Measured CPU Performance & Saved State

Reproduce with `python -m scripts.route_certificates.composable_benchmark --device cpu`:

| Architecture | Float Act. Saved | `int64` → `compact` → `packed` Routes | Step Latency: PyTorch `int64` / `packed` → C++ `compact` / `packed` |
| --- | ---: | --- | --- |
| `MorphSSM(D=128, L=4, B=4, T=96)` | **0 B** | `4.11 MB` → `516 KB` (8.0×) → `353 KB` (11.6×) | `95.0 / 176.4 ms` → **`20.6 / 22.1 ms`** (4.6× / 8.0×) |
| `TropicalMLP(D=256, L=4, B=32)` | **0 B** | `545 KB` → `68.1 KB` (8.0×) → `37.4 KB` (14.6×) | `11.9 / 16.7 ms` → **`2.80 / 3.05 ms`** (4.3× / 5.5×) |
| `TropicalCNN(C=16/32, B=8, 16×16)` | **0 B** | `943 KB` → `118.5 KB` (8.0×) → `54.5 KB` (17.3×) | `4.70 / 13.8 ms` → **`5.00 / 5.50 ms`** (2.5× vs ref packed) |
| `TropicalTransformer(D=64, L=2, B=2, T=32)` | **0 B** | `818 KB` → `106.3 KB` (7.7×) → `76.7 KB` (10.7×) | `21.6 / 48.1 ms` → **`5.65 / 6.31 ms`** (3.8× / 7.6×) |

*Measured on Apple Silicon (`arm64`), Python 3.11.5, PyTorch 2.10.0, FP32, full forward + cross-entropy + backward + SGD step. Reproduce FP32/BF16/FP16 Pareto and `FlashTropicalAttention` sequence-scaling ($T=128\dots 4096$) with `python -m scripts.route_certificates.flash_tropical_pareto_benchmark --device {cpu,mps,cuda}`.*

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
| `tikitorch.autodiff` | Composable `route_storage` (`compact`/`packed`/`int64`), stateless Philox `gumbel_route` & `GumbelRouteScheduler`, `record_routes`, `measure_saved_tensors`, `DeviceRouteTape`, `PackedRouteTape`, exact VJP primitives |
| `tikitorch.functional` | Route-sufficient max-plus, min-plus, top-$k$, 1D/2D morphological conv, norm, dropout, pooling, activation, and `flash_tropical_attention` autograd ops |
| `tikitorch.nn` | Modular layers (`linear`, `conv`, `attention` incl. `FlashTropicalAttention`, `norm`, `activations`, `sequence`, `predictive_coding`) |
| `tikitorch.models` | Composed architectures (`MorphSSM`, `TropicalMLP`, `MorphMLP`, `TropicalCNN`, `TropicalTransformer`, `MoTE`, `TropicalForwardForward`) |
| `tikitorch.optim` | Sign-, shift-, counter-, adaptive-, and checked fixed-point error-feedback optimizers |
| `tikitorch.backend` | Logical device dispatch, native C++17 CPU backend (`cpp_backend`), SRAM-tiled Triton CUDA backend (`triton_backend`), and `torch.library.custom_op` fullgraph `torch.compile` bindings (`custom_ops_mode`) |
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

The core library, composable route-sufficient autodiff engine, stateless Philox Gumbel-Route smoothing, fused FP32/BF16/FP16 C++17 CPU and SRAM-tiled Triton CUDA forward+backward kernels, `torch.library.custom_op` bindings, and `FlashTropicalAttention` ($O(T)$ route memory) are complete and verified across 1,613 automated tests. High-yield next directions for applied and dedicated-GPU evaluation include:

1. **Dedicated NVIDIA CUDA Hardware Pareto & Context-Ceiling Sweep:**
   Execute the turnkey runners (`scripts/route_certificates/flash_tropical_pareto_benchmark.py --device cuda`, `composable_benchmark.py --device cuda`, `gumbel_route_ablation.py --device cuda`, and `training_benchmark.py --device cuda`) on an A100/H100 or RTX 4090 GPU to establish measured `torch.cuda.max_memory_allocated()`, `TritonBackend` throughput, `custom_ops_mode` Inductor fusion speedups, and maximum sequence length before OOM ($T = 4096\text{--}16384+$) against `torch.compile` and layer/selective activation checkpointing.
2. **CLRS Algorithmic Dynamic Programming vs. NeurIPS 2025 *Tropical Attention*:**
   Compare `FlashTropicalAttention` (`score_variant="hilbert"`, trained with `GumbelRouteScheduler` and `tropical_topk` / `iter_topk`) directly against materialized $O(B H T^2 D)$ Tropical Attention (Hashemi et al., NeurIPS 2025) and FlashAttention Softmax Transformers across $\ge 5$ seeds on CLRS dynamic-programming tasks (Floyd–Warshall, shortest paths, longest common subsequence, knapsack), measuring max trainable context before GPU OOM, wall-clock training cost, and $4\times\text{--}16\times$ out-of-distribution length/value generalization.
3. **Composable Hybrid Transformer-FFN & Long-Sequence Physiological Waveforms (PTB-XL ECG):**
   Evaluate (a) composable hybrid Transformer blocks pairing standard FlashAttention token mixing with 0 B-float route-sufficient tropical FFN trunks (`Theorem 3.2` boundary composition), and (b) multi-seed `MorphSSM` and multi-scale `MorphConv1d` trained with `GumbelRouteScheduler` and `tropical_topk` on multi-thousand-sample 1D waveforms (e.g., PTB-XL 12-lead ECG), mapping the accuracy–VRAM–latency frontier against matched dense and checkpointed baselines.

## Development & Verification

```bash
python -m ruff check .
python -m pytest -q
python -m examples.closure_workflow
python scripts/check_release_provenance.py --inventory-only
```
