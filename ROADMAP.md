# TikiTorch Roadmap

**Scope:** TikiTorch is a PyTorch-native library for **composable route-sufficient tropical automatic differentiation** and optimized morphological deep learning.

---

## Implemented Foundation

- [x] **Composable route-sufficient autodiff (`tikitorch.autodiff`):** Generalized route-only backward across all core hard operators and model families via `route_storage("compact" | "packed" | "int64")`, `record_routes(...)`, and `measure_saved_tensors(...)`. Confirmed **0 B floating-point activations** retained across `MorphSSM`, `TropicalMLP`, `TropicalCNN`, `TropicalTransformer`, and arbitrary shared-parameter residual DAGs.
- [x] **Stateless Philox Gumbel-Route smoothing (`gumbel_route`, `GumbelRouteScheduler`):** Proved exact forward/VJP unbiasedness and closed-form Frobenius variance for Perturb-and-Route additive operators; implemented stateless 10-round Philox-4x32 centered Gumbel perturbation inside C++17 CPU, Triton CUDA, and PyTorch reference forward kernels (**0 B float activations & 0 B saved RNG noise**) alongside a 5-seed bits-vs.-trainability ablation (`scripts/route_certificates/gumbel_route_ablation.py`).
- [x] **Native C++17 CPU & Triton CUDA kernels (`tikitorch.backend`):** Zero-dependency C++17 CPU backend (12.4× `TropicalDilation`, 53.4× `MorphConv1d`, 87.3× bit-packing, and 3.4–4.6× full-step CPU speedups) plus an SRAM-tiled Triton CUDA forward and GPU bit-pack/unpack backend with transparent fallback.
- [x] **Fail-closed arithmetic closure auditing (`tikitorch.audit`):** Static structural (`assert_closed`), executed-forward (`assert_closed_runtime`), and full-step (`assert_training_closed`) verification under `strict-eager-v3` provenance semantics.
- [x] **Modular codebase, clean provenance, & CI:** Decomposed `nn/`, `models/`, and `optim/` into clean submodules; verified Ruff lint, Python 3.9–3.12 test matrix, strict MkDocs docs, isolated wheel/sdist packaging, and clean public release provenance (`scripts/check_release_provenance.py`).
- [x] **ICML conference manuscript & extended technical report:** Full two-column conference manuscript (`manuscript/icml/TikiTorch_ICML.pdf`) incorporating comprehensive background literature alongside the extended proof/appendix companion (`manuscript/TikiTorch.pdf`).

---

## Planned Milestones

1. **GPU / Triton Kernel Optimization:**
   Validate and autotune `TritonBackend` across CUDA GPUs, benchmark fused Triton backward scatter-add kernels reading compact routes directly, and register `torch.library.custom_op` fake-tensor bindings for fullgraph `torch.compile` fusion.
2. **CUDA Peak-VRAM & Latency Pareto Evaluation:**
   Run multi-scale CUDA sweeps (`scripts/route_certificates/composable_benchmark.py --device cuda` and `training_benchmark.py --device cuda`) measuring `torch.cuda.max_memory_allocated()`, OOM context ceilings, and step latency vs. eager, `torch.compile`, and activation checkpointing policies.
3. **Domain-Aligned Multi-Seed Benchmarks & Trainability Diagnostics:**
   Benchmark morphological architectures (`MorphSSM`, `TropicalCNN`, `TropicalTransformer`) across $\ge 3$ seeds on waveform/ECG, sequential vision, and algorithmic DP tasks, reporting gradient density, active-weight coverage, soft-to-hard $\tau$ schedules, and matched conventional baselines.
4. **Mixed-Precision & Tagged PyPI Release (`v0.3.0`):**
   Validate BF16/FP16 route-sufficient training, publish a tagged `v0.3.0` release and verified wheels (`python -m build && twine check dist/*`), and finalize conference submission artifacts.
