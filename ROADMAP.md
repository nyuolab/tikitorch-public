# TikiTorch Roadmap

**Scope:** TikiTorch is a PyTorch-native library for **composable route-sufficient tropical automatic differentiation** and optimized morphological deep learning.

---

## Implemented Foundation

- [x] **Composable route-sufficient autodiff (`tikitorch.autodiff`):** Generalized route-only backward across all core hard operators and model families via `route_storage("compact" | "packed" | "int64")`, `record_routes(...)`, and `measure_saved_tensors(...)`. Confirmed **0 B floating-point activations** retained across `MorphSSM`, `TropicalMLP`, `TropicalCNN`, `TropicalTransformer`, and arbitrary shared-parameter residual DAGs across FP32, BF16, and FP16.
- [x] **Stateless Philox Gumbel-Route smoothing (`gumbel_route`, `GumbelRouteScheduler`):** Proved exact forward/VJP unbiasedness and closed-form Frobenius variance for Perturb-and-Route additive operators; implemented stateless 10-round Philox-4x32 centered Gumbel perturbation inside C++17 CPU, Triton CUDA, and PyTorch reference forward kernels (**0 B float activations & 0 B saved RNG noise**) alongside a 5-seed bits-vs.-trainability ablation (`scripts/route_certificates/gumbel_route_ablation.py`).
- [x] **FlashTropical C++17 CPU & SRAM-Tiled Triton CUDA Kernels (`tikitorch.backend`):** Zero-dependency C++17 CPU and SRAM-tiled Triton CUDA forward+backward kernels across FP32/BF16/FP16 with direct in-register bit-packed route decoding (zero `int64` unpack buffers), `torch.library.custom_op` fullgraph `torch.compile` bindings (`custom_ops_mode`), and **SRAM/register-tiled `FlashTropicalAttention`** (`O(B H T D log(T D^2))` linear-in-$T$ route state and `O(B H T D)` recomputation-free backward, `1,690×–11,916×` memory reduction over dense 4D projective Tropical Attention at $T=1024\text{--}4096$).
- [x] **Fail-closed arithmetic closure auditing (`tikitorch.audit`):** Static structural (`assert_closed`), executed-forward (`assert_closed_runtime`), and full-step (`assert_training_closed`) verification under `strict-eager-v3` provenance semantics.
- [x] **Modular codebase, clean provenance, & CI:** Decomposed `nn/`, `models/`, and `optim/` into clean submodules; verified Ruff lint, 1,613-test Python 3.9–3.12 matrix (including a tile-accurate Triton DSL kernel simulator), strict MkDocs docs, isolated wheel/sdist packaging, and clean public release provenance (`scripts/check_release_provenance.py`).
- [x] **ICML conference manuscript & extended technical report:** Full 8-page two-column conference manuscript (`manuscript/icml/TikiTorch_ICML.pdf`) incorporating comprehensive background literature, theory (Theorem 3.2, Propositions 3.3 & 3.4), and empirical tables alongside the extended proof/appendix companion (`manuscript/TikiTorch.pdf`).

---

## Next Phase — Applied & Dedicated CUDA Hardware Benchmarks

1. **Dedicated NVIDIA CUDA Hardware Pareto & Context-Ceiling Sweep:**
   Execute the turnkey runners (`scripts/route_certificates/flash_tropical_pareto_benchmark.py --device cuda`, `composable_benchmark.py --device cuda`, `gumbel_route_ablation.py --device cuda`, and `training_benchmark.py --device cuda`) on an A100/H100 or RTX 4090 GPU to archive measured `torch.cuda.max_memory_allocated()`, `TritonBackend` kernel throughput, `custom_ops_mode` Inductor fusion speedups, and maximum sequence length before OOM ($T = 4096\text{--}16384+$).
2. **CLRS Algorithmic Dynamic Programming vs. NeurIPS 2025 *Tropical Attention*:**
   Benchmark `FlashTropicalAttention` trained with TikiTorch's two-knob recipe (`GumbelRouteScheduler` + `tropical_topk`) across $\ge 5$ seeds against materialized $O(B H T^2 D)$ Tropical Attention (Hashemi et al., NeurIPS 2025) and FlashAttention Softmax Transformers on CLRS combinatorial/DP tasks (Floyd–Warshall, shortest paths, LCS, knapsack), evaluating $4\times\text{--}16\times$ out-of-distribution length and value extrapolation alongside wall-clock training cost and peak VRAM.
3. **Composable Hybrid Transformer-FFN & Long-Sequence Physiological Waveforms (PTB-XL ECG):**
   Evaluate (a) hybrid Transformer blocks pairing standard FlashAttention token mixing with 0 B-float route-sufficient tropical FFN trunks (`Theorem 3.2` boundary composition), and (b) multi-seed `MorphSSM` / multi-scale `MorphConv1d` on long 1D physiological waveforms ($L = 1000\text{--}5000$, PTB-XL 12-lead ECG), mapping the accuracy–VRAM–latency Pareto frontier.
4. **Tagged `v0.3.0` Camera-Ready Release:**
   Fold the dedicated NVIDIA CUDA Pareto plots and multi-seed CLRS / PTB-XL / Hybrid-FFN tables into `manuscript/icml/icml_paper.tex`, publish a tagged `v0.3.0` release (`python -m build && twine check dist/*`), and finalize conference submission artifacts.
