# TikiTorch Manuscripts & Reproducibility

This directory contains the active conference manuscript, extended mathematical companion, literature survey, and reproducible benchmark evidence for **TikiTorch**.

* **Conference Manuscript (ICML format):** [TikiTorch_ICML.pdf](icml/TikiTorch_ICML.pdf) ([LaTeX source](icml/icml_paper.tex))
* **Extended Technical Report (proofs, counterexamples, appendix):** [TikiTorch.pdf](TikiTorch.pdf) ([LaTeX source](source/main.tex))
* **Literature Positioning & Evidence Ledger:** [LITERATURE.md](research/LITERATURE.md), [EVIDENCE.md](research/EVIDENCE.md), and [CLAIM_LEDGER.md](../docs/research/CLAIM_LEDGER.md)

---

## 1. Quick Verification (CPU)

From a clean checkout of the repository:

```bash
python -m venv .venv && source .venv/bin/activate
python -m pip install -e ".[dev,docs]"

# 1. Lint and unit / parity / closure test suite
python -m ruff check .
python -m pytest -q

# 2. Composable route-sufficient autodiff (0 B float activations) & C++17 benchmarks
python -m examples.closure_workflow
python -m scripts.route_certificates.composable_benchmark --device cpu --scale standard
python -m scripts.route_certificates.gumbel_route_ablation --device cpu --scale standard --seeds 0 1 2 3 4

# 3. Documentation build, pinned evidence integrity, and provenance gate
mkdocs build --strict
python manuscript/build.py --check
python scripts/check_release_provenance.py
```

---

## 2. CUDA & Triton Benchmarking

On a CUDA host with `triton` installed:

```bash
pip install triton

# 1. Validate Triton forward/tie/NaN and GPU bit-pack/unpack parity
python -m pytest -v tests/test_native_backends.py tests/test_composable_route_autodiff.py

# 2. Multi-architecture saved-tensor, peak VRAM, and step-latency benchmark
python -m scripts.route_certificates.composable_benchmark \
  --device cuda --scale standard --repeats 20 \
  --output manuscript/evidence/composable_cuda_benchmark.json

# 3. Five-seed Gumbel-Route bits-vs.-trainability ablation on CUDA
python -m scripts.route_certificates.gumbel_route_ablation \
  --device cuda --scale standard --seeds 0 1 2 3 4 \
  --output manuscript/evidence/gumbel_route_cuda_ablation.json

# 4. Six-arm MorphSSM Pareto comparison vs. torch.compile and checkpointing
python -m scripts.route_certificates.training_benchmark \
  --device cuda --optimizer adamw --adamw-eps 1e-4 \
  --output manuscript/evidence/cuda_six_arm_benchmark.json
```

---

## 3. Rebuilding Manuscripts Locally

```bash
# Rebuild the ICML conference manuscript
cd manuscript/icml && pdflatex icml_paper.tex && bibtex icml_paper && pdflatex icml_paper.tex && pdflatex icml_paper.tex

# Verify pinned historical tables and extended technical report offline
python manuscript/build.py --check
```

When adding new experimental tables or claims, follow the evidence boundaries in [CLAIM_LEDGER.md](../docs/research/CLAIM_LEDGER.md): report retained route bytes, peak allocator VRAM, full-step wall-clock latency, and held-out task quality separately, and preserve any OOM, parity, or compiler failures verbatim.
