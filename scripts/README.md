# Repository scripts

`scripts/` contains reproducible benchmarks and release-validation tools for TikiTorch.
Historical campaign runners (AWS F2 FPGA-LM, MuZero, fabric, and predictive-coding
explorations) are preserved in git tag `v0.2.0-archive-2026-12`.

## Route-sufficient autodiff benchmarks (`scripts/route_certificates/`)

| Script | Purpose |
| --- | --- |
| `scripts/route_certificates/composable_benchmark.py` | Multi-architecture (`MorphSSM`, `TropicalMLP`, `TropicalCNN`, `TropicalTransformer`) saved-tensor byte and latency benchmark across `int64` / `compact` / `packed` and PyTorch ref / C++17 CPU / Triton CUDA |
| `scripts/route_certificates/training_benchmark.py` | Full-step six-arm MorphSSM resource & trajectory-parity benchmark (`eager`, `compiled`, `checkpoint`, `compiled_checkpoint`, `unpacked`, `packed`) |
| `scripts/route_certificates/optimizer_diagnostic.py` | Step-by-step compiled vs. eager AdamW numerical sensitivity diagnostic |
| `scripts/route_certificates/saved_state_audit.py` | Retained-state byte audit comparing route tapes against checkpoint boundaries |
| `scripts/route_certificates/route_stability.py` | Routing margin and tie-stability probes |
| `scripts/route_certificates/trajectory_audit.py` | Multi-step gradient and parameter trajectory parity checker |

## Release and packaging checks

* `scripts/check_release_provenance.py`: fail-closed provenance gate for `docs/release_provenance.json`.
* `scripts/check_distribution_layout.py`: verifies sdist/wheel archives exclude checkout-only research trees and bytecode.
* `scripts/build_algorithmic_zoo.py`: regenerates the algorithmic tropical reasoning checkpoints under `zoo/algorithmic/`.
