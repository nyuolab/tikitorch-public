# Changelog

All notable changes to TikiTorch are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and the project aims to
follow [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### FlashTropical Fused Backward, BF16/FP16, Custom Ops, & FlashTropicalAttention (2026-12-08)

- **SRAM/register-tiled `flash_tropical_attention` (`tikitorch.functional`, `tikitorch.nn.FlashTropicalAttention`)** —
  fuses projective Hilbert (`score_variant="hilbert"`, Hashemi et al., NeurIPS 2025),
  max-plus dot-product, and $L_\infty$ scoring with online `argmax` / `min` / `maxmin`
  value aggregation across C++17 CPU, Triton CUDA, and chunked PyTorch/MPS backends.
  Eliminates both $O(B H T^2 D)$ 4-D difference tensors and $O(B H T^2)$ 2-D score
  matrices, retaining **0 B float activations** and strictly linear-in-$T$
  $O(B H T D \log(T D^2))$ discrete routes with an $O(B H T D)$ recomputation-free
  backward (`1,690x–11,916x` memory reduction at $T=1024\text{--}4096$).
- **Fused Triton CUDA & C++17 in-register bit-packed backward + BF16/FP16** —
  added `_tropical_linear_bwd_kernel`, `_morph_conv1d_fwd/bwd_kernel`, and
  `_flash_tropical_attn_fwd/bwd_kernel` in `triton_backend.py` alongside portable IEEE
  `bfloat16`/`float16` round-to-nearest-even execution and direct LSB-first bit-packed
  backward decoding (`_DTYPE_CODE_PACKED`) in `_cpp_kernels.cpp` (eliminating `int64`
  unpack temporary buffers during `loss.backward()`).
- **Opaque `torch.library.custom_op` bindings (`tikitorch.backend.custom_ops`)** —
  added `custom_ops_mode`, `register_fake`, and `register_autograd` bindings so
  `torch.compile(..., fullgraph=True)` traces native C++17 and Triton CUDA kernels with
  zero graph breaks while automatically deferring to ATen under `tikitorch.audit`.
- **Tile-accurate Triton simulator & CPU/MPS GPU Pareto evidence** — added 173 tests in
  `tests/test_flash_tropical.py` (including a deterministic Triton DSL tile interpreter
  executing all 8 `@triton.jit` kernels in CI), `scripts/route_certificates/flash_tropical_pareto_benchmark.py`,
  and archived FP32/BF16/FP16 CPU and Apple Silicon MPS GPU scaling artifacts in
  `manuscript/evidence/`.

### Stateless Philox Gumbel-Route (Perturb-and-Route) Tropical Training (2026-12-08)

- **Stateless Philox-4x32-10 Gumbel-Route smoothing (`tikitorch.autodiff.route_mode`)** —
  added `gumbel_route(tau, seed=None, *, hard_value=False)`, `set_gumbel_route`,
  `get_gumbel_tau`, `get_gumbel_hard_value`, `GumbelRouteScheduler` (`cosine`,
  `exponential`, `linear`), and exact vectorized `philox4x32_10` /
  `u32_to_centered_gumbel` / `philox_gumbel_3d` primitives using 23-bit IEEE dyadic
  midpoints and SplitMix64 per-layer sub-seeds.
- **Native C++17 CPU & Triton CUDA Philox perturbation** — integrated register-resident
  4-lane Philox-4x32-10 centered Gumbel perturbation directly into `_cpp_kernels.cpp`
  (`tropical_linear_fwd` and `morph_conv1d_fwd`), `triton_backend.py`
  (`_tropical_linear_fwd_kernel`), and all hard additive/attention/conv/top-$k$ forward
  operators in `tikitorch.functional`, preserving **0 B floating-point activations** and
  **0 B saved RNG noise** throughout $\tau > 0$ warmup.
- **Mathematical verification & 5-seed bits-vs.-trainability ablation** — added
  `tests/test_gumbel_route.py` verifying cross-backend Philox parity, forward expectation
  $\mathrm{LSE}_\tau$ and variance $\frac{\pi^2}{6}\tau^2$, unbiased pathwise VJPs, and
  closed-form Frobenius variance $\sum_{a,j} q_{aj}^2(1 - \|p_{aj}(\tau)\|_2^2)$; added
  `scripts/route_certificates/gumbel_route_ablation.py` and archived 5-seed results in
  `manuscript/evidence/gumbel_route_ablation_2026-12-08.json` and `manuscript/icml/`.

### Focused Library & Route-Sufficient Autodiff Release (2026-12-07)

- **Composable route-sufficient PyTorch autodiff (`tikitorch.autodiff.route_mode`)** —
  added `route_storage("compact" | "packed" | "int64")`, `record_routes`, `RouteRecorder`,
  and `measure_saved_tensors` (via `torch.autograd.graph.saved_tensors_hooks`). Upgraded
  all core hard operators in `tikitorch.functional` (`tropical_linear`, `tropical_dilation`,
  `tropical_topk`, `depthwise_morph_conv1d`, `tropical_conv2d`, `tropical_layer_norm`,
  `tropical_rms_norm`, `tropical_dropout`, 2D/global/adaptive max pooling, `tropical_relu`,
  `tropical_leaky_relu`, `tropical_hardtanh`, and tropical attention primitives) to retain
  **0 B floating-point activations** across arbitrary PyTorch DAGs (`MorphSSM`,
  `TropicalMLP`, `TropicalCNN`, `TropicalTransformer`), reducing saved autograd state by
  7.7–17.3× versus 64-bit routes.
- **Zero-dependency C++17 CPU backend (`tikitorch.backend.cpp_backend`)** —
  compiles `_cpp_kernels.cpp` once via host `clang++`/`g++` and loads flat C symbols via
  `ctypes` (ABI-independent across PyTorch 2.0–2.10, no `ninja`). Eliminates 3D/4D
  candidate materialization, runs lock-free multi-threaded backward scatter-adds directly
  from compact routes, and performs single-pass 64-bit-accumulator bit-packing (12.4×–87.3×
  micro-kernel CPU speedups; 3.4×–4.6× end-to-end training-step speedups). Transparently
  bypasses under `torch.compile` and `TorchDispatchMode` (`tikitorch.audit`).
- **SRAM-tiled Triton CUDA backend (`tikitorch.backend.triton_backend`)** —
  adds `TritonBackend` with SRAM-tiled tropical forward kernels and single-launch GPU
  bit-pack/unpack kernels (gracefully degrades on CPU-only hosts).
- **Modular package refactoring & predictive-coding fix** — decomposed monolithic
  `tikitorch/nn/__init__.py`, `tikitorch/models/__init__.py`, and `tikitorch/optim/__init__.py`
  into focused submodules (`nn/{_dispatch,norm,activations,linear,conv,attention,sequence,predictive_coding}`,
  `models/{_common,mlp,morphssm,transformer,cnn,forward_forward}`,
  `optim/{sign,adaptive,fixed_point}`), deduplicated `TropicalSGD` onto `SignSGD`, and
  replaced dense $O(B \cdot O \cdot I)$ allocation in `TropicalPCLayer.local_update` with
  sparse $O(B \cdot O)$ scatter-add.
- **Repository slimming & provenance R1 clearance** — archived the full historical
  research tree (including planning/MuZero, fabric, FPGA-LM campaign tooling, and Oct 20
  `pc_llm` drafts) to Git branch `archive/full-research-2026-12` / tag `v0.2.0-archive-2026-12`,
  removed the four AWS HDK `.sv` vendor-derived RTL files from the release tree, and
  established a clean orphan `release/public` branch passing `check_release_provenance.py`
  without waivers.
- **ICML conference manuscript & multi-architecture benchmark** — added
  `manuscript/icml/icml_paper.tex` / `TikiTorch_ICML.pdf` (two-column ICML conference
  format with full background literature, theory, and empirical evaluation),
  `scripts/route_certificates/composable_benchmark.py`, and live CPU evidence in
  `manuscript/evidence/composable_cpu_benchmark_2026-12-07.json`.

### Added

- Experimental `optim.fixed_point_ef_step`: exact integer error-feedback carry,
  checked overflow, transactional functional updates, and a runnable checkpoint
  example. This is distinct from floating `EFTropicalSGD`; no optimizer defaults
  or hardware/learning-performance guarantees change.
- A fixed paired k18/k20 development screen with immutable historical controls,
  full native/reference evaluation parity and library/native update checks.
- A fresh-window integer MorphLM runner with explicit CSIM/PCI backends,
  compiled native-layout checks, held-out reference evaluation, full checkpoints
  and paired checkpoint-byte comparison. Local C-simulation records remain
  separate from historical silicon results and ordinary PyTorch AdamW training.
- Offline, allowlisted AWS source packaging, budget planning and read-only
  preflight for a $10 first FPGA pilot. Cloud launch remains disabled until
  external supervision and durable reservation/teardown controls are validated.
- An untimed, source-bound AdamW numerical diagnostic with identical-state
  controls, explicit epsilon sweeps, gradient/moment/update records, and native
  fresh-batch regression tests. The benchmark exposes shared `--adamw-eps` without
  changing its default or correctness tolerances.
- A shareable `manuscript/TikiTorch.pdf` with a source/evidence-bound freshness
  manifest, offline `build.py --check`, and failed-build preservation tests.
- A consolidated research plan and student handoff under `manuscript/`, now
  prioritizing FPGA language-model pretraining with staged quality/resource gates.
- A hash/mode-checked relocation inventory for `manuscript/results/`, preserving
  frozen research evidence while allowing append-only new runs.
- Device-resident packed/unpacked route tapes, streaming hard-MorphSSM recording,
  loss-independent VJPs, and `route_logits` integration with ordinary first-order
  PyTorch autograd and saved-tensor hooks.
- A separate six-arm full-step benchmark with strict compiler capture, eager and
  compiled checkpoint policies, observed selective-policy coverage, isolated
  resource cells, source hashes, capacity sweeps and bounded
  held-out learning/trajectory checks; historical evidence remains unchanged.
- A wider three-seed CPU optimizer follow-up, explicit shape controls and a
  checked ten-case CPU comparator pilot. A two-layer native selective-checkpoint
  crash is preserved and isolated; a successful small pilot does not imply
  universal compiler support, peak-memory savings or language-model quality.
- Offline AWS runner inspection tests, explicit manual GPU/compiler validation,
  and a fail-closed provenance release gate.
- **Public-release contribution and provenance guidance** — contribution
  expectations, third-party notices, deterministic CI checks, and documented
  evidence boundaries make repository responsibilities and release checks explicit.
- **Hard-route onboarding workflow** — `examples/closure_workflow.py` connects a
  PyTorch-shaped min-plus layer, executed-path closure report, bit-packed winner
  record, and exact selected-VJP replay in one deterministic script.
- **Research navigation** — root maps under `manuscript/results/` and `scripts/` distinguish
  public examples from revision-bound runners and claim-bearing evidence.
- **Xiang handoff** — one review entry point for the unified manuscript,
  historical source drafts, durable claims and remaining experiments.
- **Exact forward-route certificates** — `tikitorch.autodiff` provides a typed
  operator registry, packed certificates, and selected-VJP replay for the
  explicitly supported hard-routed graph. Exactness, composition, tie, saved-state,
  and actual-MorphSSM tests accompany the implementation.
- **Independent research workspaces** — paper sources for route certificates and
  multiplier-free FPGA learning now live under `papers/`, with a shared publication
  map and evidence-controlled claim ledger.
- **Unified manuscript** — `manuscript/` combines the route-certificate and FPGA
  drafts; former scientific sources under `papers/` remain historical references.
- **Library-first documentation** — installation, five-minute quickstart, recipes,
  closure boundaries, API index, research map, and namespace reference now form a
  progressive PyTorch-style documentation path.
- **Reproducible route benchmarks** — matched, trajectory, stability, saved-state,
  and actual-model entry points under `scripts/route_certificates/`, with preserved
  reference rows under `manuscript/results/route_certificates/`.
- **Citation metadata** — `CITATION.cff` identifies the software artifact while the
  two research papers maintain separate bibliographies.
- **Loss modules** — `tt.nn.TropicalCrossEntropyLoss` and `tt.nn.TropicalPerceptronLoss`,
  thin `nn.Module` wrappers over the functional losses (cf. `torch.nn.CrossEntropyLoss`)
  for users who want the loss in a config / `repr`-able. `softmax="lut"` exposes the
  lookup/shift conditioning path; full-step closure remains recipe-scoped.
- **`MIGRATION.md`** — side-by-side PyTorch/TikiTorch namespace and training-loop map,
  the `set_tau` soft→hard curriculum, explicit arithmetic boundaries, and what
  intentionally differs. Canonical copy at `docs/guide/migration.md`.
- **Guide docs** (`docs/guide/`, wired into the mkdocs nav) — Foundations, Why tropical
  for ML/DL, Tropical geometry of neural nets, Beyond deep learning, Architecture &
  diagrams, Choosing a model, Migrating from PyTorch, FAQ & troubleshooting.
- **Notebooks 05 & 06** — `05_tropical_geometry` (linear regions, decision regions,
  Newton polytopes via `tikitorch.geometry`) and `06_beyond_deep_learning` (shortest-path
  DP as min-plus matmul; tropical k-means / SVM / PCA via `tikitorch.classical` /
  `tikitorch.algorithmic`).
- `dyadic_quantize` promoted to `tikitorch.nn.__all__` (already public and imported across
  the codebase); new `tests/test_exports.py` guards `__all__` hygiene.
- **Tropical Forward-Forward** — Hinton's Forward-Forward adapted to the tropical
  substrate: a layer-local learner without end-to-end backpropagation, with a
  registered full-step software audit. Its constrained choices include
  top-k goodness (not sum-of-squares), a hinge/margin local loss with a sign-gated
  scatter gradient, subtract-the-max normalization, and a sign-only update.
  Shipped as experimental models `tt.models.TropicalForwardForward` (max-plus) and
  `tt.models.DyadicForwardForward` (dyadic signed powers of two). Core in
  `tikitorch/forward_forward.py` (substrate-pluggable
  `TropicalFFLayer`, goodness fns, hinge/logistic loss, `TropicalFFTrainer`,
  negative-data generators, goodness classifier); the models train via
  `forward_forward_fit`, not `loss.backward()`. Experiments + honest report under
  `manuscript/results/forward_forward/` (`scripts/tropical_forward_forward.py`,
  `scripts/tropical_ff_mnist_benchmark.py`, `scripts/tropical_ff_diagnostics.py`).
- `scripts/build_fpga_local.sh` and an upgraded `examples/fpga_quickstart.py`:
  one command builds the LOCAL host-reference endpoint, while the example
  distinguishes catalog lookup, structural matching, endpoint availability,
  explicit runner registration, and PyTorch fallback.
- CI now compiles and runs the HLS kernel CSIM testbenches on every push.
- CI now builds and installs the wheel and source distribution, validates both
  with Twine, and exercises the installed closure CLI.

### Changed

- Reframed the manuscript for ICLR around additive hard routing's simpler
  backward dependencies and the library that exploits them. Switched to the
  pinned official ICLR 2027 style, nine-page initial limit, discussion-copy
  labels and AI/ethics/reproducibility statements. Added the measured optimizer
  diagnosis and bounded epsilon mitigation while preserving the default failure.
- Made `manuscript/README.md` the single status, next-steps and handoff document;
  consolidated supporting notes into `research/{PLAN,EVIDENCE,LITERATURE}.md` and
  moved LaTeX/generated tables and helpers into `source/` and `tools/`. Historical
  measurements and archived scientific sources are preserved; a new append-only
  CPU audit records the helper relocation without changing numerical results.

- Consolidated reviewer/student onboarding into `manuscript/HANDOFF.md` and
  made root `ROADMAP.md` a concise entry point to the detailed engineering and
  research plans. Retired handoff files remain recoverable in Git history.

- Consolidated root `papers/` into `manuscript/`: Xiang's handoff now sits beside
  the active paper, and the two superseded drafts live in `manuscript/archive/`.
  Scientific sources and local build products are preserved; navigation and
  ignore rules follow the move.

- Research artifacts now live in `manuscript/results/`, separate from the
  reusable library. Active paths follow the move; historical raw records and
  S3 object keys are preserved. Source distributions exclude checkout-only
  manuscript, research-runner and test trees.
- Supported Python metadata now matches the tested 3.9–3.12 interpreter window.
- Hard tropical layers handle arbitrary leading dimensions and use bounded
  reduction tiles/direct gradient accumulation. Hard depthwise and top-k software
  routes use deterministic first-index ties; historical silicon is not re-certified.
- Public tropical layers participate in device-aware backend dispatch; backend
  replacement is atomic and removes stale implementations.
- Closure reports distinguish unknown operations from verified-safe arithmetic,
  with coverage and execution metadata; unknown numeric operations cannot certify
  closure. Temperature validation rejects invalid hard/soft configurations.
- Local-learning helpers expose tensor-only diagnostic modes for executed-step
  auditing; default host metrics remain compatible. Adaptive FF thresholds and
  per-layer optimizer lookups no longer escape through Python scalars.
- CI runs deterministic Ruff rules once, tests every supported Python version plus
  the advertised Python 3.9/PyTorch 2.0 dependency floor, pins Node 24 actions by
  immutable SHA, and protects jobs with timeouts and concurrency cancellation.
- Runtime metadata now declares the NumPy 1.24 floor exercised by the minimum-stack
  job; development metadata similarly records its tested pytest and SciPy floors.
- Character-LM ablations use deterministic built-in text in a fresh clone, accept an
  explicit external corpus, and expose bounded `--smoke` runs.
- Merged the `pc-morphssm` research line into `main`, including route
  certificates, local-learning experiments, silicon evidence, and both
  manuscript workspaces.
- TikiTorch is now described as an independent companion in the PyTorch
  ecosystem, with an explicit comparison of what it reuses from PyTorch and
  what its tropical, route-replay, closure-audit, and hardware paths add.
- Public subpackages import eagerly so broken required dependencies or export
  errors fail at import time instead of silently replacing namespaces with
  `None`.
- The unsafe one-layer FPGA reference runner is retired and its compatibility
  hook now fails loudly. It flattened parameters in PyTorch registration order,
  which did not match the HLS named regions, and omitted B1/B2 synchronization;
  native dispatch now requires an explicitly registered, validated runner.
- FPGA binding rejects non-FPGA logical devices and unsupported endpoint indices.
  The MorphSSM catalog remains inspectable, but whole-model matching now fails
  closed until the public zero-padding boundary is made equivalent to the HLS
  kernel's skip-invalid causal boundary.
- Route-certificate retained-state summaries now use symmetric boundaries:
  1.97--2.96x for portable certificates with a supplied cotangent and
  1.69--2.79x for the current loss-inclusive replay.
- Vendor-licensed AWS/Xilinx snapshot sources are no longer present in the
  release tree; a manifest preserves object-level provenance while repository
  history review remains a required pre-publication gate.
- The public description is library-first and recipe-scoped: tropical operators do
  not make every loss, backward rule, optimizer, host call, or synthesized build
  multiplier-free. Closure claims now point to concrete audit and physical-evidence
  boundaries.
- The package export version now agrees with project metadata at `0.2.0`.
- AWS scripts (`scripts/run_tikitorch_f2_silicon.sh`,
  `scripts/run_tikitorch_gpu_benchmarks.sh`)
  no longer default to any account: `AWS_PROFILE` / `KEY_NAME` / `SG` / `AGFI`
  are required env vars; the library ships no AFI (build your own).
- `tikitorch/fpga/BUILD_NATIVE.md`: corrected the LOCAL build command (it was missing the
  `-DCSIM_ONLY -DTT_KERNEL_*` defines, without which the bridge returns rc -99).
- Distribution metadata now uses an SPDX license expression with explicit
  license files, and README links are absolute so the PyPI long description
  does not produce repository-relative broken links.

### Fixed

- The PCI bridge now reports sticky transfer/register errors through
  `tt_fpga_last_error`; failed reads leave destination and host shadow untouched.
  Compiled fake-AWS tests cover failure paths without requiring a board.
- Disabled obsolete MorphLM native drivers whose buffer layout omitted the
  current aligned CE lookup table, preventing unsafe unverified native loads.
- `tt-closure` accepts module instances without invoking `forward`, reports
  invalid targets as usage errors, and no longer lets `--report` bypass the
  closure gate or its exit status.
- The historical LM GPU launcher requires explicit launch, preserves failed
  termination state, and cannot mark failed training/logging pipelines complete.
- Distribution checks reject environment variants, generated trees, duplicate
  or special entries, and research files hidden in wheel install destinations.
  Quickstart inputs now match the documented quantized-embedding range.

- The legacy LM `--strict` gate uses canonical no-waiver reports for the actual
  training configuration, separately labels hardened candidates, and rejects
  unaudited soft schedules and CountAgreement windows.
- Research CLI defaults no longer resolve inside the Python package. Library
  quickstart documentation explains quantized-input range and multilabel loss.
- Two historical GPU/F2 launchers require explicit launch and synchronize their
  required runner scripts; offline inspection and failure handling are tested.
- `DyadicPCNet.settle_nudge` and its research runner now apply the configured
  relaxation factor `gamma`. Archived nudge measurements that used the former
  effective unit step are labeled as legacy evidence and require a corrected-gamma
  rerun before being cited as current benchmarks.
- `pc_convrnn --strict-audit` now preserves caller/model/optimizer/RNG state,
  applies the public no-waiver eager semantics, records `strict-eager-v2`, and
  fails on observed division or transcendental operations instead of labeling
  those runs `training_closed`; the G5 on-box wrapper propagates that failure
  before launching its longer quality sweep and fails closed if its final result
  upload cannot be confirmed.
- Executed-path closure audits now catch fused losses, normalization, activations,
  reductions, attention, non-dyadic means, and dynamic integer arithmetic without
  inferring shift safety from coincidental tensor values. Audits restore model,
  gradient, optimizer, mode, buffer, and PyTorch RNG state even on failure, and the
  legacy `training_zero_dsp` result no longer exempts division.
- `tt.load` and the algorithmic checkpoint loader now use PyTorch's restricted
  `weights_only=True` decoding. Automatic reconstruction is limited to public built-in
  model classes; custom classes require an existing `model=` or explicit
  `trusted=True` opt-in.
- Tracked model-zoo artifacts now have tested, artifact-specific loading instructions;
  new image-sequence bundles save only `MorphSSM` constructor arguments while run
  metadata and measured results remain in their JSON sidecars. The image benchmark
  runner now describes its actual hard-inference audit instead of claiming that its
  soft-relaxation fitting path is zero-DSP training.
- MorphSSM projection selectors now match their documented tropical/linear/identity
  behavior, closure hardening reaches all supported model families, and hardware-cost
  estimates follow the modules that actually execute.
- Fabric workers now propagate failures and cancel bounded transports instead of
  deadlocking; MCTS handles terminal roots; logical device indices, FPGA handle
  cleanup, fallback optimizer requirements, and public export contracts are validated.
- `tikitorch/prune.py` citation: the "Max-plus Operators … Pruning" paper is Zhang,
  Blusseau et al. (ISMM 2019), not Dimitriadis & Maragos.
- TCP neighbour-link frames are rank-, axis-, and payload-bounded before memory
  allocation, and split-chain listeners default to loopback unless a reachable
  interface is selected explicitly. The transport remains unauthenticated and
  unencrypted and is documented for trusted networks or protected tunnels only.

## [0.1.0] — 2026-06-08

Initial public development baseline for the tropical-semiring library. It included
specific closure-clean learning recipes and FPGA research paths; closure was not a
blanket property of every shipped model or training loop.

### Added
- **`tikitorch.functional`** — max-plus / min-plus ops with custom autograd
  (tropical linear/dilation, softmin/softmax relaxations, tropical attention
  scores, value-pull / top-k aggregation, tropical conv2d).
- **`tikitorch.nn`** — tropical / morphological layer modules (TropicalLinear,
  dilation/erosion, TropicalLayerNorm, TropicalTopK, tropical-attention and
  morphological blocks, MoTE).
- **`tikitorch.optim`** — sign-, shift-, and counter-oriented optimizers: SignSGD,
  TropicalSGD, PureTropicalSGD, plus adaptive research variants (TropicalAdam,
  FrexpMagnitudeSGD, CountAgreementSGD, ExponentEMAAdam, PerLayerStepSGD).
- **`tikitorch.models`** — MorphSSM, TropicalTransformer, MoTEModel, TropicalMLP,
  TropicalSequenceModel, MorphMLP.
- **`tikitorch.audit`** — the three-tier closure audit: `assert_closed`,
  `find_runtime_multiplies` / `assert_closed_runtime`, and `closure_report`.
- **`tikitorch.fpga`** — experimental `model.fpga()` whole-model binding and
  runners for specific local-reference and AWS F2 kernels.
- **`tikitorch.classical` / `.geometry` / `.prune` / `.algorithmic` /
  `.planning`** — classical tropical ML, tropical-geometry diagnostics, tropical
  structured pruning, the algorithmic-reasoning harness, and Tropical MuZero/MCTS.
- Bundled HLS kernels + silicon build guide; a research model zoo (`zoo/`); CI
  (ruff + pytest).

[Unreleased]: https://github.com/nyuolab/tikitorch/compare/3edd5f3...HEAD
[0.1.0]: https://github.com/nyuolab/tikitorch/tree/3edd5f3
