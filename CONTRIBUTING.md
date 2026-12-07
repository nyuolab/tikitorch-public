# Contributing to TikiTorch

Thanks for your interest. TikiTorch is a PyTorch-shaped research library with
two deliberately different surfaces: a general host-side API for tropical and
hard-routed experiments, and a narrower **audited closed subset** for concrete
multiplier-free recipes. Contributions must keep that boundary explicit.

## Dev setup

```bash
git clone https://github.com/nyuolab/tikitorch-public.git
cd tikitorch
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
python -m pip install -e ".[dev]"
```

`torch` and `numpy` are runtime dependencies. The FPGA backend is pure
Python + ctypes; the native driver is built out-of-band against the Xilinx
toolchain (see [tikitorch/fpga/](tikitorch/fpga/)) and is not needed to develop
or test the library — the board-dependent tests self-skip without hardware.

## Before you open a PR

Use a Git source checkout for development. Distribution archives contain the
library, not checkout-only tests, research runners, manuscripts or results.
For a first contribution or research review, start with the
[collaboration handoff](manuscript/README.md). The [test guide](tests/README.md)
explains focused checks and optional test groups.
The [research plan](manuscript/research/PLAN.md) is proposed work, not a request
to launch experiments or provision hardware.

Run these local checks before opening a PR:

```bash
python -m ruff check .  # pinned in the dev extra; explicit E4/E7/E9/F rules
python -m pytest -q     # default regression suite, not a scientific benchmark
python scripts/check_artifact_layout.py  # frozen research evidence and layout
```

CI (`.github/workflows/ci.yml`) runs lint once, the fast suite on Python 3.9 through
3.12, and a separate Python 3.9/PyTorch 2.0/NumPy 1.24 dependency-floor lane. It also
runs focused closure checks, C-simulation, a strict docs build, and package
build/install checks.

The end-to-end **training** tests (a tropical model learns an algorithmic task
and generalizes) are marked `slow` and **deselected by default** — they validate
research/learning claims, not library correctness, and they're stochastic and
minutes-long. Run them on demand:

```bash
python -m pytest -m slow        # the training tests only
```

## The closure contract (read this before adding an op or layer)

TikiTorch does not claim that every package component or configuration is
multiplier-free. Closure belongs to an executed recipe: hard model, loss,
reverse rule, optimizer, representative input path, and compiled build. A
component advertised as part of the closed subset must state which of those
boundaries it covers.

If you add a new op, layer, model, or optimizer:

- **No undeclared multiplies in an advertised closed path.** No `*` between tensors, no `@`/`matmul`,
  no `/`, no `exp`/`log`/`softmax` on the hot path. Tropical "multiply" is `+`;
  tropical "add" is `min`/`max`. Scaling, when unavoidable, must be a power-of-2
  bit-shift (`x * 2**k`), which the audit treats as closure-clean.
- **Test the declared boundary.** The repo ships structural and executed-path
  auditors; use both in tests:

  ```python
  from tikitorch.audit import assert_closed, assert_closed_runtime

  assert_closed(model)                         # declared module structure
  assert_closed_runtime(model, example_input)  # this executed forward path
  ```

  `assert_closed` cannot see raw arithmetic inside a custom `forward`, while
  runtime tracing covers only the path and inputs that actually execute. A
  full-training claim additionally needs `assert_training_closed` with the
  declared loss and optimizer. These are software checks, not substitutes for
  HLS operator/resource reports and routed hardware evidence.
- If a component genuinely needs a real multiply (e.g. a standard `nn.LayerNorm`
  or `nn.Linear` head), it must be a **declared, documented boundary** — not a
  silent one — so the audit can account for it.
- General host-side and experimental components may use ordinary PyTorch
  arithmetic. Do not label them closed, multiplier-free, or FPGA-ready unless
  the corresponding recipe-level tests and physical gates exist.

## Docs & notebooks

Research evidence lives in `manuscript/results/`; preserve raw records and use
new output names for reruns. See the [artifact policy](manuscript/research/EVIDENCE.md#artifact-preservation-and-layout).
The manuscript's retained-state record hashes every library Python source:
source changes require an append-only remeasurement and explicit record
selection, not editing historical hashes to make validation pass.

- The docs site is mkdocs + mkdocstrings: API pages are auto-generated from in-source
  docstrings, and the prose **Guide** lives under `docs/guide/`. Build it with
  `pip install -e ".[docs]" && mkdocs build` (what the CI docs job runs).
- The tutorial notebooks are **generated** from
  [`notebooks/_build_notebooks.py`](notebooks/_build_notebooks.py) (so they stay
  diffable). Edit the generator, not the `.ipynb`, then regenerate:

  ```bash
  python notebooks/_build_notebooks.py
  ```

## Code style

- The repository uses the explicit correctness-oriented Ruff rules in
  `[tool.ruff.lint]` in `pyproject.toml`. The dev extra pins the same Ruff release as
  CI so lint behavior cannot drift between installations.
- Tests, examples, notebooks, and scripts relax the pure-style rules
  (compact one-liners are fine there) but keep the bug-catching `F` rules on.
- Match the surrounding code's idiom, naming, and comment density.

## PRs

- Branch from current `main`. Keep the change focused and describe the *why*.
- Green CI is required. A component advertised as closed must include the
  appropriate structural, executed-path, and (when relevant) full-step tests.

Keep discussions constructive. Report suspected vulnerabilities through a
[private GitHub security advisory](https://github.com/nyuolab/tikitorch-public/security/advisories/new)
rather than in a public issue.

## License

By contributing you agree your contributions are licensed under the project's
[GPL-3.0-or-later](LICENSE).
