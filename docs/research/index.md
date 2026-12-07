# Research scope and evidence

Library documentation and research claims have different jobs. The user guide explains
how to use the current Python surface. Research claims require a frozen configuration,
archived evidence, explicit limitations, and a reproduction path.

## Evidence hierarchy

When descriptions disagree, use this order:

1. Raw artifacts and executable tests.
2. The canonical [research claim ledger](CLAIM_LEDGER.md).
3. Paper workspaces and result summaries.
4. General documentation, examples, and manuscript prose.

The ledger uses `Established`, `Measured`, `Draft evidence`, `Preliminary`, `Negative`,
and `Open` as distinct statuses. A result should be described no more broadly than its
ledger entry.

## Current workstreams

The active publication track focuses on **composable route-sufficient tropical autodiff**
and its PyTorch + native C++17 / Triton library implementation, accompanied by an
ICML-formatted conference manuscript (`manuscript/icml/TikiTorch_ICML.pdf`) and the
extended mathematical technical report (`manuscript/TikiTorch.pdf`). Start with the
[manuscripts & reproducibility guide](https://github.com/nyuolab/tikitorch-public/blob/main/manuscript/README.md)
and the [roadmap](https://github.com/nyuolab/tikitorch-public/blob/main/ROADMAP.md).
Historical research artifacts and FPGA-LM campaign tooling prior to the 2026-12-07 focus
pivot are archived separately in Git tag `v0.2.0-archive-2026-12`.

| Workstream | Workspace | Boundary |
| --- | --- | --- |
| TikiTorch library | [source and API docs](../api/index.md) | Composable route-sufficient tropical autodiff, C++17 CPU & Triton CUDA backends, closure auditing |
| Conference manuscript | [`manuscript/icml/`](https://github.com/nyuolab/tikitorch-public/tree/main/manuscript/icml) | ICML-format paper (`TikiTorch_ICML.pdf`) with background literature, theory, and live CPU evaluation; CUDA/Triton VRAM and multi-seed task evaluation planned |
| Extended technical report | [`manuscript/TikiTorch.pdf`](https://github.com/nyuolab/tikitorch-public/blob/main/manuscript/TikiTorch.pdf) | Full mathematical proofs, tie counterexamples, and historical feasibility companion |

See the [release and scientific-impact roadmap](../release_impact_roadmap.md) for the
underlying evidence and release acceptance standards.

Paper source is kept separate from the installed package and user documentation. Draft
manuscripts are working research artifacts, not release guarantees.

## Reproducing results

Begin with the [manuscripts & reproducibility guide](https://github.com/nyuolab/tikitorch-public/blob/main/manuscript/README.md)
and follow its exact commit, environment, script, and artifact references. The
[results map](https://github.com/nyuolab/tikitorch-public/blob/main/manuscript/results/README.md)
distinguishes the pinned evidence areas, and the
[runner map](https://github.com/nyuolab/tikitorch-public/blob/main/scripts/README.md) explains which
scripts are public examples versus benchmark runners.

For software behavior, use the default test suite and the focused command documented by
the workstream. For hardware claims, a CPU fallback is not reproduction: verify the
selected backend plus the compiled resource, timing, and known-answer records.

## Project boundary

Persistent developmental lives, developmental transfer, continual memory, embodiment,
and the true-agent specification belong to the separate `ontogenic-agent` programme.
They do not expand TikiTorch's software or systems claims.
