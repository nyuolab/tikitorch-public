"""Focused manuscript layout integrity checks."""

from pathlib import Path
import re

import pytest


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "manuscript"


def test_research_has_clean_manuscript_workspace():
    assert not (ROOT / "papers").exists()
    assert not (ROOT / "papers").is_symlink()
    for name in (
        "README.md",
        "TikiTorch.pdf",
        "icml/icml_paper.tex",
        "icml/TikiTorch_ICML.pdf",
        "icml/refs.bib",
        "build.py",
        "source/main.tex",
        "source/template_manifest.json",
        "research/EVIDENCE.md",
        "research/LITERATURE.md",
        "tools/generate_tables.py",
        "tools/measure_retained_state.py",
        "evidence/review_pdf.json",
        "evidence/composable_cpu_benchmark_2026-12-07.json",
        "evidence/gumbel_route_ablation_2026-12-08.json",
        "evidence/flash_tropical_pareto_cpu_2026-12-08.json",
        "evidence/flash_tropical_pareto_mps_2026-12-08.json",
    ):
        assert (PAPER / name).is_file(), f"missing manuscript file: {name}"
    assert (PAPER / "results" / "route_certificates").is_dir()


@pytest.mark.parametrize("relative", [
    "README.md",
    "research/LITERATURE.md",
    "results/route_certificates/README.md",
])
def test_manuscript_navigation_resolves(relative):
    source = PAPER / relative
    for target in re.findall(r"\]\(([^\s)]+)\)", source.read_text()):
        if "://" in target or target.startswith(("#", "mailto:")):
            continue
        target = target.split("#", 1)[0]
        if target:
            assert (source.parent / target).exists(), f"{relative}: {target}"


def test_manuscript_stays_excluded_from_distributions():
    assert "prune manuscript" in (ROOT / "MANIFEST.in").read_text().splitlines()
