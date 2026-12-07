"""The provenance gate verifies excluded HDK records and fails closed on incomplete history review."""

import copy
import json
from pathlib import Path
import subprocess
import sys

import pytest

from scripts.check_release_provenance import REQUIRED_IDS, inspect_inventory


ROOT = Path(__file__).resolve().parents[1]


def _inventory():
    return json.loads((ROOT / "docs/release_provenance.json").read_text())


def test_checked_in_inventory_excludes_all_hdk_rtl():
    manifest = _inventory()
    by_id = {r["id"]: r for r in manifest["records"]}
    for name in ("aws_ddr_muzero", "aws_ddr_pc", "aws_ddr_pc_train", "aws_ddr_train_s1"):
        assert by_id[name]["status"] == "excluded_from_release"
        assert not (ROOT / by_id[name]["path"]).exists()
    unresolved = inspect_inventory(ROOT, manifest)
    # On internal main, retained_git_history remains unresolved; on a clean orphan
    # public-release branch, all records are resolved.
    assert set(unresolved) <= {"retained_git_history"}


def test_provenance_cli_inventory_integrity_passes():
    command = [sys.executable, str(ROOT / "scripts/check_release_provenance.py"), "--inventory-only"]
    result = subprocess.run(command, text=True, capture_output=True, timeout=10)
    assert result.returncode == 0
    report = json.loads(result.stdout)
    assert report["inventory_valid"] is True
    assert set(report["unresolved"]) <= {"retained_git_history"}


@pytest.mark.parametrize("corruption,match", [
    ("missing", "required records missing"),
    ("duplicate", "unique strings"),
    ("status", "unsupported or missing status"),
    ("traversal", "path escapes checkout"),
    ("empty_approval", "review evidence"),
    ("no_reviewer", "named reviewer"),
    ("false_exclusion", "still in the release tree"),
])
def test_incomplete_or_stale_records_fail_closed(corruption, match):
    manifest = _inventory()
    first = manifest["records"][0]
    if corruption == "missing":
        manifest["records"].pop()
    elif corruption == "duplicate":
        manifest["records"].append(copy.deepcopy(first))
    elif corruption == "status":
        first["status"] = "probably_ok"
    elif corruption == "traversal":
        first["path"] = "../outside.sv"
    elif corruption == "empty_approval":
        first["status"] = "excluded_from_release"
        first["evidence"] = []
    elif corruption == "no_reviewer":
        first.update(status="excluded_from_release", evidence=["review-reference"], reviewed_by="")
    elif corruption == "false_exclusion":
        first["path"] = "pyproject.toml"
        first["status"] = "excluded_from_release"
    with pytest.raises(ValueError, match=match):
        inspect_inventory(ROOT, manifest)


def test_complete_declared_approvals_are_structurally_accepted():
    manifest = _inventory()
    for record in manifest["records"]:
        if record["status"] == "unresolved":
            record.update(
                status="excluded_from_release",
                evidence=["synthetic-clean-orphan-history"],
                reviewed_by="test-fixture",
            )
    assert inspect_inventory(ROOT, manifest) == []
    assert REQUIRED_IDS == {r["id"] for r in manifest["records"]}
