"""Reproduce the historical byte-oracle failure against saved pre-U5 source."""

import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import test_native_information_value as tests
from migrate_factor_modules import normalized


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.66/u5_stable_modules_20261027"


def main():
    source_before = RESULTS / "source_before"
    old = source_before / "codex_coding/src/v0.1.20.62/tree_factor_facts.py"
    ancient = tests.OUTPUT / "baseline_sources/tree_factor_facts.py"
    current = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/full_factor/tree_factor_facts.py"
    failed = False
    case = tests.NativeInformationValueTests("test_default_off_no_added_allocations_against_original_source")
    with patch.object(tests, "ROOT", source_before):
        try:
            case.test_default_off_no_added_allocations_against_original_source()
        except AssertionError:
            failed = True
    assert failed and old.read_bytes() != ancient.read_bytes()
    assert normalized(old.read_text()) == normalized(current.read_text())
    receipt = dict(pre_migration_assertion_failed=True, relocated_ast_equal=True,
                   original_sha256=hashlib.sha256(old.read_bytes()).hexdigest(),
                   historical_oracle_sha256=hashlib.sha256(ancient.read_bytes()).hexdigest(),
                   test=case.id(), scope="Historical byte oracle already stale; not fixed or waived as passing")
    (RESULTS / "preexisting_source_assertion.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt))


if __name__ == "__main__":
    main()
