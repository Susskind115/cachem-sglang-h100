"""Untimed CPU bootstrap contracts and small real-tree receipt differences.

CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 \
  /home/wuhang/miniconda3/envs/cachem/bin/python -B \
  codex_coding/src/v0.1.20.65/test_native_information_bootstrap.py

Each bootstrap arm starts in a fresh interpreter. Only the CUDA accounting
leaf is stubbed, following validate_native_tree_bootstrap. No service, model,
GPU, timing or descendant agent is started. --syntax-only needs no backend.
"""

import argparse
import ast
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
SCRIPT = Path(__file__).resolve()
CONFIG = ROOT / "codex_coding/results/v0.1.20.65/records_scan_profile_20261020/event_configuration.json"
MODE_ENV = "DEFERIX_NATIVE_INFORMATION_REUSE"
FEATURE_ENV = "DEFERIX_NATIVE_INFORMATION_FEATURES"
ALL_FEATURES = frozenset(("tokens", "buffer", "lease", "chain", "split", "publish", "facts", "cold"))
CASES = ("default", "off", "on", "on-empty", "on-lease", "on-publish", "env-on")
sys.dont_write_bytecode = True


def syntax_check():
    for filename in ("benchmark_native_information_reuse.py", SCRIPT.name):
        source = HERE / filename
        ast.parse(source.read_text(), filename=str(source))


def worker(case):
    template = json.loads(CONFIG.read_text())["launch_templates"]["full_factor"]
    os.environ.update(template["environment"])
    os.environ.update(CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", MAX_JOBS="1",
        OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
        SGLANG_CONVREPLAY_IDENTITY_MODE="sglang_uint32")
    os.environ["PATH"] = str(Path(sys.executable).parent) + os.pathsep + os.environ.get("PATH", "")
    for variable in (MODE_ENV, FEATURE_ENV, "DEFERIX_NATIVE_TREE_FULL_FACTOR",
                     "DEFERIX_NATIVE_PREFIX_INVARIANTS"):
        os.environ.pop(variable, None)
    sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
    argv = list(template["argv"][2:])
    enabled = case not in ("default", "off")
    expected = (frozenset() if case == "on-empty" else
                frozenset(("lease",)) if case == "on-lease" else
                frozenset(("publish",)) if case == "on-publish" else ALL_FEATURES)
    if case == "env-on":
        os.environ[MODE_ENV], os.environ[FEATURE_ENV] = "on", "all"
    elif case != "default":
        mode = "on" if enabled else "off"
        # Explicit flags must override the opposite inherited mode.
        os.environ[MODE_ENV] = "off" if enabled else "on"
        argv.extend(("--native-information-reuse", mode))
        if case.startswith("on-"):
            argv.extend(("--native-information-features",
                         "none" if not expected else ",".join(sorted(expected))))

    import launch_records_event_scope as records
    from launch_native_information_reuse import bootstrap

    original = records.bootstrap
    captured = {}

    def accounting_stub(options):
        entry = original(options)
        captured["factory"] = entry.base.full.FullFactorCache
        captured["runtime_init"] = entry.base.full.Runtime.__init__
        entry.base.budget.accounting.memory_snapshot = lambda runtime: {"cpu_accounting": True}
        return entry

    with patch.object(records, "bootstrap", side_effect=accounting_stub):
        entry = bootstrap(argv)

    from factor_reclaim_value import FactorReclaimValueAdapter
    from tree_factor_cache import TreeFullFactorCache
    from test_full_factor_paged_cache import store as cpu_store
    from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode
    import reclaim_record_events
    import torch

    full = entry.base.full
    assert captured["factory"] is TreeFullFactorCache
    assert full.Runtime.__init__ is captured["runtime_init"], "NativeState/runtime init changed"
    if not (enabled and "lease" in expected):
        assert full.Runtime.on_full_factor_request_match.__module__ == (
            "sglang.srt.mem_cache.replayssm_convreplay_runtime")
    assert full.Runtime.on_full_factor_insert_result.__module__ == (
        "sglang.srt.mem_cache.replayssm_convreplay_runtime")
    assert prefix_identity_mode() == "sglang_uint32"
    assert not FactorReclaimValueAdapter.use_record_input_proof
    assert not FactorReclaimValueAdapter.use_incremental_records
    assert not FactorReclaimValueAdapter.use_record_events
    assert reclaim_record_events._record_type is None
    assert os.environ[MODE_ENV] == ("on" if enabled else "off")
    assert os.environ["DEFERIX_RECORDS_CHECK_MODE"] == "off"
    assert os.environ["DEFERIX_RECORDS_INCREMENTAL"] == "off"
    assert not any(value.split("=", 1)[0] in (
        "--native-information-reuse", "--native-information-features") for value in sys.argv[1:])
    runtime = cpu_store(pages=32).runtime
    cache = full.FullFactorCache(runtime)
    full.STORE = cache
    try:
        assert not hasattr(runtime, "_native_state")
        assert not any(getattr(cache, name, False) for name in (
            "use_topology_delta", "use_radix_fact_view", "use_fact_event_ledger"))
        assert not cache.value_adapter.use_record_input_proof
        assert not cache.value_adapter.use_incremental_records
        assert not cache.value_adapter.use_record_events
        assert cache.use_boundary_identity_reuse
        snapshot = entry.base.budget.accounting.memory_snapshot(runtime)
        if enabled:
            from native_information_full_factor import NativeInformationFullFactorCache

            assert full.FullFactorCache is NativeInformationFullFactorCache
            assert type(cache) is NativeInformationFullFactorCache
            assert cache.information_features == expected
            assert cache.use_native_prefix_invariants == ("tokens" in expected)
            assert cache.use_native_information_facts == ("facts" in expected)
            assert cache.use_native_information_cold == ("cold" in expected)
            assert cache.requires_native_insert_result == ("publish" in expected)
            report = snapshot["native_information_reuse"]
            assert report["enabled"] and not report["native_state"]
            assert report["features"] == sorted(expected)
            assert report["identity_mode"] == "sglang_uint32"
            assert report["counters"] == dict(cache.information_stats)
        else:
            assert full.FullFactorCache is TreeFullFactorCache
            assert type(cache) is TreeFullFactorCache
            assert snapshot == {"cpu_accounting": True}, "off added an accounting wrapper"
            assert "native_information_full_factor" not in sys.modules
            assert "native_tree_state" not in sys.modules
        assert not torch.cuda.is_initialized()
        return dict(case=case, factory=type(cache).__name__, features=sorted(expected) if enabled else [],
                    native_state=False, p3_p4=False, records_events=False,
                    native_information_report="native_information_reuse" in snapshot,
                    gpu=False, service=False, timed=False)
    finally:
        cache.clear()
        assert cache.pool.available_pages == cache.pool.page_capacity
        assert cache.pool.memory_report().cache_refs == 0
        assert cache.pool.memory_report().reader_refs == 0
        full.STORE = None


class NativeInformationBootstrapTests(unittest.TestCase):
    def test_syntax(self):
        syntax_check()

    def test_zero_and_noop_percentages_are_not_measurable(self):
        import benchmark_native_information_reuse as bench

        samples = [dict(length=128, stage=stage,
                        phases={phase: dict(clock=dict(wall_ms=0.0, cpu_ms=0.0))
                                for phase in bench.PHASES},
                        management_total=dict(wall_ms=0.0, cpu_ms=0.0))
                   for stage in ("legacy", "base") for _ in range(3)]
        points = bench.summarize(samples, ("legacy", "base"), (128,))
        for row in points:
            self.assertIsNone(row["previous_deferix_time_reduction_percent"])
            self.assertIsNone(row["preceding_stage_time_reduction_percent"])
        for row in samples:
            row["phases"]["match_handoff"]["clock"]["wall_ms"] = 0.001
        for row in bench.summarize(samples, ("legacy", "base"), (128,)):
            if row["phase"] == "match_handoff":
                self.assertIsNone(row["previous_deferix_time_reduction_percent"])

    def test_fresh_bootstrap_contracts(self):
        for case in CASES:
            with self.subTest(case=case):
                completed = subprocess.run([sys.executable, "-B", str(SCRIPT), "--worker", case],
                    cwd=ROOT, env=dict(os.environ, CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1"),
                    text=True, capture_output=True, timeout=120)
                self.assertEqual(completed.returncode, 0, completed.stdout + completed.stderr)
                rows = [line.removeprefix("BOOTSTRAP_RECEIPT ") for line in completed.stdout.splitlines()
                        if line.startswith("BOOTSTRAP_RECEIPT ")]
                self.assertEqual(len(rows), 1, completed.stdout)
                receipt = json.loads(rows[0])
                self.assertEqual(receipt["case"], case)

    def test_small_real_tree_receipts(self):
        import benchmark_native_information_reuse as bench

        old = bench.lifecycle(128, "legacy", diagnostic=True)
        for stage in ("base", "lease", "cold"):
            with self.subTest(stage=stage):
                row = bench.lifecycle(128, stage, diagnostic=True)
                bench.compare(old, row)
                self.assertIn("match_handoff", row["phases"])
                self.assertIsNone(row["phases"]["snapshot"]["clock"]["wall_ms"])
                self.assertEqual(bench.activation(row)["facts"]["observed_reuses"],
                                 3 if stage == "cold" else 0)
                if stage in ("lease", "cold"):
                    self.assertEqual(row["phases"]["warm_prepare"]["counters"].get(
                        "information.parent_content_checks_avoided"), 1)
                if stage == "cold":
                    self.assertEqual(row["phases"]["acquire"]["work"]["path_calls"], 1)
                    self.assertEqual(row["phases"]["split"]["work"]["depth_edge_visits"], 0)
                    self.assertEqual(row["phases"]["cold_publish"]["work"]["match_calls"], 0)
                    self.assertEqual(row["phases"]["warm_publish"]["work"]["match_calls"], 0)
                    print("CPU_INFORMATION_RECEIPT " + json.dumps(dict(
                        length=128, semantics_equal=True,
                        path_calls=dict(legacy=old["phases"]["acquire"]["work"]["path_calls"],
                                        current=row["phases"]["acquire"]["work"]["path_calls"]),
                        depth_edges=dict(legacy=old["phases"]["split"]["work"]["depth_edge_visits"],
                                         current=row["phases"]["split"]["work"]["depth_edge_visits"]),
                        features=bench.activation(row), timed=False), sort_keys=True))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker", choices=CASES)
    parser.add_argument("--syntax-only", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    if args.syntax_only:
        syntax_check()
        print("PASS syntax (both new scripts)")
    elif args.worker:
        print("BOOTSTRAP_RECEIPT " + json.dumps(worker(args.worker), sort_keys=True))
    else:
        if os.environ.get("CUDA_VISIBLE_DEVICES") != "":
            parser.error("Run with CUDA_VISIBLE_DEVICES=''")
        unittest.main(argv=[str(SCRIPT), *remaining], verbosity=2)


if __name__ == "__main__":
    main()
