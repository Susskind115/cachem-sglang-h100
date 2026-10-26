"""Run focused CPU shared-pool regressions with immutable source provenance."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
CORE = ROOT / "main_lib/sglang/python/sglang/srt"
UNIT = ROOT / "main_lib/sglang/test/registered/unit/mem_cache"
LOCAL_TESTS = tuple(HERE / name for name in (
    "test_shared_pool_runtime.py", "test_shared_storage.py",
    "test_full_factor_shared_storage.py", "test_full_factor_paged_cache.py",
    "test_tree_factor_cache.py", "test_factor_shared_prefix_pages.py",
    "test_reclaim_transaction_launch.py", "test_linear_planner_execution.py",
))
CORE_TESTS = tuple(UNIT / name for name in (
    "test_convreplay_plan_transition.py", "test_convreplay_factor_transition.py",
    "test_replayssm_convreplay_hot_arena.py", "test_convreplay_budget.py",
))
TESTS = LOCAL_TESTS + CORE_TESTS
# Existing UnifiedTree fixtures allocate CUDA tensors even in CPU mode.
# This list is provenance for the main agent's separate GPU run, never executed here.
GPU_TESTS = tuple(
    f"{UNIT / filename}::{name}"
    for filename, names in (
        ("test_convreplay_plan_transition.py", (
            "test_real_tree_binding_retirement_and_reader_protection",
        )),
        ("test_convreplay_budget.py", (
            "test_bounded_cache_publishes_full_kv_without_donating_working_state",
        )),
        ("test_convreplay_factor_transition.py", (
            "test_payload_is_pending_until_full_kv_and_source_binding_exist",
            "test_plan_change_does_not_hide_old_factor_before_explicit_retirement",
            "test_prefix_reuse_detaches_split_nodes_and_drains_existing_readers",
            "test_source_kv_eviction_cascades_but_does_not_release_in_use_source",
            "test_state_budget_includes_factor_pages_and_pending_source_dependencies",
            "test_pressure_can_release_obsolete_factor_before_new_source_is_ready",
            "test_stale_graph_completion_does_not_touch_replacement_pages",
            "test_publication_covers_existing_interior_tree_nodes",
            "test_longer_replacement_waits_for_old_endpoint_readers",
            "test_failed_restore_withdraws_binding_and_releases_after_lease",
            "test_factor_capture_considers_shared_frontier_for_current_family_row",
            "test_physical_state_lease_survives_retiring_factor_at_same_endpoint",
        )),
    )
    for name in names
)
CORE_CPU_SELECTION = " and ".join("not " + target.split("::")[-1] for target in GPU_TESTS)
SOURCES = tuple(HERE / name for name in (
    "full_factor_paged_cache.py", "tree_factor_cache.py", "full_factor_cost_reclaim.py",
    "full_factor_prefix_reclaim.py", "launch_toolmind_paged_full.py",
    "launch_lazy_candidate_pressure.py", "run_lazy_candidate_pressure.py",
    "launch_reclaim_strategy_confirmation.py", "launch_quality_full_baseline.py",
    "launch_memory_comparison.py",
    "run_capacity65536_replay.py", "probe_shared_pool_cuda.py",
)) + tuple(HERE.parent / "v0.1.20.61" / name for name in (
    "launch_full_factor.py", "full_factor_cache.py",
)) + (CORE / "server_args.py",) + tuple(CORE / "mem_cache" / name for name in (
    "replayssm_convreplay_runtime.py", "replayssm_convreplay_shared_storage.py",
    "replayssm_convreplay_hot_arena.py", "replayssm_convreplay_hot_state_store.py",
    "replayssm_convreplay_conv_window.py", "replayssm_convreplay_factor.py",
    "replayssm_prefix_replica.py", "convreplay_plan_transition.py",
    "convreplay_factor_transition.py", "convreplay_online_planner.py",
))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(exist_ok=False)
    paths = tuple(dict.fromkeys((*TESTS, *SOURCES, Path(__file__).resolve())))

    def hashes():
        return {str(path.relative_to(ROOT)): (
            hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else None
        ) for path in paths}

    before = hashes()
    missing = [name for name, digest in before.items() if digest is None]
    environment = dict(
        CUDA_VISIBLE_DEVICES="", PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1",
        MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1",
        PYTHONPATH=os.pathsep.join((str(CORE.parents[1]), str(HERE),
                                  str(HERE.parent / "v0.1.20.61"), str(UNIT))),
    )
    command_base = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider"]
    batches = [
        dict(name="local_cpu", command=command_base + [str(path) for path in LOCAL_TESTS],
             environment=environment | {"SGLANG_USE_CPU_ENGINE": "0"}),
        dict(name="core_cpu", command=command_base + ["-k", CORE_CPU_SELECTION] +
             [str(path) for path in CORE_TESTS],
             environment=environment | {"CUDA_VISIBLE_DEVICES": "99", "SGLANG_USE_CPU_ENGINE": "1"}),
    ]
    started = datetime.now(timezone.utc).isoformat()
    clock = time.monotonic()
    error = None
    code = None
    results = []
    log = output / "tests.log"
    with log.open("x") as stream:
        if missing:
            error = "Missing required tests or sources: " + ", ".join(missing)
            stream.write(error + "\n")
        else:
            for batch in batches:
                stream.write(json.dumps(batch) + "\n")
                stream.flush()
                batch_error = None
                try:
                    result = subprocess.run(batch["command"], cwd=ROOT,
                                            env=dict(os.environ, **batch["environment"]),
                                            stdout=stream, stderr=subprocess.STDOUT, timeout=300)
                    batch_code = result.returncode
                except (subprocess.TimeoutExpired, OSError) as failure:
                    batch_error = str(failure)
                    batch_code = 1
                    stream.write(batch_error + "\n")
                results.append(batch | dict(exit_code=batch_code, error=batch_error))
            code = next((batch["exit_code"] for batch in results if batch["exit_code"]), 0)
    after = hashes()
    changed = [name for name in before if before[name] != after[name]]
    summary = dict(
        status="passed" if code == 0 and not changed and not missing else "failed",
        batches=results, cwd=str(ROOT), python=sys.executable,
        excluded_gpu_tests=list(GPU_TESTS), cpu_selection=CORE_CPU_SELECTION,
        started_utc=started, elapsed_seconds=time.monotonic() - clock,
        source_hashes=before, source_hashes_after=after,
        sources_unchanged=not changed, changed_sources=changed, missing_sources=missing,
        exit_code=code, error=error, log=str(log),
    )
    (output / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    printable = summary | {"source_hashes": f"{len(before)} files",
                           "source_hashes_after": f"{len(after)} files"}
    print(json.dumps(printable, indent=2))
    print(log.read_text()[-5000:])
    raise SystemExit(0 if summary["status"] == "passed" else 1)


if __name__ == "__main__":
    main()
