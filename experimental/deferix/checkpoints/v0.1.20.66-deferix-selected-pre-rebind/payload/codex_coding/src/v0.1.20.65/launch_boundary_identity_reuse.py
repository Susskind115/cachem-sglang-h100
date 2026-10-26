"""Opt-in boundary identity reuse on the existing Full Factor serving launcher."""

import argparse
import functools
import importlib
import os
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
MODE_ENV = "DEFERIX_BOUNDARY_IDENTITY_REUSE"


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--boundary-identity-reuse", choices=("off", "on"),
                        default=os.environ.get(MODE_ENV, "off"))
    options, remaining = parser.parse_known_args(argv)
    if options.boundary_identity_reuse not in ("off", "on"):
        raise ValueError("Invalid inherited boundary identity reuse mode")
    enabled = options.boundary_identity_reuse == "on"
    peek = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    peek.add_argument("--candidate-maintenance")
    base_options, _ = peek.parse_known_args(remaining)
    if enabled and base_options.candidate_maintenance == "spc":
        raise ValueError("SPC baseline must keep boundary identity reuse off")
    # Spawned workers re-enter this module after our CLI flag was consumed.
    os.environ[MODE_ENV] = options.boundary_identity_reuse
    sys.argv[1:] = remaining
    sys.path.insert(0, str(HERE.parent / "v0.1.20.62"))
    entry = importlib.import_module("launch_lazy_candidate_pressure")
    if base_options.candidate_maintenance != "spc":
        from full_factor_cache import FullFactorCache
        from tree_factor_cache import TreeFullFactorCache
        from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager

        FullFactorCache.use_restore_identity_reuse = enabled
        TreeFullFactorCache.use_boundary_identity_reuse = enabled
        ReplaySSMConvReplayRuntimeManager.use_plan_identity_reuse = enabled
        original = entry.base.budget.accounting.memory_snapshot

        @functools.wraps(original)
        def snapshot(runtime):
            result = original(runtime)
            from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode

            store = entry.base.full.STORE
            result["boundary_identity_reuse"] = dict(
                plan=runtime.use_plan_identity_reuse,
                restore=store.use_restore_identity_reuse,
                tree=store.use_boundary_identity_reuse,
            )
            result["boundary_identity_contract"] = dict(
                identity_mode=prefix_identity_mode(),
                **{name: getattr(store, name, False) for name in (
                    "use_radix_fact_view", "use_fact_event_ledger", "use_topology_delta")},
                use_record_input_proof=getattr(store.value_adapter, "use_record_input_proof", False),
            )
            plan_cache = getattr(runtime, "_plan_identity_cache", {})
            restore_cache = getattr(store, "_restore_identity_cache", {})
            result["boundary_identity_cache"] = dict(
                plan_groups=len(plan_cache),
                plan_endpoints=sum(len(value[1]) for value in plan_cache.values()),
                restore_prefixes=len(restore_cache),
                restore_endpoints=sum(len(value[1]) for value in restore_cache.values()),
            )
            return result

        entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main

        main(entry)
