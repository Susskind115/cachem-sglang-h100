"""Bootstrap the shared272 baseline, then install the two CPU detail probes.

The probes own hooks.ENABLED gating and their hooks.flush wrappers. Spawned
workers import this module again, so installation must precede main().
"""

import argparse
import functools
import importlib
import os
from pathlib import Path
import shutil
import sys


HERE = Path(__file__).resolve().parent
LEGACY = HERE.parent / "v0.1.20.62"
NINJA_BIN = Path("/home/wuhang/miniconda3/envs/cachem/bin")
OFF_SWITCHES = ("use_radix_fact_view", "use_fact_event_ledger", "use_topology_delta")


def configure(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    for flag in ("convreplay-state-capture", "candidate-maintenance", "factor-reclaim-context",
                 "linear-state-prior", "planner-execution"):
        parser.add_argument("--" + flag)
    parser.add_argument("--convreplay-full-factor-shared-budget", type=int)
    parser.add_argument("--linear-state-prior-strength", type=float, default=2.0)
    options, _ = parser.parse_known_args(argv)
    expected = dict(convreplay_state_capture="leftsnap", candidate_maintenance="lazy",
        factor_reclaim_context="reuse_candidates_eligible", linear_state_prior="tail",
        planner_execution="async", convreplay_full_factor_shared_budget=272,
        linear_state_prior_strength=2.0)
    if vars(options) != expected:
        raise ValueError(f"management detail requires the shared272 baseline: {expected}")
    for key, value in dict(FACTOR_MEMORY_METHOD="full_factor",
            FULL_FACTOR_STATE_PLANNER="linear_hull", FULL_FACTOR_RECLAIM_MODE="tree",
            SGLANG_CONVREPLAY_IDENTITY_MODE="sglang_uint32", MAX_JOBS="1").items():
        if os.environ.get(key) != value:
            raise ValueError(f"management detail requires {key}={value}")
    if not os.environ.get("LIFECYCLE_OUTPUT"):
        raise ValueError("management detail requires LIFECYCLE_OUTPUT")
    for key in ("LIFECYCLE_INSTRUMENT", "LIFECYCLE_NSYS", "FULL_FACTOR_PROFILE"):
        if os.environ.get(key, "0") != "0":
            raise ValueError(f"management detail requires {key}=0")
    path = os.environ.get("PATH", "")
    if path.split(os.pathsep)[0] != str(NINJA_BIN):
        os.environ["PATH"] = str(NINJA_BIN) + os.pathsep + path
    ninja = shutil.which("ninja")
    if ninja is None or Path(ninja).parent != NINJA_BIN:
        raise ValueError("cachem/bin Ninja is required")


def feature_contract(store, adapter, identity):
    switches = {name: getattr(store, name, False) for name in OFF_SWITCHES}
    switches["use_record_input_proof"] = getattr(adapter, "use_record_input_proof", False)
    if any(value is not False for value in switches.values()):
        raise ValueError(f"P3/P4, record_input_proof and topology_delta must remain off: {switches}")
    mode = identity.prefix_identity_mode()
    if mode != "sglang_uint32":
        raise ValueError(f"Imported identity mode differs from frozen P1 mode: {mode}")
    return dict(identity_mode=mode, **switches)


def bootstrap(argv):
    configure(argv)
    sys.path.insert(0, str(LEGACY))
    entry = importlib.import_module("launch_lazy_candidate_pressure")
    # Legacy bootstrap adds older helper paths; keep the new probes unambiguous.
    sys.path.insert(0, str(HERE))
    adapter = importlib.import_module("factor_reclaim_value").FactorReclaimValueAdapter
    identity = importlib.import_module("sglang.srt.mem_cache.convreplay_identity")
    feature_contract(entry.base.full.FullFactorCache, adapter, identity)
    management = importlib.import_module("management_detail_probe")
    management_probe = management.install(entry)
    if not callable(getattr(management, "current_capture_context", None)):
        raise ValueError("management_detail_probe must expose current_capture_context")
    identity_probe = importlib.import_module("identity_detail_probe").install(entry)
    original = entry.base.budget.accounting.memory_snapshot

    @functools.wraps(original)
    def snapshot(runtime):
        result = original(runtime)
        store = entry.base.full.STORE
        result["management_detail_contract"] = feature_contract(store, store.value_adapter, identity)
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry, management_probe, identity_probe


def main(entry):
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    try:
        load_plugins()
        run_server(prepare_server_args(entry.serving_argv))
    finally:
        try:
            entry.base.configured.reuse.save()
        finally:
            try:
                entry.base.budget.hooks.flush()
            finally:
                kill_process_tree(os.getpid(), include_parent=False)


if __name__ in ("__main__", "__mp_main__"):
    entry, management_probe, identity_probe = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        main(entry)
