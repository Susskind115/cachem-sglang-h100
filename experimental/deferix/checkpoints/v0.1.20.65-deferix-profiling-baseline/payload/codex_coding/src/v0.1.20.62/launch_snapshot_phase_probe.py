"""Use the unchanged lazy-pressure CLI/environment; add snapshot-only clocks.

LIFECYCLE_OUTPUT receives snapshot_phases_rankN.jsonl on control_stop/flush.
No host spans, NVTX/nsys, worker clocks, CUDA clocks or synchronization enabled.
"""

import argparse
import os
import sys


def configure(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--convreplay-full-factor-shared-budget", type=int)
    parser.add_argument("--convreplay-state-capture")
    parser.add_argument("--candidate-maintenance")
    parser.add_argument("--factor-reclaim-context")
    parser.add_argument("--linear-state-prior")
    parser.add_argument("--linear-state-prior-strength", type=float, default=2.0)
    parser.add_argument("--planner-execution", default="async")
    args, _ = parser.parse_known_args(argv)
    expected = dict(convreplay_full_factor_shared_budget=272,
                    convreplay_state_capture="leftsnap", candidate_maintenance="lazy",
                    factor_reclaim_context="reuse_candidates_eligible",
                    linear_state_prior="tail", linear_state_prior_strength=2.0,
                    planner_execution="async")
    if vars(args) != expected:
        raise ValueError(f"snapshot probe requires the active baseline: {expected}")
    for name, value in (("FACTOR_MEMORY_METHOD", "full_factor"),
                        ("FULL_FACTOR_STATE_PLANNER", "linear_hull"),
                        ("FULL_FACTOR_RECLAIM_MODE", "tree")):
        if os.environ.get(name) != value:
            raise ValueError(f"snapshot probe requires {name}={value}")
    if not os.environ.get("LIFECYCLE_OUTPUT"):
        raise ValueError("snapshot probe requires LIFECYCLE_OUTPUT")
    os.environ.update(LIFECYCLE_INSTRUMENT="0", LIFECYCLE_NSYS="0")


configure(sys.argv[1:])
import launch_lazy_candidate_pressure as entry
from snapshot_phase_probe import install

probe = install(entry)


def main():
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(entry.serving_argv))
    finally:
        try:
            entry.base.configured.reuse.save()
        finally:
            entry.base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
