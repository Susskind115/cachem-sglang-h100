"""Compare uncached and event-invalidated coverage on the same tree lifecycle."""

import os
import sys

import launch_factor_aware_planner as base

MODE = os.environ["FACTOR_COVERAGE_MODE"]
if MODE == "cached":
    from factor_coverage_view import IncrementalCoverageIndex
    base.CoverageIndex = IncrementalCoverageIndex
elif MODE != "indexed":
    raise ValueError(MODE)

original_save = base.save


def save():
    store = base.full.STORE
    if store is not None:
        index = store.coverage_index
        base.STATS["coverage_mode"] = MODE
        base.STATS["coverage_view"] = index.report() if hasattr(index, "report") else {}
    original_save()


base.save = save


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        save()
        base.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
