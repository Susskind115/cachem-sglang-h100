"""Frozen AR32 bootstrap with optional management diagnostics and candidate."""

import argparse
import os
import sys

from launch_reclaim_strategy_confirmation import bootstrap


if __name__ in ("__main__", "__mp_main__"):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--factor-management-candidate", action="store_true")
    parser.add_argument("--factor-tree-facts", choices=("on", "off"))
    parser.add_argument("--factor-coverage-summary", choices=("on", "off"))
    options, remaining = parser.parse_known_args(sys.argv[1:])
    base, serving_argv = bootstrap(remaining)
    if options.factor_coverage_summary is not None:
        from factor_reclaim_value import FactorReclaimValueAdapter

        FactorReclaimValueAdapter.use_coverage_summary = options.factor_coverage_summary == "on"
    if options.factor_tree_facts == "off":
        base.full.FullFactorCache.valuation_facts = lambda self: None
    if options.factor_management_candidate:
        import factor_management_candidate

        factor_management_candidate.install(base)
    if os.environ.get("DEFERIX_FOCUSED_TAIL_DIR"):
        import focused_tail_observer
        import factor_management_observer

        observer = focused_tail_observer.install(base)
        factor_management_observer.install(base, observer)
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(serving_argv))
        finally:
            base.configured.reuse.save()
            base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
