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
    parser.add_argument("--factor-record-facts-cache", choices=("on", "off"))
    parser.add_argument("--factor-reclaim-group-reuse", choices=("on", "off"))
    parser.add_argument("--tp-main-cpus", type=int, nargs=4)
    options, remaining = parser.parse_known_args(sys.argv[1:])
    base, serving_argv = bootstrap(remaining)
    if options.tp_main_cpus is not None:
        import tp_main_cpu_placement

        tp_main_cpu_placement.install(base.budget.hooks, options.tp_main_cpus,
                                     os.environ["DEFERIX_CPU_PLACEMENT_DIR"])
    if options.factor_record_facts_cache is not None:
        import tree_factor_facts

        tree_factor_facts.use_record_fact_cache = options.factor_record_facts_cache == "on"
    if options.factor_coverage_summary is not None:
        from factor_reclaim_value import FactorReclaimValueAdapter

        FactorReclaimValueAdapter.use_coverage_summary = options.factor_coverage_summary == "on"
    if options.factor_tree_facts == "off":
        base.full.FullFactorCache.valuation_facts = lambda self: None
    if options.factor_management_candidate:
        import factor_management_candidate

        factor_management_candidate.install(base)
    if options.factor_reclaim_group_reuse is not None:
        import reclaim_group_reuse_install

        reclaim_group_reuse_install.install(base, options.factor_reclaim_group_reuse == "on")
    if os.environ.get("DEFERIX_FOCUSED_TAIL_DIR"):
        import focused_tail_observer

        observer = focused_tail_observer.install(base)
        if os.environ.get("DEFERIX_FACTOR_MANAGEMENT_DETAIL", "1") == "1":
            import factor_management_observer

            factor_management_observer.install(base, observer)
        if os.environ.get("DEFERIX_FACTOR_MANAGEMENT_COUNTS") == "1":
            import factor_management_counts

            factor_management_counts.install(base, observer)
        if os.environ.get("DEFERIX_CPU_INPUT_CAPTURE_RID"):
            import snapshot_cpu_capture

            snapshot_cpu_capture.install(observer, observer.directory / "cpu_inputs",
                os.environ["DEFERIX_CPU_INPUT_CAPTURE_RID"])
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
