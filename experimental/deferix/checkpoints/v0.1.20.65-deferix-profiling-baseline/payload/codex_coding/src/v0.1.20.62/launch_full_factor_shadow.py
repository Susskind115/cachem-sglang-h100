"""Keep AB active; optionally evaluate frozen jobs in an isolated CPU worker."""

import argparse
import os
import sys

parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--state-planner-shadow", choices=("off", "compare"), default="off")
parser.add_argument("--state-planner-shadow-dir")
parser.add_argument("--state-planner-shadow-solver", choices=("a_only", "state_dp", "grid_replace", "bucket_fast", "linear_hull"), default="a_only")
options, remaining = parser.parse_known_args(sys.argv[1:])
if options.state_planner_shadow == "compare" and not options.state_planner_shadow_dir:
    parser.error("compare requires --state-planner-shadow-dir")

original_argv = sys.argv
try:
    sys.argv = [sys.argv[0], *remaining]
    import launch_lazy_candidate_pressure as serving
finally:
    sys.argv = original_argv

if options.state_planner_shadow == "compare":
    if not serving.full or serving.options.candidate_maintenance != "lazy":
        raise ValueError("Shadow validation requires the accepted lazy Full Factor configuration")
    from install_full_factor_shadow import install
    install(options.state_planner_shadow_dir, serving.base.budget.hooks,
            candidate_solver=options.state_planner_shadow_solver)

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(serving.serving_argv))
    finally:
        if serving.full:
            serving.base.configured.reuse.save()
        serving.base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
