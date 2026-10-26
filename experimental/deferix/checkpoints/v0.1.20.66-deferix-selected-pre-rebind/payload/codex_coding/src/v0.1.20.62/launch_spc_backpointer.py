"""Isolated State-DP path representation switch, with original timing wrappers."""

import argparse
import functools
import sys

import launch_spc_relax_linear as linear


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--spc-linear-implementation", choices=("reference", "fast", "backpointer"),
                        default="reference")
    options, remaining = parser.parse_known_args(argv)
    mode, _ = linear.parse_experiment(remaining)
    implementation = options.spc_linear_implementation
    if implementation != "reference":
        if mode.spc_cost_mode != "linear":
            parser.error("optimized implementation requires linear cost mode")
        if implementation == "fast":
            from spc_linear_fast import build_fast_family_options as build
        else:
            from spc_linear_backpointer import build_backpointer_family_options as build
        linear.build_linear_family_options = build
    base = linear.bootstrap(remaining)
    owner = base.base.budget.hooks.Runtime
    original = owner.__init__

    @functools.wraps(original)
    def initialize(runtime, *args, **kwargs):
        original(runtime, *args, **kwargs)
        runtime._online_planner._spc_relax_stats["linear_implementation"] = implementation

    owner.__init__ = initialize
    return base


if __name__ in ("__main__", "__mp_main__"):
    base = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        import os
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(base.serving_argv))
        finally:
            base.base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
