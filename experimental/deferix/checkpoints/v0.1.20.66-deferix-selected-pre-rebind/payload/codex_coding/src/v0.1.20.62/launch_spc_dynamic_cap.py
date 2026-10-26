"""Opt-in, process-local dynamic K caps over the existing SPC launch chain."""

import argparse
import sys

import launch_spc_backpointer as backpointer
import launch_spc_relax_linear as linear


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--spc-dynamic-cap", choices=("off", "ema"), default="off")
    options, remaining = parser.parse_known_args(argv)
    check = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    check.add_argument("--spc-linear-implementation", default="reference")
    check.add_argument("--candidate-maintenance")
    implementation, _ = check.parse_known_args(remaining)
    mode, _ = linear.parse_experiment(remaining)
    contract = dict(mode=options.spc_dynamic_cap, cost=mode.spc_cost_mode,
                    cap=mode.spc_local_state_cap,
                    implementation=implementation.spc_linear_implementation)
    if options.spc_dynamic_cap == "ema":
        if (mode.spc_cost_mode != "linear" or mode.spc_local_state_cap != 272
                or implementation.spc_linear_implementation != "backpointer"
                or implementation.candidate_maintenance != "spc"):
            parser.error("ema requires linear/backpointer/local272 and --candidate-maintenance spc")

    from spc_dynamic_cap_online import install
    original_install = linear.install

    def install_dynamic(base, local_options, **kwargs):
        return install(base, options.spc_dynamic_cap, contract=contract,
                       install_linear=lambda: original_install(base, local_options, **kwargs))

    # The backpointer bootstrap selects the builder before linear.install runs.
    # Install control inside the unchanged relax observe/build timing wrappers.
    linear.install = install_dynamic
    try:
        return backpointer.bootstrap(remaining)
    finally:
        linear.install = original_install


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
