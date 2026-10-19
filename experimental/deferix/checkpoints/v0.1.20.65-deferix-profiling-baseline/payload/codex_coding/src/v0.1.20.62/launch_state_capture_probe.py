"""Opt-in targeted State capture diagnosis over the frozen SPC dynamic chain."""

import argparse
import sys

import launch_spc_dynamic_cap as dynamic


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--state-capture-probe", choices=("off", "targeted"), default="off")
    options, remaining = parser.parse_known_args(argv)
    if options.state_capture_probe == "targeted":
        check = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        check.add_argument("--convreplay-state-capture", default="exact")
        check.add_argument("--spc-local-state-cap", type=int, default=4)
        check.add_argument("--candidate-maintenance")
        contract, _ = check.parse_known_args(remaining)
        if (contract.convreplay_state_capture != "exact" or contract.spc_local_state_cap not in (4, 272)
                or contract.candidate_maintenance != "spc"):
            parser.error("targeted requires exact capture, local4/local272 and --candidate-maintenance spc")
    base = dynamic.bootstrap(remaining)
    from state_capture_probe import install
    install(base, options.state_capture_probe, argv=argv)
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
