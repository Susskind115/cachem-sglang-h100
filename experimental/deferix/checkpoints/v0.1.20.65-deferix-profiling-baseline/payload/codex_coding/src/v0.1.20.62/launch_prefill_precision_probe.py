"""Diagnostic-only first-layer checkpoints; do not use its latencies."""

import argparse
import os
from pathlib import Path
import sys

def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--batch-probe-case", required=True)
    parser.add_argument("--precision-fp32-allreduce", action="store_true")
    parser.add_argument("--precision-fixed-allreduce", action="store_true")
    options, remaining = parser.parse_known_args(argv)
    import launch_reclaim_strategy_confirmation as serving
    base, remaining = serving.bootstrap(remaining)
    import prefill_precision_probe as probe
    probe.install(base, options.batch_probe_case, Path(os.environ["LIFECYCLE_OUTPUT"]),
                  options.precision_fp32_allreduce, options.precision_fixed_allreduce)
    return base, remaining

if __name__ in ("__main__", "__mp_main__"):
    base, argv = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree
        load_plugins()
        try:
            run_server(prepare_server_args(argv))
        finally:
            base.configured.reuse.save()
            base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
