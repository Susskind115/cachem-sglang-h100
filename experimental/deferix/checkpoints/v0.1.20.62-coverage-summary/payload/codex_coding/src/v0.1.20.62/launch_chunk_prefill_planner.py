"""Opt-in chunked prefill valuation over the runtime-plan reuse launcher."""

import os
import sys

PREFILL_COST_PATH = os.environ["PREFILL_CHUNK_COST"]

import launch_runtime_plan_reuse as reuse
from chunk_prefill_planner import worker

base = reuse.base
base.async_module._worker = worker


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        reuse.save()
        base.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
