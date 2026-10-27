"""Tree-owned Factor intervals over the existing shared pool and graph launch."""

import os
import sys

import launch_toolmind_paged_full as base

if not base.IS_FULL or os.environ.get("FULL_FACTOR_RECLAIM_MODE") != "tree":
    raise ValueError("Tree Factor launcher requires the tree policy")


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        base.configured.reuse.save()
        base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
