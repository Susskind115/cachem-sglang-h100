"""Same Full Factor policy with rank-zero host diagnostic capture only."""

import os
import sys
import functools

import launch_toolmind_paged_full as base
from factor_zero_capture import install

if not base.IS_FULL or os.environ.get("FULL_FACTOR_RECLAIM_MODE") != "cost":
    raise ValueError("Zero diagnosis requires the unchanged cost-reclaim Full mode")
install(base.full.FullFactorCache, defer_reports=True)

original_request = base.budget.hooks.Req.init_next_round_input


@functools.wraps(original_request)
def request(req, *args, **kwargs):
    if (req.sampling_params.custom_params or {}).get("lifecycle_control") == "stop":
        base.full.STORE._zero_capture.dump_enabled = True
    return original_request(req, *args, **kwargs)


base.budget.hooks.Req.init_next_round_input = request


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
