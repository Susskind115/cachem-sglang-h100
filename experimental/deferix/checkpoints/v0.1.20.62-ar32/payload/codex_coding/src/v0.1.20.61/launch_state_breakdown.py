"""State-only diagnostics with the same detailed common hooks as full Factor."""

import os
import sys

import launch_online_lifecycle as hooks
from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager as Runtime
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
from sglang.srt.mem_cache.convreplay_async_planner import AsyncABWorker
from sglang.srt.distributed.parallel_state import GroupCoordinator
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.model_executor.convreplay_transfer_graph import ConvReplayTransferGraph

hooks.annotate(Runtime, "_apply_online_envelope", "plan_apply")
hooks.annotate(ConvReplayOnlinePlanner, "accept_async", "plan_accept")
hooks.annotate(GroupCoordinator, "broadcast_object", "tp_object_broadcast")
hooks.annotate(AsyncABWorker, "advance", "worker_poll")
hooks.annotate(AsyncABWorker, "submit", "worker_submit")
hooks.annotate(LogitsProcessor, "_get_fp32_lm_head_weight", "head_weight")
hooks.annotate(ConvReplayTransferGraph, "copy", "state_transfer")

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
