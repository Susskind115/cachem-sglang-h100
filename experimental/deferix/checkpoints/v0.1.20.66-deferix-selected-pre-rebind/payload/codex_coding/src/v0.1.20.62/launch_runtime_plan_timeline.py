"""Matched diagnostic clocks over plain/reused plans with cached coverage."""

import multiprocessing as mp
import os
import sys

from factor_timeline_events import emit, flush

emit("runtime_timeline_launcher_enter", process_name=mp.current_process().name)
import launch_runtime_plan_reuse as plans
import launch_factor_timeline as trace

trace.annotate(trace.hooks.ConvReplayOnlinePlanner, "_build_unified_plan", "runtime_plan_build")
trace.annotate(trace.hooks.ConvReplayOnlinePlanner, "accept_async", "runtime_plan_accept")
trace.annotate(trace.hooks.Runtime, "_apply_online_envelope", "runtime_plan_apply")

original_finish_gpu = trace.finish_gpu


def finish_gpu():
    if trace.GPU:
        trace.torch.cuda.synchronize()
        forwards = [row for row in trace.GPU if row[0] == "model_forward"]
        for previous, current in zip(forwards, forwards[1:]):
            emit("gpu_gap", rank=0, previous_id=previous[1], id=current[1],
                 previous_rids=previous[2], rids=current[2],
                 elapsed_ms=previous[4].elapsed_time(current[3]),
                 definition="Stream interval between sampled forward events; only adjacent actual batches may be compared")
    original_finish_gpu()


trace.finish_gpu = finish_gpu

# Flush a process's business events before it sends the final control response;
# the client may terminate the service immediately after receiving that response.
from sglang.srt.managers import detokenizer_manager as detok

original_sock_send = detok.sock_send


def sock_send(socket, obj, *args, **kwargs):
    ids = getattr(obj, "rids", ()) or ()
    if "control_stop" in ids:
        flush()
    return original_sock_send(socket, obj, *args, **kwargs)


detok.sock_send = sock_send


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        plans.save()
        trace.hooks.flush()
        flush()
        kill_process_tree(os.getpid(), include_parent=False)
