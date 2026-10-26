"""External profiling hooks on the committed P0-P3 engine baseline."""

import functools
import os
import sys
import time

import torch
import launch_gdn_graph_probe
import launch_ab_breakdown_server as trace_context
from sglang.srt.mem_cache.replayssm_convreplay_runtime import ReplaySSMConvReplayRuntimeManager as Runtime
from sglang.srt.model_executor.gdn_prefill_graph import GDNPrefillGraphMetadata
from sglang.srt.layers.attention.flashinfer_backend import FlashInferAttnBackend
from sglang.srt.model_executor.convreplay_transfer_graph import ConvReplayTransferGraph
from sglang.srt.layers.logits_processor import LogitsProcessor

prepare_original=Runtime.prepare_natural_route


def prepare(runtime,request,**kwargs):
    custom=request.sampling_params.custom_params or {}
    if "probe_transfer" in custom:
        pool=runtime.materialized_state_pool
        if not hasattr(pool,"_probe_saved_transfer"):
            pool._probe_saved_transfer=pool.transfer_graph
        assert pool._probe_saved_transfer is not None
        pool.transfer_graph=pool._probe_saved_transfer if custom["probe_transfer"] else None
    return prepare_original(runtime,request,**kwargs)


Runtime.prepare_natural_route=prepare


def annotate(cls,method,name):
    original=getattr(cls,method)
    @functools.wraps(original)
    def wrapped(*args,**kwargs):
        if trace_context.ACTIVE.get() is None:
            return original(*args,**kwargs)
        clock=trace_context.CLOCK.get()
        if clock is not None:
            wall,cpu=time.perf_counter_ns(),time.thread_time_ns()
            try:
                return original(*args,**kwargs)
            finally:
                clock.setdefault("p0p3_sections",[]).append(dict(name=name,wall_ms=(time.perf_counter_ns()-wall)/1e6,
                                                               cpu_ms=(time.thread_time_ns()-cpu)/1e6))
        with torch.cuda.nvtx.range(name):
            return original(*args,**kwargs)
    setattr(cls,method,wrapped)


annotate(GDNPrefillGraphMetadata,"fill","P0P3/GDN_METADATA")
annotate(FlashInferAttnBackend,"init_forward_metadata_out_graph","P0P3/FA_PLAN")
annotate(ConvReplayTransferGraph,"copy","P0P3/STATE_COPY")
annotate(LogitsProcessor,"_get_logits","P0P3/LM_HEAD")
annotate(LogitsProcessor,"_get_fp32_lm_head_weight","P0P3/HEAD_WEIGHT")


if __name__=="__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree
    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(),include_parent=False)
