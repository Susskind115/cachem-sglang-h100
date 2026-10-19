"""Reuse fixed-layout and thread-clock probes with GDN eligibility telemetry."""

import json
import logging
import os
from pathlib import Path
import sys

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"codex_coding/src/v0.1.20.60"))
from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
online_observe = ConvReplayOnlinePlanner.observe
import launch_ab_breakdown_server
if os.environ.get("GDN_PROBE_ONLINE")=="1":
    ConvReplayOnlinePlanner.observe = online_observe
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.model_executor.gdn_prefill_graph import gdn_graph_ineligible_reason

original=ModelRunner.forward
LOG=logging.getLogger("gdn_graph_probe")


def forward(runner,batch,*args,**kwargs):
    if os.environ.get("GDN_PROBE_TRANSFER")=="off":
        manager=getattr(runner,"_convreplay_runtime_manager",None)
        if manager is not None and manager.materialized_state_pool is not None:
            manager.materialized_state_pool.transfer_graph=None
    result=original(runner,batch,*args,**kwargs)
    rids=getattr(batch,"rids",None) or []
    if rids and any(r.startswith(("qc_clock_","qc_measure_","qc_prep_","qc_online_")) for r in rids):
        graph_runner=runner.prefill_cuda_graph_runner
        enabled=getattr(graph_runner,"enable_prefill_gdn_graph",False)
        reason=gdn_graph_ineligible_reason(batch,graph_runner.gdn_graph_max_requests,
            allow_state_capture=getattr(graph_runner,"enable_prefill_state_capture_graph",False),
            allow_convreplay_state_capture=graph_runner.buffer_registry.has_slot("convreplay_state_capture_queue_valid"),
            allow_convreplay_install=bool(runner.attn_backend.linear_attn_backend.convreplay_install_graph_states)) if enabled else "disabled"
        data=dict(enabled=enabled,reason=reason,graph=bool(result.can_run_graph),
                  queue_used=batch.convreplay_state_capture_queue_used,
                  capture_source=batch.convreplay_capture_source,
                  stats=getattr(graph_runner,"gdn_graph_stats",{}))
        LOG.info("GDN_PROBE rids=%s data=%s",rids,json.dumps(data))
    return result


ModelRunner.forward=forward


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
