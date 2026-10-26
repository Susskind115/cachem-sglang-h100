"""Optional post-forward State snapshots, copied to CPU only after the probe."""

import functools
import logging
import os
from pathlib import Path
import sys

import torch

import launch_ingress_probe as entry
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.model_executor.model_runner import ModelRunner

SNAPSHOTS = {}
LOG = logging.getLogger("overlap_probe")
original_snapshot = entry.full.hooks.snapshot


def snapshot(runtime):
    result = original_snapshot(runtime)
    args = runtime.model_runner.server_args
    result["overlap_mode"] = dict(
        enabled=not args.disable_overlap_schedule,
        bounded_ingress=args.enable_convreplay_ingress_overlap)
    return result


entry.full.hooks.snapshot = snapshot

if os.environ.get("OVERLAP_CAPTURE_STATES") == "1":
    original_forward = ModelRunner.forward

    @functools.wraps(original_forward)
    def forward(model, batch, *args, **kwargs):
        rids = entry.full.hooks.rids_of(batch)
        selected = bool(rids and any(r.startswith("life_") for r in rids))
        if selected:
            LOG.info("OVERLAP_PROBE_FORWARD_STARTED rids=%s", rids)
        result = original_forward(model, batch, *args, **kwargs)
        if selected:
            runtime = model._get_convreplay_runtime_manager()
            slots = runtime._restore_slots(batch)
            cache = model.req_to_token_pool.mamba_pool.mamba_cache
            temporal = cache.temporal.index_select(1, slots)
            conv = cache.conv[0].index_select(1, slots)
            for row, rid in enumerate(rids):
                SNAPSHOTS[rid] = (temporal[:, row], conv[:, row])
        return result

    ModelRunner.forward = forward
    original_prepare = Req.init_next_round_input

    @functools.wraps(original_prepare)
    def prepare(req, *args, **kwargs):
        custom = req.sampling_params.custom_params or {}
        if custom.get("lifecycle_control") == "stop" and SNAPSHOTS:
            target = Path(os.environ["LIFECYCLE_OUTPUT"]) / f"probe_states_rank{entry.full.hooks.rank()}.pt"
            torch.save({rid: tuple(t.cpu() for t in tensors) for rid, tensors in SNAPSHOTS.items()}, target)
            SNAPSHOTS.clear()
        return original_prepare(req, *args, **kwargs)

    Req.init_next_round_input = prepare


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        entry.flush()
        entry.full.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
