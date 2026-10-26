"""TP4 actual chunk-forward calibration; planning disabled only in this probe."""

import json
import os
from pathlib import Path
import sys

import torch
import launch_quality_full_baseline as base

hooks = base.hooks
hooks.Runtime._observe_online_request = lambda self, *args, **kwargs: None
original_restore = hooks.Runtime.restore
original_forward = hooks.ModelRunner.forward


def measured(batch):
    return any(str(r).startswith('calib_') for r in (getattr(batch, 'rids', None) or []))


def restore(runtime, batch):
    if not measured(batch):
        return original_restore(runtime, batch)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = original_restore(runtime, batch)
    end.record()
    batch._chunk_cost_restore_events = start, end
    return result


def forward(runner, batch, *args, **kwargs):
    if not measured(batch):
        return original_forward(runner, batch, *args, **kwargs)
    row = dict(rids=list(batch.rids), batch=int(batch.batch_size),
               prefix_tokens=list(batch.extend_prefix_lens_cpu),
               active_tokens=list(batch.extend_seq_lens_cpu))
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = original_forward(runner, batch, *args, **kwargs)
    end.record()
    end.synchronize()
    pair = getattr(batch, '_chunk_cost_restore_events', None)
    restore_ms = pair[0].elapsed_time(pair[1]) if pair else 0.0
    total = start.elapsed_time(end)
    graph = bool(result.can_run_graph)
    row.update(total_ms=total, restore_ms=restore_ms, cost_ms=total - restore_ms,
               mode='graph' if graph else 'eager',
               bucket=int(runner.prefill_cuda_graph_runner.last_replay_num_tokens) if graph else 0,
               rank=hooks.rank())
    with (Path(os.environ['LIFECYCLE_OUTPUT']) / f'forward_rank{hooks.rank()}.jsonl').open('a') as stream:
        stream.write(json.dumps(row) + '\n')
    return result


hooks.Runtime.restore = restore
hooks.ModelRunner.forward = forward

if __name__ == '__main__':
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
