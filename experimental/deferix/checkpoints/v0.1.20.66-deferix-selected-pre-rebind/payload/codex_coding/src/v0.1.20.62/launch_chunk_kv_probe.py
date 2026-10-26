"""Read-only host boundary diagnostics for chunked KV ownership."""

import json
import os
from pathlib import Path
import sys

import launch_quality_full_baseline as configured

hooks = configured.hooks
cache_class = hooks.UnifiedRadixCache


def snapshot(tree, req, stage):
    if not req.rid.startswith('life_chunk_'):
        return
    row = dict(stage=stage, rid=req.rid, cache_protected_len=req.cache_protected_len,
        prefix_indices_len=len(req.prefix_indices), extend_start=req.extend_range.start,
        extend_end=req.extend_range.end,
        mamba_slot=None if req.mamba_pool_idx is None else int(req.mamba_pool_idx.item()),
        available=tree.token_to_kv_pool_allocator.available_size(),
        output_tokens=len(req.output_ids))
    path = Path(os.environ['LIFECYCLE_OUTPUT']) / f'chunk_kv_rank{hooks.rank()}.jsonl'
    with path.open('a') as stream:
        stream.write(json.dumps(row) + '\n')


def wrap(name):
    original = getattr(cache_class, name)

    def call(tree, req, *args, **kwargs):
        snapshot(tree, req, name + ':before')
        result = original(tree, req, *args, **kwargs)
        snapshot(tree, req, name + ':after')
        return result

    setattr(cache_class, name, call)


wrap('cache_unfinished_req')
wrap('cache_finished_req')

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
