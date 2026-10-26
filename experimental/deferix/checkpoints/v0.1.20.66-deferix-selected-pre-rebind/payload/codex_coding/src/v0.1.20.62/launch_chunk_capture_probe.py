"""Record chunk publication evidence without changing capture or routing."""

import json
import os
from pathlib import Path
import sys

import launch_runtime_plan_reuse as configured

base = configured.base
store_class = base.full.FullFactorCache
original_publish = store_class.publish

if os.environ.get('CHUNK_CAPTURE_ONLY') == '1':
    # Isolate capture continuity from the separately bounded cost calibration.
    base.hooks.Runtime._observe_online_request = lambda self, *args, **kwargs: None


def publish(store, tree, req, tokens):
    pending = store.pending.get(req.rid)
    result = original_publish(store, tree, req, tokens)
    if pending is not None and req.rid.startswith('life_chunk_'):
        row = dict(rid=req.rid, endpoint=len(pending.tokens), group=pending.group,
            generation=pending.generation, valid=pending.valid,
            origin_tokens=len(req.origin_input_ids), slot_count=len(pending.slots),
            mapping_capacity=store.slots.numel(), continuations=list(store.continuations),
            prefix_slots=pending.slots[:8], tail_slots=pending.slots[-8:],
            used_tokens=store.capacity-len(store.free),
            refs_sum=sum(store.refs), record_slots_sum=sum(len(r.slots) for r in store.records.values()),
            skipped_unbacked_prefix=store.stats['skipped_unbacked_prefix'])
        path = Path(os.environ['LIFECYCLE_OUTPUT']) / f'chunk_capture_rank{base.hooks.rank()}.jsonl'
        with path.open('a') as stream:
            stream.write(json.dumps(row) + '\n')
    return result


store_class.publish = publish

if __name__ == '__main__':
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        base.save()
        base.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
