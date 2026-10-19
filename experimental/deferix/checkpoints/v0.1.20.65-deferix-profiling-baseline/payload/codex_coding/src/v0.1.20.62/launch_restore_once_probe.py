"""Observe restore instructions at each real forward; no routing changes."""

import json
import os
from pathlib import Path
import sys

import launch_chunk_prefill_planner as configured

base = configured.base
original = base.full.FullFactorCache.restore


def restore(store, batch, readers):
    rids = batch.rids or []
    if any(rid.startswith('life_once_') for rid in rids):
        slots = store.runtime._restore_slots(batch).tolist()
        row = dict(rids=rids,prefix=batch.extend_prefix_lens_cpu,
            active=batch.extend_seq_lens_cpu,slots=slots,
            endpoints=batch.convreplay_restore_endpoints,
            groups=batch.convreplay_restore_groups,
            lease_present=[rid in store.leases for rid in rids])
        with (Path(os.environ['LIFECYCLE_OUTPUT'])/f'restore_forward_rank{base.hooks.rank()}.jsonl').open('a') as stream:
            stream.write(json.dumps(row)+'\n')
    return original(store,batch,readers)


base.full.FullFactorCache.restore=restore

if __name__=='__main__':
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        configured.reuse.save()
        base.hooks.flush()
        kill_process_tree(os.getpid(),include_parent=False)
