"""Launch either engine with identical host-only prefix telemetry."""

import logging
import os
import sys

from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache


def install():
    original_match = UnifiedRadixCache.match_prefix
    original_extend = ScheduleBatch.prepare_for_extend
    logger = logging.getLogger("quality_comb_observation")

    def match(cache, params):
        result = original_match(cache, params)
        req = params.req
        if req is not None and str(req.rid).startswith("qc_"):
            req._qc_full_kv_match = int(result.full_kv_hit_length)
        return result

    def extend(batch):
        pending = []
        for req in batch.reqs:
            if str(req.rid).startswith("qc_") and not getattr(req, "_qc_recorded", False):
                pending.append((req, getattr(req, "_qc_full_kv_match", None),
                                len(req.prefix_indices)))
        result = original_extend(batch)
        for req, matched, recurrent in pending:
            req._qc_recorded = True
            logger.info("QC_STRUCT rid=%s x=%s c=%d prompt=%d", req.rid,
                        matched, recurrent, len(req.origin_input_ids))
        return result

    UnifiedRadixCache.match_prefix = match
    ScheduleBatch.prepare_for_extend = extend


# Spawned scheduler processes execute this module before their target function.
install()

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        kill_process_tree(os.getpid(), include_parent=False)
