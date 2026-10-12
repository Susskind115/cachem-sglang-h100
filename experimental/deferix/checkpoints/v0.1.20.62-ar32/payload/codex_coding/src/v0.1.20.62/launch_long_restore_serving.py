"""Switch only the experimental full-Factor direct restore implementation."""

import os
import sys

import launch_quality_full_baseline as accounting
import token_restore_probe

MODE = os.environ.get("LONG_RESTORE_MODE", "segmented256")
if MODE not in ("segmented256", "bucket8192"):
    raise ValueError(MODE)
if MODE == "bucket8192":
    from long_token_restore import LongTokenRestoreLibrary

    class ServingLongLibrary(LongTokenRestoreLibrary):
        def __init__(self, pool, weights, bias, max_tokens=4096):
            super().__init__(pool, weights, bias, max_tokens=8192)

    token_restore_probe.TokenRestoreLibrary = ServingLongLibrary

original_snapshot = accounting.accounting.memory_snapshot


def snapshot(runtime):
    result = original_snapshot(runtime)
    library = accounting.accounting.full.STORE.direct_library
    result["long_restore"] = dict(mode=MODE, graph_lengths=sorted(library.graphs),
                                 graph_count=len(library.graphs), max_tokens=library.slots.numel())
    return result


accounting.accounting.memory_snapshot = snapshot


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        accounting.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
