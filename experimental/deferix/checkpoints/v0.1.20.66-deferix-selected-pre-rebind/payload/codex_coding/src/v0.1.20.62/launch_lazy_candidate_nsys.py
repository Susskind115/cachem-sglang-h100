"""Diagnostic-only eager/lazy candidate switch on the same 8K contract."""

import argparse
import os
import sys

parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
parser.add_argument("--candidate-maintenance", choices=("eager", "lazy"), required=True)
options, remaining = parser.parse_known_args(sys.argv[1:])
original_argv = sys.argv[:]
sys.argv[1:] = remaining

import launch_capacity65536_8k_replay as entry
sys.argv[:] = original_argv
from tree_factor_cache import TreeFullFactorCache
from full_factor_paged_cache import PagedFullFactorCache

if options.candidate_maintenance == "eager":
    def eager_prepare(store, requests):
        store._drain()
        store._maintain_candidates()
        return PagedFullFactorCache.prepare(store, requests)

    TreeFullFactorCache.prepare = eager_prepare

import focused_tail_observer

focused_tail_observer._TP_PHASES = focused_tail_observer._TP_PHASES | {"maintain_candidates"}
observer = focused_tail_observer.install(entry.base)

if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(entry.serving_argv))
    finally:
        focused_tail_observer.flush()
        entry.base.configured.reuse.save()
        entry.base.budget.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
