"""Experimental constructor-only tail switch; imported by spawned serving workers."""

import argparse
import functools
import os
import sys


def parse_experiment(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--factor-tail-reclaim", choices=("off", "on"), required=True)
    args, remaining = parser.parse_known_args(argv)
    return args.factor_tail_reclaim == "on", remaining


def install(cache_class, enabled):
    old_init, old_clear = cache_class.__init__, cache_class.clear
    old_reclaim, old_report = cache_class.reclaim_record, cache_class.report

    @functools.wraps(old_init)
    def initialize(store, *args, **kwargs):
        kwargs.update(reclaim_selection="sequential", tail_reclaim=enabled)
        old_init(store, *args, **kwargs)
        store._tail_trace, store._tail_dropped = [], 0

    @functools.wraps(old_clear)
    def clear(store):
        result = old_clear(store)
        store._tail_trace, store._tail_dropped = [], 0
        return result

    @functools.wraps(old_reclaim)
    def reclaim(store, record, required_pages):
        action = store._selected_action
        parent = record.node.parent
        row = dict(group=record.group, node_id=record.node_id,
                   prefix_identity=record.ref.stop.prefix_hash,
                   before_start=record.span_start, before_stop=record.span_stop,
                   tree_parent_id=parent.id if parent is not None else None,
                   required_pages=required_pages,
                   keep_tokens=action.keep_tokens if action else 0,
                   expected_pages=action.expected_pages if action else None,
                   loss_ms=action.loss_ms if action else None)
        before = store.pool.available_pages
        result = old_reclaim(store, record, required_pages)
        row["freed_pages"] = store.pool.available_pages - before
        row["action"] = "trim" if row["keep_tokens"] > 0 else "whole"
        # keep_tokens is an absolute endpoint; cold trace spans precede the action.
        row["trim_start"] = row["keep_tokens"] if row["action"] == "trim" else row["before_start"]
        row["trim_stop"] = row["before_stop"]
        receipt = getattr(store, "tail_reclaim_last_trim", None)
        row["trim_receipt"] = dict(receipt) if row["action"] == "trim" and receipt is not None else None
        row["after_tree_parent_id"] = record.node.parent.id if record.node.parent is not None else None
        if len(store._tail_trace) < 256:
            store._tail_trace.append(row)
        else:
            store._tail_dropped += 1
        return result

    @functools.wraps(old_report)
    def report(store):
        result = old_report(store)
        result["tail_reclaim_trace"] = dict(rows=store._tail_trace, dropped=store._tail_dropped)
        return result

    cache_class.__init__, cache_class.clear = initialize, clear
    cache_class.reclaim_record, cache_class.report = reclaim, report


def bootstrap(argv):
    enabled, remaining = parse_experiment(argv)
    # Leave sys.argv intact: spawn re-executes this module and needs the switch.
    import launch_cold_tail_factor as existing

    install(existing.cache_class, enabled)
    return existing.base, remaining


if __name__ in ("__main__", "__mp_main__"):
    base, serving_argv = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(serving_argv))
        finally:
            base.configured.reuse.save()
            base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
