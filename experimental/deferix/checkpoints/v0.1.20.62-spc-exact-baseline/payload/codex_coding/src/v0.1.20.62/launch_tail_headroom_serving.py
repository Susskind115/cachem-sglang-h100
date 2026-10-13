"""Constructor-only fixed headroom; the same bootstrap runs in spawned workers."""

import argparse
import functools
import os
import sys

import launch_tail_reclaim_serving as tail


def parse_experiment(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--factor-tail-headroom", type=int, choices=(0, 8), required=True)
    args, remaining = parser.parse_known_args(argv)
    return args.factor_tail_headroom, remaining


def install(cache_class, headroom):
    if type(headroom) is not int or headroom not in (0, 8):
        raise ValueError("Headroom must be 0 or 8")
    installed = cache_class.__dict__.get("_headroom_harness_installed")
    if installed is not None:
        if installed != headroom:
            raise ValueError("Cannot change an installed lane")
        return
    # Install the existing bounded trace exactly once, then inject only the ctor.
    tail.install(cache_class, True)
    old_init = cache_class.__init__

    @functools.wraps(old_init)
    def initialize(store, *args, **kwargs):
        kwargs["tail_reclaim_headroom_pages"] = headroom
        old_init(store, *args, **kwargs)

    cache_class.__init__ = initialize
    cache_class._headroom_harness_installed = headroom


def bootstrap(argv):
    headroom, remaining = parse_experiment(argv)
    import launch_cold_tail_factor as existing

    install(existing.cache_class, headroom)
    # Preserve sys.argv so spawn sees the experiment CLI, not an environment flag.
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
