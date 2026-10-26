"""Opt-in READY identity inheritance across proven planner spine extensions."""

import argparse
import os
import sys


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--ready-prefix-inheritance", choices=("off", "on"),
                        default=os.environ.get("DEFERIX_READY_PREFIX_INHERITANCE", "off"))
    if sum(arg.split("=", 1)[0] == "--ready-prefix-inheritance" for arg in argv) > 1:
        raise ValueError("Duplicate READY inheritance control")
    options, remaining = parser.parse_known_args(argv)
    os.environ["DEFERIX_READY_PREFIX_INHERITANCE"] = options.ready_prefix_inheritance
    from launch_native_sequence_identity import bootstrap as base_bootstrap
    from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
    entry = base_bootstrap(remaining)
    cache = entry.base.full.FullFactorCache
    if not cache.use_native_sequence_identity:
        raise ValueError("Keep native integer input adaptation ON")
    enabled = options.ready_prefix_inheritance == "on"
    cache.use_ready_prefix_inheritance = enabled
    ConvReplayOnlinePlanner.use_ready_prefix_inheritance = enabled
    original = entry.base.budget.accounting.memory_snapshot

    def snapshot(runtime):
        result = original(runtime)
        result["ready_prefix_inheritance"] = dict(enabled=enabled,
            planner_enabled=bool(getattr(runtime._online_planner, "use_ready_prefix_inheritance", False)))
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main
        main(entry)
