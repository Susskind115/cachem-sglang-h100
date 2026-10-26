"""Opt-in static payload reuse over the unchanged lightweight withdraw base."""

import argparse
import os
import sys


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--lightweight-split-publish", choices=("off", "on"),
                        default=os.environ.get("DEFERIX_LIGHTWEIGHT_SPLIT_PUBLISH", "off"))
    controls = [arg.split("=", 1)[0] for arg in argv]
    if controls.count("--lightweight-split-publish") > 1:
        raise ValueError("Duplicate lightweight split/publish control")
    options, remaining = parser.parse_known_args(argv)
    os.environ["DEFERIX_LIGHTWEIGHT_SPLIT_PUBLISH"] = options.lightweight_split_publish
    from launch_lightweight_group_rows import bootstrap as base_bootstrap

    entry = base_bootstrap(remaining)
    from tree_factor_cache import TreeFullFactorCache

    enabled = options.lightweight_split_publish == "on"
    TreeFullFactorCache.use_lightweight_split_publish = enabled
    entry.base.full.FullFactorCache.use_lightweight_split_publish = enabled
    original = entry.base.budget.accounting.memory_snapshot

    def snapshot(runtime):
        result = original(runtime)
        result["lightweight_split_publish"] = dict(enabled=enabled)
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main

        main(entry)
