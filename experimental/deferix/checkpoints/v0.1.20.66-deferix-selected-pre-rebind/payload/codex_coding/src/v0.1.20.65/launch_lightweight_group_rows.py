"""Current native-information Deferix with an explicit lightweight delta switch."""

import argparse
import os
import sys

HERE = os.path.dirname(__file__)


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--lightweight-withdraw-delta", choices=("off", "on"),
                        default=os.environ.get("DEFERIX_LIGHTWEIGHT_WITHDRAW_DELTA", "off"))
    options, remaining = parser.parse_known_args(argv)
    controls = [arg.split("=", 1)[0] for arg in argv]
    if controls.count("--lightweight-withdraw-delta") > 1:
        raise ValueError("Duplicate lightweight withdraw control")
    enabled = options.lightweight_withdraw_delta == "on"
    os.environ["DEFERIX_LIGHTWEIGHT_WITHDRAW_DELTA"] = options.lightweight_withdraw_delta
    sys.path.insert(0, HERE)
    from launch_native_information_reuse import bootstrap as native_bootstrap

    entry = native_bootstrap(remaining)
    from tree_factor_cache import TreeFullFactorCache

    TreeFullFactorCache.use_lightweight_withdraw_delta = enabled
    full = entry.base.full
    if getattr(full, "FullFactorCache", None) is not None:
        full.FullFactorCache.use_lightweight_withdraw_delta = enabled
    original_snapshot = entry.base.budget.accounting.memory_snapshot

    def snapshot(runtime):
        result = original_snapshot(runtime)
        result["lightweight_withdraw_delta"] = dict(enabled=enabled)
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main

        main(entry)
