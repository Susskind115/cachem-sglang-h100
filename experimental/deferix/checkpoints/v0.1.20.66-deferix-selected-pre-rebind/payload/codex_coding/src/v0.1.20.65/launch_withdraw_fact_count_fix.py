"""Opt-in correction of the cumulative whole-withdraw facts count guard."""

import argparse
import os
import sys


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--withdraw-fact-count-fix", choices=("off", "on"),
                        default=os.environ.get("DEFERIX_WITHDRAW_FACT_COUNT_FIX", "off"))
    if sum(a.split("=", 1)[0] == "--withdraw-fact-count-fix" for a in argv) > 1:
        raise ValueError("Duplicate withdraw fact count control")
    options, remaining = parser.parse_known_args(argv)
    os.environ["DEFERIX_WITHDRAW_FACT_COUNT_FIX"] = options.withdraw_fact_count_fix
    from launch_ready_prefix_inheritance import bootstrap as current_bootstrap
    entry = current_bootstrap(remaining)
    cache = entry.base.full.FullFactorCache
    if not cache.use_lightweight_withdraw_delta or not cache.use_ready_prefix_inheritance:
        raise ValueError("Preserve the latest candidate controls")
    enabled = options.withdraw_fact_count_fix == "on"
    cache.use_withdraw_fact_count_fix = enabled
    original = entry.base.budget.accounting.memory_snapshot
    def snapshot(runtime):
        result = original(runtime)
        result["withdraw_fact_count_fix"] = dict(enabled=enabled)
        return result
    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main
        main(entry)
