"""Default-off immutable GroupRows carry on the latest withdraw-fix candidate."""

import argparse
import os
import sys


def bootstrap(argv):
    flag = "--cross-transaction-group-rows"
    if sum(arg.split("=", 1)[0] == flag for arg in argv) > 1:
        raise ValueError("Duplicate cross transaction group rows control")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument(flag, choices=("off", "on"),
                        default=os.environ.get("DEFERIX_CROSS_TRANSACTION_GROUP_ROWS", "off"))
    options, remaining = parser.parse_known_args(argv)
    os.environ["DEFERIX_CROSS_TRANSACTION_GROUP_ROWS"] = options.cross_transaction_group_rows
    from launch_withdraw_fact_count_fix import bootstrap as parent_bootstrap
    entry = parent_bootstrap(remaining)
    store = entry.base.full.FullFactorCache
    if not store.use_withdraw_fact_count_fix:
        raise ValueError("Cross transaction group rows requires the parent withdraw fix on")
    enabled = options.cross_transaction_group_rows == "on"
    store.use_cross_transaction_group_rows = enabled
    original = entry.base.budget.accounting.memory_snapshot

    def snapshot(runtime):
        result = original(runtime)
        result["cross_transaction_group_rows"] = dict(enabled=enabled)
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main
        main(entry)
