"""Default-off cross-transaction diagnostics on the current candidate."""

import argparse
import os
import sys


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--source-mapped-profile", choices=("off", "on"),
                        default=os.environ.get("DEFERIX_SOURCE_MAPPED_PROFILE", "off"))
    if sum(a.split("=", 1)[0] == "--source-mapped-profile" for a in argv) > 1:
        raise ValueError("Duplicate profile control")
    options, remaining = parser.parse_known_args(argv)
    os.environ["DEFERIX_SOURCE_MAPPED_PROFILE"] = options.source_mapped_profile
    from launch_withdraw_fact_count_fix import bootstrap as current_bootstrap
    entry = current_bootstrap(remaining)
    if not entry.base.full.FullFactorCache.use_withdraw_fact_count_fix:
        raise ValueError("Measure the latest withdraw count candidate")
    if options.source_mapped_profile == "off":
        return entry
    from group_rows_transition_probe import install
    probe = install(entry)
    original = entry.base.budget.accounting.memory_snapshot

    def snapshot(runtime):
        result = original(runtime)
        result["source_mapped_profile"] = dict(enabled=True, diagnostic=True, report=probe.report())
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main
        main(entry)
