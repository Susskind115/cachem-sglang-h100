"""Optional topology/owner diagnostics on the existing lightweight baseline."""

import argparse
import functools
import os
import sys

MODE_ENV = "DEFERIX_TOPOLOGY_OWNER_PROFILE"


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--topology-owner-profile", choices=("off", "on"),
                        default=os.environ.get(MODE_ENV, "off"))
    if sum(a.split("=", 1)[0] == "--topology-owner-profile" for a in argv) > 1:
        raise ValueError("Duplicate topology profile flag")
    options, remaining = parser.parse_known_args(argv)
    os.environ[MODE_ENV] = options.topology_owner_profile
    sys.path.insert(0, os.path.dirname(__file__))
    from launch_lightweight_group_rows import bootstrap as lightweight_bootstrap

    entry = lightweight_bootstrap(remaining)
    if options.topology_owner_profile == "off":
        return entry
    if os.environ.get("DEFERIX_LIGHTWEIGHT_WITHDRAW_DELTA") != "on":
        raise ValueError("Topology profiling requires lightweight withdraw on")
    from topology_owner_probe import install

    probe = install(entry)
    original = entry.base.budget.accounting.memory_snapshot

    @functools.wraps(original)
    def snapshot(runtime):
        result = original(runtime)
        result["topology_owner_profile"] = dict(enabled=True, diagnostic=True, report=probe.report())
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main
        main(entry)
