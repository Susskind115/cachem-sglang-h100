"""Plain stage2 records A/B bootstrap, including multiprocessing spawn re-entry."""

import argparse
import functools
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MODE_ENV = "DEFERIX_RECORDS_INCREMENTAL"


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--records-incremental", choices=("off", "on"),
                        default=os.environ.get(MODE_ENV, "off"))
    parser.add_argument("--boundary-identity-reuse", choices=("off", "on"), default="on")
    options, remaining = parser.parse_known_args(argv)
    if options.records_incremental not in ("off", "on"):
        raise ValueError("Invalid inherited records incremental mode")
    if options.boundary_identity_reuse != "on":
        raise ValueError("Stage2 requires boundary identity reuse on in both arms")
    if os.environ.get("SGLANG_CONVREPLAY_IDENTITY_MODE") != "sglang_uint32":
        raise ValueError("Stage2 requires native sglang_uint32 identity")
    os.environ[MODE_ENV] = options.records_incremental
    sys.path.insert(0, str(HERE.parent / "v0.1.20.62"))
    from factor_reclaim_value import FactorReclaimValueAdapter

    if not hasattr(FactorReclaimValueAdapter, "use_incremental_records"):
        raise ValueError("Stage2 FactorReclaimValueAdapter.use_incremental_records is missing")
    FactorReclaimValueAdapter.use_incremental_records = options.records_incremental == "on"
    from launch_boundary_identity_reuse import bootstrap as boundary_bootstrap

    entry = boundary_bootstrap([*remaining, "--boundary-identity-reuse", "on"])
    original = entry.base.budget.accounting.memory_snapshot

    @functools.wraps(original)
    def snapshot(runtime):
        result = original(runtime)
        result["records_incremental"] = entry.base.full.STORE.value_adapter.use_incremental_records
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main

        main(entry)
