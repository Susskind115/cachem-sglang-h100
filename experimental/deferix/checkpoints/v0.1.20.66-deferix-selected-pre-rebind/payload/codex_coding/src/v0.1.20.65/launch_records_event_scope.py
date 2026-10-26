"""Three records routes, including consumed-CLI multiprocessing spawn re-entry."""

import argparse
import functools
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MODE_ENV = "DEFERIX_RECORDS_CHECK_MODE"
MODES = dict(off=(False, False), witness=(True, False), events=(True, True))


def bootstrap(argv):
    controls = [arg.split("=", 1)[0] for arg in argv]
    if controls.count("--records-check-mode") > 1 or "--records-incremental" in controls:
        raise ValueError("Use one records check mode, without a records-incremental override")
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--records-check-mode", choices=tuple(MODES),
                        default=os.environ.get(MODE_ENV, "off"))
    options, remaining = parser.parse_known_args(argv)
    mode = options.records_check_mode
    if mode not in MODES:
        raise ValueError("Invalid inherited records check mode")
    os.environ[MODE_ENV] = mode
    sys.path.insert(0, str(HERE.parent / "v0.1.20.62"))
    from factor_reclaim_value import FactorReclaimValueAdapter
    from launch_records_incremental import bootstrap as incremental_bootstrap

    if not hasattr(FactorReclaimValueAdapter, "use_record_events"):
        raise ValueError("FactorReclaimValueAdapter.use_record_events is missing")
    incremental, events = MODES[mode]
    FactorReclaimValueAdapter.use_record_events = events
    entry = incremental_bootstrap([*remaining, "--records-incremental", "on" if incremental else "off"])
    original = entry.base.budget.accounting.memory_snapshot

    @functools.wraps(original)
    def snapshot(runtime):
        result = original(runtime)
        result["records_event_scope"] = entry.base.full.STORE.value_adapter.use_record_events
        result["records_check_mode"] = mode
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main

        main(entry)
