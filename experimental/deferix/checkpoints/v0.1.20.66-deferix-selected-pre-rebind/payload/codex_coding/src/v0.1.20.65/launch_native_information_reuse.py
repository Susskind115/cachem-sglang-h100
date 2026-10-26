"""Hash-compatible native information reuse; the measured legacy base is default."""

import argparse
import functools
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True
HERE = Path(__file__).resolve().parent
MODE_ENV = "DEFERIX_NATIVE_INFORMATION_REUSE"
FEATURE_ENV = "DEFERIX_NATIVE_INFORMATION_FEATURES"
_BOOTSTRAP = None


def bootstrap(argv):
    global _BOOTSTRAP
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--native-information-reuse", choices=("off", "on"),
                        default=os.environ.get(MODE_ENV, "off"))
    parser.add_argument("--native-information-features", default=os.environ.get(FEATURE_ENV, "all"))
    parser.add_argument("--records-check-mode", choices=("off", "events"), default="off")
    parser.add_argument("--boundary-identity-reuse", choices=("on",), default="on")
    controls = [arg.split("=", 1)[0] for arg in argv]
    for flag in ("--native-information-reuse", "--native-information-features",
                 "--records-check-mode", "--boundary-identity-reuse"):
        if controls.count(flag) > 1:
            raise ValueError("Duplicate native information control")
    if any(flag in controls for flag in ("--native-tree-full-factor", "--native-prefix-invariants",
                                        "--records-incremental")):
        raise ValueError("Native information reuse requires the unchanged records-off base")
    options, remaining = parser.parse_known_args(argv)
    enabled = options.native_information_reuse == "on"
    mode = enabled, options.native_information_features
    if _BOOTSTRAP is not None:
        raise ValueError("Select native information mode once in a fresh process")
    if os.environ.get("SGLANG_CONVREPLAY_IDENTITY_MODE", "sglang_uint32") != "sglang_uint32":
        raise ValueError("Native information reuse preserves uint32 identity")
    if enabled:
        if (os.environ.get("FACTOR_MEMORY_METHOD") != "full_factor"
                or os.environ.get("FULL_FACTOR_RECLAIM_MODE") != "tree"
                or os.environ.get("FULL_FACTOR_STATE_PLANNER") != "linear_hull"):
            raise ValueError("Native information serving requires the existing tree/linear_hull base")
    os.environ[MODE_ENV] = options.native_information_reuse
    os.environ[FEATURE_ENV] = options.native_information_features
    os.environ["SGLANG_CONVREPLAY_IDENTITY_MODE"] = "sglang_uint32"
    sys.path.insert(0, str(HERE))
    from launch_records_event_scope import bootstrap as records_bootstrap

    entry = records_bootstrap([*remaining, "--records-check-mode", options.records_check_mode,
                               "--boundary-identity-reuse", "on"])
    _BOOTSTRAP = mode
    if not enabled:
        return entry
    from native_information_full_factor import NativeInformationFullFactorCache, parse_features

    features = parse_features(options.native_information_features)
    full = entry.base.full
    if full.STORE is not None or hasattr(full.Runtime, "on_full_factor_insert_result"):
        raise ValueError("Select native information reuse before runtime construction")
    NativeInformationFullFactorCache.default_information_features = features
    full.FullFactorCache = NativeInformationFullFactorCache

    if "lease" in features:
        def matched(runtime, tree, request, result):
            store = full.STORE
            if store is not None and store.runtime is runtime:
                store.observe_match(tree, request, result)
        full.Runtime.on_full_factor_request_match = matched

    if "publish" in features:
        def inserted(runtime, tree, request, tokens, result):
            store = full.STORE
            if store is not None and store.runtime is runtime:
                store.publish_from_insert(tree, request, tokens, result)
        full.Runtime.on_full_factor_insert_result = inserted

    original = entry.base.budget.accounting.memory_snapshot

    @functools.wraps(original)
    def snapshot(runtime):
        result = original(runtime)
        store = full.STORE
        result["native_information_reuse"] = dict(
            enabled=True, features=sorted(features), identity_mode="sglang_uint32",
            native_state=False, counters=dict(store.information_stats))
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main
        main(entry)
