"""Opt-in SGLang integer adaptation; identity caches and comparisons unchanged."""

import argparse
import os
import sys


def bootstrap(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--native-sequence-identity", choices=("off", "on"),
                        default=os.environ.get("DEFERIX_NATIVE_SEQUENCE_IDENTITY", "off"))
    if sum(arg.split("=", 1)[0] == "--native-sequence-identity" for arg in argv) > 1:
        raise ValueError("Duplicate native sequence control")
    options, remaining = parser.parse_known_args(argv)
    os.environ["DEFERIX_NATIVE_SEQUENCE_IDENTITY"] = options.native_sequence_identity
    from launch_lightweight_split_publish import bootstrap as base_bootstrap
    entry = base_bootstrap(remaining)
    from full_factor_cache import FullFactorCache
    from native_information_full_factor import NativeInformationFullFactorCache
    from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode
    from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner

    if entry.base.full.FullFactorCache is not NativeInformationFullFactorCache or prefix_identity_mode() != "sglang_uint32":
        raise ValueError("Requires native-information Full Factor with flat uint32 identity")
    enabled = options.native_sequence_identity == "on"
    FullFactorCache.use_native_sequence_identity = enabled
    NativeInformationFullFactorCache.use_native_sequence_identity = enabled
    ConvReplayOnlinePlanner.use_native_sequence_identity = enabled
    original = entry.base.budget.accounting.memory_snapshot

    def snapshot(runtime):
        result = original(runtime)
        result["native_sequence_identity"] = dict(enabled=enabled, identity_mode=prefix_identity_mode(),
            cache_policy_changed=False, retained_native_buffers=False,
            planner_integer_input=bool(getattr(runtime._online_planner, "use_native_sequence_identity", False)))
        return result

    entry.base.budget.accounting.memory_snapshot = snapshot
    return entry


if __name__ in ("__main__", "__mp_main__"):
    entry = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from launch_management_detail import main
        main(entry)
