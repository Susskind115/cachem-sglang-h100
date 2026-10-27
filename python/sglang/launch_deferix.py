"""Launch the selected Deferix profile without experimental business launchers."""

import argparse
from dataclasses import asdict
import json
import os
import sys


def configure(argv):
    from sglang.srt.mem_cache.full_factor.config import DeferixConfig
    from sglang.srt.mem_cache.full_factor.custom_ar import configure_env

    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--deferix-config-path", required=True)
    parser.add_argument("--describe-deferix", action="store_true")
    options, remaining = parser.parse_known_args(argv)
    config = DeferixConfig.load(options.deferix_config_path)
    cleaned = configure_env(dict(os.environ), extended=True)
    loaded = sys.modules.get("sglang.srt.distributed.device_communicators.custom_all_reduce_v2")
    if loaded is not None:
        expected = dict(_DEFAULT_MAX_SIZE=16384 * 1024, _FORCE_PULL_SIZE_KB=32768,
                        _FORCE_PUSH_SIZE_KB=None)
        if any(getattr(loaded, key, None) != value for key, value in expected.items()):
            raise RuntimeError("Deferix AR32 must be configured before importing the communicator")
    # Business settings come from the explicit profile, not inherited launchers.
    prefixes = ("FULL_FACTOR_", "FACTOR_", "DEFERIX_", "RUNTIME_PLAN_", "LONG_RESTORE_")
    cleaned = {key: value for key, value in cleaned.items() if not key.startswith(prefixes)}
    cleaned["SGLANG_CONVREPLAY_IDENTITY_MODE"] = "sglang_uint32"
    for key in os.environ.keys() - cleaned.keys():
        os.environ.pop(key, None)
    os.environ.update(cleaned)
    return options, config, [*remaining, "--deferix-config-path", options.deferix_config_path]


def main(argv=None):
    options, config, serving = configure(sys.argv[1:] if argv is None else argv)
    if options.describe_deferix:
        print(json.dumps(dict(profile=asdict(config), server_argv=serving,
                             solver="FullFactorLinearHullPlanner", execution="spawn",
                             identity="sglang_uint32"), indent=2))
        return
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    args = prepare_server_args(serving)
    config.validate_server(args)
    try:
        run_server(args)
    finally:
        kill_process_tree(os.getpid(), include_parent=False)


if __name__ == "__main__":
    main()
