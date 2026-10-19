"""Replay two SPC execution configurations on current source, not historical code."""

import argparse
import functools
import os
import sys
from types import SimpleNamespace

import launch_stage1_spc as stage1
import launch_reclaim_strategy_confirmation as execution
from custom_ar32_config import describe_communicator


MIB = 1024 * 1024
STATE_CAPTURES = ("exact", "leftsnap")
MODES = {
    "legacy": dict(buckets=stage1.BUCKETS[:-2], pull_mib=16),
    "current": dict(buckets=stage1.BUCKETS[:], pull_mib=32),
}


def parse_experiment(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--spc-execution-mode", choices=tuple(MODES), action="append")
    parser.add_argument("--state-capture", choices=STATE_CAPTURES, action="append")
    parser.add_argument("--convreplay-state-capture", choices=STATE_CAPTURES, action="append")
    parser.add_argument("--prefill-graph-cap", type=int, action="append")
    parser.add_argument("--custom-ar-pull-mib", type=int, action="append")
    parser.add_argument("--cuda-graph-bs-prefill", nargs="+", type=int)
    options, remaining = parser.parse_known_args(argv)
    modes = options.spc_execution_mode or ["current"]
    if len(modes) != 1:
        raise ValueError("Specify --spc-execution-mode at most once")
    captures = (options.state_capture or []) + (options.convreplay_state_capture or [])
    if len(captures) > 1 or (captures and captures[0] not in STATE_CAPTURES):
        raise ValueError("Specify one state capture policy")
    state_capture = captures[0] if captures else "exact"
    mode = modes[0]
    settings = MODES[mode]
    for flag, values, expected in (
        ("--prefill-graph-cap", options.prefill_graph_cap, settings["buckets"][-1]),
        ("--custom-ar-pull-mib", options.custom_ar_pull_mib, settings["pull_mib"]),
    ):
        if values is not None and values != [expected]:
            raise ValueError(f"SPC {mode} requires {flag} {expected}: {values}")
    if options.cuda_graph_bs_prefill is not None and not set(
            options.cuda_graph_bs_prefill).issubset(stage1.BUCKETS):
        raise ValueError("SPC replay requires the accepted prefill bucket set")
    # Stage-1 owns the SPC contract. Normalize a shared template's buckets to
    # the selected mode without changing chunking or graph eligibility logic.
    remaining = stage1.parse_experiment(remaining)
    _, remaining = execution.parse_experiment([
        "--prefill-graph-cap", str(settings["buckets"][-1]),
        *remaining[:remaining.index("--cuda-graph-bs-prefill")],
        "--cuda-graph-bs-prefill", *map(str, settings["buckets"]),
    ])
    capture_args = ["--convreplay-state-capture", state_capture]
    graph_index = remaining.index("--cuda-graph-bs-prefill")
    remaining[graph_index:graph_index] = capture_args
    return mode, remaining


def validate_execution_snapshot(runtime, snapshot, mode):
    settings = MODES[mode]
    graph = snapshot["prefill_graph"]
    runner = runtime.model_runner.prefill_cuda_graph_runner
    if (graph["buckets"] != settings["buckets"]
            or {shape["size"] for shape in graph["shapes"]} != set(settings["buckets"])
            or any(shape["variant_label"] is not None for shape in graph["shapes"])
            or runner.max_num_tokens != settings["buckets"][-1]):
        raise ValueError(f"SPC {mode} runtime prefill graph mismatch: {graph}")

    comm = runtime.model_runner.tp_group.ca_comm
    actual = snapshot["custom_all_reduce_v2"]
    if (actual["class"] != "CustomAllReduceV2" or actual["disabled"]
            or comm.world_size != 4):
        raise ValueError(f"SPC {mode} requires enabled TP4 CustomAllReduceV2: {actual}")
    # Resolve tuning only after SGLang has been imported by bootstrap. Preserve
    # push/one-shot/multicast defaults; the forced 32 MiB pull lifts only 2-shot.
    from sglang.srt.distributed.device_communicators.configs.custom_all_reduce_v2 import (
        get_all_reduce_config,
    )

    tuned = get_all_reduce_config(4)
    pull_bytes = settings["pull_mib"] * MIB
    push_bytes = min(tuned.max_push_bytes, 16 * MIB)
    if mode == "current":
        tuned = tuned._replace(**{
            context: getattr(tuned, context)._replace(two_shot_pull_threshold=pull_bytes)
            for context in ("graph", "eager")
        })
    tuned = tuned.clip(max_push_bytes=push_bytes, max_pull_bytes=pull_bytes)
    expected = describe_communicator(SimpleNamespace(
        max_pull_size=pull_bytes, max_push_size=push_bytes, config=tuned))
    conflicts = {key: (actual[key], expected[key])
                 for key in ("max_pull_size", "max_push_size", "config")
                 if actual[key] != expected[key]}
    if conflicts:
        raise ValueError(f"SPC {mode} runtime AR capacity/threshold mismatch: {conflicts}")


def install_hooks(accounting, mode, state_capture="exact"):
    installed = getattr(accounting.memory_snapshot, "_spc_execution_mode", None)
    if installed is not None:
        if installed != mode:
            raise ValueError("Cannot change an installed SPC execution mode")
        if getattr(accounting.memory_snapshot, "_spc_state_capture", "exact") != state_capture:
            raise ValueError("Cannot change an installed state capture policy")
        return
    stage1.install_hooks(accounting)
    original = accounting.memory_snapshot

    @functools.wraps(original)
    def memory_snapshot(runtime, *args, **kwargs):
        result = dict(original(runtime, *args, **kwargs))
        validate_execution_snapshot(runtime, result, mode)
        actual_capture = getattr(runtime.model_runner.server_args, "convreplay_state_capture", "exact")
        if actual_capture != state_capture:
            raise ValueError(
                f"SPC state capture mismatch: requested={state_capture}, actual={actual_capture}"
            )
        result["spc_execution_mode"] = mode
        result["spc_state_capture"] = state_capture
        return result

    memory_snapshot._spc_execution_mode = mode
    memory_snapshot._spc_state_capture = state_capture
    accounting.memory_snapshot = memory_snapshot


def bootstrap(argv):
    mode, remaining = parse_experiment(argv)
    state_capture = remaining[remaining.index("--convreplay-state-capture") + 1]
    for key, expected in (("FACTOR_MEMORY_METHOD", "spc_state_only"),
                          ("MEMORY_LOCAL_CAP", "4"),
                          ("FULL_FACTOR_SKIP_LEGACY_INSTALL", "1")):
        if os.environ.get(key) != expected:
            raise ValueError(f"SPC replay requires {key}={expected}")
    execution._configure_custom_ar(MODES[mode]["pull_mib"])
    # Keep sys.argv intact: spawned workers must select the same execution mode.
    import launch_quality_full_baseline as base

    if base.accounting.full is not None:
        raise ValueError("SPC replay unexpectedly loaded Full Factor hooks")
    install_hooks(base.accounting, mode, state_capture)
    return base, remaining


if __name__ in ("__main__", "__mp_main__"):
    base, serving_argv = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(serving_argv))
        finally:
            base.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
