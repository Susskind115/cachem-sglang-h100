"""Serving defaults: tail8, 8192-token prefill graphs, and 32 MiB pull AR."""

import argparse
import functools
import os
import sys

from custom_ar32_config import configure_env, describe_communicator

POLICIES = {"whole": (False, 0), "tail0": (True, 0), "tail8": (True, 8)}


def _parse_experiment(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--reclaim-policy", choices=tuple(POLICIES), default="tail8")
    parser.add_argument("--prefill-graph-cap", type=int, choices=(4096, 8192), default=8192)
    parser.add_argument("--custom-ar-pull-mib", type=int, choices=(16, 32), default=32)
    args, remaining = parser.parse_known_args(argv)
    if "--enable-prefill-gdn-graph" in remaining:
        buckets = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
        buckets.add_argument("--cuda-graph-bs-prefill", nargs="+", type=int)
        settings, remaining = buckets.parse_known_args(remaining)
        values = settings.cuda_graph_bs_prefill
        if values is None:
            values = [16, 32, 64, 128, 256, 512, 1024, 2048, 4096]
            if args.prefill_graph_cap == 8192:
                values.append(6144)
        if max(values) > args.prefill_graph_cap:
            raise ValueError("Explicit prefill buckets exceed --prefill-graph-cap")
        values = sorted(set(values) | {args.prefill_graph_cap})
        remaining.extend(["--cuda-graph-bs-prefill", *map(str, values)])
    return args, remaining


def parse_experiment(argv):
    args, remaining = _parse_experiment(argv)
    return args.reclaim_policy, remaining


def _configure_custom_ar(pull_mib):
    env = configure_env(dict(os.environ), extended=pull_mib == 32)
    module_name = "sglang.srt.distributed.device_communicators.custom_all_reduce_v2"
    loaded = sys.modules.get(module_name)
    if loaded is not None:
        # These sizes are frozen at import time; changing env cannot update them.
        expected = {
            "_DEFAULT_MAX_SIZE": int(env["SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB"]) * 1024,
            "_FORCE_PULL_SIZE_KB": 32768 if pull_mib == 32 else None,
            "_FORCE_PUSH_SIZE_KB": None,
        }
        conflicts = [
            f"{name}: loaded={getattr(loaded, name, 'unknown')!r}, requested={value!r}"
            for name, value in expected.items()
            if getattr(loaded, name, "unknown") != value
        ]
        if conflicts:
            raise RuntimeError(
                f"Cannot apply --custom-ar-pull-mib {pull_mib}: custom_all_reduce_v2 "
                "was already imported with conflicting configuration ("
                + "; ".join(conflicts)
                + "). Restart in a fresh process and call bootstrap before importing SGLang."
            )
    for name in os.environ.keys() - env.keys():
        os.environ.pop(name, None)
    os.environ.update(env)


def install(cache_class, policy):
    enabled, headroom = POLICIES[policy]
    installed = cache_class.__dict__.get("_confirmation_policy")
    if installed is not None:
        if installed != policy:
            raise ValueError("Cannot change an installed experiment policy")
        return
    import launch_tail_reclaim_serving as tail

    tail.install(cache_class, enabled)
    old_init = cache_class.__init__

    @functools.wraps(old_init)
    def initialize(store, *args, **kwargs):
        kwargs["tail_reclaim_headroom_pages"] = headroom
        old_init(store, *args, **kwargs)

    cache_class.__init__ = initialize
    cache_class._confirmation_policy = policy


def install_runtime_snapshot(base):
    accounting = base.budget.accounting
    original = accounting.memory_snapshot
    if getattr(original, "_custom_ar_serving_snapshot", False):
        return

    @functools.wraps(original)
    def memory_snapshot(runtime, *args, **kwargs):
        result = dict(original(runtime, *args, **kwargs))
        model_runner = getattr(runtime, "model_runner", None)
        group = getattr(model_runner, "tp_group", None)
        comm = getattr(group, "ca_comm", None)
        result["custom_all_reduce_v2"] = {
            **describe_communicator(comm),
            "disabled": bool(getattr(comm, "disabled", True)),
            "graph_inputs_registered": getattr(comm, "_graph_counter", None),
        }
        runner = getattr(model_runner, "prefill_cuda_graph_runner", None)
        backend = getattr(runner, "backend", None)
        result["prefill_graph"] = {
            "buckets": list(getattr(runner, "capture_num_tokens", None) or ()),
            "shapes": [
                {"size": key.size, "variant_label": key.variant_label}
                for key in (getattr(backend, "_graphs", None) or {})
            ],
            "stats": dict(getattr(runner, "gdn_graph_stats", None) or {}),
        }
        return result

    memory_snapshot._custom_ar_serving_snapshot = True
    accounting.memory_snapshot = memory_snapshot


def bootstrap(argv):
    args, remaining = _parse_experiment(argv)
    _configure_custom_ar(args.custom_ar_pull_mib)
    # Keep sys.argv intact so spawned workers apply the same CLI configuration.
    import launch_cold_tail_factor as existing
    install(existing.cache_class, args.reclaim_policy)
    install_runtime_snapshot(existing.base)
    return existing.base, remaining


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
            base.configured.reuse.save()
            base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
