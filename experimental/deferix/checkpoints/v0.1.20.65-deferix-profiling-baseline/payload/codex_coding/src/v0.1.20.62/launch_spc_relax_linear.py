"""SPC original local4/local272 and fixed-linear local272, sharing native timers."""

import argparse
import functools
import os
import sys

import launch_spc_relax as relax
from spc_linear_cost import build_linear_family_options, fit_linear_cost_model


def parse_experiment(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--spc-cost-mode", choices=("original", "linear"), default="original")
    cost, remaining = parser.parse_known_args(argv)
    options, remaining = relax.parse_experiment(remaining)
    options.spc_cost_mode = cost.spc_cost_mode
    if options.spc_cost_mode == "linear" and options.spc_local_state_cap != 272:
        parser.error("--spc-cost-mode linear requires --spc-local-state-cap 272")
    return options, remaining


def install(base, options, *, relax_install=None):
    """Put dispatch inside the original launcher's timed original_build call."""
    from sglang.srt.mem_cache.convreplay_unified_value import UnifiedValuePlanner, BATCH_CURVE

    mode, cap = options.spc_cost_mode, options.spc_local_state_cap
    if mode not in ("original", "linear") or (mode == "linear" and cap != 272):
        raise ValueError("linear SPC requires local272; cost mode must be original or linear")
    runtime_cls = base.base.budget.hooks.Runtime
    flags = dict(spc_cost_mode=mode, spc_local_state_cap=cap, explicit=options.explicit)
    installed = getattr(runtime_cls.__init__, "_spc_relax_linear_flags", None)
    if installed is not None:
        if installed != flags:
            raise ValueError("SPC cost mode is already installed in this process")
        return
    if getattr(runtime_cls.__init__, "_spc_relax_flags", None) is not None:
        raise ValueError("SPC linear launcher must install before the original relax timers")
    model = fit_linear_cost_model(BATCH_CURVE) if mode == "linear" else None
    original_build = UnifiedValuePlanner.build_family_options

    @functools.wraps(original_build)
    def dispatch(core, input_data, runtime):
        local_model = getattr(core, "_spc_linear_cost_model", None)
        if local_model is None:
            return original_build(core, input_data, runtime)
        return build_linear_family_options(core, input_data, runtime, local_model)

    # relax.install captures dispatch as original_build, then adds its unchanged
    # build/observe/allocation instrumentation outside it for every cost mode.
    UnifiedValuePlanner.build_family_options = dispatch
    try:
        (relax.install if relax_install is None else relax_install)(base, options)
    except BaseException:
        UnifiedValuePlanner.build_family_options = original_build
        raise
    original_init = runtime_cls.__init__

    @functools.wraps(original_init)
    def initialize(runtime, *args, **kwargs):
        original_init(runtime, *args, **kwargs)
        planner = runtime._online_planner
        core = planner._unified_planner
        core._spc_linear_cost_model = model
        planner._spc_relax_stats.update(
            cost_mode=mode, linear_cost_model=None if model is None else model.receipt(),
        )

    initialize._spc_relax_linear_flags = flags
    runtime_cls.__init__ = initialize


def bootstrap(argv):
    options, remaining = parse_experiment(argv)
    forwarded = (["--spc-local-state-cap", str(options.spc_local_state_cap)]
                 if options.explicit else []) + remaining
    original_install = relax.install

    def install_with_cost(base, local_options):
        local_options.spc_cost_mode = options.spc_cost_mode
        install(base, local_options, relax_install=original_install)

    # The existing bootstrap owns env checks, pressure-chain import, argv
    # restoration and spawn behavior. Inject dispatch only once that chain exists.
    relax.install = install_with_cost
    try:
        return relax.bootstrap(forwarded)
    finally:
        relax.install = original_install


if __name__ in ("__main__", "__mp_main__"):
    base = bootstrap(sys.argv[1:])
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(base.serving_argv))
        finally:
            base.base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
