"""Whole-only common-path ablations over the unchanged serving launch chain.

Profile output: LIFECYCLE_OUTPUT/whole_common_profile_rank{rank}.json.
Times are host wall/thread CPU nanoseconds, never GPU kernel times. Inclusive
times overlap; only exclusive times are additive. Probe overhead remains in
parent exclusive times. ownership_change is an upper bound for ownership++:
it includes the mandatory dirty flag and coverage notification.
"""

import argparse
import atexit
from contextvars import ContextVar
import functools
import json
import os
from pathlib import Path
import sys
import time
from types import CellType, FunctionType, SimpleNamespace

import launch_reclaim_strategy_confirmation as confirmation

MODES = ("baseline", "diagnostics_off", "report_io_off", "common_off")
STAGES = (
    "candidate_maintenance", "valuation_refresh", "valuation_loss",
    "candidate_selection", "reclaim_execution", "tail_trace", "cold_trace",
    "posterior_trace", "tree_split", "ownership_change",
    "split_candidate_discard", "maintenance_candidate_discard",
    "withdraw_candidate_discard", "other_candidate_discard",
    "factor_report_construction", "lifecycle_snapshot", "memory_snapshot",
    "planner_report_construction", "report_serialization", "report_sync_write",
    "lifecycle_sync_write",
)
METRICS = ("inclusive_wall_ns", "exclusive_wall_ns",
           "inclusive_cpu_ns", "exclusive_cpu_ns")


def empty_metrics():
    return dict(calls=0, max_wall_ns=0, max_cpu_ns=0, **dict.fromkeys(METRICS, 0))


def parse_experiment(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--whole-common-mode", choices=MODES, required=True)
    parser.add_argument("--whole-common-profile", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    return args, remaining


class WholeCommonProfile:
    def __init__(self, mode, wall_clock=time.perf_counter_ns,
                 cpu_clock=time.thread_time_ns):
        self.mode, self.wall_clock, self.cpu_clock = mode, wall_clock, cpu_clock
        self.stack = ContextVar("whole_common_stack", default=())
        self.boundary = ContextVar("whole_common_boundary", default=None)
        self.active = False
        self.window = 0
        self.start_ns = self.stop_ns = None
        self.stages = {}

    def reset(self):
        if self.stack.get():
            raise RuntimeError("Cannot reset inside a profiled call")
        self.window += 1
        self.stages = {name: dict(empty_metrics(), by_phase={
            phase: empty_metrics() for phase in ("during_requests", "control")})
            for name in STAGES}
        self.start_ns, self.stop_ns = self.wall_clock(), None
        self.active = True

    def wrap(self, function, name):
        @functools.wraps(function)
        def measured(*args, **kwargs):
            if not self.active:
                return function(*args, **kwargs)
            label = name() if callable(name) else name
            parent = self.stack.get()
            frame = [label, 0, 0]
            token = self.stack.set((*parent, frame))
            wall, cpu = self.wall_clock(), self.cpu_clock()
            try:
                return function(*args, **kwargs)
            finally:
                elapsed_cpu = self.cpu_clock() - cpu
                elapsed_wall = self.wall_clock() - wall
                self.stack.reset(token)
                if parent:
                    parent[-1][1] += elapsed_wall
                    parent[-1][2] += elapsed_cpu
                row = self.stages[label]
                phase = "control" if self.boundary.get() in ("start", "stop") else "during_requests"
                for metrics in (row, row["by_phase"][phase]):
                    metrics["calls"] += 1
                    metrics["inclusive_wall_ns"] += elapsed_wall
                    metrics["exclusive_wall_ns"] += max(0, elapsed_wall - frame[1])
                    metrics["inclusive_cpu_ns"] += elapsed_cpu
                    metrics["exclusive_cpu_ns"] += max(0, elapsed_cpu - frame[2])
                    metrics["max_wall_ns"] = max(metrics["max_wall_ns"], elapsed_wall)
                    metrics["max_cpu_ns"] = max(metrics["max_cpu_ns"], elapsed_cpu)
        return measured

    def discard_stage(self):
        names = [frame[0] for frame in self.stack.get()]
        if "tree_split" in names:
            return "split_candidate_discard"
        if "candidate_maintenance" in names:
            return "maintenance_candidate_discard"
        if "withdraw" in names:
            return "withdraw_candidate_discard"
        return "other_candidate_discard"

    def payload(self, rank, complete):
        return dict(
            schema_version=1, mode=self.mode, rank=rank, pid=os.getpid(),
            policy=dict(reclaim_policy="whole", reclaim_selection="sequential",
                        tail_reclaim=False, tail_reclaim_headroom_pages=0),
            interval=dict(name="whole_only_control_start_to_control_stop",
                          window=self.window, start_ns=self.start_ns,
                          stop_ns=self.stop_ns, complete=complete,
                          includes_control_reports=True, excludes_warmup=True,
                          report_cost_note="Start/stop report costs belong to control, not request TTFT."),
            stages=self.stages,
            totals=dict(exclusive_wall_ns=sum(r["exclusive_wall_ns"] for r in self.stages.values()),
                        exclusive_cpu_ns=sum(r["exclusive_cpu_ns"] for r in self.stages.values()),
                        by_phase={phase: {
                            metric: sum(r["by_phase"][phase][metric] for r in self.stages.values())
                            for metric in ("exclusive_wall_ns", "exclusive_cpu_ns")}
                            for phase in ("during_requests", "control")}),
            limitations=[
                "Inclusive stages overlap; sum exclusive fields only.",
                "Exclusive means subtract direct instrumented children, not all work inside a callee.",
                "Host timers do not synchronize CUDA or measure GPU kernel duration.",
                "Parent self time includes child probe overhead; profile perturbs the measurement.",
                "ownership_change includes old dirty/coverage work; it is not ownership++ time.",
                "Boundary reports are included; profile serialization/write itself is excluded.",
                "max_wall_ns/max_cpu_ns are per-call inclusive maxima, not additive.",
            ])

    def dump(self, output, rank, complete=True):
        if not self.active:
            return None
        self.stop_ns = self.wall_clock()
        self.active = False
        target = Path(output) / f"whole_common_profile_rank{rank}.json"
        target.write_text(json.dumps(self.payload(rank, complete), indent=2, allow_nan=False) + "\n")
        return target


def rebind(function, **bindings):
    """Clone one launcher function; leave its module and other callers intact."""
    namespace = function.__globals__
    freevars = function.__code__.co_freevars
    unknown = bindings.keys() - namespace.keys() - set(freevars)
    if unknown:
        raise ValueError(f"Missing launcher bindings: {sorted(unknown)}")
    if any(name not in freevars for name in bindings):
        namespace = dict(namespace, **{k: v for k, v in bindings.items() if k not in freevars})
    closure = function.__closure__
    if closure:
        closure = tuple(CellType(bindings[name]) if name in bindings else cell
                        for name, cell in zip(freevars, closure))
    clone = FunctionType(function.__code__, namespace, function.__name__,
                         function.__defaults__, closure)
    clone.__kwdefaults__ = function.__kwdefaults__
    functools.update_wrapper(clone, function)
    return clone


def profile_reclaim(function, profile):
    labels = {"launch_tail_reclaim_serving.py": "tail_trace",
              "launch_cold_tail_factor.py": "cold_trace",
              "launch_posterior_factor.py": "posterior_trace"}
    # wraps() copies __module__; co_filename retains the actual definition site.
    label = labels.get(Path(function.__code__.co_filename).name)
    if label is None:
        return profile.wrap(function, "reclaim_execution")
    inner = profile_reclaim(function.__wrapped__, profile)
    return profile.wrap(rebind(function, old_reclaim=inner), label)


def install(cache_class, mode, profile=None):
    if mode not in MODES:
        raise ValueError(mode)
    contract = (mode, profile is not None)
    installed = cache_class.__dict__.get("_whole_common_contract")
    if installed is not None:
        if installed != contract:
            raise ValueError("Cannot change an installed whole-common experiment")
        return
    confirmation.install(cache_class, "whole")
    if mode in ("diagnostics_off", "common_off"):
        # Keep all runtime tail report fields and all old cold/posterior facts.
        # Bypass only the outer tail-launcher trace/reset/report increments.
        before_tail_init = cache_class.__init__.__wrapped__.__wrapped__

        @functools.wraps(before_tail_init)
        def initialize(store, *args, **kwargs):
            kwargs.update(reclaim_selection="sequential", tail_reclaim=False,
                          tail_reclaim_headroom_pages=0)
            before_tail_init(store, *args, **kwargs)

        cache_class.__init__ = initialize
        for name in ("clear", "reclaim_record", "report"):
            setattr(cache_class, name, getattr(cache_class, name).__wrapped__)
    if mode == "common_off":
        from whole_common_fastpath import install as install_fastpath
        install_fastpath(cache_class)
    if profile is not None:
        original_init = cache_class.__init__

        @functools.wraps(original_init)
        def initialize_profile(store, *args, **kwargs):
            original_init(store, *args, **kwargs)
            for name, stage in (("refresh", "valuation_refresh"), ("loss", "valuation_loss")):
                setattr(store.value_adapter, name, profile.wrap(getattr(store.value_adapter, name), stage))
            store.candidates.discard = profile.wrap(store.candidates.discard, lambda: profile.discard_stage())

        cache_class.__init__ = initialize_profile
        for name, stage in (("_maintain_candidates", "candidate_maintenance"),
                            ("select_reclaim_record", "candidate_selection"),
                            ("on_node_split", "tree_split"),
                            ("_changed", "ownership_change"),
                            ("report", "factor_report_construction")):
            setattr(cache_class, name, profile.wrap(getattr(cache_class, name), stage))
        original_withdraw = cache_class._withdraw
        # Attribution must not insert untimed frames that swallow child durations.
        original_discard_stage = profile.discard_stage
        withdraw_context = ContextVar("whole_common_withdraw", default=False)

        def discard_stage():
            stage = original_discard_stage()
            return "withdraw_candidate_discard" if stage == "other_candidate_discard" and withdraw_context.get() else stage

        profile.discard_stage = discard_stage

        @functools.wraps(original_withdraw)
        def withdraw(*args, **kwargs):
            token = withdraw_context.set(True)
            try:
                return original_withdraw(*args, **kwargs)
            finally:
                withdraw_context.reset(token)

        cache_class._withdraw = withdraw
        cache_class.reclaim_record = profile_reclaim(cache_class.reclaim_record, profile)
    cache_class._whole_common_contract = contract


def install_report_hooks(base, mode, profile):
    hooks = base.budget.hooks
    boundary = profile.boundary if profile else ContextVar("whole_common_boundary", default=None)
    if mode == "report_io_off":
        original_snapshot, original_emit = hooks.snapshot, hooks.emit

        def snapshot(runtime):
            if boundary.get() not in ("start", "stop"):
                return None
            return original_snapshot(runtime)

        def emit(row):
            if row.get("kind") != "inventory":
                return original_emit(row)

        hooks.snapshot, hooks.emit = snapshot, emit
    if profile is not None:
        hooks.snapshot = profile.wrap(hooks.snapshot, "lifecycle_snapshot")
        hooks.flush = profile.wrap(hooks.flush, "lifecycle_sync_write")
        accounting = base.budget.accounting
        accounting.memory_snapshot = profile.wrap(accounting.memory_snapshot, "memory_snapshot")
        reuse = base.configured.reuse
        reuse.base.save = profile.wrap(reuse.base.save, "planner_report_construction")
        # Only these two report-producing modules receive local Path/json proxies.
        # pathlib and json themselves remain untouched (including lifecycle logs).
        for module in (accounting, reuse.base):
            real_path, real_json = module.Path, module.json

            class ReportPath:
                def __init__(self, path):
                    self.path = path

                def __truediv__(self, name):
                    return ReportPath(self.path / name)

                def write_text(self, *args, **kwargs):
                    return profile.wrap(self.path.write_text, "report_sync_write")(*args, **kwargs)

            module.Path = lambda *args, _path=real_path, **kwargs: ReportPath(_path(*args, **kwargs))
            module.json = SimpleNamespace(dumps=profile.wrap(real_json.dumps, "report_serialization"))
    original_request = hooks.Req.init_next_round_input

    @functools.wraps(original_request)
    def request(req, *args, **kwargs):
        command = (req.sampling_params.custom_params or {}).get("lifecycle_control")
        token = boundary.set(command)
        if profile is not None and command == "start":
            profile.reset()
        try:
            result = original_request(req, *args, **kwargs)
            if profile is not None and command == "stop":
                profile.dump(os.environ["LIFECYCLE_OUTPUT"], hooks.rank())
            return result
        finally:
            boundary.reset(token)

    hooks.Req.init_next_round_input = request
    if profile is not None:
        atexit.register(lambda: profile.dump(os.environ["LIFECYCLE_OUTPUT"], hooks.rank(), complete=False))


def bootstrap(argv):
    args, remaining = parse_experiment(argv)
    import launch_cold_tail_factor as existing
    profile = WholeCommonProfile(args.whole_common_mode) if args.whole_common_profile else None
    install(existing.cache_class, args.whole_common_mode, profile)
    if profile is not None or args.whole_common_mode == "report_io_off":
        install_report_hooks(existing.base, args.whole_common_mode, profile)
    # Keep sys.argv intact: spawned workers parse the experiment switches again.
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
