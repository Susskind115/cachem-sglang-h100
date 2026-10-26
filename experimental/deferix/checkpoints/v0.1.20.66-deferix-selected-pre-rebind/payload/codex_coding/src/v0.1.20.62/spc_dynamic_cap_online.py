"""Single-owner online adapter; caps never invalidate or reconstruct menus.

The frontier boundary precedes the native candidate loop. Prepare each real
planning input once there, freeze all visible arrivals, then return these same
inputs to the loop. Final feedback comes directly from the native allocator.
All control executes inside the existing observe timer. Physical cache flushes
retain planner/controller history; reinitializing a planner resets both.
"""

from contextvars import ContextVar
from dataclasses import asdict
import functools
import time

from spc_dynamic_cap import CapConfig, DynamicCapController


_ACTIVE = ContextVar("spc_dynamic_cap_online", default=None)


def _stats(mode):
    return dict(mode=mode, config=asdict(CapConfig()),
                counters=dict(rounds=0, builds=0, cache_uses=0,
                              control_wall_ms=0.0, control_cpu_ms=0.0),
                groups={}, history=[], violations=0)


class _OnlineControl:
    def __init__(self, planner):
        self.planner = planner
        self.controller = DynamicCapController(CapConfig())
        self.stats = _stats("ema")
        # Native last_allocation_ms surrounds the allocator wrapper, including
        # feedback. Control overlaps build/allocation; all are inside observe.
        self.stats["allocation_includes_feedback"] = True
        self.menus = {}
        self.inputs = {}
        self.built = set()
        self.round_id = 0
        self.finished = False

    def control(self, function, *args, **kwargs):
        wall, cpu = time.perf_counter_ns(), time.thread_time_ns()
        try:
            return function(*args, **kwargs)
        finally:
            counters = self.stats["counters"]
            counters["control_wall_ms"] += (time.perf_counter_ns() - wall) / 1e6
            counters["control_cpu_ms"] += (time.thread_time_ns() - cpu) / 1e6

    def require(self, condition, message):
        if not condition:
            self.stats["violations"] += 1
            raise RuntimeError("SPC dynamic cap: " + message)

    def begin(self):
        self.round_id += 1
        self.built = set()
        self.finished = False
        self.controller.begin_round(self.round_id, {
            str(group): data.family.arrivals for group, data in self.inputs.items()
        })
        self.stats["counters"]["rounds"] += 1

    def query(self, core, data, runtime):
        from sglang.srt.mem_cache.convreplay_unified_value import STATE_LATTICE_STRIDE

        group = str(data.family.family_id)
        self.require(group not in self.built, "multiple builds for one group/round")
        self.require(not self.finished and group in self.inputs,
                     "build outside the current planning round")
        self.built.add(group)
        n = data.current_prefix_limit // STATE_LATTICE_STRIDE
        owned = sum(0 < source <= n * STATE_LATTICE_STRIDE
                    and source % STATE_LATTICE_STRIDE == 0
                    for source in set(runtime.states) | set(runtime.pending_states))
        cap = self.controller.cap_for(group, legal_sources=n, owned_count=owned)
        self.menus[group] = dict(requested_cap=cap, actual_cap=None,
                                 legal_sources=n, owned=owned)
        self.stats["counters"]["builds"] += 1
        return cap

    def built_menu(self, core, data, menu):
        group = str(data.family.family_id)
        actual = core.last_state_search.get("state_budget", 0)
        self.require(max((len(option.states) for option in menu), default=0) <= actual,
                     "menu exceeds actual cap")
        self.require(actual <= self.menus[group]["requested_cap"], "cap exceeded")
        if actual == 0 and self.menus[group]["requested_cap"] != 0:
            # Empty-demand early returns have actual cap zero. Register that
            # receipt through the public API; no solve or decision is repeated.
            self.controller.cap_for(group, legal_sources=0, owned_count=0)
        self.menus[group]["actual_cap"] = actual

    def feedback(self, choices, allocation):
        self.require(not self.finished, "multiple allocations in one round")
        groups = {}
        heat = self.controller.diagnostics()["groups"]
        for group, menu in choices.items():
            key = str(group)
            self.require(key in self.menus, "cached menu has no cap receipt")
            entry = self.menus[key]
            actual = entry["actual_cap"]
            selected = len(allocation[group].states)
            self.require(actual is not None and 0 <= selected <= actual <= 272,
                         "invalid global selection/cap")
            self.controller.record_selection(key, selected, actual)
            built = key in self.built
            self.stats["counters"]["cache_uses"] += int(not built)
            groups[key] = dict(actual_cap=actual, selected=selected, built=built,
                               legal_sources=entry["legal_sources"],
                               heat=heat.get(key, {}).get("heat", 0.0), owned=entry["owned"])
        self.stats["groups"] = groups
        self.stats["history"].append(dict(round_id=self.round_id, groups=groups, violations=0))
        self.finished = True


def _attach(planner):
    state = _OnlineControl(planner)
    planner._spc_dynamic_cap = planner._unified_planner._spc_dynamic_cap = state
    planner._spc_relax_stats["dynamic_cap"] = state.stats


def install(base, mode, *, contract, install_linear):
    """Called before linear installs the original timers. Idempotent per arm."""
    if mode not in ("off", "ema"):
        raise ValueError("dynamic cap mode must be off or ema")
    import launch_spc_relax as relax
    import launch_spc_relax_linear as linear
    from sglang.srt.mem_cache import convreplay_online_planner as online

    owner = base.base.budget.hooks.Runtime
    previous = getattr(owner.__init__, "_spc_dynamic_cap_install", None)
    if previous is not None:
        # backpointer.bootstrap selects its builder on every call, including
        # rejected calls. Keep the installed dispatch intact in either case.
        linear.build_linear_family_options = previous["build"]
        if previous["mode"] != mode:
            raise ValueError("SPC dynamic cap mode is already installed in this process")
        if previous["contract"] != contract:
            raise ValueError("SPC dynamic cap contract is already installed in this process: "
                             f"{previous['contract']} != {contract}")
        install_linear()
        return

    restored = []

    def patch(owner, name, value):
        restored.append((owner, name, getattr(owner, name)))
        setattr(owner, name, value)

    builder = linear.build_linear_family_options
    if mode == "ema":
        cls = online.ConvReplayOnlinePlanner
        original_observe = cls.observe
        original_frontier = cls._frontier_family
        original_input = cls._planning_input
        original_allocate = online.allocate_options_globally
        original_init = cls.__init__

        @functools.wraps(original_observe)
        def observe(planner, *args, **kwargs):
            state = getattr(planner, "_spc_dynamic_cap", None)
            if state is None:
                return original_observe(planner, *args, **kwargs)
            state.require(_ACTIVE.get() is None, "nested observe is unsupported")
            token = _ACTIVE.set(state)
            try:
                return original_observe(planner, *args, **kwargs)
            finally:
                state.inputs = {}
                _ACTIVE.reset(token)

        @functools.wraps(original_frontier)
        def frontier(planner, current):
            result = original_frontier(planner, current)
            state = getattr(planner, "_spc_dynamic_cap", None)
            if state is not None and _ACTIVE.get() is state:
                candidates = [*planner.families.values()]
                if result is not None:
                    candidates.append(result)
                state.inputs = {
                    candidate.family_id: original_input(
                        planner, candidate, is_current=candidate.family_id == current.family_id,
                        is_frontier=candidate is result)
                    for candidate in candidates
                }
                state.control(state.begin)
            return result

        @functools.wraps(original_input)
        def planning_input(planner, candidate, **kwargs):
            state = getattr(planner, "_spc_dynamic_cap", None)
            if state is not None and _ACTIVE.get() is state:
                return state.inputs[candidate.family_id]
            return original_input(planner, candidate, **kwargs)

        @functools.wraps(builder)
        def build(core, data, runtime, model):
            state = getattr(core, "_spc_dynamic_cap", None)
            if state is None:
                return builder(core, data, runtime, model)
            state.require(_ACTIVE.get() is state, "tracked build requires planner.observe")
            cap = state.control(state.query, core, data, runtime)
            core.last_state_search = {}
            menu = builder(core, data, runtime, model, solve_cap=cap)
            state.control(state.built_menu, core, data, menu)
            return menu

        @functools.wraps(original_allocate)
        def allocate(choices, **kwargs):
            result = original_allocate(choices, **kwargs)
            state = _ACTIVE.get()
            if state is not None:
                state.control(state.feedback, choices, result)
            return result

        @functools.wraps(original_init)
        def planner_init(planner, *args, **kwargs):
            old = getattr(planner, "_spc_dynamic_cap", None)
            if old is not None:
                core = planner._unified_planner
                config, model, stats = core.config, core._spc_linear_cost_model, planner._spc_relax_stats
            original_init(planner, *args, **kwargs)
            if old is not None:
                core = planner._unified_planner
                if (core is None or planner.policy != "unified" or planner.enable_factors
                        or planner.async_planning or planner.global_allocator != "greedy"
                        or planner.budget_state_equivalents != 272 or planner._ab_planner is not None):
                    raise ValueError("SPC dynamic cap planner reset changed its contract")
                core.config, core._spc_linear_cost_model = config, model
                core._spc_relax_stats = planner._spc_relax_stats = stats
                _attach(planner)

        patch(cls, "observe", observe)
        patch(cls, "_frontier_family", frontier)
        patch(cls, "_planning_input", planning_input)
        patch(cls, "__init__", planner_init)
        patch(online, "allocate_options_globally", allocate)
        patch(linear, "build_linear_family_options", build)

    try:
        install_linear()
    except BaseException:
        for target, name, value in reversed(restored):
            setattr(target, name, value)
        raise
    original_runtime_init = owner.__init__

    @functools.wraps(original_runtime_init)
    def initialize(runtime, *args, **kwargs):
        original_runtime_init(runtime, *args, **kwargs)
        planner = runtime._online_planner
        if mode == "ema":
            relax._validate(runtime, 272)
            if planner._spc_relax_stats["cost_mode"] != "linear":
                raise ValueError("SPC dynamic cap requires linear State-only SPC")
            _attach(planner)
        else:
            planner._spc_relax_stats["dynamic_cap"] = _stats("off")

    initialize._spc_dynamic_cap_install = dict(
        mode=mode, contract=dict(contract), build=linear.build_linear_family_options)
    owner.__init__ = initialize
