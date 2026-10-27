"""Past-only A/B interval menus using an explicit B=1 cost calibration."""

from collections import OrderedDict
import json
import math
from statistics import median

import numpy as np

from sglang.srt.mem_cache.convreplay_demand_posterior import (
    DemandPosteriorConfig,
    build_demand_posterior,
)
from sglang.srt.mem_cache.convreplay_global_allocator import allocate_options_exact
from sglang.srt.mem_cache.convreplay_unified_value import FactorCandidate, LayoutOption


class ABIntervalPlanner:
    def __init__(self, core, cost_path, *, demand_config=None):
        self.core = core
        # Read independently of the generic core's legacy endpoint prior.
        self.demand_posterior_config = (
            DemandPosteriorConfig.from_env() if demand_config is None else demand_config
        )
        self.demand_posterior_diagnostics = {}
        with open(cost_path) as stream:
            self.costs = json.load(stream)["costs"]
        self.buckets = sorted(
            (int(k), float(v)) for k, v in self.costs["monotonic_buckets"].items()
        )
        self.restore = sorted(
            (int(k), float(v)) for k, v in self.costs["restore_increment"].items()
        )
        if (
            not self.buckets
            or not self.restore
            or any(
                k <= 0 or not math.isfinite(v) or v < 0
                for k, v in (*self.buckets, *self.restore)
            )
            or any(b[1] < a[1] for a, b in zip(self.buckets, self.buckets[1:]))
        ):
            raise ValueError(
                "A/B requires finite nondecreasing bucket costs and nonnegative restore costs"
            )
        self.cache = OrderedDict()
        self.last_a = {}
        self.last_b = {}
        self.diagnostics = {}

    def service(self, raw):
        keys, values = map(np.asarray, zip(*self.buckets))
        if np.any(raw > keys[-1]):
            raise ValueError(
                "A/B prompt exceeds the explicitly calibrated prefill range"
            )
        return values[np.searchsorted(keys, np.maximum(1, raw))]

    def service_cost(self, totals, targets, endpoints, data):
        return self.service_components(totals, targets, endpoints, data)[0]

    def service_components(self, totals, targets, endpoints, data):
        raw = totals - targets
        return self.service(raw), raw, np.zeros_like(raw, dtype=float)

    def cost_context(self, data):
        return ()

    def rows(self, data):
        # Preserve joint suffix rows for nonlinear bucket costs. Frequency mode
        # is pure empirical demand; neither mode revives the legacy suffix prior.
        posterior = build_demand_posterior(
            data.demand_snapshot,
            data.current_prefix_limit,
            config=self.demand_posterior_config,
            counts=(
                data.family.endpoint_suffix_counts
                if data.demand_snapshot is None
                else None
            ),
        )
        report = posterior.report()
        # Workers carry summaries; the helper/reclaimer retain quadrature proof.
        report.pop("prior_cells", None)
        self.demand_posterior_diagnostics[data.family.family_id] = report
        native = int(round(median(data.native_history))) if data.native_history else 0
        # Genuine miss service cost is layout-invariant and cancels in deltas.
        # Keep its probability mass excluded rather than renormalizing hits.
        return posterior.rows, native

    def menu(
        self, rows, native, data, runtime, sites, mandatory=(), factors=False, cap=32
    ):
        key = (
            rows,
            native,
            data.current_prefix_limit,
            data.effective_sample_size,
            data.capture_row_available,
            runtime.inventory_key(),
            sites,
            mandatory,
            factors,
            cap,
            self.demand_posterior_config,
            self.cost_context(data),
        )
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        config = self.core.config
        action = lambda states, spans: self.core._action_cost(
            runtime, states, spans, capture_row_available=data.capture_row_available
        )
        empty_action = action((), ())
        if not rows:
            return [LayoutOption((), (), 0, empty_action, 0, 0, 0, empty_action, 0)]
        endpoints = np.asarray([r[0] for r in rows])
        totals = np.asarray([r[0] + r[1] for r in rows])
        weights = np.asarray([r[2] for r in rows])
        future = config.base_future_consumers + data.effective_sample_size
        baseline_service, baseline_tokens, baseline_recovery = self.service_components(
            totals, np.minimum(endpoints, native), endpoints, data
        )
        baseline_time = float(baseline_service @ weights)
        baseline_active = float(baseline_tokens @ weights)
        baseline_restore = float(baseline_recovery @ weights)
        tables = [dict() for _ in sites]
        terminal = {}
        for i, source in enumerate(sites):
            if any(s < source for s in mandatory) or cap < 8:
                continue
            mask = endpoints < source
            init_service, init_tokens, init_recovery = self.service_components(
                totals[mask],
                np.minimum(endpoints[mask], native),
                endpoints[mask],
                data,
            )
            tables[i][8] = (
                future * float(init_service @ weights[mask])
                + action((source,), ()),
                (source,),
                (),
                float(init_tokens @ weights[mask]),
                float(init_recovery @ weights[mask]),
            )
        for i, source in enumerate(sites):
            state_delta = action((source,), ()) - empty_action
            for j in range(i + 1, len(sites) + 1):
                last = j == len(sites)
                end = data.current_prefix_limit if last else sites[j]
                mask = (endpoints >= source) & (True if last else endpoints < end)
                e, total, w = endpoints[mask], totals[mask], weights[mask]
                required = max(
                    (s for s in mandatory if source < s and (last or s < end)),
                    default=source,
                )
                limit = min(end - source, config.max_factor_tokens or end - source)
                max_pages = min(limit // 16, cap - 8) if factors else 0
                lengths = {16 * p for p in range(max_pages + 1)}
                # Existing partial pages remain reusable candidates.
                if factors:
                    lengths.update(
                        f.stop - source
                        for f in (
                            *runtime.factors.values(),
                            *runtime.pending_factors.values(),
                        )
                        if f.source == source
                        and 0 < f.stop - source <= limit
                        and math.ceil((f.stop - source) / 16) <= cap - 8
                    )
                for length in sorted(lengths):
                    stop, pages = source + length, math.ceil(length / 16)
                    if stop < required:
                        continue
                    factor = (
                        FactorCandidate(
                            source,
                            stop,
                            pages,
                            tuple(sorted(set(int(x) for x in e if x <= stop))),
                        )
                        if pages
                        else None
                    )
                    physical = np.minimum(e, max(source, native))
                    targets = np.maximum(physical, np.minimum(e, stop))
                    distance = np.where(targets > physical, targets - source, 0)
                    restore = np.where(
                        distance > 0, np.interp(distance, *zip(*self.restore)), 0
                    )
                    service, active_tokens, recovery_cost = self.service_components(
                        total, targets, e, data
                    )
                    extra_action = (
                        action((source,), (factor,)) - empty_action - state_delta
                        if factor
                        else 0.0
                    )
                    next_action = 0 if last else action((end,), ()) - empty_action
                    edge = (
                        future * float((service + restore) @ w)
                        + extra_action
                        + next_action
                    )
                    active = float(active_tokens @ w)
                    recovery = float((restore + recovery_cost) @ w)
                    destination = terminal if last else tables[j]
                    for used, (score, states, spans, active_sum, restore_sum) in tables[
                        i
                    ].items():
                        units = used + pages + (0 if last else 8)
                        if units > cap:
                            continue
                        candidate = (
                            score + edge,
                            states + (() if last else (end,)),
                            spans + ((factor,) if factor else ()),
                            active_sum + active,
                            restore_sum + recovery,
                        )
                        if (
                            units not in destination
                            or candidate[0] < destination[units][0] - 1e-10
                        ):
                            destination[units] = candidate
        result = []
        if not mandatory:
            result.append(
                LayoutOption(
                    (),
                    (),
                    0,
                    empty_action,
                    baseline_active,
                    baseline_active,
                    baseline_restore,
                    empty_action,
                    0,
                )
            )
        for units, (score, states, spans, active, recovery) in sorted(terminal.items()):
            result.append(
                LayoutOption(
                    states,
                    spans,
                    units / 8,
                    score - future * baseline_time,
                    baseline_active,
                    active,
                    recovery,
                    action(states, spans),
                    0,
                )
            )
        self.cache[key] = result
        while len(self.cache) > 128:
            self.cache.popitem(last=False)
        return result

    def build_menus(self, inputs, *, budget, current_layouts):
        self.demand_posterior_diagnostics = {}
        prepared, state_menus, ideal = {}, {}, {}
        for group, (data, runtime) in inputs.items():
            rows, native = self.rows(data)
            # Demand-domain representatives plus resident sites keep reuse visible.
            sites = tuple(
                sorted(
                    {int(e) // 64 * 64 for e, _, _ in rows if e >= 64}
                    | {
                        s
                        for s in set(runtime.states) | runtime.pending_states
                        if 0 < s <= data.current_prefix_limit and s % 64 == 0
                    }
                )
            )
            prepared[group] = rows, native, data, runtime, sites
            ideal[group] = self.menu(
                rows, native, data, runtime, sites, cap=8 * len(sites)
            )
            state_menus[group] = [
                o
                for o in ideal[group]
                if o.resource_eighths
                <= min(budget, self.core.config.max_local_budget_state_equivalents) * 8
            ]
        a = allocate_options_exact(
            state_menus,
            global_budget_state_equivalents=budget,
            current_layouts=current_layouts,
        )
        b = {
            g: min(menu, key=lambda o: (o.score_ms, o.resource_eighths))
            for g, menu in ideal.items()
        }
        self.last_a, self.last_b = a, b
        menus = {}
        for group, (rows, native, data, runtime, _) in prepared.items():
            owned = set(runtime.states) | runtime.pending_states
            owned.update(
                f.source
                for f in (*runtime.factors.values(), *runtime.pending_factors.values())
            )
            sites = tuple(
                sorted(
                    set(a[group].states)
                    | set(b[group].states)
                    | {
                        s
                        for s in owned
                        if 0 < s <= data.current_prefix_limit and s % 64 == 0
                    }
                )
            )
            menus[group] = self.menu(
                rows,
                native,
                data,
                runtime,
                sites,
                mandatory=a[group].states,
                factors=self.core.config.enable_factors,
                cap=min(budget, self.core.config.max_local_budget_state_equivalents)
                * 8,
            )
        self.diagnostics = dict(
            groups=len(inputs),
            cache_entries=len(self.cache),
            a_units=sum(o.resource_eighths for o in a.values()),
            demand_posterior_diagnostics=dict(self.demand_posterior_diagnostics),
        )
        return menus
