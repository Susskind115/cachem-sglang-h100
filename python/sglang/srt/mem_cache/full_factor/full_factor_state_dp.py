"""Budget-bounded State interval DP for the opt-in A-stage shadow solver.

Demand, calibrated service costs, inventory action costs, and global allocation
remain owned by the existing planners. Only local State menu construction is
specialized here.
"""

import numpy as np

from sglang.srt.mem_cache.full_factor.full_factor_state_planner import FullFactorStatePlanner, _validate_budget
from sglang.srt.mem_cache.convreplay_unified_value import LayoutOption


def _counters():
    return dict(service_evaluations=0, service_rows=0, dp_transitions=0,
                cache_hits=0, cache_misses=0, cache_evictions=0,
                exact_comparisons=0, exact_path_evaluations=0)


class FullFactorStateDPPlanner(FullFactorStatePlanner):
    def build_menus(self, inputs, *, budget, current_layouts):
        _validate_budget(budget)
        self.demand_posterior_diagnostics = {}
        self.state_dp_diagnostics = _counters()
        cap = min(budget, self.core.config.max_local_budget_state_equivalents) * 8
        menus = {}
        for group, (data, runtime) in inputs.items():
            rows, native = self.rows(data)
            sites = tuple(sorted(
                {int(e) // 64 * 64 for e, _, _ in rows if e >= 64}
                | {s for s in set(runtime.states) | runtime.pending_states
                   if 0 < s <= data.current_prefix_limit and s % 64 == 0}
            ))
            menus[group] = self._state_menu(
                rows, native, data, runtime, sites, cap=cap, budget=budget)
        self.diagnostics = dict(
            groups=len(inputs), cache_entries=len(self.cache),
            demand_posterior_diagnostics=dict(self.demand_posterior_diagnostics),
            **self.state_dp_diagnostics,
        )
        return menus

    def _state_menu(self, rows, native, data, runtime, sites, *, cap=32,
                    budget=None):
        stats = self.__dict__.setdefault("state_dp_diagnostics", _counters())
        # A namespace keeps inherited menu() cache entries independent. Include
        # config as well as the old semantic key and the actual global budget.
        key = (
            "state-interval-dp", rows, native, data.current_prefix_limit,
            data.effective_sample_size, data.capture_row_available,
            runtime.inventory_key(), sites, (), False, cap,
            self.demand_posterior_config, self.cost_context(data),
            self.core.config, budget,
        )
        if key in self.cache:
            stats["cache_hits"] += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        stats["cache_misses"] += 1

        def remember(result):
            self.cache[key] = result
            while len(self.cache) > 128:
                self.cache.popitem(last=False)
                stats["cache_evictions"] += 1
            return result

        def action(states):
            return self.core._action_cost(
                runtime, states, (),
                capture_row_available=data.capture_row_available)

        empty_action = action(())
        if not rows:
            return remember([LayoutOption(
                (), (), 0, empty_action, 0, 0, 0, empty_action, 0)])

        endpoints = np.asarray([r[0] for r in rows])
        totals = np.asarray([r[0] + r[1] for r in rows])
        weights = np.asarray([r[2] for r in rows])
        future = self.core.config.base_future_consumers + data.effective_sample_size

        def components(total, targets, ends):
            stats["service_evaluations"] += 1
            stats["service_rows"] += len(ends)
            return self.service_components(total, targets, ends, data)

        baseline = components(totals, np.minimum(endpoints, native), endpoints)
        baseline_time, baseline_active, baseline_restore = (
            float(values @ weights) for values in baseline)
        empty = LayoutOption(
            (), (), 0, empty_action, baseline_active, baseline_active,
            baseline_restore, empty_action, 0)
        count = len(sites)
        max_states = min(count, cap // 8)
        if max_states < 1:
            return remember([empty])

        # rows() sorts by (endpoint, suffix), so every interval is contiguous.
        starts = np.searchsorted(endpoints, sites, side="left")
        bounds = (*map(int, starts), len(rows))

        def cumulative(values, w):
            result = np.empty((3, len(w) + 1), dtype=float)
            result[:, 0] = 0.0
            for destination, component in zip(result, values):
                np.cumsum(component * w, out=destination[1:])
            return result

        baseline_prefix = cumulative(baseline, weights)
        services, prefixes = [], []
        single_actions = tuple(action((source,)) for source in sites)
        deltas = tuple(value - empty_action for value in single_actions)
        for source, start in zip(sites, starts):
            e = endpoints[start:]
            values = components(
                totals[start:], np.minimum(e, max(source, native)), e)
            services.append(values)
            prefixes.append(cumulative(values, weights[start:]))

        # Bound accumulated prefix/subtraction and path-addition roundoff. Only
        # comparisons near AB's tolerance need the original interval reductions.
        service_scale = max(
            float(np.sum(np.abs(baseline[0] * weights))),
            *(float(np.sum(np.abs(values[0] * weights[start:])))
              for values, start in zip(services, starts)),
        )
        action_scale = abs(empty_action) + sum(map(abs, single_actions))
        roundoff = (np.finfo(float).eps * 32 * (len(rows) + max_states + 1)
                    * max(1.0, abs(future) * service_scale * (max_states + 1)
                          + action_scale * (2 * max_states + 1)))
        site_index = {source: i for i, source in enumerate(sites)}
        exact_paths = {}

        def exact_path(states, last):
            """Replay AB's reductions and additions, without reevaluating service."""
            identity = (states, last)
            if identity in exact_paths:
                return exact_paths[identity]
            stats["exact_path_evaluations"] += 1
            first = bounds[site_index[states[0]]]
            initial = tuple(float(values[:first] @ weights[:first])
                            for values in baseline)
            score = future * initial[0] + single_actions[site_index[states[0]]]
            active, recovery = initial[1:]
            for position, source in enumerate(states):
                at_end = position + 1 == len(states)
                if at_end and not last:
                    break
                i = site_index[source]
                j = count if at_end else site_index[states[position + 1]]
                start, stop = bounds[i], bounds[j]
                length = stop - start
                costs = tuple(float(values[:length] @ weights[start:stop])
                              for values in services[i])
                next_action = 0 if j == count else deltas[j]
                edge = future * costs[0] + 0.0 + next_action
                score = score + edge
                active = active + costs[1]
                recovery = recovery + costs[2]
            result = (score, states, active, recovery)
            exact_paths[identity] = result
            return result

        tables = [dict() for _ in sites]
        terminal = {}
        for i, source in enumerate(sites):
            initial = baseline_prefix[:, bounds[i]]
            tables[i][1] = (
                future * float(initial[0]) + single_actions[i],
                (source,), float(initial[1]), float(initial[2]))

        # Preserve AB's i -> j -> insertion-ordered occupancy traversal. A
        # future transition never reduces occupancy, so capping K here is exact.
        for i, source in enumerate(sites):
            for j in range(i + 1, count + 1):
                last = j == count
                length = bounds[j] - bounds[i]
                cost, active, recovery = prefixes[i][:, length]
                next_action = 0 if last else deltas[j]
                edge = future * float(cost) + 0.0 + next_action
                destination = terminal if last else tables[j]
                for used, (score, states, active_sum, restore_sum) in tables[i].items():
                    units = used + (0 if last else 1)
                    if units > max_states:
                        continue
                    stats["dp_transitions"] += 1
                    candidate = (
                        score + edge,
                        states + (() if last else (sites[j],)),
                        active_sum + float(active), restore_sum + float(recovery))
                    previous = destination.get(units)
                    if previous is not None:
                        if abs(candidate[0] - previous[0]) <= 1e-10 + roundoff:
                            stats["exact_comparisons"] += 1
                            candidate = exact_path(candidate[1], last)
                            previous = exact_path(previous[1], last)
                            destination[units] = previous
                        if not candidate[0] < previous[0] - 1e-10:
                            continue
                    destination[units] = candidate

        result = [empty]
        # Global allocation compares raw floats, without AB's local tolerance.
        # Reconstruct every returned path in AB's original segment grouping;
        # a whole-layout dot or prefix subtraction would change exact ties.
        for units, entry in sorted(terminal.items()):
            score, states, active, recovery = exact_path(entry[1], True)
            result.append(LayoutOption(
                states, (), float(units), score - future * baseline_time,
                baseline_active, active, recovery, action(states), 0))
        return remember(result)
