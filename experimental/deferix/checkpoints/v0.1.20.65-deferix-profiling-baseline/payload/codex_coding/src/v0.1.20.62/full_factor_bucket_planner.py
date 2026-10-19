"""Exact covered-demand bucket windows over the existing State candidate grid.

For a covered row, suffix prefill is independent of the selected State. The
remaining recovery objective is a finite staircase. Prefix demand masses turn
each distance bucket into an affine interval in H(next_state), allowing a
sliding minimum instead of pairwise State transitions. Mixed groups keep the
unchanged general interval DP.
"""

from collections import deque
import math

import numpy as np

from full_factor_grid_planner import FullFactorGridPlanner, evaluate_grid_layout


class FullFactorBucketPlanner(FullFactorGridPlanner):
    def build_menus(self, inputs, *, budget, current_layouts):
        self.bucket_diagnostics = dict(
            fast_groups=0, fallback_groups=0, fallback_reasons={},
            fast_cache_hits=0, fast_cache_misses=0, window_queries=0,
            window_insertions=0, native_queries=0, final_rescores=0,
            groups={})
        result = super().build_menus(inputs, budget=budget, current_layouts=current_layouts)
        self.diagnostics["bucket"] = self.bucket_diagnostics
        return result

    def _state_menu(self, rows, native, data, runtime, sites, *, cap=32, budget=None):
        report = self.bucket_diagnostics
        reason = ("empty_demand" if not rows else
                  "mixed_or_uncovered" if any(e > self._coverage.get(data.family.family_id, 0)
                                              for e, _, _ in rows) else None)
        if reason is not None:
            report["fallback_groups"] += 1
            report["fallback_reasons"][reason] = report["fallback_reasons"].get(reason, 0) + 1
            report["groups"][data.family.family_id] = dict(path="general", reason=reason)
            return super()._state_menu(rows, native, data, runtime, sites, cap=cap, budget=budget)
        report["fast_groups"] += 1
        report["groups"][data.family.family_id] = dict(path="bucket", candidates=len(sites))
        stats = self.state_dp_diagnostics
        key = ("covered-bucket-v1", rows, native, data.current_prefix_limit,
               data.effective_sample_size, data.capture_row_available,
               runtime.inventory_key(), sites, cap, budget, self.core.config,
               self.demand_posterior_config, self.cost_context(data))
        if key in self.cache:
            stats["cache_hits"] += 1
            report["fast_cache_hits"] += 1
            self.cache.move_to_end(key)
            return self.cache[key]
        stats["cache_misses"] += 1
        report["fast_cache_misses"] += 1

        def remember(options):
            self.cache[key] = options
            while len(self.cache) > 128:
                self.cache.popitem(last=False)
                stats["cache_evictions"] += 1
            return options

        # Use the shared evaluator for calibration validation and exported
        # components, including the physical-State transfer at zero distance.
        empty = evaluate_grid_layout(self, data, runtime, ())
        report["final_rescores"] += 1
        max_states = min(len(sites), cap // 8)
        if max_states < 1:
            return remember([empty])
        endpoints = np.asarray([e for e, _, _ in rows], dtype=np.int64)
        weights = np.asarray([w for _, _, w in rows], dtype=float)
        future = self.core.config.base_future_consumers + data.effective_sample_size
        sources = np.asarray(sites, dtype=np.int64)
        upper = np.asarray(self.restore_buckets, dtype=np.int64)
        if self.chain_restore is not None:
            upper = np.concatenate((upper, 8192 + upper))
            recovery = self.chain_restore.cost
            zero_cost = self.chain_restore.physical_state_ms
        else:
            positive_upper = upper.copy()
            def recovery(distances):
                distances = np.asarray(distances)
                if np.any(distances < 0) or np.any(distances > positive_upper[-1]):
                    raise ValueError("covered recovery distance exceeds calibrated range")
                values = np.full(distances.shape, self.physical_state_ms, dtype=float)
                positive = distances > 0
                values[positive] = self.restore_values[np.searchsorted(positive_upper, distances[positive])]
                return values
            zero_cost = self.physical_state_ms
        rates = np.concatenate(([zero_cost], recovery(upper)))
        upper = np.concatenate(([0], upper))
        lower = np.concatenate(([0], upper[:-1] + 1))
        baseline_recovery = recovery(np.maximum(0, endpoints - native))
        mass_prefix = np.concatenate(([0.0], np.cumsum(weights)))
        baseline_prefix = np.concatenate(([0.0], np.cumsum(weights * baseline_recovery)))

        def H(points):
            return mass_prefix[np.searchsorted(endpoints, points, side="left")]

        def G(points):
            return baseline_prefix[np.searchsorted(endpoints, points, side="left")]

        count = len(sites)
        final = max(int(endpoints[-1]), sites[-1]) + 1
        queries = np.concatenate((sources, [final]))
        query_mass, query_baseline = H(queries), G(queries)
        first_high = int(np.searchsorted(sources, native, side="right"))
        high = sources[first_high:]
        starts = high[:, None] + lower[None, :]
        stops = high[:, None] + upper[None, :] + 1
        start_mass = H(starts)
        band_mass = H(stops) - start_mass
        cumulative = np.cumsum(band_mass * rates[None, :], axis=1)
        previous_bands = np.concatenate((np.zeros((len(high), 1)), cumulative[:, :-1]), axis=1)
        intercept = previous_bands - start_mass * rates[None, :]

        empty_action = self.core._action_cost(runtime, (), (),
                                             capture_row_available=data.capture_row_available)
        single_actions = [self.core._action_cost(runtime, (s,), (),
                                                capture_row_available=data.capture_row_available)
                          for s in sites]
        increments = [value - empty_action for value in single_actions]
        # Entry: prefix recovery/action score, ascending path, reversed tie key.
        previous = [(future * float(query_baseline[i]) + single_actions[i], (s,), (s,))
                    for i, s in enumerate(sites)]
        options = [empty]

        def transitions(entries, need_next):
            windows = [deque() for _ in rates]
            cursors = [first_high] * len(rates)
            low_cursor, low_best = 0, None
            next_entries = [None] * count
            terminal = None
            for j, target in enumerate(queries):
                target = int(target)
                best = None
                # For s <= native, W(s,t)=G(t)-G(s), a prefix-min query.
                while low_cursor < first_high and sites[low_cursor] < target:
                    entry = entries[low_cursor]
                    if entry is not None:
                        value = (entry[0] - future * float(query_baseline[low_cursor]),
                                 entry[2], low_cursor)
                        if low_best is None or value < low_best:
                            low_best = value
                    low_cursor += 1
                if low_best is not None:
                    report["native_queries"] += 1
                    best = (low_best[0] + future * float(query_baseline[j]),
                            low_best[1], low_best[2])
                for band, rate in enumerate(rates):
                    window = windows[band]
                    latest = target - int(lower[band]) - 1
                    cursor = cursors[band]
                    while cursor < count and sites[cursor] <= latest:
                        entry = entries[cursor]
                        if entry is not None:
                            value = (entry[0] + future * float(intercept[cursor-first_high, band]),
                                     entry[2], cursor)
                            while window and value <= window[-1]:
                                window.pop()
                            window.append(value)
                            report["window_insertions"] += 1
                        cursor += 1
                    cursors[band] = cursor
                    # Actual distances were validated above. Beyond the last
                    # band, H is constant, so its terminal query can extend.
                    if band + 1 < len(rates):
                        earliest = target - int(upper[band]) - 1
                        while window and sites[window[0][2]] < earliest:
                            window.popleft()
                    report["window_queries"] += 1
                    if window:
                        value = (window[0][0] + future * float(rate) * float(query_mass[j]),
                                 window[0][1], window[0][2])
                        if best is None or value < best:
                            best = value
                if best is None:
                    continue
                entry = entries[best[2]]
                if j == count:
                    terminal = entry[1]
                elif need_next:
                    next_entries[j] = (best[0] + increments[j],
                                       entry[1] + (target,), (target,) + entry[2])
            return next_entries, terminal

        for used in range(1, max_states + 1):
            next_entries, path = transitions(previous, used < max_states)
            if path is None:
                raise RuntimeError("Covered State DP has no terminal layout")
            option = evaluate_grid_layout(self, data, runtime, path)
            if not math.isfinite(option.score_ms):
                raise ValueError("Nonfinite covered State score")
            options.append(option)
            report["final_rescores"] += 1
            previous = next_entries
        return remember(options)
