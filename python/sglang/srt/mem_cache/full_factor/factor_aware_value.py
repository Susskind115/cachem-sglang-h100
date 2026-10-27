"""CPU-only counterfactual A/B service cost with externally supplied Factor coverage.

Recovery JSON contract::

    {"restore_ms": {"16": ..., "32": ..., "64": ..., "128": ...,
                    "256": ..., "512": ..., "1024": ..., "2048": ...,
                    "4096": ..., "8192": ...},
     "physical_state_ms": 0.0, "provenance": "measurement identifier",
     "samples": [...]}  # Additional calibration metadata is allowed.

Positive distances use the smallest calibrated upper bucket (recover plus final
State transfer). Zero distance uses physical_state_ms. No interpolation or
extrapolation. Coverage is a continuous prefix [0, depth] of the family's
planning prefix, supplied afresh for each job, not inferred from runtime history.
"""

from collections.abc import Mapping
import json
import math

import numpy as np

from sglang.srt.mem_cache.convreplay_ab_planner import ABIntervalPlanner


RESTORE_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192)


class FactorAwareABPlanner(ABIntervalPlanner):
    def __init__(self, core, cost_path, recovery_cost_path, *, demand_config=None):
        if core.config.enable_factors:
            raise ValueError("Factor-aware A/B requires enable_factors=False")
        super().__init__(core, cost_path, demand_config=demand_config)
        with open(recovery_cost_path) as stream:
            curve = json.load(stream)
        if not isinstance(curve, dict) or not {
            "restore_ms", "physical_state_ms", "provenance"
        } <= set(curve):
            raise ValueError("recovery curve requires restore_ms, physical_state_ms, provenance")
        restore = curve["restore_ms"]
        if not isinstance(restore, dict) or set(restore) != {
            str(bucket) for bucket in RESTORE_BUCKETS
        }:
            raise ValueError("recovery curve requires all buckets through 8192")
        values = [restore[str(bucket)] for bucket in RESTORE_BUCKETS]
        physical = curve["physical_state_ms"]
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(value)
            or value < 0
            for value in (*values, physical)
        ):
            raise ValueError("recovery costs must be finite nonnegative numbers")
        if not isinstance(curve["provenance"], (str, dict)) or not curve["provenance"]:
            raise ValueError("recovery curve requires nonempty provenance")
        self.restore_buckets = np.asarray(RESTORE_BUCKETS)
        self.restore_values = np.asarray(values, dtype=float)
        self.physical_state_ms = float(physical)
        self.curve_key = (tuple(map(float, values)), float(physical))
        self._coverage = {}

    def set_coverage(self, coverage):
        """Replace this job's family-id -> continuous covered-prefix depth snapshot."""
        if not isinstance(coverage, Mapping) or any(
            not isinstance(group, str)
            or not group
            or isinstance(depth, bool)
            or not isinstance(depth, int)
            or depth < 0
            for group, depth in coverage.items()
        ):
            raise ValueError("coverage must map family ids to nonnegative integer depths")
        self._coverage = dict(coverage)

    def cost_context(self, data):
        family_id = data.family.family_id
        return (family_id, self._coverage.get(family_id, 0), self.curve_key)

    def service_components(self, totals, targets, endpoints, data):
        covered = endpoints <= self._coverage.get(data.family.family_id, 0)
        if not np.any(covered):
            return super().service_components(totals, targets, endpoints, data)
        cost = np.empty(endpoints.shape, dtype=float)
        active = np.empty(endpoints.shape, dtype=float)
        recovery_cost = np.zeros(endpoints.shape, dtype=float)
        uncovered = ~covered
        if np.any(uncovered):
            original_cost, original_active, _ = super().service_components(
                totals[uncovered], targets[uncovered], endpoints[uncovered], data
            )
            cost[uncovered] = original_cost
            active[uncovered] = original_active
        distance = endpoints[covered] - targets[covered]
        if np.any(distance < 0) or np.any(distance > self.restore_buckets[-1]):
            raise ValueError("covered recovery distance exceeds calibrated range")
        recovery = np.full(distance.shape, self.physical_state_ms)
        positive = distance > 0
        recovery[positive] = self.restore_values[
            np.searchsorted(self.restore_buckets, distance[positive])
        ]
        active[covered] = totals[covered] - endpoints[covered]
        recovery_cost[covered] = recovery
        cost[covered] = self.service(active[covered]) + recovery
        return cost, active, recovery_cost
