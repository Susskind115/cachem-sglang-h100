"""Opt-in precise State valuation with partial existing Factor coverage.

This module is deliberately State-only. It models the already installed
continuous Factor prefix supplied by ``set_coverage``; it does not account for
new Factor spans selected by the original A/B planner. Existing Factor A/B and
the linear-cost planner keep their own service models.
"""

from collections.abc import Mapping
from statistics import median

import numpy as np

from full_factor_bucket_planner import FullFactorBucketPlanner
from full_factor_grid_planner import FullFactorGridPlanner


class PartialCoverageServiceMixin:
    """Use the calibrated route through a partial existing Factor prefix."""

    partial_coverage_model = "precise_partial_v1"

    def _partial_coverage_for(self, data):
        depth = self._coverage.get(data.family.family_id, 0)
        if (isinstance(depth, bool) or not isinstance(depth, int)
                or depth < 0 or depth > data.current_prefix_limit):
            raise ValueError("partial Factor coverage must fit the current prefix")
        return depth

    def cost_context(self, data):
        return super().cost_context(data) + (self.partial_coverage_model,)

    def service_components(self, totals, targets, endpoints, data):
        depth = self._partial_coverage_for(data)
        totals, targets, endpoints = np.broadcast_arrays(
            np.asarray(totals), np.asarray(targets), np.asarray(endpoints)
        )
        values = (totals, targets, endpoints)
        if any(value.dtype.kind not in "iuf" or np.any(~np.isfinite(value))
               or np.any(value != np.floor(value)) for value in values):
            raise ValueError("service lengths must be finite integers")
        if (np.any(targets < 0) or np.any(targets > endpoints)
                or np.any(endpoints < 0)
                or np.any(endpoints > data.current_prefix_limit)
                or np.any(totals < endpoints) or np.any(totals > 16384)):
            raise ValueError("invalid State, endpoint, suffix, or context length")

        native = int(round(median(data.native_history))) if data.native_history else 0
        native = max(0, min(native, data.current_prefix_limit))
        effective = np.maximum(targets, np.minimum(endpoints, native))

        # A request ending inside the installed Factor prefix can always use
        # Factor. For a deeper endpoint, Factor is useful only when the source
        # State lies strictly before the coverage boundary.
        use_factor = (endpoints <= depth) | (effective < depth)
        factor_endpoint = np.minimum(endpoints, depth)
        prefill_endpoint = np.where(use_factor, factor_endpoint, effective)
        distance = np.where(use_factor, factor_endpoint - effective, 0)
        active = totals - prefill_endpoint

        recovery = np.zeros(distance.shape, dtype=float)
        positive = use_factor & (distance > 0)
        if self.chain_restore is not None:
            factor_distances = distance[use_factor]
            if np.any(factor_distances > 16384):
                raise ValueError("partial recovery distance exceeds calibrated range")
            recovery[use_factor] = self.chain_restore.cost(factor_distances)
        else:
            factor_distances = distance[use_factor]
            if np.any(factor_distances > self.restore_buckets[-1]):
                raise ValueError("partial recovery distance exceeds calibrated range")
            recovery[use_factor] = self.physical_state_ms
            recovery[positive] = self.restore_values[
                np.searchsorted(self.restore_buckets, distance[positive])
            ]
        cost = self.prefill.cost(active, prefill_endpoint) + recovery
        return cost, active, recovery


class FullFactorPartialStateDPPlanner(PartialCoverageServiceMixin,
                                      FullFactorGridPlanner):
    """Full-grid State DP using precise partial-coverage service costs.

    The class is a comparison arm only. It inherits grid geometry, State DP,
    action costs, and global allocation; only the service valuation is changed.
    """

    candidate_policy = "grid_replace"


class FullFactorPartialBucketPlanner(PartialCoverageServiceMixin,
                                     FullFactorBucketPlanner):
    """Partial-coverage valuation with the same bucket fast path as v1."""

    candidate_policy = "grid_replace"


__all__ = ("PartialCoverageServiceMixin", "FullFactorPartialStateDPPlanner",
           "FullFactorPartialBucketPlanner")
