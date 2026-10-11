"""Shared discounted Dirichlet means over positive overlap and genuine misses.

Discounted counts are approximate Dirichlet evidence, not IID samples. The
positive prior uses mass-conserving quadrature of observed prompt lengths and
uniform integer overlap endpoints; its total concentration is per group.
"""

from __future__ import annotations

import math
import os
from bisect import bisect_left
from collections.abc import Iterable, Mapping
from dataclasses import dataclass

from sglang.srt.mem_cache.convreplay_demand_profile import DemandKey, DemandSnapshot

DemandRows = tuple[tuple[int, int, float], ...]


@dataclass(frozen=True)
class DemandPosteriorConfig:
    mode: str = "frequency"
    strength: float = 4.0
    position_bins: int = 16
    length_bins: int = 4

    def __post_init__(self) -> None:
        if self.mode not in ("posterior", "frequency"):
            raise ValueError("demand mode must be posterior or frequency")
        if (
            isinstance(self.strength, bool)
            or not isinstance(self.strength, (int, float))
            or not math.isfinite(self.strength)
            or self.strength < 0
        ):
            raise ValueError("demand prior strength must be finite and nonnegative")
        for name in ("position_bins", "length_bins"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
                raise ValueError(f"demand {name} must be a positive integer")

    @classmethod
    def from_env(cls) -> DemandPosteriorConfig:
        return cls(
            mode=os.environ.get("DEFERIX_DEMAND_MODE", "frequency"),
            strength=float(os.environ.get("DEFERIX_DEMAND_PRIOR_STRENGTH", "4")),
            position_bins=int(os.environ.get("DEFERIX_DEMAND_POSITION_BINS", "16")),
            length_bins=int(os.environ.get("DEFERIX_DEMAND_LENGTH_BINS", "4")),
        )


@dataclass(frozen=True)
class DemandPosterior:
    rows: DemandRows
    weighted_rows: DemandRows
    mode: str
    prior_fraction: float
    concentration: float
    empirical_mass: float
    forecast_mass: float
    miss_probability: float
    prior_mass: float
    miss_mass: float
    seed_miss_mass: float
    length_representatives: tuple[tuple[int, float], ...]
    prior_cells: tuple[tuple[int, int, int, int, float], ...]
    config: DemandPosteriorConfig

    @property
    def cache_key(self) -> tuple:
        return (
            self.config,
            self.rows,
            self.weighted_rows,
            self.concentration,
            self.miss_probability,
            self.length_representatives,
        )

    def report(self) -> dict:
        return {
            "mode": self.mode,
            "prior_strength": self.config.strength,
            "position_bins": self.config.position_bins,
            "length_bins": self.config.length_bins,
            "prior_fraction": self.prior_fraction,
            "prior_mass": self.prior_mass,
            "concentration": self.concentration,
            "empirical_mass": self.empirical_mass,
            "forecast_mass": self.forecast_mass,
            "miss_probability": self.miss_probability,
            "miss_mass": self.miss_mass,
            "seed_miss_mass": self.seed_miss_mass,
            "positive_probability": math.fsum(row[2] for row in self.rows),
            "length_representatives": self.length_representatives,
            "prior_cells": tuple(
                {
                    "total_tokens": total,
                    "start": start,
                    "end": end,
                    "representative": endpoint,
                    "pseudocount": mass,
                }
                for total, start, end, endpoint, mass in self.prior_cells
            ),
            "prior_endpoint_counts": tuple(
                (
                    total,
                    sum(
                        end - start + 1
                        for t, start, end, _, _ in self.prior_cells
                        if t == total
                    ),
                )
                for total, _ in self.length_representatives
            ),
            "discount": "approximate Dirichlet evidence from discounted counts",
            "quadrature": (
                "approximate cost integration: empirical rows are exact; prior rows "
                "aggregate disjoint cells of a uniform law over ALL integer endpoints, "
                "not exact point probabilities; observed-length law uses weighted "
                "quantile representatives, with no fabricated total lengths"
            ),
        }


def _length_law(
    lengths: Mapping[int, float], bins: int
) -> tuple[tuple[int, float], ...]:
    items = sorted(
        (length, weight)
        for length, weight in lengths.items()
        if length > 0 and weight > 0
    )
    mass = math.fsum(weight for _, weight in items)
    if not mass:
        return ()
    if len(items) <= bins:
        return tuple((length, weight / mass) for length, weight in items)
    cumulative = []
    running = 0.0
    for _, weight in items:
        running += weight / mass
        cumulative.append(running)
    # Equal-mass quantile slices may split a heavy atom. Each slice retains
    # its whole mass and chooses an actually observed length at its midpoint.
    representatives: dict[int, float] = {}
    for index in range(bins):
        midpoint = (index + 0.5) / bins
        length = items[min(bisect_left(cumulative, midpoint), len(items) - 1)][0]
        weight = (index + 1) / bins - index / bins
        representatives[length] = representatives.get(length, 0.0) + weight
    return tuple(sorted(representatives.items()))


def build_demand_posterior(
    snapshot: DemandSnapshot | None,
    prefix_limit: int,
    *,
    config: DemandPosteriorConfig | None = None,
    counts: Mapping[DemandKey, float] | None = None,
    prompt_lengths: Iterable[int] = (),
) -> DemandPosterior:
    """Return positive rows without renormalizing away genuine miss evidence.

    Snapshot length counts are authoritative. Legacy inputs fall back to
    empirical e+s totals, then explicitly supplied *observed* prompt lengths.
    Frequency mode ignores misses and prior, preserving old count weights.
    """
    config = config if config is not None else DemandPosteriorConfig.from_env()
    if (
        isinstance(prefix_limit, bool)
        or not isinstance(prefix_limit, int)
        or prefix_limit < 0
    ):
        raise ValueError("prefix limit must be a nonnegative integer")
    source = (
        counts
        if counts is not None
        else dict(snapshot.joint_counts)
        if snapshot is not None
        else {}
    )
    positive: dict[DemandKey, float] = {}
    empirical_lengths: dict[int, float] = {}
    for (endpoint, suffix), weight in source.items():
        if (
            isinstance(endpoint, bool)
            or not isinstance(endpoint, int)
            or isinstance(suffix, bool)
            or not isinstance(suffix, int)
            or endpoint < 0
            or suffix < 0
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("invalid demand position or count")
        if endpoint > 0 and weight > 0:
            total = endpoint + suffix
            empirical_lengths[total] = empirical_lengths.get(total, 0.0) + weight
            if endpoint <= prefix_limit:
                positive[(endpoint, suffix)] = float(weight)
    # Use the legacy summation order in frequency mode for exact compatibility.
    empirical_mass = (
        sum(positive.values())
        if config.mode == "frequency"
        else math.fsum(positive.values())
    )
    forecast_mass = max(empirical_mass, 1.0)
    if config.mode == "frequency":
        weighted_rows = tuple(
            (e, s, weight) for (e, s), weight in sorted(positive.items())
        )
        rows = tuple((e, s, weight / empirical_mass) for e, s, weight in weighted_rows)
        return DemandPosterior(
            rows,
            weighted_rows,
            config.mode,
            0.0,
            empirical_mass,
            empirical_mass,
            empirical_mass,
            0.0,
            0.0,
            0.0,
            0.0,
            (),
            (),
            config,
        )

    lengths = (
        dict(getattr(snapshot, "prompt_length_counts", ()))
        if snapshot is not None
        else {}
    )
    if not lengths:
        lengths = empirical_lengths
    if not lengths:
        for length in prompt_lengths:
            if isinstance(length, bool) or not isinstance(length, int) or length < 0:
                raise ValueError("observed prompt length must be a nonnegative integer")
            lengths[length] = lengths.get(length, 0.0) + 1.0
    for length, weight in lengths.items():
        if (
            isinstance(length, bool)
            or not isinstance(length, int)
            or length < 0
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("invalid prompt length count")
    representatives = _length_law(lengths, config.length_bins)
    prior: dict[DemandKey, float] = {}
    cells = []
    for total, length_weight in representatives:
        limit = min(prefix_limit, total)
        bins = min(config.position_bins, limit)
        for index in range(bins):
            start = index * limit // bins + 1
            end = (index + 1) * limit // bins
            endpoint = (start + end) // 2
            key = (endpoint, total - endpoint)
            weight = length_weight * (end - start + 1) / limit
            prior[key] = prior.get(key, 0.0) + weight
            cells.append((total, start, end, endpoint, weight))
    prior_total = math.fsum(prior.values())
    prior_mass = config.strength if prior_total else 0.0
    miss_counts = (
        getattr(snapshot, "miss_length_counts", ()) if snapshot is not None else ()
    )
    seed_miss_mass = (
        getattr(snapshot, "seed_miss_mass", 0.0) if snapshot is not None else 0.0
    )
    if not math.isfinite(seed_miss_mass) or seed_miss_mass < 0:
        raise ValueError("invalid seed miss mass")
    for length, weight in miss_counts:
        if (
            isinstance(length, bool)
            or not isinstance(length, int)
            or length < 0
            or not math.isfinite(weight)
            or weight < 0
        ):
            raise ValueError("invalid miss length count")
    miss_mass = max(
        math.fsum(weight for _, weight in miss_counts) - seed_miss_mass, 0.0
    )
    concentration = math.fsum((empirical_mass, miss_mass, prior_mass))
    weights = dict(positive)
    if prior_mass:
        for key, weight in prior.items():
            weights[key] = weights.get(key, 0.0) + prior_mass * weight / prior_total
    rows = tuple(
        (e, s, weight / concentration)
        for (e, s), weight in sorted(weights.items())
        if weight > 0
    )
    weighted_rows = tuple(
        (e, s, probability * forecast_mass) for e, s, probability in rows
    )
    return DemandPosterior(
        rows,
        weighted_rows,
        config.mode,
        prior_mass / concentration if concentration else 0.0,
        concentration,
        empirical_mass,
        forecast_mass,
        miss_mass / concentration if concentration else 0.0,
        prior_mass,
        miss_mass,
        seed_miss_mass,
        representatives,
        tuple(
            (total, start, end, endpoint, prior_mass * weight / prior_total)
            for total, start, end, endpoint, weight in cells
        ),
        config,
    )
