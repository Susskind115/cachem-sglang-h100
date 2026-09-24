"""Request-weighted overlap statistics shared by State and Factor planning."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

DemandKey = tuple[int, int]


def posterior_probabilities(
    counts: Mapping[DemandKey, float],
    *,
    prior: Mapping[DemandKey, float] | None = None,
    prior_strength: float = 0.0,
) -> dict[DemandKey, float]:
    """Mix empirical mass with normalized prior pseudocounts."""
    if not math.isfinite(prior_strength) or prior_strength < 0:
        raise ValueError("prior strength must be finite and nonnegative")

    def checked(source):
        result = {}
        for (endpoint, suffix), weight in source.items():
            if endpoint <= 0 or suffix < 0 or not math.isfinite(weight) or weight < 0:
                raise ValueError("invalid overlap weight or position")
            if weight > 0:
                result[(endpoint, suffix)] = float(weight)
        return result

    weights = checked(counts)
    prior_weights = checked(prior or {})
    prior_mass = math.fsum(prior_weights.values())
    if prior_mass and prior_strength:
        for key, weight in prior_weights.items():
            weights[key] = weights.get(key, 0.0) + prior_strength * (
                weight / prior_mass
            )
    mass = math.fsum(weights.values())
    if not mass:
        return {}
    return {key: weight / mass for key, weight in sorted(weights.items())}


@dataclass(frozen=True)
class DemandSnapshot:
    version: int
    gamma: float
    arrivals: int
    hits: int
    misses: int
    unavailable: int
    joint_counts: tuple[tuple[DemandKey, float], ...]
    observed_mass: float
    squared_hit_mass: float

    @property
    def hit_mass(self) -> float:
        return math.fsum(weight for _, weight in self.joint_counts)

    @property
    def hit_rate(self) -> float:
        return self.hit_mass / self.observed_mass if self.observed_mass else 0.0

    @property
    def effective_sample_size(self) -> float:
        return (
            self.hit_mass**2 / self.squared_hit_mass if self.squared_hit_mass else 0.0
        )

    def probabilities(self, *, prior=None, prior_strength=0.0):
        return posterior_probabilities(
            dict(self.joint_counts), prior=prior, prior_strength=prior_strength
        )


class GroupDemandProfile:
    """Decay on group arrivals, with O(1) updates and immutable read snapshots.

    Each bin stores its value and last update sequence. Only snapshot creation
    visits all bins. Misses and unavailable observations advance the clock but
    never create a positive-overlap sample.
    """

    def __init__(self, *, gamma: float = 0.99):
        if not math.isfinite(gamma) or not 0 < gamma <= 1:
            raise ValueError("decay must lie in (0, 1]")
        self.gamma = float(gamma)
        self.arrivals = 0
        self.hits = 0
        self.misses = 0
        self.unavailable = 0
        self._observed_mass = 0.0
        self._squared_hit_mass = 0.0
        self._bins: dict[DemandKey, tuple[float, int]] = {}
        self._snapshot_cache: DemandSnapshot | None = None

    def observe(self, overlap_tokens: int | None, prompt_tokens: int) -> None:
        if prompt_tokens < 0 or (
            overlap_tokens is not None and not 0 <= overlap_tokens <= prompt_tokens
        ):
            raise ValueError("overlap must lie inside the request")
        self.arrivals += 1
        self._snapshot_cache = None
        self._observed_mass *= self.gamma
        self._squared_hit_mass *= self.gamma * self.gamma
        if overlap_tokens is None:
            self.unavailable += 1
            return
        self._observed_mass += 1.0
        if overlap_tokens == 0:
            self.misses += 1
            return
        self.hits += 1
        key = (overlap_tokens, prompt_tokens - overlap_tokens)
        value, sequence = self._bins.get(key, (0.0, self.arrivals))
        self._bins[key] = (
            value * self.gamma ** (self.arrivals - sequence) + 1.0,
            self.arrivals,
        )
        self._squared_hit_mass += 1.0

    def snapshot(self) -> DemandSnapshot:
        if self._snapshot_cache is not None:
            return self._snapshot_cache
        rows = []
        for key, (value, sequence) in sorted(self._bins.items()):
            weight = value * self.gamma ** (self.arrivals - sequence)
            if weight:
                rows.append((key, weight))
        self._snapshot_cache = DemandSnapshot(
            version=self.arrivals,
            gamma=self.gamma,
            arrivals=self.arrivals,
            hits=self.hits,
            misses=self.misses,
            unavailable=self.unavailable,
            joint_counts=tuple(rows),
            observed_mass=self._observed_mass,
            squared_hit_mass=self._squared_hit_mass,
        )
        return self._snapshot_cache
