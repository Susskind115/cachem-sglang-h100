"""Planner-local SPC tail evidence; never written to shared demand history."""

from dataclasses import dataclass
import math
from numbers import Real


__all__ = ("LinearStatePriorConfig",)


@dataclass(frozen=True)
class LinearStatePriorConfig:
    mode: str = "none"
    strength: float = 2.0
    lattice_sigma: float = 0.1
    support_lattices: int = 16

    def __post_init__(self):
        if self.mode not in ("none", "tail"):
            raise ValueError("linear State prior mode must be none or tail")
        if (isinstance(self.strength, bool) or not isinstance(self.strength, Real)
                or not math.isfinite(self.strength) or self.strength < 0):
            raise ValueError("linear State prior strength must be finite and nonnegative")
        if (isinstance(self.lattice_sigma, bool)
                or not isinstance(self.lattice_sigma, Real)
                or not math.isfinite(self.lattice_sigma) or self.lattice_sigma <= 0):
            raise ValueError("linear State prior lattice_sigma must be finite and positive")
        if (isinstance(self.support_lattices, bool)
                or not isinstance(self.support_lattices, int)
                or self.support_lattices < 0):
            raise ValueError("linear State prior support_lattices must be a nonnegative integer")


def tail_prior_rows(prefix_limit, config):
    """Include the last lattice and up to support_lattices preceding lattices."""
    if (isinstance(prefix_limit, bool) or not isinstance(prefix_limit, int)
            or not 0 <= prefix_limit <= 16384):
        raise ValueError("linear State prior prefix must be an integer within [0,16384]")
    if config.mode == "none" or config.strength == 0:
        return ()
    end = prefix_limit // 64 * 64
    raw = tuple((endpoint, 0, math.exp(-((end - endpoint) / 64)
                                     / config.lattice_sigma))
                for endpoint in range(max(64, end - config.support_lattices * 64),
                                      end + 1, 64))
    total = math.fsum(weight for _, _, weight in raw)
    return tuple((endpoint, suffix, weight / total)
                 for endpoint, suffix, weight in raw if weight > 0)
