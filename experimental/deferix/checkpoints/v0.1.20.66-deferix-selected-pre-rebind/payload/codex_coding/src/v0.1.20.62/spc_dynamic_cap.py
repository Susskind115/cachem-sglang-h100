"""Pure, round-causal K limits for one SPC solve per group per planning round.

This module neither filters sources nor changes scores or global allocation.
The caller solves once using cap_for() or replays a cached menu, then records the
FINAL globally selected K, rather than the local solver's candidate count. Cached
feedback uses the menu's actual cap, without querying a new cap to validate it.
No same-round retry is needed.

Arrivals are cumulative observations, not timestamped events. A group's first
known count is treated as its current delta (with zero prior heat), even if those
arrivals are historical. For skipped rounds, all delta is credited at observation
time with the ONE-round arrival weight; only old heat gets the full gap decay.
An omitted group keeps its cumulative count and still decays on every round.
"""

from dataclasses import asdict, dataclass
import math


def _nonnegative_int(name: str, value: int) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        raise ValueError(f"{name} must be a nonnegative integer")


def _group_name(group: str) -> None:
    if not isinstance(group, str) or not group:
        raise ValueError("group must be a nonempty string")


def _finite_number(name: str, value: float) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(value)
    ):
        raise ValueError(f"{name} must be a finite number")


@dataclass(frozen=True)
class CapConfig:
    """global_budget is the explicit hard budget; 272 is only the default.

    Minimums, ownership protection and quantum alignment yield to the hard N/B
    limits. shrink_fraction bounds the reduction BEFORE upward quantum rounding.
    """

    global_budget: int = 272
    min_cap: int = 4
    quantum: int = 4
    half_life_rounds: float = 4
    headroom: int = 4
    near_fraction: float = 0.75
    shrink_fraction: float = 0.25

    def __post_init__(self) -> None:
        for name in ("global_budget", "min_cap", "quantum", "headroom"):
            _nonnegative_int(name, getattr(self, name))
        if self.quantum == 0:
            raise ValueError("quantum must be positive")
        for name in ("half_life_rounds", "near_fraction", "shrink_fraction"):
            _finite_number(name, getattr(self, name))
        if self.half_life_rounds <= 0:
            raise ValueError("half_life_rounds must be positive")
        if not 0 < self.near_fraction <= 1:
            raise ValueError("near_fraction must be in (0, 1]")
        if not 0 <= self.shrink_fraction <= 1:
            raise ValueError("shrink_fraction must be in [0, 1]")


@dataclass(frozen=True)
class _Selection:
    round_id: int
    selected: int
    cap: int


class DynamicCapController:
    """Single-owner controller; queries never update decision state.

    begin_round() freezes heat and prior feedback. record_selection() accepts at
    most one result per group per round and stages it for the next begin_round().
    This includes cached-menu feedback: once per group per round, next round only.
    A group without new feedback retains its last recorded selection/actual cap;
    repeated reads or skipped feedback do not compound expansion or shrinkage.
    Query receipts validate new caps but never participate in cap decisions.
    """

    def __init__(self, config: CapConfig):
        if not isinstance(config, CapConfig):
            raise ValueError("config must be a CapConfig")
        self._config = config
        self._decay_exponent = -math.log(2) / config.half_life_rounds
        self._decay_per_round = math.exp(self._decay_exponent)
        self._arrival_weight = -math.expm1(self._decay_exponent)
        self._round_id: int | None = None
        self._counts: dict[str, int] = {}
        self._deltas: dict[str, int] = {}
        self._heat: dict[str, float] = {}
        self._total_heat = 0.0
        self._heat_targets: dict[str, int] = {}
        self._planning_view: dict[str, _Selection] = {}
        self._pending: dict[str, _Selection] = {}
        self._issued_caps: dict[str, set[int]] = {}

    def _round_up(self, value: int) -> int:
        quantum = self._config.quantum
        return ((value + quantum - 1) // quantum) * quantum

    def _require_round(self) -> None:
        if self._round_id is None:
            raise RuntimeError("begin_round must be called first")

    def begin_round(self, round_id: int, arrivals: dict[str, int]) -> None:
        """Validate atomically, decay every group, then publish a new snapshot."""
        _nonnegative_int("round_id", round_id)
        if self._round_id is not None and round_id <= self._round_id:
            raise ValueError("round_id must be strictly increasing")
        if not isinstance(arrivals, dict):
            raise ValueError("arrivals must be a dict of cumulative counts")
        counts = self._counts.copy()
        for group, count in arrivals.items():
            _group_name(group)
            _nonnegative_int("arrival count", count)
            if count < counts.get(group, 0):
                raise ValueError(f"arrival count decreased for {group!r}")
            counts[group] = count

        gap = 1 if self._round_id is None else round_id - self._round_id
        decay = math.exp(self._decay_exponent * gap)
        deltas = {group: count - self._counts.get(group, 0)
                  for group, count in counts.items()}
        try:
            heat = {group: decay * self._heat.get(group, 0.0)
                    + self._arrival_weight * delta
                    for group, delta in deltas.items()}
            total_heat = math.fsum(heat.values())
        except OverflowError as error:
            raise ValueError("arrival counts exceed finite heat range") from error
        if not math.isfinite(total_heat):
            raise ValueError("arrival counts exceed finite heat range")
        targets = {
            group: max(self._config.min_cap, self._round_up(math.ceil(
                self._config.global_budget * (value / total_heat)
            ))) if total_heat else self._config.min_cap
            for group, value in heat.items()
        }

        self._counts = counts
        self._deltas = deltas
        self._heat = heat
        self._total_heat = total_heat
        self._heat_targets = targets
        self._planning_view = {**self._planning_view, **self._pending}
        self._pending = {}
        self._issued_caps = {}
        self._round_id = round_id

    def cap_for(self, group: str, *, legal_sources: int, owned_count: int) -> int:
        """Return a read-only K bound; N is the full legal source count.

        owned_count is the size of the union of legal ready and pending sources,
        without duplicates. It protects search capacity, NOT mandatory retention
        of particular sources. Unknown groups have zero heat and are not enrolled
        by this read. Identical inputs always give the same cap within a round.
        """
        self._require_round()
        _group_name(group)
        _nonnegative_int("legal_sources", legal_sources)
        _nonnegative_int("owned_count", owned_count)
        if owned_count > legal_sources:
            raise ValueError("owned_count cannot exceed legal_sources")
        config = self._config
        target = max(self._heat_targets.get(group, config.min_cap),
                     owned_count, config.min_cap)
        previous = self._planning_view.get(group)
        if previous is not None:
            target = max(target, previous.selected + config.headroom)
            if previous.selected >= config.near_fraction * previous.cap:
                target = max(target, 2 * previous.cap)
            else:
                target = max(target, math.ceil(
                    (1 - config.shrink_fraction) * previous.cap
                ))
        cap = min(self._round_up(target), legal_sources, config.global_budget)
        # Observational receipt only: never read by the cap decision above.
        self._issued_caps.setdefault(group, set()).add(cap)
        return cap

    def record_selection(self, group: str, selected: int, cap: int) -> None:
        """Stage final selected K and actual menu cap for subsequent rounds.

        Accept a cap issued for this group this round OR the actual cap frozen in
        its planning view. The latter permits cached-menu replay even when heat
        has changed the current target, with no new cap query. Cached feedback
        follows the same once-per-group-per-round and next-round-only contract.
        No source identities or oracle are consulted.
        """
        self._require_round()
        _group_name(group)
        _nonnegative_int("selected", selected)
        _nonnegative_int("cap", cap)
        if selected > cap or cap > self._config.global_budget:
            raise ValueError("require 0 <= selected <= cap <= global_budget")
        if group in self._pending:
            raise RuntimeError("selection already recorded for this group/round")
        previous = self._planning_view.get(group)
        if (cap not in self._issued_caps.get(group, ())
                and (previous is None or cap != previous.cap)):
            raise ValueError("cap must be issued this round or match prior actual cap")
        self._pending[group] = _Selection(self._round_id, selected, cap)

    def diagnostics(self) -> dict:
        """Return detached data; mutating the result cannot change decisions."""
        groups = (self._counts.keys() | self._planning_view.keys()
                  | self._pending.keys())
        return {
            "round_id": self._round_id,
            "config": asdict(self._config),
            "decay_per_round": self._decay_per_round,
            "arrival_weight": self._arrival_weight,
            "total_heat": self._total_heat,
            "groups": {
                group: {
                    "arrivals": self._counts.get(group, 0),
                    "delta": self._deltas.get(group, 0),
                    "heat": self._heat.get(group, 0.0),
                    "heat_target": self._heat_targets.get(
                        group, self._config.min_cap),
                    "previous_selection": (asdict(self._planning_view[group])
                                           if group in self._planning_view else None),
                    "pending_selection": (asdict(self._pending[group])
                                          if group in self._pending else None),
                }
                for group in sorted(groups)
            },
        }
