"""Natural prefix-tree State placement with a bounded exact-node LRU."""

from __future__ import annotations

from dataclasses import dataclass


Route = tuple[str, int]


def _same_target(left, right) -> bool:
    if left is None or right is None:
        return False
    if left is right:
        return True
    matches = getattr(left, "matches", None)
    return bool(matches(right)) if matches is not None else left == right


@dataclass
class NaturalStateCandidate:
    route: Route
    identity: object
    kind: str
    serial: int
    last_used: int
    resident: bool = True


class NaturalTreeStatePlanner:
    """Maintain one natural State candidate per observed request.

    A branching boundary takes precedence over the final natural track
    boundary, matching the conservative SGLang extra-buffer behavior. The
    history is larger than the resident set so an evicted exact boundary can
    return after a later hit without retaining unbounded metadata.
    """

    def __init__(self, *, capacity: int = 64, history_capacity: int | None = None):
        if type(capacity) is not int or capacity <= 0:
            raise ValueError("natural-tree State capacity must be positive")
        if history_capacity is None:
            history_capacity = capacity * 4
        if type(history_capacity) is not int or history_capacity < capacity:
            raise ValueError("natural-tree history capacity must cover residents")
        self.capacity = capacity
        self.history_capacity = history_capacity
        self.generation = 0
        self.serial = 0
        self.history: dict[Route, NaturalStateCandidate] = {}
        self.last_route: Route | None = None
        self.stats = dict(
            observations=0,
            branch_candidates=0,
            track_candidates=0,
            duplicate_candidates=0,
            resident_evictions=0,
            history_evictions=0,
            physical_evictions=0,
            touches=0,
        )

    def observe(
        self,
        *,
        group: str,
        branch_endpoint: int | None,
        track_endpoint: int | None,
        branch_identity,
        track_identity,
    ) -> dict[Route, object]:
        self.stats["observations"] += 1
        self.serial += 1
        self.generation += 1

        endpoint = int(branch_endpoint or 0)
        identity = branch_identity
        kind = "branch"
        if endpoint <= 0:
            endpoint = int(track_endpoint or 0)
            identity = track_identity
            kind = "track"
        if endpoint <= 0 or identity is None:
            self.last_route = None
            return self.desired()

        route = (str(group), endpoint)
        self._add_or_touch(route, identity, kind)
        if self.last_route is None:
            self.last_route = self._find_exact(endpoint, identity)
        return self.desired()

    def touch(self, route: Route) -> None:
        candidate = self.history.get((str(route[0]), int(route[1])))
        if candidate is None:
            return
        self.serial += 1
        candidate.last_used = self.serial
        if not candidate.resident:
            candidate.resident = True
            self._make_capacity()
        self.stats["touches"] += 1

    def evict_resident(self, route: Route) -> dict[Route, object] | None:
        candidate = self.history.get((str(route[0]), int(route[1])))
        if candidate is None or not candidate.resident:
            return None
        candidate.resident = False
        self.generation += 1
        self.stats["physical_evictions"] += 1
        self._make_history_capacity()
        return self.desired()

    def desired(self) -> dict[Route, object]:
        return {
            candidate.route: candidate.identity
            for candidate in self.history.values()
            if candidate.resident
        }

    def _add_or_touch(self, route: Route, identity, kind: str) -> None:
        old = self.history.get(route)
        if old is not None and _same_target(old.identity, identity):
            old.kind = kind if kind == "branch" else old.kind
            old.last_used = self.serial
            old.resident = True
            self.stats["duplicate_candidates"] += 1
            self.last_route = old.route
            self._make_capacity()
            self._make_history_capacity()
            return

        exact = self._find_exact(route[1], identity)
        if exact is not None:
            exact.kind = kind if kind == "branch" else exact.kind
            exact.last_used = self.serial
            exact.resident = True
            self.stats["duplicate_candidates"] += 1
            self.last_route = exact.route
            self._make_capacity()
            self._make_history_capacity()
            return

        if old is not None:
            self.history.pop(route)
        self.history[route] = NaturalStateCandidate(
            route=route,
            identity=identity,
            kind=kind,
            serial=self.serial,
            last_used=self.serial,
        )
        self.last_route = route
        self.stats[f"{'branch' if kind == 'branch' else 'track'}_candidates"] += 1
        self._make_capacity()
        self._make_history_capacity()

    def _make_capacity(self) -> None:
        residents = [item for item in self.history.values() if item.resident]
        while len(residents) > self.capacity:
            victim = min(residents, key=lambda item: (item.last_used, item.serial))
            victim.resident = False
            residents.remove(victim)
            self.stats["resident_evictions"] += 1

    def _make_history_capacity(self) -> None:
        while len(self.history) > self.history_capacity:
            victim = min(
                self.history.values(),
                key=lambda item: (item.resident, item.last_used, item.serial),
            )
            if victim.resident:
                break
            del self.history[victim.route]
            self.stats["history_evictions"] += 1

    def _find_exact(self, endpoint: int, identity) -> NaturalStateCandidate | None:
        return next((
            candidate for candidate in self.history.values()
            if candidate.route[1] == endpoint
            and _same_target(candidate.identity, identity)
        ), None)

    def retarget(self, old_route: Route, new_route: Route, identity) -> bool:
        old = self.history.pop((str(old_route[0]), int(old_route[1])), None)
        if old is None:
            return False
        self.serial += 1

        new_route = str(new_route[0]), int(new_route[1])
        exact = self._find_exact(new_route[1], identity)
        if exact is not None:
            exact.last_used = self.serial
            exact.resident = True
            exact.kind = old.kind
            self.last_route = exact.route
        else:
            old.route = new_route
            old.identity = identity
            old.last_used = self.serial
            old.resident = True
            self.history[new_route] = old
            self.last_route = new_route
        self._make_capacity()
        self._make_history_capacity()
        return True
