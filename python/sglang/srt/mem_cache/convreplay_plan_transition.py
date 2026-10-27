"""State desired/inventory reconciliation with reader and Factor dependencies."""

from dataclasses import dataclass
import logging
from typing import Callable

logger = logging.getLogger(__name__)


def _same_target(left, right):
    # Missing targets never prove content equality. Native targets carry a
    # relation independently of their optional content digest.
    if left is None or right is None:
        return False
    if left is right:
        return True
    matches = getattr(left, "matches", None)
    return bool(matches(right)) if matches is not None else left == right


@dataclass(eq=False)
class StateInstall:
    route: tuple[str, int]
    identity: object
    owner: str
    ref: object
    phase: str = "reserved"


class StatePlanTransition:
    """One installation ticket per content object; generations do not cancel KEEP.

    Runtime callbacks detach tree bindings and order GPU work before release.
    A captured payload remains pending until its Full-KV binding succeeds.
    """

    def __init__(
        self,
        pool,
        budget: int,
        *,
        detach: Callable,
        release: Callable,
        extra_units=lambda: 0,
        waiting_groups=lambda: set(),
        can_release=lambda ticket: True,
        reclaim=lambda: None,
    ):
        self.pool = pool
        self.budget = budget
        self.detach = detach
        self.release = release
        self.extra_units = extra_units
        self.waiting_groups = waiting_groups
        self.can_release = can_release
        self.reclaim = reclaim
        self.desired: dict[tuple[str, int], object] = {}
        self.entries: dict[tuple[str, int], StateInstall] = {}
        self.generation = -1
        self.counts = dict(reserved=0, captured=0, ready=0, retired=0, released=0)

    def update(self, generation, desired):
        if generation < self.generation:
            raise ValueError("State layout generation went backwards")
        if any(target is None for target in desired.values()):
            raise ValueError("State desired target must not be None")
        self.generation = generation
        self.desired = dict(desired)
        for ticket in tuple(self.entries.values()):
            identity = self.desired.get(ticket.route)
            if _same_target(identity, ticket.identity):
                # KEEP was proved once here. Later completion checks can use
                # the same target object without re-reading its prefix.
                ticket.identity = identity
                continue
            if ticket.phase != "ready" or identity is not None:
                self.retire(ticket)
        self.settle()

    def current(self, ticket):
        return (
            self.entries.get(ticket.route) is ticket
            and _same_target(self.desired.get(ticket.route), ticket.identity)
            and ticket.phase != "retiring"
        )

    def retarget_desired(self, old_route, new_route, identity) -> bool:
        """Move an unmaterialized desired route to an actual capture boundary."""
        old_identity = self.desired.get(old_route)
        if old_identity is None or identity is None:
            return False
        if old_route == new_route:
            return _same_target(old_identity, identity)
        if old_route in self.entries or new_route in self.entries:
            target = self.entries.get(new_route)
            if target is None or not _same_target(target.identity, identity) or target.phase != "ready":
                return False
            self.desired.pop(old_route, None)
            self.desired[new_route] = identity
            return True
        existing = self.desired.get(new_route)
        if existing is not None and not _same_target(existing, identity):
            return False
        self.desired.pop(old_route, None)
        self.desired[new_route] = identity
        return True

    def reserve(self, route, identity, owner, *, diagnostic=None):
        if diagnostic is not None:
            diagnostic["stage"] = "settle"
        self.settle()
        if diagnostic is not None:
            diagnostic["stage"] = "desired"
        if not _same_target(self.desired.get(route), identity):
            if diagnostic is not None:
                diagnostic["code"] = "RESERVE_DESIRED"
            return None
        existing = self.entries.get(route)
        if existing is not None:
            if diagnostic is not None:
                diagnostic.update(
                    code=("REUSED_RESERVED" if existing.owner == owner
                          and existing.phase == "reserved" else "RESERVE_EXISTING"),
                    existing=[existing.owner, existing.phase],
                )
                if existing.owner == owner and existing.phase == "reserved":
                    diagnostic["ref"] = [existing.ref.slot_id, existing.ref.generation]
            return (
                existing
                if existing.owner == owner and existing.phase == "reserved"
                else None
            )
        ref = self._reserve_slot() if diagnostic is None else self._reserve_slot(diagnostic)
        if ref is None:
            if diagnostic is not None:
                diagnostic["stage"] = "reclaim"
            self.reclaim()
            if diagnostic is not None:
                diagnostic["stage"] = "settle_retry"
            self.settle()
            ref = self._reserve_slot() if diagnostic is None else self._reserve_slot(diagnostic)
        if ref is None:
            # Under pressure only obsolete objects may yield space. A reader
            # can delay reclamation, even when its object stops accepting hits.
            for old in tuple(self.entries.values()):
                if _same_target(self.desired.get(old.route), old.identity):
                    continue
                if diagnostic is not None:
                    diagnostic["stage"] = "retire"
                self.retire(old)
                ref = self._reserve_slot() if diagnostic is None else self._reserve_slot(diagnostic)
                if ref is not None:
                    break
        if ref is None:
            if diagnostic is not None:
                diagnostic["code"] = "RESERVE_CAPACITY"
            return None
        ticket = StateInstall(route, identity, owner, ref)
        self.entries[route] = ticket
        if diagnostic is not None:
            diagnostic["stage"] = "reserved_lifecycle"
        self._record("reserved", ticket)
        if diagnostic is not None:
            diagnostic["code"] = "RESERVED_NEW"
            diagnostic["ref"] = [ref.slot_id, ref.generation]
        return ticket

    def _record(self, action, ticket):
        self.counts[action] += 1
        logger.info(
            "ConvReplay State lifecycle action=%s group=%s endpoint=%d owner=%s "
            "slot=%d generation=%d entries=%d",
            action,
            *ticket.route,
            ticket.owner,
            ticket.ref.slot_id,
            ticket.ref.generation,
            len(self.entries),
        )
        observer = getattr(self, "_deferix_observer", None)
        if observer is not None:
            observer.state_record(self, action, ticket)

    def _reserve_slot(self, diagnostic=None):
        if diagnostic is not None:
            # Preserve the original operand evaluation and allocation order.
            diagnostic["stage"] = "capacity_operands"
            capacity = self.pool.capacity
            free = self.pool.available_size()
            extra = self.extra_units()
            budget = self.budget
            attempt = dict(capacity=capacity, free=free, extra=extra, budget=budget)
            diagnostic.setdefault("attempts", []).append(attempt)
            if capacity - free + extra + 1 > budget:
                attempt["status"] = "BUDGET"
                return None
            diagnostic["stage"] = "pool_reserve"
            ref = self.pool.reserve()
            attempt["status"] = "POOL_NOREF" if ref is None else "ALLOCATED"
            return ref
        if (
            self.pool.capacity - self.pool.available_size() + self.extra_units() + 1
            > self.budget
        ):
            return None
        return self.pool.reserve()

    def captured(self, ticket):
        if not self.current(ticket) or ticket.phase != "reserved":
            return False
        ticket.phase = "captured"
        self._record("captured", ticket)
        return True

    def publish(self, ticket):
        if not self.current(ticket) or ticket.phase != "captured":
            return False
        ticket.phase = "ready"
        self._record("ready", ticket)
        self.settle()
        return True

    def cancel_owner(self, owner):
        for ticket in tuple(self.entries.values()):
            if ticket.owner == owner and ticket.phase in ("reserved", "captured"):
                self.retire(ticket)

    def retire(self, ticket):
        if self.entries.get(ticket.route) is not ticket:
            return
        if ticket.phase != "retiring":
            ticket.phase = "retiring"
            self.detach(ticket)
            self._record("retired", ticket)
        if self.pool.ref_counts(ticket.ref)[1] == 0 and self.can_release(ticket):
            self.release(ticket)
            if self.pool.ref_counts(ticket.ref)[0]:
                self.pool.release_cache(ticket.ref)
            else:
                self.pool.discard_reserved(ticket.ref)
            del self.entries[ticket.route]
            self._record("released", ticket)

    def settle(self, *, pressure=False):
        ready = {
            route
            for route, ticket in self.entries.items()
            if ticket.phase == "ready" and _same_target(self.desired.get(route), ticket.identity)
        }
        waiting_groups = {route[0] for route in self.desired.keys() - ready}
        waiting_groups.update(self.waiting_groups())
        for ticket in tuple(self.entries.values()):
            if ticket.phase == "retiring" or (
                not _same_target(self.desired.get(ticket.route), ticket.identity)
                and (pressure or ticket.route[0] not in waiting_groups)
            ):
                self.retire(ticket)
