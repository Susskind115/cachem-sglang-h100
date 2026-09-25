"""State desired/inventory reconciliation with reader and Factor dependencies."""

from dataclasses import dataclass
import logging
from typing import Callable

logger = logging.getLogger(__name__)


@dataclass(eq=False)
class StateInstall:
    route: tuple[str, int]
    identity: str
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
        self.desired: dict[tuple[str, int], str] = {}
        self.entries: dict[tuple[str, int], StateInstall] = {}
        self.generation = -1
        self.counts = dict(reserved=0, captured=0, ready=0, retired=0, released=0)

    def update(self, generation, desired):
        if generation < self.generation:
            raise ValueError("State layout generation went backwards")
        self.generation = generation
        self.desired = dict(desired)
        for ticket in tuple(self.entries.values()):
            identity = self.desired.get(ticket.route)
            if identity == ticket.identity:
                continue
            if ticket.phase != "ready" or identity is not None:
                self.retire(ticket)
        self.settle()

    def current(self, ticket):
        return (
            self.entries.get(ticket.route) is ticket
            and self.desired.get(ticket.route) == ticket.identity
            and ticket.phase != "retiring"
        )

    def reserve(self, route, identity, owner):
        self.settle()
        if self.desired.get(route) != identity:
            return None
        existing = self.entries.get(route)
        if existing is not None:
            return (
                existing
                if existing.owner == owner and existing.phase == "reserved"
                else None
            )
        ref = self._reserve_slot()
        if ref is None:
            self.reclaim()
            self.settle()
            ref = self._reserve_slot()
        if ref is None:
            # Under pressure only obsolete objects may yield space. A reader
            # can delay reclamation, even when its object stops accepting hits.
            for old in tuple(self.entries.values()):
                if self.desired.get(old.route) == old.identity:
                    continue
                self.retire(old)
                ref = self._reserve_slot()
                if ref is not None:
                    break
        if ref is None:
            return None
        ticket = StateInstall(route, identity, owner, ref)
        self.entries[route] = ticket
        self._record("reserved", ticket)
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

    def _reserve_slot(self):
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
            if ticket.phase == "ready" and self.desired.get(route) == ticket.identity
        }
        waiting_groups = {route[0] for route in self.desired.keys() - ready}
        waiting_groups.update(self.waiting_groups())
        for ticket in tuple(self.entries.values()):
            if ticket.phase == "retiring" or (
                self.desired.get(ticket.route) != ticket.identity
                and (pressure or ticket.route[0] not in waiting_groups)
            ):
                self.retire(ticket)
