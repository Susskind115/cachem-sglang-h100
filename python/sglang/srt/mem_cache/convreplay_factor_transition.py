"""Explicit Factor payload/view lifetimes over the existing physical page pool."""

from dataclasses import dataclass
import logging

logger = logging.getLogger(__name__)


@dataclass
class FactorInstall:
    pool: object
    ref: object
    ready_event: object = None
    prefix_identity: str | None = None
    prefix_tokens: tuple | None = None
    source_generation: int = 0
    owner: object = None
    phase: str = "ready"
    extra_key: object = None


class FactorPlanTransition:
    def __init__(self, entries, *, detach, release, state_waiting):
        self.entries = entries
        self.detach = detach
        self.release = release
        self.state_waiting = state_waiting
        self.desired = {}
        self.counts = dict(
            reserved=0, captured=0, ready=0, retired=0, released=0, reused=0
        )

    def wanted(self, route, record):
        return self.desired.get(route) == (
            record.ref.source.token_length,
            record.prefix_identity,
        )

    def reusable(self, route, record):
        if record.phase == "retiring":
            return False
        if self.wanted(route, record):
            return True
        # An interior endpoint view shares the desired parent's pages. It does
        # not create a separate installation or an extra memory charge.
        return any(
            parent.phase == "ready"
            and key[0] == route[0]
            and self.wanted(key, parent)
            and record.ref.source == parent.ref.source
            and set(record.ref.pages).issubset(parent.ref.pages)
            for key, parent in self.entries.items()
        )

    def update(self, desired):
        self.desired = dict(desired)
        for route, record in tuple(self.entries.items()):
            if (
                record.phase in ("reserved", "captured", "binding")
                or route in self.desired
            ) and not self.wanted(route, record):
                self.retire(route, record)

    def current(self, route, record):
        return self.entries.get(route) is record and record.phase != "retiring"

    def pending_groups(self):
        return {
            route[0]
            for route, desired in self.desired.items()
            if route not in self.entries
            or self.entries[route].phase != "ready"
            or not self.wanted(route, self.entries[route])
        }

    def uses_source(self, route):
        return any(
            key[0] == route[0] and record.ref.source.token_length == route[1]
            for key, record in self.entries.items()
        )

    def record(self, action, route, item):
        self.counts[action] += 1
        logger.info(
            "ConvReplay Factor lifecycle action=%s group=%s source=%d stop=%d generation=%d",
            action,
            route[0],
            item.ref.source.token_length,
            route[1],
            item.ref.pages[0].generation,
        )

    def publish(self, route, record):
        if not self.current(route, record) or not self.wanted(route, record):
            return False
        record.phase = "ready"
        self.record("ready", route, record)
        self.settle()
        return True

    def cancel_owner(self, owner):
        for route, record in tuple(self.entries.items()):
            if record.owner == owner and record.phase in ("reserved", "captured"):
                self.retire(route, record)

    def retire(self, route, record):
        if self.entries.get(route) is not record:
            return
        if record.phase != "retiring":
            record.phase = "retiring"
            self.detach(route, record)
            self.record("retired", route, record)
        if not record.pool.has_readers(record.ref):
            self.release(route, record)
            record.pool.retire(record.ref)
            del self.entries[route]
            self.record("released", route, record)

    def settle(self, *, pressure=False):
        waiting = self.pending_groups() | self.state_waiting()
        for route, record in tuple(self.entries.items()):
            if record.phase == "retiring" or (
                not self.reusable(route, record)
                and (pressure or route[0] not in waiting)
            ):
                self.retire(route, record)
