"""Serving-thread invalidation ledger for P4 fact reuse.

The ledger records event scope only. It never declares a record valid, never
decides physical retirement, and never replaces execution-time rechecks.
Unknown events conservatively invalidate the whole derived fact set.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReclaimImpact:
    all_dirty: bool
    event_count: int
    node_ids: frozenset
    ref_keys: frozenset
    pages: frozenset
    affected_groups: frozenset = frozenset()
    event_affected_records: int = 0
    event_full_dirty: int = 0

    @property
    def full_dirty(self):
        return self.all_dirty


def fact_event_ledger_enabled(store):
    """Install the opt-in default without changing older store behavior."""
    try:
        enabled = getattr(store, "use_fact_event_ledger")
    except AttributeError:
        try:
            store.use_fact_event_ledger = False
        except (AttributeError, TypeError):
            pass
        return False
    return enabled is True


class ReclaimFactEventLedger:
    """Bounded event-to-fact impact state for one reclaim scope."""

    KNOWN = frozenset({
        "publish_key", "allocate", "publish_view", "publish_page_view",
        "acquire", "release_reader", "release_cache", "replace", "rollback",
        "reserve_prefix", "publish", "remove", "clear",
    })

    def __init__(self):
        self.clear()
        self._physical = None

    def bind_physical(self, physical):
        """Bind the scope to the physical eligibility reverse indexes."""
        self._physical = physical

    def clear(self):
        self._all_dirty = False
        self._event_count = 0
        self._node_ids = set()
        self._ref_keys = set()
        self._pages = set()
        self._groups = set()
        self._affected_groups = set()
        self._page_groups = {}
        self._ref_groups = {}
        self._node_groups = {}
        self._event_affected_records = 0
        self._event_full_dirty = 0

    @staticmethod
    def _discard(index, key, group):
        groups = index.get(key)
        if groups is None:
            return
        groups.discard(group)
        if not groups:
            del index[key]

    def unregister(self, group, *, preserve_impact=False):
        """Remove one record from all reverse indexes in this scope."""
        if group not in self._groups:
            return
        self._groups.discard(group)
        if not preserve_impact:
            self._affected_groups.discard(group)
        for index in (self._page_groups, self._ref_groups, self._node_groups):
            for key, groups in tuple(index.items()):
                if group in groups:
                    self._discard(index, key, group)

    def register(self, group, *, pages=(), ref_key=None, node_ids=()):
        """Register a record's immutable selectors for reverse event lookup."""
        self.unregister(group, preserve_impact=True)
        self._groups.add(group)
        for page in tuple(pages):
            self._page_groups.setdefault(page, set()).add(group)
        if ref_key is not None:
            self._ref_groups.setdefault(ref_key, set()).add(group)
        for node_id in tuple(node_ids):
            self._node_groups.setdefault(node_id, set()).add(group)

    def register_record(self, record, *, group=None, pages=None, ref_key=None,
                        node_ids=None):
        """Register a record without consulting pool state."""
        if group is None:
            group = getattr(record, "group", record)
        ref = getattr(record, "ref", None)
        if pages is None:
            pages = getattr(ref, "pages", ())
        if ref_key is None and ref is not None:
            source = getattr(ref, "source", None)
            stop = getattr(ref, "stop", None)
            if source is not None and stop is not None:
                ref_key = (source, stop)
        if node_ids is None:
            node_id = getattr(record, "node_id", None)
            node_ids = () if node_id is None else (node_id,)
        self.register(group, pages=pages, ref_key=ref_key, node_ids=node_ids)

    def register_records(self, records):
        for record in records:
            self.register_record(record)

    @property
    def affected_groups(self):
        if self._all_dirty:
            groups = set(self._groups)
            groups.update(self._physical_all_groups())
            return frozenset(groups)
        return frozenset(self._affected_groups)

    def stats(self):
        return {
            "event_affected_records": len(self.affected_groups),
            "event_full_dirty": self._event_full_dirty,
        }

    def _physical_all_groups(self):
        physical = self._physical
        if physical is None:
            return set()
        try:
            return {
                signature[0].group
                for item in physical._entries.values()
                for signature in (item[0],)
            }
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            return set()

    def _physical_groups(self, pages, ref_key, node_ids, *, include_ref):
        """Resolve selectors through FactorPhysicalEligibility's indexes."""
        physical = self._physical
        if physical is None:
            return set(), True, False
        try:
            page_index = physical._pages
            ref_index = physical._refs
            entries = physical._entries
            if not isinstance(page_index, dict) or not isinstance(ref_index, dict):
                return set(), False, False
            if not isinstance(entries, dict):
                return set(), False, False
            selected = set()
            for page in pages:
                groups = page_index.get(page)
                if groups is not None:
                    selected.update(groups)
            if include_ref and ref_key is not None:
                groups = ref_index.get(ref_key)
                if groups is not None:
                    selected.update(groups)
            if node_ids:
                for item in entries.values():
                    signature = item[0]
                    record = signature[0]
                    node_id = getattr(record, "node_id", None)
                    if node_id in node_ids:
                        selected.add(record.group)
            return selected, not getattr(physical, "_all_dirty", False), bool(entries)
        except (AttributeError, KeyError, IndexError, TypeError, ValueError):
            return set(), False, False

    def _local_groups(self, pages, ref_key, node_ids, *, include_ref):
        """Resolve selectors through the ledger's fallback record index."""
        selected = set()
        for page in pages:
            groups = self._page_groups.get(page)
            if groups is not None:
                selected.update(groups)
        if include_ref and ref_key is not None:
            groups = self._ref_groups.get(ref_key)
            if groups is not None:
                selected.update(groups)
        for node_id in node_ids:
            groups = self._node_groups.get(node_id)
            if groups is not None:
                selected.update(groups)
        return selected, True

    @staticmethod
    def _selectors_well_formed(pages, ref_key, node_ids):
        return (type(pages) is tuple and type(node_ids) is tuple
                and (ref_key is None
                     or (type(ref_key) is tuple and len(ref_key) == 2)))

    def event(self, kind, *, node_ids=(), ref_key=None, pages=(),
              affected_groups=()):
        self._event_count += 1
        if type(node_ids) is tuple:
            self._node_ids.update(node_ids)
        if type(ref_key) is tuple and len(ref_key) == 2:
            self._ref_keys.add(ref_key)
        if type(pages) is tuple:
            self._pages.update(pages)

        include_ref = not pages
        physical_groups, physical_ok, physical_has_entries = self._physical_groups(
            pages, ref_key, node_ids, include_ref=include_ref)
        local_groups, local_ok = self._local_groups(
            pages, ref_key, node_ids, include_ref=include_ref)
        has_entries = bool(self._groups) or physical_has_entries
        kind_known = type(kind) is str and kind in self.KNOWN
        full_dirty = (not kind_known
                      or not self._selectors_well_formed(pages, ref_key, node_ids)
                      or not physical_ok
                      or (kind == "clear" and has_entries))
        if full_dirty:
            self._all_dirty = True
            self._event_full_dirty = 1

        selected = set(affected_groups)
        selected.update(physical_groups)
        selected.update(local_groups)
        for node_id in node_ids:
            selected.update(self._node_groups.get(node_id, ()))

        # A page carries its allocation generation. When pages are present,
        # never fall back to the ref key, whose source/stop pair can be reused.
        before = len(self._affected_groups)
        self._affected_groups.update(selected & self._groups)
        self._event_affected_records += len(self._affected_groups) - before
        if self._all_dirty:
            self._affected_groups.update(self._groups)

    def acknowledge(self, groups=None):
        """Drop impact after the selected records passed dynamic validation."""
        if groups is None or self._all_dirty:
            self._affected_groups.clear()
            self._all_dirty = False
            return
        self._affected_groups.difference_update(groups)
        if not self._affected_groups:
            self._all_dirty = False

    def impact(self):
        return ReclaimImpact(
            all_dirty=self._all_dirty,
            event_count=self._event_count,
            node_ids=frozenset(self._node_ids),
            ref_keys=frozenset(self._ref_keys),
            pages=frozenset(self._pages),
            affected_groups=self.affected_groups,
            event_affected_records=len(self.affected_groups),
            event_full_dirty=self._event_full_dirty,
        )
