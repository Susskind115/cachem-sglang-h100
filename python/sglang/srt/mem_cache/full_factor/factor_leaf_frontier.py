"""Event-maintained structural Factor leaves; eligibility is never cached.

records() returns canonical-order leaves, or None outside a supported scope.
Reader-blocked and zero-yield leaves remain members. Unknown events and failed
proofs drop the index; its next use performs a full structural enumeration.
With a standalone store, ownership events maintain the index across scopes.
"""


class FactorLeafFrontier:
    def __init__(self, reuse=None, *, store=None):
        if (reuse is None) == (store is None):
            raise ValueError("Provide either a reuse scope or a standalone store")
        self.reuse = reuse
        self.store = reuse.store if reuse is not None else store
        self.clear()

    def count(self, name, amount=1):
        if self.reuse is not None:
            self.reuse.count("frontier_" + name, amount)
        else:
            self.store.reclaim_fact_stats["frontier_" + name] += amount

    @property
    def active(self):
        return self.reuse is None or self.reuse.active

    def clear(self):
        self._members = {}
        self._children = {}
        self._leaves = {}
        self._order = {}
        self._next_order = 0
        self._version = None
        self._built = False

    def invalidate(self, reason="unknown_event"):
        self.clear()
        self.count("fallbacks")
        self.count("fallback_" + reason)

    def _sync_leaf(self, node_id):
        item = self._members.get(node_id)
        if item is not None and not self._children.get(node_id, 0):
            self._leaves[node_id] = item[0]
        else:
            old = self._leaves.pop(node_id, None)
            if old is not None and self.reuse is not None:
                self.store.candidates.discard(old.group)

    def _adjust(self, node, delta):
        if node is None:
            raise ValueError("root_record")
        value = self._children.get(node.id, 0) + delta
        if value < 0:
            raise ValueError("child_count")
        if value:
            self._children[node.id] = value
        else:
            self._children.pop(node.id, None)
        self._sync_leaf(node.id)

    def _add(self, record):
        node = record.node
        if node.id in self._members:
            raise ValueError("duplicate_node")
        self._members[node.id] = (record, node, node.parent, record.group)
        self._order[node.id] = self._next_order
        self._next_order += 1
        self._adjust(node.parent, 1)
        self._sync_leaf(node.id)

    def check_record(self, record):
        item = self._members.get(record.node_id)
        if (item is None or item[0] is not record or item[1] is not record.node
                or item[2] is not record.node.parent or item[3] != record.group):
            raise ValueError("frontier_record")

    def records(self, *, canonical_order=True):
        """Return structural leaves, including physically blocked members.

        This is also the diagnostic interface for a full _factor_leaf oracle.
        Scoped valuation callers still need their snapshot/proof. A standalone
        selector consumes ownership events and checks physical eligibility live.
        """
        if not self.active:
            return None
        if self._built and (self._version != self.store._ownership_version
                            or len(self._members) != len(self.store._node_records)):
            self.invalidate("untracked_change")
        if not self._built:
            try:
                records = tuple(self.store._node_records.values())
                for record in records:
                    self._add(record)
                # The original predicate is the oracle, including its exact
                # direct-child/id semantics (there is no valid flag filter).
                for record in records:
                    self.count("build_record_checks")
                    leaf = self.store._factor_leaf(record)
                    if leaf != (record.node_id in self._leaves):
                        raise ValueError("child_links")
                self._version = self.store._ownership_version
                self._built = True
                self.count("builds")
            except (AttributeError, KeyError, TypeError, ValueError):
                self.invalidate("build_failed")
                return None
        else:
            self.count("reuses")
        try:
            for node_id, record in self._leaves.items():
                if self.store._node_records.get(node_id) is not record:
                    raise ValueError("stale_leaf")
                self.check_record(record)
        except (AttributeError, KeyError, TypeError, ValueError):
            self.invalidate("stale_leaf")
            return None
        result = (tuple(self._leaves[node_id] for node_id in
                        sorted(self._leaves, key=self._order.__getitem__))
                  if canonical_order else tuple(self._leaves.values()))
        self.count("records_visited", len(result))
        return result

    def event(self, event, *args):
        if not self.active or not self._built:
            return
        self.count("events")
        self.count("event_" + event)
        try:
            if event == "new_interval":
                record, = args
                self._add(record)
            elif event == "split":
                new_parent, child = args
                item = self._members.get(child.id)
                if item is not None:
                    record, node, old_parent, group = item
                    if (node is not child or child.parent is not new_parent
                            or new_parent.parent is not old_parent
                            or new_parent.id in self._members):
                        raise ValueError("split_links")
                    # Core has already changed child.parent, but has NOT yet
                    # replaced old_parent.children[...]. Do not scan that map.
                    self._adjust(old_parent, -1)
                    self._members[child.id] = (record, node, new_parent, group)
                    self._adjust(new_parent, 1)
                elif child.id in self.store._node_records:
                    raise ValueError("split_record")
                # An unowned child contributes no direct Factor child count.
                # Its split is still observed, even though no owner is added.
            elif event == "withdraw":
                record, = args
                self.check_record(record)
                item = self._members.pop(record.node_id)
                if self.reuse is not None:
                    self.store.candidates.discard(item[3])
                self._leaves.pop(record.node_id, None)
                self._order.pop(record.node_id, None)
                self._adjust(item[2], -1)
            elif event == "settled":
                self._version = self.store._ownership_version
            else:
                raise ValueError("unknown_event")
        except (AttributeError, KeyError, TypeError, ValueError):
            self.invalidate("event_" + event)
