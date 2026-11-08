"""Cross-capture reuse for READY positions with an unchanged inventory."""

from dataclasses import dataclass


@dataclass(frozen=True)
class ReadyPositionDelta:
    receipt: object
    changed: tuple
    removed: tuple
    unchanged_pairs: frozenset
    inherited_matches: frozenset


@dataclass(frozen=True)
class _ReadyReceipt:
    prefix: tuple
    inventory: tuple
    matching: tuple
    matched_pairs: tuple
    hashes: dict


class ReadyPositionReuse:
    """Reuse only object-identical immutable prefixes and exact inventories."""

    _MAX_GROUPS = 4096

    def __init__(self):
        self._receipts = {}

    def clear(self):
        self._receipts.clear()

    def positions(self, stats, group, prefix, ready, live_hashes):
        delta = self.delta(stats, group, prefix, ready)
        if delta is None or delta.changed or delta.removed:
            return None
        receipt = delta.receipt
        live_hashes.update(receipt.hashes)
        stats["ready_position_reuses"] += 1
        stats["ready_position_entries_reused"] += len(receipt.inventory)
        return list(receipt.matching)

    def delta(self, stats, group, prefix, ready):
        receipt = self._receipts.get(group)
        if receipt is None:
            stats["ready_position_receipt_misses"] += 1
            return None
        try:
            inventory = tuple(ready)
        except TypeError:
            stats["ready_position_receipt_invalid_inventory"] += 1
            return None
        if type(prefix) is not tuple or receipt.prefix is not prefix:
            stats["ready_position_receipt_changed_inputs"] += 1
            return None
        if receipt.inventory == inventory:
            return ReadyPositionDelta(
                receipt, (), (), frozenset(), frozenset())

        old_pairs = frozenset(receipt.inventory)
        current_pairs = frozenset(inventory)
        # A position added here or given a new identity must be re-validated;
        # every other position can inherit the previous match result.
        changed = tuple(pair for pair in inventory if pair not in old_pairs)
        removed = tuple(pair for pair in receipt.inventory
                        if pair not in current_pairs)
        removed_positions = {
            position for position, _ in receipt.inventory
            if position not in {current for current, _ in current_pairs}}
        unchanged_pairs = current_pairs - set(changed)
        inherited_matches = frozenset(receipt.matched_pairs) - set(removed)
        stats["ready_position_delta_reuses"] += 1
        stats["ready_position_delta_changed_entries"] += len(changed)
        stats["ready_position_delta_removed_entries"] += len(removed_positions)
        stats["ready_position_delta_unchanged_entries"] += (
            len(inventory) - len(changed))
        return ReadyPositionDelta(
            receipt, changed, removed, unchanged_pairs, inherited_matches)

    def remember(self, stats, group, prefix, ready, matching, matched_pairs,
                 live_hashes):
        if type(prefix) is not tuple:
            return
        try:
            inventory = tuple(ready)
            hashes = {key: live_hashes[key] for position, _ in inventory
                      if (key := (group, position)) in live_hashes}
        except TypeError:
            stats["ready_position_receipt_invalid_remember"] += 1
            return
        if len(self._receipts) >= self._MAX_GROUPS and group not in self._receipts:
            self._receipts.clear()
            stats["ready_position_receipt_resets"] += 1
        self._receipts[group] = _ReadyReceipt(
            prefix, inventory, tuple(matching), tuple(matched_pairs), hashes)
