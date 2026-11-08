"""Cross-capture reuse for READY positions with an unchanged inventory."""

from dataclasses import dataclass


@dataclass(frozen=True)
class _ReadyReceipt:
    prefix: tuple
    inventory: tuple
    matching: tuple
    hashes: dict


class ReadyPositionReuse:
    """Reuse only object-identical immutable prefixes and exact inventories."""

    _MAX_GROUPS = 4096

    def __init__(self):
        self._receipts = {}

    def clear(self):
        self._receipts.clear()

    def positions(self, stats, group, prefix, ready, live_hashes):
        receipt = self._receipts.get(group)
        if receipt is None:
            stats["ready_position_receipt_misses"] += 1
            return None
        try:
            inventory = tuple(ready)
        except TypeError:
            stats["ready_position_receipt_invalid_inventory"] += 1
            return None
        if (type(prefix) is not tuple or receipt.prefix is not prefix
                or receipt.inventory != inventory):
            stats["ready_position_receipt_changed_inputs"] += 1
            return None
        live_hashes.update(receipt.hashes)
        stats["ready_position_reuses"] += 1
        stats["ready_position_entries_reused"] += len(receipt.inventory)
        return list(receipt.matching)

    def remember(self, stats, group, prefix, ready, matching, live_hashes):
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
            prefix, inventory, tuple(matching), hashes)
