"""One capture's record proof; tokens link observations without retaining history."""

from dataclasses import dataclass, field
from types import MappingProxyType


@dataclass
class ReclaimValidation:
    # Entries use local coverage's (record, frozen, start, stop, tree, node, edge).
    # The first four fields also satisfy the legacy cold-input comparison.
    records: object
    transaction: object
    topology: object
    token: object = field(default_factory=object)
    previous_token: object = None
    local_checked: bool = False
    stable: bool = False
    snapshot: object = None

    def __post_init__(self):
        self.records = MappingProxyType(self.records)
