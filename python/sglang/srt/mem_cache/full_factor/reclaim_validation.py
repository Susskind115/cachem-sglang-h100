"""One capture's record proof; tokens link observations without retaining history."""

from dataclasses import dataclass, field
from contextlib import contextmanager
from contextvars import ContextVar
from collections import OrderedDict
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


@dataclass(frozen=True)
class RecordInputProof:
    token: object
    record: object
    group: str
    generation: int
    tokens: tuple
    namespace: str | None
    binding: tuple
    tree: object


@dataclass
class RecordInputCapture:
    adapter: object
    store: object
    token: object = field(default_factory=object)
    facts: object = None
    active: bool = True
    consumed: bool = False

    def invalidate(self):
        self.active = False
        self.facts = None


record_input_capture = ContextVar("record_input_capture", default=None)


@contextmanager
def record_input_scope(adapter):
    previous = record_input_capture.get()
    if previous is not None:
        previous.invalidate()
    capture = RecordInputCapture(adapter, adapter.store)
    token = record_input_capture.set(capture)
    adapter._record_input_capture = capture
    try:
        yield capture
    finally:
        capture.invalidate()
        if adapter._record_input_capture is capture:
            adapter._record_input_capture = None
        record_input_capture.reset(token)


# These modules are already loaded by the native cache before proof issuance.
from sglang.srt.mem_cache.full_factor.cold_tail_value import ColdTailValueAdapter
from sglang.srt.mem_cache.full_factor.factor_reclaim_value import FactorReclaimValueAdapter
from sglang.srt.mem_cache.full_factor.reclaim_tree_facts import TransactionTreeFacts
from sglang.srt.mem_cache.full_factor.tree_factor_cache import TreeFullFactorCache
from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore
import sglang.srt.mem_cache.full_factor.tree_factor_facts as _tree_facts
import sglang.srt.mem_cache.full_factor.reclaim_tree_facts as _transaction_facts

_VALUATION_FACTS = TreeFullFactorCache.valuation_facts
_TRANSACTION_CAPTURE = TransactionTreeFacts.capture
_BUILD = _tree_facts._build_tree_factor_facts
_BUILD_PUBLIC = _tree_facts.build_tree_factor_facts
_TRANSACTION_BUILD = _transaction_facts._build_tree_factor_facts
_CAPTURE = FactorReclaimValueAdapter._capture
_CAPTURE_SNAPSHOT = FactorReclaimValueAdapter._capture_snapshot
_CAPTURE_BODY = FactorReclaimValueAdapter._capture_snapshot_body
_CAPTURE_RECORDS = FactorReclaimValueAdapter._capture_records
_BINDING = FactorReclaimValueAdapter._binding
_NODE_BY_ID = UnifiedTreeCore.node_by_id


def native_record_input_source(adapter):
    from sglang.srt.mem_cache.full_factor.reclaim_record_events import directories_supported

    store = adapter.store
    transaction = getattr(store, "_reclaim_tree_facts", None)
    return (type(adapter) in (FactorReclaimValueAdapter, ColdTailValueAdapter)
            and type(store) is TreeFullFactorCache
            and directories_supported(store)
            and store.value_adapter is adapter
            and getattr(store.valuation_facts, "__func__", None) is _VALUATION_FACTS
            and _tree_facts._build_tree_factor_facts is _BUILD
            and _tree_facts.build_tree_factor_facts is _BUILD_PUBLIC
            and _transaction_facts._build_tree_factor_facts is _TRANSACTION_BUILD
            and _transaction_facts._build_tree_factor_facts is _BUILD
            and (transaction is None or (
                type(transaction) is TransactionTreeFacts
                and getattr(transaction.capture, "__func__", None) is _TRANSACTION_CAPTURE))
            and getattr(adapter._capture, "__func__", None) is _CAPTURE
            and getattr(adapter._capture_snapshot, "__func__", None) is _CAPTURE_SNAPSHOT
            and getattr(adapter._capture_snapshot_body, "__func__", None) is _CAPTURE_BODY
            and getattr(adapter._capture_records, "__func__", None) is _CAPTURE_RECORDS
            and adapter._binding is _BINDING)
