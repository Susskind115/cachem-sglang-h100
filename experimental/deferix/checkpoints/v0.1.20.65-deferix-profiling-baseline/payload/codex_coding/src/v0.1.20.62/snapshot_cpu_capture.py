"""Opt-in host-only capture for one request's Factor valuation inputs.

Only explicit CPU fields enter the capsule. Tensor residency is a boolean, not
a tensor copy. Pickle serialization and content hashing run after control_stop.
Local pickle artifacts are trusted experiment inputs, never external files.
Replay covers valuation over frozen READY inventory, excluding its producer.
"""

from copy import deepcopy
from contextvars import ContextVar
from dataclasses import asdict
from enum import Enum
import functools
import hashlib
import json
import os
from pathlib import Path
import pickle
import time


REPLAY_BOUNDARY = "frozen_inventory_valuation"
TOPOLOGY_INVARIANTS = (
    "record_node_ids", "common_tree_core", "arena_identity",
    "canonical_owner_identity", "parent_child_mapping", "rooted_acyclic_topology",
    "supported_types_and_keys",
)


class TokenBufferMemo:
    """Retain only exact immutable token tuples; never retain deepcopy's memo."""

    def __init__(self):
        self._verified = {}

    def remember(self, tokens):
        if id(tokens) in self._verified:
            return
        if type(tokens) is not tuple or any(type(t) is not int for t in tokens):
            raise TypeError("Unsupported token buffer: expected exact tuple[int]")
        self._verified[id(tokens)] = tokens

    def copy(self, value):
        memo = self._verified.copy()
        _check_cpu_graph(value, memo, set())
        return deepcopy(value, memo)

    def clear(self):
        self._verified.clear()


def _check_cpu_graph(value, immutable, seen):
    if value is None or type(value) in (str, int, float, bool):
        return
    if id(value) in immutable or id(value) in seen:
        return
    if isinstance(value, Enum):
        _check_cpu_graph(value.value, immutable, seen)
        return
    if type(value) not in (tuple, list, dict):
        raise TypeError(f"Non-CPU capsule field: {type(value).__name__}")
    seen.add(id(value))
    if type(value) is dict:
        for key, item in value.items():
            _check_cpu_graph(key, immutable, seen)
            _check_cpu_graph(item, immutable, seen)
    else:
        for item in value:
            _check_cpu_graph(item, immutable, seen)


def _require_topology(condition, message):
    if not condition:
        raise AssertionError(f"Unsupported CPU capture topology: {message}")


def supported_topology(store):
    """Prove the identity relations that a CPU reconstruction cannot recover."""
    from full_factor_cache import Record
    from sglang.srt.mem_cache.radix_cache import RadixKey
    from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeCore, UnifiedTreeNode

    records = list(store.records.values())
    _require_topology(bool(records), "empty record set")
    tree = getattr(records[0], "tree", None)
    core = getattr(tree, "tree_core", None)
    _require_topology(type(core) is UnifiedTreeCore, "unsupported tree core")
    closure = {}
    for group, record in store.records.items():
        _require_topology(type(record) is Record, "unsupported record type")
        _require_topology(record.group == group, "store key differs from record group")
        _require_topology(record.tree is tree and record.tree.tree_core is core,
                          "records do not share tree/core identity")
        _require_topology(type(getattr(record, "node", None)) is UnifiedTreeNode,
                          "unsupported record node")
        _require_topology(getattr(record, "node_id", None) == record.node.id,
                          "record.node_id differs from node.id")
        _require_topology(type(getattr(getattr(record, "ref", None), "stop", None)) is ReplaySSMLogicalNodeId,
                          "unsupported endpoint type")
        node, pending = record.node, set()
        while True:
            _require_topology(type(node) is UnifiedTreeNode, "unsupported node type")
            _require_topology(id(node) not in pending, "parent cycle")
            _require_topology(core._node_arena.get(node.id) is node, "arena identity differs")
            _require_topology(core.node_by_id(node.id) is node, "arena lookup identity differs")
            previous = closure.get(node.id)
            if previous is not None:
                _require_topology(previous is node, "duplicate node id")
                break
            pending.add(id(node))
            closure[node.id] = node
            if node.parent is None:
                _require_topology(node is core.root_node, "chain does not reach root")
                break
            _require_topology(type(node.key) is RadixKey and not node.key.is_bigram,
                              "unsupported radix key")
            _require_topology(type(node.parent) is UnifiedTreeNode, "unsupported parent node")
            _require_topology(node.parent.children.get(node.key.child_key(core.page_size)) is node,
                              "current parent/child mapping differs")
            node = node.parent
    for node_id, owner in store._node_records.items():
        _require_topology(type(owner) is Record, "unsupported canonical owner")
        _require_topology(store.records.get(owner.group) is owner,
                          "canonical owner differs from store.records")
        _require_topology(owner.node_id == node_id and owner.node.id == node_id
                          and closure.get(node_id) is owner.node,
                          "canonical node identity differs")
    proof = dict(version=1, invariants={name:True for name in TOPOLOGY_INVARIANTS},
                 records=len(records), nodes=len(closure), canonical=len(store._node_records))
    return core, closure, proof


def plain(value):
    if isinstance(value, Enum):
        return plain(value.value)
    if value is None or type(value) in (str, int, float, bool):
        return value
    if type(value) in (tuple, list):
        return type(value)(plain(v) for v in value)
    if type(value) is dict:
        return {plain(k):plain(v) for k,v in value.items()}
    raise TypeError(f"Non-CPU capsule field: {type(value).__name__}")


def demand_data(value):
    return asdict(value) if value is not None else None


def freeze_inputs(adapter, runtime, planner, epoch, token_memo=None):
    """Freeze valuation inputs after proving supported live topology identities."""
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType
    import tree_factor_facts

    store = adapter.store
    records = list(store.records.values())
    assert records and adapter._costs is not None
    assert not tree_factor_facts.use_record_fact_cache, "Capture the accepted OFF base"
    core, closure, proof = supported_topology(store)
    nodes = [dict(id=node.id, parent=node.parent.id if node.parent else None,
                  tokens=tuple(node.key) if node.key is not None else (),
                  extra_key=node.key.extra_key if node.key is not None else None,
                  is_bigram=node.key.is_bigram if node.key is not None else False,
                  full=node.component_data[ComponentType.FULL].value is not None,
                  children=[(key,child.id) for key,child in node.children.items() if child.id in closure])
             for node in closure.values()]
    record_rows = [dict(group=r.group, tokens=r.tokens, generation=r.generation,
        valid=r.valid, readers=r.readers, slots_length=len(r.slots), node_id=r.node_id,
        span_start=r.span_start, span_stop=r.span_stop, extra_key=r._extra_key,
        binding=adapter._binding(r.binding), ref_stop=asdict(r.ref.stop),
        prefix_receipt=r.tokens is getattr(r,"_tree_prefix_tokens",None),
        key_receipt=r.node.key is getattr(r,"_tree_edge_key",None)) for r in records]
    families = []
    for group,family in planner.families.items():
        profile = family.demand_profile
        fields = {k:v for k,v in vars(profile).items() if k != "_snapshot_cache"}
        families.append(dict(group=group, planning_prefix=getattr(family,"planning_prefix",None),
            common_prefix=family.common_prefix, prompt_lengths=tuple(getattr(family,"prompt_lengths",())),
            profile=fields, profile_snapshot=demand_data(profile._snapshot_cache)))
    inventory = runtime.planner_inventory()
    ready = [(group,tuple(item.states),dict(item.state_prefix_identities)) for group,item in inventory.items()]
    cached_demand = (tuple((g,p,demand_data(d)) for g,p,d in adapter._demand)
                     if adapter._demand is not None else None)
    cache = {name:getattr(adapter,name) for name in (
        "_weighted_demand", "_posterior_reports", "_geometry", "_hashes", "_validated_paths",
        "_capture_valuation_context", "_allow_empty_demand")}
    cache.update(_demand=cached_demand, _demand_token=plain(adapter._demand_token))
    capsule = dict(schema=2, replay_boundary=REPLAY_BOUNDARY, topology_proof=proof,
        epoch=plain(epoch), nodes=nodes, records=record_rows,
        canonical=[(node_id,r.group) for node_id,r in store._node_records.items()],
        root_id=core.root_node.id, page_size=core.page_size,
        ownership_version=store._ownership_version, cost_version=store._cost_version,
        families=families, ready=ready, adapter_cache=cache,
        costs=asdict(adapter._costs), limits=asdict(adapter.limits),
        demand_config=asdict(adapter.demand_config), use_coverage_summary=adapter.use_coverage_summary)
    token_memo = token_memo if token_memo is not None else TokenBufferMemo()
    for record in records:
        if record.tokens is getattr(record, "_tree_prefix_tokens", None):
            token_memo.remember(record.tokens)
    # Prefix/cache buffers have an exact-type immutability proof independent of
    # the tree producer receipt. Keep their original identities, including stale ones.
    for row in nodes:
        token_memo.remember(row["tokens"])
    for row in families:
        for name in ("planning_prefix", "common_prefix"):
            if type(row[name]) is tuple:
                token_memo.remember(row[name])
    for group, prefix, demand in cached_demand or ():
        token_memo.remember(prefix)
    for prefix, tokens, depth in cache["_geometry"].values():
        token_memo.remember(prefix)
        token_memo.remember(tokens)
    for prefix, identity in cache["_hashes"].values():
        token_memo.remember(prefix)
    for tokens in cache["_validated_paths"].values():
        token_memo.remember(tokens)
    return token_memo.copy(capsule)


def semantic_snapshot(snapshot):
    result = asdict(snapshot)
    result.pop("token")
    return result


def install(observer, directory, target="life_state_84"):
    from factor_reclaim_value import FactorReclaimValueAdapter
    import factor_reclaim_value
    import tree_factor_cache

    snapshots, hashes, errors = [], [], []
    token_memo = TokenBufferMemo()
    active_prepare = ContextVar("cpu_capture_prepare",default=None)
    original_prepare = tree_factor_cache.TreeFullFactorCache.prepare
    @functools.wraps(original_prepare)
    def prepare(store, requests):
        selected = dict(rids=[r.rid for r in requests],phases=["factor_capture_prepare"])
        token = active_prepare.set(selected)
        try:
            return original_prepare(store,requests)
        finally:
            active_prepare.reset(token)
    tree_factor_cache.TreeFullFactorCache.prepare = prepare

    def context():
        selected = active_prepare.get()
        if selected is not None:
            return selected if target in selected["rids"] else None
        stack = observer.stack.get()
        if not stack or target not in stack[-1]["rids"] or stack[-1].get("name") != "factor_publish":
            return None
        return dict(rids=list(stack[-1]["rids"]),
                    phases=[frame.get("name", "unknown") for frame in stack])

    original = FactorReclaimValueAdapter._capture
    @functools.wraps(original)
    def capture(adapter, runtime, planner, epoch):
        ctx = context()
        if ctx is None:
            return original(adapter,runtime,planner,epoch)
        started = time.perf_counter_ns()
        frozen = freeze_inputs(adapter,runtime,planner,epoch,token_memo)
        frozen["context"] = ctx
        frozen["index"] = len(snapshots)
        frozen["capture_overhead_ms"] = (time.perf_counter_ns()-started)/1e6
        started, cpu = time.perf_counter_ns(), time.thread_time_ns()
        try:
            result = original(adapter,runtime,planner,epoch)
        except Exception as exc:
            errors.append(dict(index=len(snapshots),type=type(exc).__name__,message=str(exc)))
            raise
        finally:
            frozen["online_wall_ms"] = (time.perf_counter_ns()-started)/1e6
            frozen["online_cpu_ms"] = (time.thread_time_ns()-cpu)/1e6
        # Snapshot contains CPU values only; defer expensive materialization.
        snapshots.append((frozen,result))
        return result
    FactorReclaimValueAdapter._capture = capture

    def wrap_hash(owner, name, label):
        function = getattr(owner,name)
        @functools.wraps(function)
        def hashed(tokens):
            ctx = context()
            if ctx is None:
                return function(tokens)
            saved = tuple(tokens)
            started, cpu = time.perf_counter_ns(), time.thread_time_ns()
            output = function(tokens)
            hashes.append(dict(index=len(hashes),function=label,tokens=saved,output=output,
                context=ctx,wall_ms=(time.perf_counter_ns()-started)/1e6,
                cpu_ms=(time.thread_time_ns()-cpu)/1e6))
            return output
        setattr(owner,name,hashed)
    wrap_hash(tree_factor_cache,"_token_prefix_identity","tree_descriptor_identity")
    wrap_hash(factor_reclaim_value,"_identity","valuation_identity")

    finish = observer.finish
    def flush():
        finish()
        rank = observer.rank()
        if not snapshots and not hashes:
            return
        output = Path(directory)
        output.mkdir(parents=True,exist_ok=True)
        materialized = []
        for capsule,result in snapshots:
            capsule["expected"] = semantic_snapshot(result)
            materialized.append(capsule)
        payload = dict(schema=2,replay_boundary=REPLAY_BOUNDARY,rank=rank,pid=os.getpid(),target=target,
            affinity=sorted(os.sched_getaffinity(0)),snapshots=materialized,hashes=hashes,errors=errors)
        # Reject accidental tensor/object leakage before writing trusted pickle.
        plain(payload)
        data = pickle.dumps(payload,protocol=5)
        path = output / f"cpu_inputs_rank{rank}.pkl"
        with path.open("xb") as stream:
            stream.write(data)
        (output / f"cpu_inputs_rank{rank}.json").write_text(json.dumps(dict(
            schema=2,replay_boundary=REPLAY_BOUNDARY,rank=rank,pid=os.getpid(),target=target,snapshots=len(snapshots),
            hashes=len(hashes),bytes=len(data),sha256=hashlib.sha256(data).hexdigest(),
            affinity=payload["affinity"],errors=errors),indent=2)+"\n")
        snapshots.clear()
        hashes.clear()
        token_memo.clear()
    observer.finish = flush
