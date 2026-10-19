"""Opt-in host-only evidence collector; never changes values or victim order."""

from dataclasses import asdict
import functools
import hashlib
import json
import os
from pathlib import Path
import time


class ZeroCapture:
    def __init__(self, store):
        self.store = store
        runner = getattr(store.runtime, "model_runner", None)
        parallel = getattr(runner, "ps", None)
        self.rank = int(getattr(parallel, "tp_rank", getattr(runner, "tp_rank", 0)))
        self.enabled = self.rank == 0
        self.dump_enabled = True
        self.snapshots = []
        self.snapshot_ids = {}
        self.scores = {}
        self.windows = []
        self.actions = []
        self.releases = []
        self.retire_action_ids = {}
        self.paths = []
        self.path_ids = {}
        self.dump_count = 0
        self.saved_actions = -1
        self.saved_releases = -1
        self.saved_path = None

    def path(self, tokens):
        tokens = tuple(tokens)
        found = self.path_ids.get(tokens)
        if found is None:
            found = len(self.paths)
            self.paths.append(tokens)
            self.path_ids[tokens] = found
        return found

    def snapshot_id(self, adapter):
        snapshot = adapter.snapshot
        if snapshot is None:
            return None
        key = id(snapshot)
        if key not in self.snapshot_ids:
            self.snapshot_ids[key] = len(self.snapshots)
            # Both objects are immutable host snapshots, retained until dump.
            self.snapshots.append((snapshot, adapter._demand))
        return self.snapshot_ids[key]

    def score(self, adapter, record, keep, value, cache_hit):
        sid = self.snapshot_id(adapter)
        key = (sid, record.group, record.generation, keep)
        previous = self.scores.get(key)
        if previous is None:
            previous = dict(snapshot_id=sid, group=record.group,
                            generation=record.generation, keep_tokens=keep,
                            loss_ms=value, reason=adapter.last_reason,
                            calls=0, cache_hits=0)
            self.scores[key] = previous
        elif previous["loss_ms"] != value:
            previous["conflicting_value"] = value
        previous["calls"] += 1
        previous["cache_hits"] += int(cache_hit)

    def registry(self):
        return [dict(group=r.group, generation=r.generation, valid=r.valid,
                     length=len(r.tokens), path_id=self.path(r.tokens),
                     namespace=getattr(r, "_extra_key", None),
                     readers=r.readers, pages=[asdict(page) for page in r.ref.pages])
                for r in self.store.records.values()]

    def tree(self, tree):
        if tree is None or not hasattr(tree, "tree_core"):
            return dict(nodes=[], reason="tree_unavailable")
        from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType

        runtime = self.store.runtime
        stack, seen, nodes = [tree.tree_core.root_node], set(), []
        while stack:
            node = stack.pop()
            if node.id in seen:
                continue
            seen.add(node.id)
            stack.extend(node.children.values())
            full = node.component_data[ComponentType.FULL]
            mamba = node.component_data[ComponentType.MAMBA]
            metadata = mamba.metadata
            span = metadata.get("convreplay_logical_span")
            sources = metadata.get("convreplay_source_states", {})
            key = node.key
            nodes.append(dict(
                id=node.id, parent=node.parent.id if node.parent is not None else None,
                key_path_id=self.path(key.raw_token_ids() if key is not None else ()),
                extra_key=key.extra_key if key is not None else None,
                bigram=bool(key.is_bigram) if key is not None else False,
                full=full.value is not None, mamba=mamba.value is not None,
                host_mamba=mamba.host_value is not None,
                logical_span=asdict(span) if span is not None else None,
                source_states=[dict(binding=asdict(binding), valid=runtime.has_source_state(binding))
                               for binding in sources.values()],
                other_binding=any(name in metadata for name in (
                    "replayssm_prefix_state_binding", "replayssm_deferred_prefix_binding")),
                metadata_keys=sorted(metadata),
                dependencies=[asdict(binding) for binding in
                              metadata.get("convreplay_logical_span_dependencies", {}).values()],
            ))
        return dict(nodes=nodes, root_id=tree.tree_core.root_node.id,
                    page_size=getattr(tree, "page_size", None), reason=None)

    def ready_states(self):
        inventory = self.store.runtime.planner_inventory()
        return [dict(group=group, endpoint=endpoint,
                     identity=item.state_prefix_identities.get(endpoint))
                for group, item in sorted(inventory.items()) for endpoint in sorted(item.states)]

    def export_snapshot(self, sid, snapshot, demand, costs, cost_ids):
        cost_id = None
        if snapshot.costs is not None:
            key = id(snapshot.costs)
            if key not in cost_ids:
                cost_ids[key] = len(costs)
                costs.append(asdict(snapshot.costs))
            cost_id = cost_ids[key]
        return dict(
            id=sid, token_hash=hashlib.sha256(repr(snapshot.token).encode()).hexdigest(),
            reason=snapshot.reason, cost_id=cost_id,
            records=[dict(group=r.group, generation=r.generation,
                          path_id=self.path(r.tokens), namespace=r.namespace, binding=r.binding)
                     for r in snapshot.records],
            rows_by_record=[[asdict(row) for row in rows] for rows in snapshot.rows_by_record],
            demand=[dict(group=group, prefix_id=self.path(prefix),
                         joint_counts=list(value.joint_counts), version=value.version,
                         arrivals=value.arrivals, unavailable=value.unavailable)
                    for group, prefix, value in demand or ()],
            demand_rows=snapshot.demand_rows, demand_mass=snapshot.demand_mass,
            ready_states=snapshot.ready_states,
        )

    def dump(self):
        if not self.enabled or not self.actions or not self.dump_enabled:
            return dict(enabled=self.enabled, actions=len(self.actions), saved=False)
        if self.saved_actions == len(self.actions) and self.saved_releases == len(self.releases):
            return dict(enabled=True, actions=len(self.actions), saved=True, path=self.saved_path)
        costs, cost_ids = [], {}
        snapshots = [self.export_snapshot(i, snapshot, demand, costs, cost_ids)
                     for i, (snapshot, demand) in enumerate(self.snapshots)]
        folder = Path(os.environ["LIFECYCLE_OUTPUT"])
        suffix = "" if self.dump_count == 0 else f"_checkpoint{self.dump_count}"
        path = folder / f"factor_zero_rank{self.rank}{suffix}.json"
        payload = dict(schema_version=1, diagnostic_only=True, performance_comparable=False,
                       rank=self.rank, policy_unchanged=True, no_extra_tree_matches=True,
                       token_paths=self.paths, costs=costs, snapshots=snapshots,
                       scores=list(self.scores.values()), selections=self.windows,
                       actions=self.actions, releases=self.releases,
                       dropped_scores=0, dropped_actions=0)
        with path.open("x") as stream:
            json.dump(payload, stream, separators=(",", ":"), allow_nan=False)
            stream.write("\n")
        self.saved_actions, self.saved_path = len(self.actions), str(path)
        self.saved_releases = len(self.releases)
        self.dump_count += 1
        return dict(enabled=True, actions=len(self.actions), saved=True, path=str(path),
                    snapshots=len(snapshots), unique_scores=len(self.scores))


def install(cache_class, *, defer_reports=False):
    from factor_reclaim_candidates import CandidateTable
    from factor_reclaim_value import FactorReclaimValueAdapter

    if getattr(cache_class, "_zero_capture_installed", False):
        raise RuntimeError("Zero capture must only be installed once")
    cache_class._zero_capture_installed = True
    old_init, old_clear = cache_class.__init__, cache_class.clear
    old_report, old_reclaim = cache_class.report, cache_class.reclaim_record
    old_drop = cache_class._drop
    old_loss, old_select = FactorReclaimValueAdapter.loss, CandidateTable.select

    def attach(store):
        trace = ZeroCapture(store)
        trace.dump_enabled = not defer_reports
        store._zero_capture = trace
        store.candidates._zero_capture = (trace, "immediate")
        store.deferred_candidates._zero_capture = (trace, "deferred")

    @functools.wraps(old_init)
    def initialize(store, *args, **kwargs):
        old_init(store, *args, **kwargs)
        attach(store)

    @functools.wraps(old_clear)
    def clear(store):
        result = old_clear(store)
        attach(store)
        return result

    @functools.wraps(old_loss)
    def loss(adapter, record, keep):
        trace = getattr(adapter.store, "_zero_capture", None)
        index = adapter._indices.get(record.group)
        cached = (index, keep) in adapter._loss_cache
        value = old_loss(adapter, record, keep)
        if trace is not None and trace.enabled:
            trace.score(adapter, record, keep, value, cached)
        return value

    @functools.wraps(old_select)
    def select(table, required_pages, validate):
        owner = getattr(table, "_zero_capture", None)
        if owner is None or not owner[0].enabled:
            return old_select(table, required_pages, validate)
        trace, kind = owner
        pool = [asdict(a) for group in table._groups.values() for a in group.actions]
        heap = table._recency_heap if table._unknown_actions else table._cost_heap
        width = 1 if table._unknown_actions else table._lookahead
        window = [asdict(entry[5]) for entry in sorted(
            (entry for entry in heap if table._current(entry)), key=lambda entry: entry[:4])[:width]]
        result = old_select(table, required_pages, validate)
        trace.windows.append(dict(id=len(trace.windows), table=kind, required_pages=required_pages,
                                  candidates=pool, initial_window=window,
                                  selected=asdict(result) if result is not None else None,
                                  snapshot_id=trace.snapshot_id(trace.store.value_adapter)))
        return result

    @functools.wraps(old_reclaim)
    def reclaim(store, record, required_pages):
        trace = store._zero_capture
        if not trace.enabled:
            return old_reclaim(store, record, required_pages)
        action = store._selected_action
        row = dict(id=len(trace.actions), monotonic_ns=time.perf_counter_ns(),
                   snapshot_id=trace.snapshot_id(store.value_adapter),
                   group=record.group, generation=record.generation,
                   keep_tokens=action.keep_tokens if action else 0,
                   loss_ms=action.loss_ms if action else None,
                   action=asdict(action) if action else None,
                   deferred=store._selected_deferred, required_pages=required_pages,
                   before_records=trace.registry(), before_tree=trace.tree(record.tree),
                   ready_states=trace.ready_states())
        before = store.pool.available_pages
        trace.retire_action_ids[record.group, record.generation] = row["id"]
        result = old_reclaim(store, record, required_pages)
        row.update(after_records=trace.registry(), after_tree=trace.tree(record.tree),
                   immediate_freed_pages=store.pool.available_pages-before,
                   record_valid_after=record.valid, generation_after=record.generation)
        trace.actions.append(row)
        return result

    @functools.wraps(old_drop)
    def drop(store, record):
        trace = getattr(store, "_zero_capture", None)
        if trace is None or not trace.enabled:
            return old_drop(store, record)
        existed = record.group in store.records
        before = store.pool.available_pages
        result = old_drop(store, record)
        if existed and record.group not in store.records:
            trace.releases.append(dict(
                action_id=trace.retire_action_ids.get((record.group, record.generation)),
                group=record.group, generation=record.generation,
                freed_pages=store.pool.available_pages-before,
                monotonic_ns=time.perf_counter_ns()))
        return result

    @functools.wraps(old_report)
    def report(store):
        result = old_report(store)
        result["zero_diagnostic"] = store._zero_capture.dump()
        return result

    cache_class.__init__, cache_class.clear = initialize, clear
    cache_class.report, cache_class.reclaim_record = report, reclaim
    cache_class._drop = drop
    FactorReclaimValueAdapter.loss, CandidateTable.select = loss, select
