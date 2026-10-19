"""Bounded CPU sidecar for marginal Full Factor reclaim cost.

Integration: construct FactorReclaimValueAdapter(store), call refresh() on the
serving thread before preparing candidates, and revalue when it returns True.
Call coverage_changed() after publication/retirement/trim, then refresh again.
loss(record, keep_tokens) never reads a tree, tensor, pool, or other records.

The supported model is standalone B1 service for empirical joint-count rows on
one observer namespace. A row fully covered by a published Factor uses measured
restore from its deepest identity-matching READY State, plus suffix prefill.
Partial coverage uses restore to the deepest retained/alternative prefix, then
prefill the remaining request. This is explicitly a B1 cost surrogate, since
inventory does not prove the runtime's intermediate radix boundary. Alternate
records retain coverage by token content and _extra_key,
not by Factor-ref namespace (which is a per-record allocation namespace).

Frequency mode preserves decayed empirical counts. Posterior mode uses the
shared joint predictor and its explicit group forecast mass. Physical-page
yield remains outside this evaluator, and no uncertainty bonus is added.
Per-row improvements are clamped to zero, giving conservative nonnegative loss
within this service model. Empty demand, mixed namespaces, missing calibration,
capacity overflow return None, never fabricated zero.
This is not an exact batched runtime estimator: promotion segmentation, native
unregistered States, tree metadata overwrite/availability and route selection
among bindings remain candidate-manager/request-time validation concerns.
"""

from bisect import bisect_left
from collections import Counter
from contextlib import contextmanager
from dataclasses import dataclass
import hashlib
import math
from numbers import Real
import os
import time


def _identity(tokens):
    digest = hashlib.sha256()
    for token in tokens:
        digest.update(int(token).to_bytes(8, "little", signed=False))
    return "sha256:" + digest.hexdigest()


def _number(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError("cost/count must be a CPU real number")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise ValueError("cost/count must be finite and nonnegative")
    return value


def _primitive(value):
    if value is None or type(value) in (str, int, bool):
        return value
    if isinstance(value, tuple):
        return tuple(_primitive(item) for item in value)
    if hasattr(value, "slot_id") and hasattr(value, "generation"):
        return (int(value.slot_id), int(value.generation))
    raise ValueError("unsupported CPU namespace/ref identity")


def _coverage_summary(matches):
    """Return max depth, its count, next distinct depth, and unique max index."""
    maximum = second = count = 0
    winner = None
    for index, matched in enumerate(matches):
        if matched > maximum:
            second, maximum = maximum, matched
            count, winner = 1, index
        elif matched == maximum:
            count += 1
            winner = index if count == 1 else None
        elif matched > second:
            second = matched
    return maximum, count, second, winner


@dataclass(frozen=True)
class SnapshotLimits:
    groups: int = 128
    records: int = 512
    rows: int = 4096
    prefix_tokens: int = 16384
    pairs: int = 262144
    states: int = 512

    def __post_init__(self):
        if any(type(v) is not int or v <= 0 for v in vars(self).values()):
            raise ValueError("snapshot bounds must be positive integers")


@dataclass(frozen=True)
class CostCalibration:
    """By-value measured costs; from_estimator accepts AB/Full Factor solvers.

    Plain AB restore_increment is not a Full Factor restore measurement. Supply
    restore_buckets/restore_values or a chain_restore calibration explicitly.
    Chunk grids preserve the existing evaluator's prefix/eager interpolation.
    """

    prefill_buckets: tuple[tuple[int, float], ...]
    restore_buckets: tuple[tuple[int, float], ...]
    physical_state_ms: float | None = None
    graph_grid: tuple[tuple[float, ...], ...] = ()
    eager_grid: tuple[tuple[float, ...], ...] = ()
    chain_values: tuple[float, ...] = ()
    provenance: str = "injected CPU calibration"

    def __post_init__(self):
        for name in ("prefill_buckets", "restore_buckets"):
            points = tuple((int(k), _number(v)) for k, v in getattr(self, name))
            if any(k <= 0 for k, _ in points) or any(
                a[0] >= b[0] for a, b in zip(points, points[1:])
            ):
                raise ValueError("calibration keys must increase")
            object.__setattr__(self, name, points)
        for name in ("graph_grid", "eager_grid"):
            object.__setattr__(self, name, tuple(tuple(_number(v) for v in row)
                                               for row in getattr(self, name)))
        object.__setattr__(self, "chain_values", tuple(_number(v) for v in self.chain_values))
        if self.physical_state_ms is not None:
            object.__setattr__(self, "physical_state_ms", _number(self.physical_state_ms))
        if bool(self.graph_grid) != bool(self.eager_grid):
            raise ValueError("chunk prefill requires both grids")
        if self.graph_grid and (len(self.graph_grid) != 3 or len(self.eager_grid) != 3
                or any(len(row) != 9 for row in self.graph_grid)
                or any(len(row) != 3 for row in self.eager_grid)):
            raise ValueError("invalid chunk prefill grid")
        if self.chain_values and len(self.chain_values) != 20:
            raise ValueError("invalid complete restore chain grid")

    @classmethod
    def from_estimator(cls, estimator, *, prefill=None, recovery=None, chain=None):
        prefill = prefill if prefill is not None else getattr(estimator, "prefill", None)
        recovery = recovery if recovery is not None else estimator
        chain = chain if chain is not None else getattr(estimator, "chain_restore", None)
        keys = getattr(recovery, "restore_buckets", ())
        values = getattr(recovery, "restore_values", ())
        return cls(
            tuple(getattr(estimator, "buckets", ())), tuple(zip(keys, values)),
            getattr(chain if chain is not None else recovery, "physical_state_ms", None),
            tuple(tuple(row) for row in prefill._graph) if prefill is not None else (),
            tuple(tuple(row) for row in prefill._eager) if prefill is not None else (),
            tuple(chain._values) if chain is not None else (),
            repr((getattr(prefill, "key", None), getattr(chain, "key", None),
                  getattr(recovery, "curve_key", None))),
        )

    @staticmethod
    def _lookup(points, length):
        column = bisect_left(tuple(k for k, _ in points), max(1, length))
        return points[column][1] if column < len(points) else None

    def prefill(self, raw, prefix):
        if raw < 0 or prefix < 0:
            return None
        if not self.graph_grid:
            # AB service() maps zero to the smallest positive bucket.
            return self._lookup(self.prefill_buckets, raw)
        if raw + prefix > 16384:
            return None
        total = 0.0
        while raw:
            active = min(raw, 8192)
            row = min(prefix // 8192, 1)
            weight = (prefix - row * 8192) / 8192.0
            if active <= 4096:
                column = bisect_left((16, 32, 64, 128, 256, 512, 1024, 2048, 4096), active)
                low, high = self.graph_grid[row][column], self.graph_grid[row + 1][column]
            else:
                column = 0 if active < 6144 else 1
                left, right = (4097, 6144, 8192)[column:column + 2]
                fraction = (active - left) / (right - left)
                low, high = (grid[column] * (1 - fraction) + grid[column + 1] * fraction
                             for grid in self.eager_grid[row:row + 2])
            total += low * (1 - weight) + high * weight
            prefix += active
            raw -= active
        return total

    def restore(self, distance):
        if distance == 0:
            return self.physical_state_ms
        if distance < 0:
            return None
        if self.chain_values:
            if distance > 16384:
                return None
            second = distance > 8192
            column = bisect_left((16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192),
                                 distance - 8192 * second)
            return self.chain_values[column + 10 * second]
        return self._lookup(self.restore_buckets, distance)


@dataclass(frozen=True)
class RecordSnapshot:
    group: str
    generation: int
    tokens: tuple[int, ...]
    namespace: object
    binding: tuple


@dataclass(frozen=True)
class DemandCostRow:
    group: str
    endpoint: int
    suffix: int
    count: float
    depth: int
    alternative_depth: int
    ready_source: int
    covered_ms: float | None
    fallback_ms: float | None


@dataclass(frozen=True)
class FactorCostSnapshot:
    """Immutable, picklable host values only; geometry is indexed per record."""

    token: tuple
    records: tuple[RecordSnapshot, ...] = ()
    rows_by_record: tuple[tuple[DemandCostRow, ...], ...] = ()
    demand_mass: float = 0.0
    demand_rows: int = 0
    ready_states: int = 0
    reason: str | None = None
    costs: CostCalibration | None = None
    unavailable: int = 0


class _Unknown(ValueError):
    pass


class FactorReclaimValueAdapter:
    """No mutation of runtime, planner, records or candidate lifecycle.

    Optional costs/limits inject CPU fixtures. Otherwise calibration is copied
    from runtime._online_planner._ab_planner plus the existing launcher env:
    PREFILL_CHUNK_COST, FACTOR_AWARE_RECOVERY_COST and FACTOR_CHAIN_COST.
    Files are loaded once; call clear() after replacing calibration contents.
    Demand updates are active through refresh_warmup_requests (default eight),
    then batched by refresh_interval (default eight). Committed planner refreshes
    also advance demand. READY/coverage changes reuse frozen demand in between.
    refresh() is O(groups + States + records) in registration metadata, not O(1):
    StatePlanTransition has no versioned map and store.serial misses retirement.
    Unchanged epochs avoid histogram snapshots, inventory and geometry scans.
    """

    # Set False before the first refresh to run the original coverage oracle.
    use_coverage_summary = True
    use_reclaim_group_reuse = False

    def __init__(self, store, *, costs=None, limits=None, demand_config=None,
                 use_reclaim_group_reuse=None):
        from sglang.srt.mem_cache.convreplay_demand_posterior import (
            DemandPosteriorConfig,
            build_demand_posterior,
        )

        self.store = store
        self.demand_config = demand_config or DemandPosteriorConfig.from_env()
        self._posterior_builder = build_demand_posterior
        self._weighted_demand = {}
        self._posterior_reports = {}
        self._capture_valuation_context = False
        self._allow_empty_demand = False
        self._valuation_contexts = {}
        self.limits = limits or SnapshotLimits()
        self._injected_costs = costs
        self._costs = costs
        self.snapshot = None
        self._epoch = None
        self._dirty = True
        self._indices = {}
        self._loss_cache = {}
        self._stats = Counter()
        self._unknown = Counter()
        self.last_reason = None
        self._demand_token = None
        self._demand = None
        self._geometry = {}
        self._hashes = {}
        self._validated_paths = {}
        self.use_reclaim_group_reuse = (type(self).use_reclaim_group_reuse
                                        if use_reclaim_group_reuse is None
                                        else use_reclaim_group_reuse)
        self._reclaim_reuse = None
        self._reclaim_record_cache = None

    def reclaim_reuse_scope(self, *, reuse_validation=False, local_coverage=False,
                            cold_summary=False, shared_validation=False):
        """Bound reuse to one prepare; entry/exit (also nested) clear caches."""
        from reclaim_group_reuse import ReclaimGroupReuse

        if self._reclaim_reuse is None:
            self._reclaim_reuse = ReclaimGroupReuse()
        return self._reclaim_reuse.scope(reuse_validation=reuse_validation,
                                         local_coverage=local_coverage,
                                         cold_summary=cold_summary,
                                         shared_validation=shared_validation)

    def coverage_changed(self):
        self._dirty = True
        self._loss_cache.clear()

    @contextmanager
    def record_reuse_scope(self):
        """Reuse immutable record values only after fresh dynamic validation."""
        was_active = self._reclaim_record_cache is not None
        self._reclaim_record_cache = {}
        try:
            yield
        finally:
            self._reclaim_record_cache = {} if was_active else None

    def clear(self):
        self.snapshot = None
        self._epoch = None
        self._costs = self._injected_costs
        self._indices.clear()
        self._loss_cache.clear()
        self._dirty = True
        self.last_reason = None
        self._demand_token = self._demand = None
        self._weighted_demand.clear()
        self._posterior_reports.clear()
        self._valuation_contexts.clear()
        self._geometry.clear()
        self._hashes.clear()
        self._validated_paths.clear()
        if self._reclaim_record_cache is not None:
            self._reclaim_record_cache.clear()
        if self._reclaim_reuse is not None:
            self._reclaim_reuse.clear()

    def _registrations(self):
        runtime = self.store.runtime
        planner = getattr(runtime, "_online_planner", None)
        if planner is None:
            raise _Unknown("no_online_observer")
        families = planner.families
        records = self.store.records
        transition = getattr(runtime, "_state_transition", None)
        entries = getattr(transition, "entries", {})
        refs = getattr(runtime, "_state_replica_refs", {})
        states = getattr(runtime, "_states", {})
        if len(families) > self.limits.groups or len(records) > self.limits.records:
            raise _Unknown("snapshot_registration_bound")
        if max(len(entries), len(refs), len(states)) > self.limits.states:
            raise _Unknown("snapshot_state_bound")
        family_key = []
        interval = max(1, int(getattr(planner, "refresh_interval", 8)))
        warmup = max(0, int(getattr(planner, "refresh_warmup_requests", 8)))
        for group, family in sorted(families.items()):
            profile = getattr(family, "demand_profile", None)
            if profile is None:
                raise _Unknown("missing_empirical_profile")
            prefix = getattr(family, "planning_prefix", None) or family.common_prefix
            if len(prefix) > self.limits.prefix_tokens:
                raise _Unknown("snapshot_prefix_bound")
            if len(profile._bins) > self.limits.rows:
                raise _Unknown("snapshot_row_bound")
            batch = (profile.arrivals if profile.arrivals <= warmup else
                     warmup + (profile.arrivals - warmup) // interval * interval)
            family_key.append((group, id(profile), batch))
        record_key = []
        for group, record in sorted(records.items()):
            if len(record.tokens) > self.limits.prefix_tokens:
                raise _Unknown("snapshot_prefix_bound")
            binding = getattr(record, "binding", None)
            record_key.append((group, record.generation, record.valid, id(record.tokens),
                               len(record.tokens), len(record.slots),
                               _primitive(getattr(record, "_extra_key", None)),
                               getattr(record, "tree", None) is not None,
                               self._binding(binding)))
        ticket_key = tuple((route, ticket.phase, ticket.identity, _primitive(ticket.ref))
                           for route, ticket in sorted(entries.items()))
        demand_token = (getattr(planner, "_async_epoch", None),
                        getattr(planner, "refresh_count", None),
                        getattr(planner, "_async_applied", None),
                        getattr(planner, "decision_version", None), tuple(family_key),
                        tuple(vars(self.demand_config).items()))
        epoch = (demand_token, tuple(record_key),
                 tuple(sorted(getattr(transition, "counts", {}).items())), ticket_key,
                 tuple((route, _primitive(ref)) for route, ref in sorted(refs.items())),
                 tuple(sorted(states)),
                 tuple(sorted(getattr(runtime, "_state_prefix_identities", {}).items())))
        return runtime, planner, epoch

    @staticmethod
    def _binding(binding):
        if binding is None:
            return ()
        return (binding.group, binding.source, binding.stop, binding.generation,
                getattr(binding, "source_generation", 0))

    def _calibration(self, planner):
        if self._costs is not None:
            return self._costs
        estimator = getattr(planner, "_ab_planner", None)
        if estimator is None:
            raise _Unknown("missing_prefill_calibration")
        prefill = recovery = chain = None
        if os.environ.get("PREFILL_CHUNK_COST"):
            from chunk_prefill_cost import ChunkPrefillCost
            prefill = ChunkPrefillCost(os.environ["PREFILL_CHUNK_COST"])
        if os.environ.get("FACTOR_CHAIN_COST"):
            from chunk_restore_cost import ChunkRestoreCost
            chain = ChunkRestoreCost(os.environ["FACTOR_CHAIN_COST"])
        if os.environ.get("FACTOR_AWARE_RECOVERY_COST"):
            import json
            from types import SimpleNamespace
            with open(os.environ["FACTOR_AWARE_RECOVERY_COST"]) as stream:
                data = json.load(stream)
            if not data.get("provenance"):
                raise _Unknown("missing_restore_provenance")
            points = sorted((int(k), v) for k, v in data["restore_ms"].items())
            recovery = SimpleNamespace(restore_buckets=tuple(k for k, _ in points),
                                       restore_values=tuple(v for _, v in points),
                                       physical_state_ms=data["physical_state_ms"],
                                       curve_key=repr(data))
        self._costs = CostCalibration.from_estimator(estimator, prefill=prefill,
                                                     recovery=recovery, chain=chain)
        return self._costs

    def refresh(self):
        started = time.perf_counter()
        try:
            return self._refresh()
        except BaseException:
            if self._reclaim_reuse is not None and (
                    self._reclaim_reuse.local_coverage or self._reclaim_reuse.shared_validation):
                self._reclaim_reuse.clear()
            raise
        finally:
            self._stats["refresh_ms"] += (time.perf_counter() - started) * 1000

    def _refresh(self):
        self._stats["refresh_checks"] += 1
        try:
            runtime, planner, epoch = self._registrations()
            if not self._dirty and epoch == self._epoch:
                return False
            started = time.perf_counter()
            try:
                snapshot = self._capture(runtime, planner, epoch)
            finally:
                elapsed = (time.perf_counter() - started) * 1000
                self._stats["snapshot_ms"] += elapsed
                self._stats["last_snapshot_ms"] = elapsed
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            if self._reclaim_reuse is not None and (
                    self._reclaim_reuse.local_coverage or self._reclaim_reuse.shared_validation):
                self._reclaim_reuse.clear()
            reason = str(exc) if isinstance(exc, _Unknown) else "invalid_snapshot_input"
            epoch = ("unknown", reason)
            if not self._dirty and self._epoch == epoch:
                return False
            snapshot = FactorCostSnapshot(epoch, reason=reason)
        self._epoch, self.snapshot, self._dirty = epoch, snapshot, False
        self._indices = {record.group: index for index, record in enumerate(snapshot.records)}
        self._loss_cache.clear()
        self._stats["snapshot_captures"] += 1
        self.last_reason = snapshot.reason
        return True

    def _capture_records(self, facts):
        records = []
        real_records = []
        validated_paths = {}
        memo = self._reclaim_record_cache
        retained = {} if memo is not None else None
        reuse = self._reclaim_reuse
        shared = reuse is not None and reuse.active and reuse.shared_validation
        current = None
        if shared:
            from reclaim_tree_facts import TransactionTreeFacts
            from tree_factor_facts import TreeFactorFacts

            reuse.validation = None
            transaction = getattr(self.store, "_reclaim_tree_facts", None)
            topology = getattr(transaction, "_topology", None)
            if (type(facts) is TreeFactorFacts
                    and type(transaction) is TransactionTreeFacts
                    and topology is not None and facts._edges is topology.edges):
                current = {}
            else:
                self._stats["reclaim_shared_producer_fallback_missing_proof"] += 1
        for group, record in sorted(self.store.records.items()):
            if not record.valid:
                continue
            binding = self._binding(getattr(record, "binding", None))
            if (not binding or getattr(record, "tree", None) is None
                    or binding[:4] != (group, 0, len(record.tokens), record.generation)
                    or len(record.slots) != len(record.tokens)
                    or not hasattr(record, "_extra_key")):
                raise _Unknown("unaligned_record_binding")
            fact = facts._record(record) if current is not None else None
            valid = (fact.valid if fact is not None else
                     facts.valid_record(record) if facts is not None else None)
            if valid is None:
                self._stats["tree_fact_validation_fallbacks"] += 1
                valid = self.store.valid(record.binding, len(record.tokens))
            else:
                self._stats["tree_fact_validations"] += 1
            if not valid:
                raise _Unknown("unaligned_record_binding")
            if self._validated_paths.get(group) is not record.tokens:
                if type(record.tokens) is not tuple or any(type(t) is not int or t < 0
                                                          for t in record.tokens):
                    raise _Unknown("nonimmutable_record_path")
            validated_paths[group] = record.tokens
            namespace = _primitive(record._extra_key)
            previous = memo.get(group) if memo is not None else None
            if (previous is not None and previous[0] is record
                    and previous[1].tokens is record.tokens
                    and previous[1].generation == record.generation
                    and previous[1].namespace == namespace
                    and previous[1].binding == binding):
                frozen = previous[1]
                self._stats["reclaim_record_snapshot_reuses"] += 1
            else:
                frozen = RecordSnapshot(group, record.generation, record.tokens,
                                        namespace, binding)
                if memo is not None:
                    self._stats["reclaim_record_snapshot_builds"] += 1
            if retained is not None:
                retained[group] = record, frozen
            if current is not None:
                self._stats["reclaim_shared_producer_record_checks"] += 1
                start = getattr(record, "span_start", None)
                stop = getattr(record, "span_stop", None)
                if (fact is None or not fact.valid or type(start) is not int
                        or type(stop) is not int or type(frozen.tokens) is not tuple):
                    current = None
                    self._stats["reclaim_shared_producer_fallback_record_proof"] += 1
                else:
                    current[group] = (record, frozen, start, stop, record.tree,
                                      record.node, fact.edge)
            records.append(frozen)
            real_records.append(record)
        namespaces = {record.namespace for record in records}
        self._validated_paths = validated_paths
        if len(namespaces) > 1:
            raise _Unknown("observer_namespace_ambiguous")
        if retained is not None:
            self._reclaim_record_cache = retained
        if current is not None:
            from reclaim_validation import ReclaimValidation

            reuse.validation = ReclaimValidation(current, transaction, topology)
            self._stats["reclaim_shared_producer_captures"] += 1
        return records, real_records

    def _capture_demand(self, planner, epoch):
        if self._demand is None or self._demand_token != epoch[0]:
            frozen_demand = []
            weighted_demand, posterior_reports = {}, {}
            for group, family in sorted(planner.families.items()):
                prefix = tuple(getattr(family, "planning_prefix", None) or family.common_prefix)
                old = next((p for g, p, _ in self._demand or () if g == group), None)
                if old == prefix:
                    prefix = old
                demand = family.demand_profile.snapshot()
                predicted = self._posterior_builder(
                    demand, len(prefix), config=self.demand_config,
                    prompt_lengths=tuple(getattr(family, "prompt_lengths", ())))
                weighted_demand[group] = predicted.weighted_rows
                posterior_reports[group] = predicted.report()
                frozen_demand.append((group, prefix, demand))
            self._demand = tuple(frozen_demand)
            self._weighted_demand, self._posterior_reports = weighted_demand, posterior_reports
            self._demand_token = epoch[0]
            self._stats["demand_captures"] += 1

    def _capture_ready(self, runtime):
        inventory = runtime.planner_inventory()
        ready = []
        for group, item in sorted(inventory.items()):
            for endpoint in sorted(item.states):
                identity = item.state_prefix_identities.get(endpoint)
                if not identity:
                    raise _Unknown("missing_ready_identity")
                ready.append((endpoint, identity))
        if len(ready) > self.limits.states:
            raise _Unknown("snapshot_state_bound")
        return ready

    def _capture(self, runtime, planner, epoch):
        reuse = self._reclaim_reuse
        if (reuse is None or not reuse.active
                or not (reuse.cold_summary or reuse.shared_validation)):
            return self._capture_snapshot(runtime, planner, epoch)
        try:
            return self._capture_snapshot(runtime, planner, epoch)
        except BaseException:
            # Direct callers need the same source lifetime as refresh callers.
            if reuse.shared_validation:
                reuse.clear()
            else:
                reuse.release_contexts()
            raise

    def _capture_snapshot(self, runtime, planner, epoch):
        if self._reclaim_reuse is not None:
            self._reclaim_reuse.validation = None
        get_facts = getattr(self.store, "valuation_facts", None)
        facts = get_facts() if get_facts is not None else None
        if facts is not None:
            self._stats["tree_fact_snapshots"] += 1
            if hasattr(facts, "static_cache_hits"):
                self._stats["tree_static_cache_hits"] += facts.static_cache_hits
                self._stats["tree_static_cache_misses"] += facts.static_cache_misses
                self._stats["tree_static_cache_peak_tokens"] = max(
                    self._stats["tree_static_cache_peak_tokens"], facts.static_cache_tokens)
        if self._reclaim_reuse is not None:
            # Release old sources before local.prepare mutates coverage owners.
            self._reclaim_reuse.release_contexts()
        self._valuation_contexts = {}
        costs = self._calibration(planner)
        records, real_records = self._capture_records(facts)
        self._capture_demand(planner, epoch)
        reuse = (self._reclaim_reuse if self.use_reclaim_group_reuse
                 and self.use_coverage_summary and self._reclaim_reuse is not None
                 and self._reclaim_reuse.active else None)
        # Registration epochs do not include pool liveness/refcounts. READY
        # inventory must be read even when all registration fields match.
        ready = self._capture_ready(runtime)
        if reuse is not None:
            reuse.retain_groups(self._demand)
        indexed = [[] for _ in records]
        rows, mass, pairs, unavailable = 0, 0.0, 0, 0
        if sum(len(rows) for rows in self._weighted_demand.values()) > self.limits.rows:
            raise _Unknown("snapshot_row_bound")
        if len(records) * len(self._demand) > self.limits.pairs:
            raise _Unknown("snapshot_geometry_bound")
        track_local = reuse is not None and reuse.local_coverage
        cold_summary = reuse is not None and reuse.cold_summary
        local = reuse.local if track_local else None
        if local is not None and not local.prepare(self, records, real_records, facts):
            local = None
        live_geometry = self._geometry if local is not None and local.retain_geometry else {}
        live_hashes = {}
        for group, prefix, demand in self._demand:
            unavailable += demand.unavailable
            matching_states = []
            for position, identity in ready:
                if not 0 < position <= len(prefix):
                    continue
                key = group, position
                cached = live_hashes.get(key, self._hashes.get(key))
                compatible = getattr(facts, "token_identity_compatible", False)
                if compatible and cached is not None and cached[0] is prefix:
                    live_hashes[key] = cached
                    self._stats["tree_fact_identity_cache_hits"] += 1
                    if identity == cached[1]:
                        matching_states.append(position)
                    continue
                prefix_identity = (facts.prefix_identity(prefix, position)
                                   if facts is not None else None)
                if prefix_identity is not None:
                    self._stats["tree_fact_identities"] += 1
                    if compatible:
                        live_hashes[key] = prefix, prefix_identity
                    if identity == prefix_identity:
                        matching_states.append(position)
                    continue
                self._stats["tree_fact_identity_fallbacks"] += 1
                if cached is None or cached[0] is not prefix:
                    cached = prefix, _identity(prefix[:position])
                    self._stats["identity_hashes"] += 1
                live_hashes[key] = cached
                if identity == cached[1]:
                    matching_states.append(position)
            coverage = local.get(self, group, prefix) if local is not None else None
            if coverage is None:
                if track_local:
                    self._stats["reclaim_local_geometry_record_scans"] += len(records)
                missing = [index for index, record in enumerate(records)
                           if (cached := self._geometry.get((group, record.group))) is None
                           or cached[0] is not prefix or cached[1] is not record.tokens] if facts is not None else []
                fact_matches = None
                if facts is not None:
                    fact_matches = (facts.matching_lengths(prefix, [real_records[i] for i in missing])
                                    if missing else ())
                if fact_matches is None:
                    self._stats["tree_fact_geometry_fallbacks"] += 1
                else:
                    self._stats["tree_fact_geometry_rows"] += len(missing)
                fact_depths = dict(zip(missing, fact_matches)) if fact_matches is not None else {}
                if facts is not None:
                    self._stats["tree_fact_geometry_cache_hits"] += len(records) - len(missing)
                matches = []
                for index, record in enumerate(records):
                    key = group, record.group
                    cached = self._geometry.get(key)
                    if index in fact_depths:
                        cached = prefix, record.tokens, fact_depths[index]
                    elif cached is None or cached[0] is not prefix or cached[1] is not record.tokens:
                        low, high = 0, min(len(prefix), len(record.tokens))
                        if prefix[:high] == record.tokens[:high]:
                            low = high
                        while low < high:
                            mid = (low + high + 1) // 2
                            if prefix[:mid] == record.tokens[:mid]:
                                low = mid
                            else:
                                high = mid - 1
                        cached = prefix, record.tokens, low
                        self._stats["lcp_computations"] += 1
                    live_geometry[key] = cached
                    matches.append(cached[2])
                if local is not None:
                    coverage = local.build(self, group, prefix, matches)
                    if self._capture_valuation_context and not cold_summary:
                        matches = coverage.matches
            else:
                # Summary consumers need no ordered per-record materialization.
                matches = (local.ordered_matches(self, coverage)
                           if self._capture_valuation_context and not cold_summary else None)
            proven_summary = coverage.summary(local.indices) if coverage is not None else None
            if self._capture_valuation_context:
                if track_local and coverage is None:
                    self._stats["reclaim_local_matches_materializations"] += 1
                    self._stats["reclaim_local_matches_record_scans"] += len(records)
                if cold_summary and coverage is not None and prefix and records:
                    context = dict(prefix=prefix, demand=demand, matches=coverage.matches,
                                   ready=tuple(sorted(set(matching_states))),
                                   coverage_summary=proven_summary, record_count=len(records))
                    if coverage.matches is None:
                        from reclaim_local_coverage import ValuationMatchesSource
                        source = ValuationMatchesSource(coverage, local.order, self._stats)
                        context["_matches_source"] = source
                        if reuse.sources is None:
                            reuse.sources = []
                        reuse.sources.append(source)
                else:
                    if matches is None:
                        matches = local.ordered_matches(self, coverage)
                    context = dict(prefix=prefix, demand=demand, matches=tuple(matches),
                                   ready=tuple(sorted(set(matching_states))))
                if cold_summary:
                    context["_cold_summary_requested"] = True
                self._valuation_contexts[group] = context
            if reuse is not None:
                result = reuse.group_rows(self, group, prefix, matches, matching_states,
                                          records, costs, rows, pairs,
                                          proven_summary=proven_summary)
                if result is not None:
                    for count in result.masses:
                        rows += 1
                        mass += count
                        pairs += len(records)
                    if result.rows:
                        winner = (local.indices[result.winner_group] if local is not None else
                                  next(index for index, record in enumerate(records)
                                       if record.group == result.winner_group))
                        indexed[winner].extend(result.rows)
                    continue
            summary_built = False
            for endpoint, suffix, raw_count in self._weighted_demand[group]:
                count = _number(raw_count)
                if not count:
                    continue
                if (type(endpoint) is not int or type(suffix) is not int
                        or not 0 < endpoint <= len(prefix) or suffix < 0):
                    raise _Unknown("unaligned_empirical_path")
                rows += 1
                mass += count
                pairs += len(records)
                if rows > self.limits.rows or pairs > self.limits.pairs:
                    raise _Unknown("snapshot_geometry_bound")
                source = max((p for p in matching_states if p <= endpoint), default=0)
                if self.use_coverage_summary:
                    # Build after row validation, preserving its failure order.
                    if not summary_built:
                        if track_local and proven_summary is None:
                            self._stats["reclaim_local_summary_record_scans"] += len(records)
                        maximum, max_count, runner_up, winner = (
                            proven_summary if proven_summary is not None else _coverage_summary(matches))
                        summary_built = True
                        self._stats["coverage_summary_builds"] += 1
                    best = min(endpoint, maximum)
                    second = min(endpoint, runner_up)
                    self._stats["coverage_summary_rows"] += 1
                    # Logical row/record pairs, not the oracle's multiple passes.
                    self._stats["coverage_summary_record_scans_avoided"] += len(records)
                else:
                    depths = [min(endpoint, matched) for matched in matches]
                    best = max(depths, default=0)
                    winners = sum(depth == best for depth in depths)
                    second = max((depth for depth in depths if depth < best), default=0)
                covered = self._service(costs, endpoint + suffix, best, source)
                fallback = self._service(costs, endpoint + suffix, 0, source)
                if self.use_coverage_summary:
                    # Clamping can create ties, but cannot make a tied max unique.
                    if best > 0 and max_count == 1 and endpoint > runner_up:
                        indexed[winner].append(DemandCostRow(group, endpoint, suffix, count,
                                                            best, second, source, covered,
                                                            fallback))
                else:
                    for index, depth in enumerate(depths):
                        if depth > 0 and depth == best and winners == 1:
                            indexed[index].append(DemandCostRow(group, endpoint, suffix, count,
                                                               depth, second, source, covered,
                                                               fallback))
        self._geometry, self._hashes = live_geometry, live_hashes
        if not rows and not self._allow_empty_demand:
            raise _Unknown("empty_empirical_demand")
        snapshot = FactorCostSnapshot(epoch, tuple(records), tuple(tuple(r) for r in indexed),
                                      mass, rows, len(ready), costs=costs, unavailable=unavailable)
        if reuse is not None and reuse.validation is not None:
            reuse.validation.snapshot = snapshot
        return snapshot

    @staticmethod
    def _service(costs, total, coverage, source):
        target = max(coverage, source)
        prefill = costs.prefill(total - target, target)
        restore = costs.restore(target - source) if target > source else (
            costs.physical_state_ms if source else 0.0)
        return prefill + restore if prefill is not None and restore is not None else None

    def _reject(self, reason):
        self.last_reason = reason
        self._unknown[reason] += 1
        return None

    def loss(self, record, keep_tokens):
        self._stats["loss_calls"] += 1
        if self._dirty or self.snapshot is None:
            return self._reject("refresh_required")
        if self.snapshot.reason:
            return self._reject(self.snapshot.reason)
        if type(keep_tokens) is not int or not 0 <= keep_tokens <= len(record.tokens):
            return self._reject("invalid_keep_tokens")
        index = self._indices.get(record.group)
        if index is None:
            return self._reject("record_not_in_snapshot")
        frozen = self.snapshot.records[index]
        if (record.generation != frozen.generation or record.tokens != frozen.tokens
                or not record.valid or self._binding(record.binding) != frozen.binding
                or _primitive(getattr(record, "_extra_key", None)) != frozen.namespace):
            return self._reject("stale_record")
        key = index, keep_tokens
        if key in self._loss_cache:
            self._stats["loss_cache_hits"] += 1
            self.last_reason = self._loss_cache[key][1]
            return self._loss_cache[key][0]
        losses, reason = [], None
        for row in self.snapshot.rows_by_record[index]:
            after = max(min(row.depth, keep_tokens), row.alternative_depth)
            if after == row.depth or after >= row.endpoint:
                continue
            if row.ready_source >= row.depth:
                continue
            after_ms = (row.fallback_ms if after <= row.ready_source else
                        self._service(self.snapshot.costs, row.endpoint + row.suffix,
                                      after, row.ready_source))
            if row.covered_ms is None or after_ms is None:
                reason = "uncalibrated_service_cost"
                break
            losses.append(row.count * max(0.0, after_ms - row.covered_ms))
        result = None if reason else math.fsum(losses)
        self._stats["fallback_losses" if reason else "known_losses"] += 1
        # Bound candidate-result storage even if a caller probes every cut point.
        if len(self._loss_cache) >= self.limits.pairs:
            self._loss_cache.clear()
        self._loss_cache[key] = result, reason
        self.last_reason = reason
        if reason:
            self._unknown[reason] += 1
        return result

    def report(self):
        snapshot = self.snapshot
        stats = dict(self._stats)
        for name in ("snapshot_ms", "last_snapshot_ms", "refresh_ms", "known_losses", "fallback_losses",
                     "tree_fact_snapshots", "tree_fact_validations", "tree_fact_geometry_rows",
                     "tree_fact_identities", "tree_fact_validation_fallbacks",
                     "tree_fact_geometry_fallbacks", "tree_fact_identity_fallbacks",
                     "coverage_summary_builds", "coverage_summary_rows",
                     "coverage_summary_record_scans_avoided"):
            stats.setdefault(name, 0)
        if self.use_reclaim_group_reuse:
            for name in ("reclaim_reuse_group_hits", "reclaim_reuse_group_misses",
                         "reclaim_reuse_groups_rebuilt"):
                stats.setdefault(name, 0)
        return dict(stats, unknown_reasons=dict(self._unknown),
                    demand_mode=self.demand_config.mode,
                    demand_posterior=dict(config=vars(self.demand_config).copy(),
                                          groups=self._posterior_reports.copy()),
                    last_reason=self.last_reason, dirty=self._dirty,
                    records=len(snapshot.records) if snapshot else 0,
                    demand_rows=snapshot.demand_rows if snapshot else 0,
                    empirical_mass=math.fsum(weight for _, _, demand in self._demand or ()
                                             for _, weight in demand.joint_counts),
                    weighted_demand_mass=snapshot.demand_mass if snapshot else 0.0,
                    ready_states=snapshot.ready_states if snapshot else 0,
                    score_units=("ms times decayed empirical request count"
                                 if self.demand_config.mode == "frequency" else
                                 "ms times forecast mass weighted by posterior predictive probability"),
                    calibration_provenance=self._costs.provenance if self._costs else None,
                    unavailable_observations=snapshot.unavailable if snapshot else 0,
                    supported_subset="B1 retained-prefix surrogate over configured joint demand weights",
                    runtime_exact=False,
                    refresh_token="observer/profile epoch + READY tickets/refs + record binding/path",
                    namespace_contract="single radix _extra_key; observer has no namespace",
                    limits=vars(self.limits).copy())


ValueAdapter = FactorReclaimValueAdapter
