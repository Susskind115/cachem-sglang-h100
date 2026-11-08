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
import math
from numbers import Real
import os
import time

from sglang.srt.mem_cache.convreplay_identity import canonical_prefix_identity
from sglang.srt.mem_cache.full_factor.reclaim_change_journal import (
    DemandGroupAdded,
    DemandGroupRemoved,
    DemandPrefixChanged,
)
from sglang.srt.mem_cache.full_factor.reclaim_ready_positions import ReadyPositionReuse


def _identity(tokens):
    return canonical_prefix_identity(tokens)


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


class _SnapshotMatchesIterator:
    def __init__(self, adapter, matches):
        self.adapter = adapter
        self.snapshot = adapter.snapshot
        self.records = adapter.snapshot_records()
        self.matches = matches
        self.iterator = None

    def __iter__(self):
        return self

    def _check_snapshot(self):
        if self.adapter.snapshot is not self.snapshot:
            raise RuntimeError("valuation snapshot changed during match iteration")

    def __next__(self):
        self._check_snapshot()
        if self.iterator is None:
            self.iterator = enumerate(self.matches)
        try:
            index, matched = next(self.iterator)
        except StopIteration:
            self._check_snapshot()
            raise
        self._check_snapshot()
        return self.records[index], matched


class FactorReclaimValueAdapter:
    """No mutation of runtime, planner, records or candidate lifecycle.

    Optional costs/limits inject CPU fixtures. Otherwise calibration is copied
    from runtime._online_planner._ab_planner plus the existing launcher env:
    PREFILL_CHUNK_COST, FACTOR_AWARE_RECOVERY_COST and FACTOR_CHAIN_COST.
    Files are loaded once; call clear() after replacing calibration contents.
    Demand updates are active through refresh_warmup_requests (default eight),
    then batched by refresh_interval (default eight). Committed planner refreshes
    also advance demand. READY/coverage changes reuse frozen demand in between.
    Reference refresh is O(groups + States + records) in registration metadata:
    StatePlanTransition has no versioned map and store.serial misses retirement.
    Unchanged epochs avoid histogram snapshots, inventory and geometry scans.
    Opt-in event scopes can reuse registration rows while observing canonical
    Record and directory writes; dynamic facts and READY remain capture-local.
    """

    # Set False before the first refresh to run the original coverage oracle.
    use_coverage_summary = True
    use_reclaim_group_reuse = False
    use_record_input_proof = False
    use_incremental_records = False
    use_record_events = False

    _REFRESH_EPOCH_PARTS = (
        "demand", "records", "transition_counts", "tickets",
        "state_refs", "states", "prefix_identities",
    )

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
        self._ready_position_reuse = ReadyPositionReuse()
        self._validated_paths = {}
        self.use_reclaim_group_reuse = (type(self).use_reclaim_group_reuse
                                        if use_reclaim_group_reuse is None
                                        else use_reclaim_group_reuse)
        self._reclaim_reuse = None
        self._reclaim_record_cache = None
        self._record_input_capture = None
        self._incremental_records_scope = None
        self._record_witness_failures = []
        self._source_mapped_detail = os.environ.get("DEFERIX_SOURCE_MAPPED_PROFILE") == "on"
        self._source_mapped_identity_groups = Counter()

    def reclaim_reuse_scope(self, *, reuse_validation=False, local_coverage=False,
                            cold_summary=False, shared_validation=False):
        """Keep dynamic proofs local; optionally carry immutable group rows."""
        from sglang.srt.mem_cache.full_factor.reclaim_group_reuse import ReclaimGroupReuse

        if self._reclaim_reuse is None:
            self._reclaim_reuse = ReclaimGroupReuse(
                key_rebind=getattr(self.store, "group_rows_key_rebind", True)
            )
        retain_rows = (getattr(self.store, "use_cross_transaction_group_rows", False) is True
                       and self._reclaim_reuse.row_carry_supported(self))
        return self._reclaim_reuse.scope(reuse_validation=reuse_validation,
                                         local_coverage=local_coverage,
                                         cold_summary=cold_summary,
                                         shared_validation=shared_validation,
                                         retain_rows=retain_rows,
                                         retain_coverage=getattr(self.store, "use_event_coverage", False))

    def invalidate_coverage(self):
        reuse = self._reclaim_reuse
        if reuse is not None and reuse.local is not None and reuse.local.event_coverage:
            reuse.release_contexts()
            reuse.local.clear()

    def coverage_record_added(self, record, source_group=None):
        reuse = self._reclaim_reuse
        if reuse is not None and reuse.local is not None and reuse.local.event_coverage:
            reuse.release_contexts()
            if getattr(self.store, "reclaim_change_consumer", False):
                return
            reuse.local.record_added(self, record, source_group)

    def coverage_record_removed(self, record):
        reuse = self._reclaim_reuse
        if reuse is not None and reuse.local is not None and reuse.local.event_coverage:
            reuse.release_contexts()
            if getattr(self.store, "reclaim_change_consumer", False):
                return
            reuse.local.record_removed(self, record)

    def coverage_changed(self):
        scope = getattr(self, "_snapshot_scope_reuse", None)
        if scope is not None and scope.pending is None:
            scope.invalidate("coverage_changed")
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
        if self._incremental_records_scope is not None:
            self._incremental_records_scope.disable("clear")
        if self._record_input_capture is not None:
            self._record_input_capture.invalidate()
            self._record_input_capture = None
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
        self._ready_position_reuse.clear()
        self._source_mapped_identity_groups.clear()
        self._validated_paths.clear()
        if self._reclaim_record_cache is not None:
            self._reclaim_record_cache.clear()
        if self._reclaim_reuse is not None:
            self._reclaim_reuse.clear()

    def snapshot_record(self, group):
        """Return the current frozen record, without extending its validity."""
        if self.snapshot is None:
            return None
        index = self._indices.get(group)
        return self.snapshot.records[index] if index is not None else None

    def snapshot_rows(self, group):
        """Return current cost rows; an absent record is not an empty row set."""
        if self.snapshot is None:
            raise KeyError(group)
        return self.snapshot.rows_by_record[self._indices[group]]

    def snapshot_records(self):
        """Return the existing ordered tuple for this capture."""
        return self.snapshot.records if self.snapshot is not None else ()

    def snapshot_matches(self, matches):
        """Associate matches with this capture only, preserving length errors."""
        return _SnapshotMatchesIterator(self, matches)

    def _registrations(self):
        self._stats["records_registration_scans"] += 1
        incremental = self._incremental_records_scope
        if incremental is not None:
            incremental.begin_registration()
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
        snapshot_scope = getattr(self, "_snapshot_scope_reuse", None)
        lightweight_delta = None
        if getattr(self.store, "use_lightweight_withdraw_delta", False):
            get_delta = getattr(self.store, "lightweight_withdraw_delta", None)
            lightweight_delta = get_delta() if callable(get_delta) else None
        record_key = incremental.registration_rows() if incremental is not None else None
        if record_key is None and snapshot_scope is not None:
            record_key = snapshot_scope.registration_rows()
        if record_key is None and lightweight_delta is not None:
            cached_key = lightweight_delta.get("record_key")
            if cached_key is not None:
                if not lightweight_delta["applied"]:
                    deleted = set(lightweight_delta["deleted_groups"])
                    record_key = tuple(row for row in cached_key if row[0] not in deleted)
                    lightweight_delta["record_key"] = record_key
                    lightweight_delta["applied"] = True
                    self._stats["lightweight_withdraw_registration_reuses"] += 1
                    self._stats["lightweight_withdraw_registration_visits_avoided"] += len(cached_key)
                else:
                    record_key = cached_key
                    self._stats["lightweight_withdraw_registration_reuses"] += 1
        if record_key is None:
            record_key = []
            visits = 0
            try:
                for group, record in sorted(records.items()):
                    visits += 1
                    if len(record.tokens) > self.limits.prefix_tokens:
                        raise _Unknown("snapshot_prefix_bound")
                    binding = getattr(record, "binding", None)
                    record_key.append((group, record.generation, record.valid, id(record.tokens),
                                       len(record.tokens), len(record.slots),
                                       _primitive(getattr(record, "_extra_key", None)),
                                       getattr(record, "tree", None) is not None,
                                       self._binding(binding)))
            finally:
                self._stats["records_registration_visits"] += visits
        if snapshot_scope is not None:
            snapshot_scope.registered(record_key)
        if lightweight_delta is not None and lightweight_delta.get("record_key") is None:
            lightweight_delta["record_key"] = tuple(record_key)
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
        if lightweight_delta is not None and lightweight_delta["valid"]:
            dynamic_token = (epoch[0], *epoch[2:])
            if lightweight_delta["dynamic_token"] is None:
                lightweight_delta["dynamic_token"] = dynamic_token
            elif lightweight_delta["dynamic_token"] != dynamic_token:
                lightweight_delta["valid"] = False
        if incremental is not None:
            incremental.end_registration(epoch)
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
        config = getattr(getattr(self.store, "runtime", None), "_deferix_config", None)
        prefill_path = config.prefill_cost_path if config is not None else os.environ.get("PREFILL_CHUNK_COST")
        chain_path = config.chain_cost_path if config is not None else os.environ.get("FACTOR_CHAIN_COST")
        recovery_path = config.recovery_cost_path if config is not None else os.environ.get("FACTOR_AWARE_RECOVERY_COST")
        if prefill_path:
            from sglang.srt.mem_cache.full_factor.chunk_prefill_cost import ChunkPrefillCost
            prefill = ChunkPrefillCost(prefill_path)
        if chain_path:
            from sglang.srt.mem_cache.full_factor.chunk_restore_cost import ChunkRestoreCost
            chain = ChunkRestoreCost(chain_path)
        if recovery_path:
            import json
            from types import SimpleNamespace
            with open(recovery_path) as stream:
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
        observer = getattr(getattr(self.store, "runtime", None), "_deferix_observer", None)
        if observer is not None:
            return observer.value_refresh(self, self._refresh_runtime)
        return self._refresh_runtime()

    def _refresh_runtime(self):
        started = time.perf_counter()
        try:
            return self._refresh()
        except BaseException:
            if self._incremental_records_scope is not None:
                self._incremental_records_scope.disable("exception")
            if self._reclaim_reuse is not None and (
                    self._reclaim_reuse.local_coverage or self._reclaim_reuse.shared_validation
                    or getattr(self.store, "use_cross_transaction_group_rows", False) is True):
                self._reclaim_reuse.clear()
            raise
        finally:
            self._stats["refresh_ms"] += (time.perf_counter() - started) * 1000

    def _refresh(self):
        self._stats["refresh_checks"] += 1
        snapshot_scope = getattr(self, "_snapshot_scope_reuse", None)
        if snapshot_scope is not None:
            snapshot_scope.check()
        try:
            runtime, planner, epoch = self._registrations()
            if not self._dirty and epoch == self._epoch:
                return False
            self._record_refresh_reasons(epoch)
            started = time.perf_counter()
            try:
                snapshot = self._capture(runtime, planner, epoch)
            finally:
                elapsed = (time.perf_counter() - started) * 1000
                self._stats["snapshot_ms"] += elapsed
                self._stats["last_snapshot_ms"] = elapsed
        except (AttributeError, KeyError, TypeError, ValueError, OSError) as exc:
            if snapshot_scope is not None:
                snapshot_scope.invalidate("capture_failed")
            if self._incremental_records_scope is not None:
                self._incremental_records_scope.disable("invalid_snapshot")
            if self._reclaim_reuse is not None and (
                    self._reclaim_reuse.local_coverage or self._reclaim_reuse.shared_validation
                    or getattr(self.store, "use_cross_transaction_group_rows", False) is True):
                self._reclaim_reuse.clear()
            reason = str(exc) if isinstance(exc, _Unknown) else "invalid_snapshot_input"
            epoch = ("unknown", reason)
            if not self._dirty and self._epoch == epoch:
                return False
            self._stats["refresh_reason_capture_error"] += 1
            snapshot = FactorCostSnapshot(epoch, reason=reason)
        self._epoch, self.snapshot, self._dirty = epoch, snapshot, False
        dense_started = (time.perf_counter()
                         if getattr(self.store, "reclaim_snapshot_diagnostics", False) else None)
        self._indices = {record.group: index for index, record in enumerate(snapshot.records)}
        if dense_started is not None:
            self._stats["scope_dense_index_ms"] += (time.perf_counter() - dense_started) * 1000
        self._stats["records_index_rebuilds"] += 1
        self._stats["records_index_entries"] += len(snapshot.records)
        self._loss_cache.clear()
        self._stats["snapshot_captures"] += 1
        self.last_reason = snapshot.reason
        if snapshot_scope is not None:
            snapshot_scope.snapshot_published(snapshot)
        return True

    def _record_refresh_reasons(self, epoch):
        """Count input domains changed by a full capture without altering it."""
        if self._epoch is None:
            self._stats["refresh_reason_initial"] += 1
            return
        self._stats["refresh_reason_dirty"] += int(self._dirty)
        previous = self._epoch
        if (not isinstance(epoch, tuple) or not isinstance(previous, tuple)
                or len(epoch) != len(previous)
                or len(epoch) != len(self._REFRESH_EPOCH_PARTS)):
            self._stats["refresh_reason_epoch_unknown"] += 1
            return
        changed = False
        for index, name in enumerate(self._REFRESH_EPOCH_PARTS):
            if epoch[index] != previous[index]:
                changed = True
                self._stats[f"refresh_reason_epoch_{name}"] += 1
        if not changed:
            self._stats["refresh_reason_epoch_unchanged"] += 1

    def _capture_records(self, facts, *, _input_capture=None):
        started = time.perf_counter()
        work = [0] * 7
        try:
            return self._capture_records_body(facts, work, _input_capture=_input_capture)
        except BaseException:
            if self._incremental_records_scope is not None:
                self._incremental_records_scope.disable("record_exception")
            raise
        finally:
            self._stats["records_capture_ms"] += (time.perf_counter() - started) * 1000
            if self._incremental_records_scope is not None and self._incremental_records_scope.events:
                self._stats["records_event_static_reuses"] += work[5]
            for name, value in zip(("capture_visits", "static_checks", "dynamic_checks",
                                    "witness_checks", "live_checks", "incremental_records",
                                    "full_scan_visits"), work):
                self._stats["records_" + name] += value

    def _capture_records_body(self, facts, work, *, _input_capture=None):
        scope = self._incremental_records_scope
        incremental = scope is not None and scope.prepare(facts)
        if not incremental:
            self._stats["records_full_scans"] += 1
        records = []
        real_records = []
        validated_paths = {}
        memo = self._reclaim_record_cache
        retained = {} if memo is not None and not incremental else None
        seeding = scope is not None and scope.can_seed
        if seeding:
            from sglang.srt.mem_cache.full_factor.full_factor_cache import Record
            from sglang.srt.mem_cache.base_prefix_cache import ConvReplayLogicalSpanBinding
        reuse = self._reclaim_reuse
        shared = reuse is not None and reuse.active and reuse.shared_validation
        current = None
        input_capture = None
        lightweight_delta = None
        if getattr(self.store, "use_lightweight_withdraw_delta", False):
            get_delta = getattr(self.store, "lightweight_withdraw_delta", None)
            lightweight_delta = get_delta() if callable(get_delta) else None
        if (lightweight_delta is not None
                and not lightweight_delta.get("capture_records_applied", False)
                and not incremental and _input_capture is None and memo):
            previous_groups = tuple(memo)
            live_groups = tuple(group for group in previous_groups
                                if group in self.store.records)
            current_count = len(self.store.records)
            if len(live_groups) != current_count and shared:
                from sglang.srt.mem_cache.full_factor.reclaim_tree_facts import TransactionTreeFacts
                from sglang.srt.mem_cache.full_factor.tree_factor_facts import TreeFactorFacts

                transaction = getattr(self.store, "_reclaim_tree_facts", None)
                if (type(facts) is TreeFactorFacts
                        and type(transaction) is TransactionTreeFacts
                        and transaction._delta_reused
                        and transaction._previous_facts is facts
                        and lightweight_delta.get("tree_facts_applied", False)
                        and facts.ownership_version == self.store._ownership_version
                        and facts.cost_version == self.store._cost_version):
                    # The current withdrawal producer already excluded captures.
                    # The output loop below checks each surviving owner identity.
                    current_count = len(facts._records)
            if (len(live_groups) == current_count
                    and all(self.store.records[group] is memo[group][0]
                            for group in live_groups)):
                records = [memo[group][1] for group in live_groups]
                real_records = [memo[group][0] for group in live_groups]
                validated_paths = {group: frozen.tokens
                                    for group, frozen in zip(live_groups, records)}
                retained = {group: (self.store.records[group], frozen)
                            for group, frozen in zip(live_groups, records)}
                lightweight_delta["capture_records_applied"] = True
                if shared:
                    from sglang.srt.mem_cache.full_factor.reclaim_tree_facts import TransactionTreeFacts
                    from sglang.srt.mem_cache.full_factor.tree_factor_facts import TreeFactorFacts
                    transaction = getattr(self.store, "_reclaim_tree_facts", None)
                    topology = getattr(transaction, "_topology", None)
                    if (type(facts) is not TreeFactorFacts
                            or type(transaction) is not TransactionTreeFacts
                            or topology is None):
                        lightweight_delta["valid"] = False
                    else:
                        from sglang.srt.mem_cache.full_factor.reclaim_validation import ReclaimValidation
                        current = {}
                        for record, frozen in zip(real_records, records):
                            fact = facts._record(record)
                            if fact is None or not fact.valid:
                                lightweight_delta["valid"] = False
                                break
                            current[record.group] = (
                                record, frozen, record.span_start, record.span_stop,
                                record.tree, record.node, fact.edge)
                        if lightweight_delta["valid"]:
                            reuse.validation = ReclaimValidation(current, transaction, topology)
                if lightweight_delta["valid"]:
                    self._stats["records_full_scans"] -= 1
                    self._stats["lightweight_withdraw_record_reuses"] += 1
                    self._stats["lightweight_withdraw_capture_visits_avoided"] += len(records)
                    self._validated_paths = validated_paths
                    self._reclaim_record_cache = retained
                    return records, real_records
                lightweight_delta["capture_records_applied"] = False
                records, real_records, validated_paths, retained = [], [], {}, {}
        if _input_capture is not None:
            from sglang.srt.mem_cache.full_factor.reclaim_validation import RecordInputCapture, RecordInputProof, record_input_capture
            from sglang.srt.mem_cache.full_factor.tree_factor_facts import TreeFactorFacts

            if (type(_input_capture) is RecordInputCapture
                    and _input_capture is self._record_input_capture
                    and record_input_capture.get() is _input_capture
                    and _input_capture.adapter is self and _input_capture.store is self.store
                    and _input_capture.active and not _input_capture.consumed
                    and type(facts) is TreeFactorFacts and _input_capture.facts is facts
                    and facts._input_token is _input_capture.token
                    and all(type(group) is str for group in self.store.records)):
                input_capture = _input_capture
                input_capture.consumed = True
            else:
                self._stats["record_input_proof_fallbacks"] += 1
        if shared:
            from sglang.srt.mem_cache.full_factor.reclaim_tree_facts import TransactionTreeFacts
            from sglang.srt.mem_cache.full_factor.tree_factor_facts import TreeFactorFacts

            reuse.validation = None
            transaction = getattr(self.store, "_reclaim_tree_facts", None)
            topology = getattr(transaction, "_topology", None)
            if (type(facts) is TreeFactorFacts
                    and type(transaction) is TransactionTreeFacts
                    and topology is not None and facts._edges is topology.edges):
                current = {}
            else:
                self._stats["reclaim_shared_producer_fallback_missing_proof"] += 1
        source = (scope.entries.items() if incremental else sorted(self.store.records.items()))
        snapshot_scope = getattr(self, "_snapshot_scope_reuse", None)
        for row_index, (group, item) in enumerate(source):
            record = item[0] if incremental else item
            work[0] += 1
            if not incremental:
                work[6] += 1
            fact = None
            proof = None
            frozen = None
            if incremental and scope.events:
                frozen = item[1]
                fact = facts._record(record)
                if fact is None:
                    scope.disable("event_record_identity")
                    return self._capture_records_body(facts, work, _input_capture=_input_capture)
            elif incremental:
                _, frozen, witness, old_binding, old_slots = item
                row = scope.rows[row_index]
                work[3] += 1
                work[4] += 1
                if (row != witness or self.store.records.get(group) is not record
                        or record.group != group or record.generation != witness[1]
                        or record.valid is not witness[2] or id(record.tokens) != witness[3]
                        or record.slots is not old_slots
                        or (getattr(record, "tree", None) is not None) is not witness[7]
                        or getattr(record, "binding", None) is not old_binding
                        or getattr(record, "_extra_key", _MISSING_RECORD_NAMESPACE) != witness[6]):
                    scope.note_witness_failure(group, record, frozen, row, witness, old_binding, old_slots)
                    scope.disable("static_witness")
                    # A late mismatch must not publish a mixed static capture.
                    return self._capture_records_body(facts, work, _input_capture=_input_capture)
            if input_capture is not None and input_capture.active:
                from sglang.srt.mem_cache.full_factor.full_factor_cache import Record

                if type(record) is Record and type(record.valid) is bool and not record.valid:
                    continue
                if type(record) is Record and type(record.slots) is range:
                    fact = facts._record(record)
                    candidate = fact.input_proof if fact is not None else None
                    if (type(candidate) is RecordInputProof
                            and candidate.token is input_capture.token
                            and candidate.record is record and candidate.group == group):
                        proof = candidate
                if proof is None:
                    input_capture.invalidate()
                    self._stats["record_input_proof_fallbacks"] += 1
            if not (incremental and scope.events) and not record.valid:
                if seeding and scope.events:
                    scope.disable("event_noncanonical_record")
                if seeding and not scope.disabled:
                    if type(record) is not Record or type(record.valid) is not bool:
                        scope.disable("unsupported_record")
                    else:
                        scope.entries[group] = (record, None, scope.rows[row_index],
                                                getattr(record, "binding", None), record.slots)
                continue
            if frozen is None and snapshot_scope is not None:
                frozen = snapshot_scope.frozen_record(record)
            work[2] += 1
            if frozen is None:
                work[1] += 1
            tokens = (frozen.tokens if frozen is not None else
                      proof.tokens if proof is not None else record.tokens)
            generation = (frozen.generation if frozen is not None else
                          proof.generation if proof is not None else record.generation)
            binding = (frozen.binding if frozen is not None else
                       proof.binding if proof is not None else
                       self._binding(getattr(record, "binding", None)))
            if frozen is None:
                aligned = (fact.valid and binding[2] == len(tokens) if proof is not None else
                           bool(binding and getattr(record, "tree", None) is not None
                                and binding[:4] == (group, 0, len(tokens), generation)))
                if (not aligned
                        or len(record.slots) != len(tokens)
                        or not hasattr(record, "_extra_key")):
                    raise _Unknown("unaligned_record_binding")
            if fact is None:
                fact = facts._record(record) if current is not None or incremental else None
            valid = (fact.valid if fact is not None else
                     facts.valid_record(record) if facts is not None else None)
            if valid is None:
                self._stats["tree_fact_validation_fallbacks"] += 1
                valid = self.store.valid(record.binding, len(tokens))
            else:
                self._stats["tree_fact_validations"] += 1
            if not valid:
                raise _Unknown("unaligned_record_binding")
            if frozen is None and self._validated_paths.get(group) is not tokens:
                if type(tokens) is not tuple:
                    raise _Unknown("nonimmutable_record_path")
                prefix_fact = None
                if getattr(self.store, "use_native_prefix_invariants", False):
                    from sglang.srt.mem_cache.full_factor.tree_factor_facts import TreeFactorFacts

                    if type(facts) is TreeFactorFacts:
                        if (getattr(self.store, "use_native_information_facts", False)
                                and fact is not None):
                            prefix_fact = fact
                            self._stats["native_information_fact_lookups_avoided"] += 1
                        else:
                            prefix_fact = facts._record(record)
                if prefix_fact is not None and prefix_fact.validated_tokens is tokens:
                    self._stats["prefix_validation_inherited"] += 1
                    self._stats["prefix_validation_inherited_tokens"] += len(tokens)
                else:
                    self._stats["prefix_validation_scans"] += 1
                    if any(type(t) is not int or t < 0 for t in tokens):
                        raise _Unknown("nonimmutable_record_path")
                    # Count tokens only after a successful complete validation.
                    self._stats["prefix_validation_scanned_tokens"] += len(tokens)
            validated_paths[group] = tokens
            namespace = (frozen.namespace if frozen is not None else
                         proof.namespace if proof is not None else _primitive(record._extra_key))
            if proof is not None:
                self._stats["record_input_proofs_consumed"] += 1
            previous = memo.get(group) if memo is not None and frozen is None else None
            if frozen is not None:
                work[5] += 1
            elif (previous is not None and previous[0] is record
                    and previous[1].tokens is tokens
                    and previous[1].generation == generation
                    and previous[1].namespace == namespace
                    and previous[1].binding == binding):
                frozen = previous[1]
                self._stats["reclaim_record_snapshot_reuses"] += 1
            else:
                frozen = RecordSnapshot(group, generation, tokens, namespace, binding)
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
            if seeding and not scope.disabled:
                row = scope.rows[row_index]
                if (type(record) is not Record or type(group) is not str
                        or type(record.generation) is not int or type(record.valid) is not bool
                        or type(record.slots) is not range
                        or type(record.binding) is not ConvReplayLogicalSpanBinding
                        or type(binding[0]) is not str
                        or any(type(value) is not int for value in binding[1:])
                        or (record._extra_key is not None and type(record._extra_key) is not str)
                        or row != (group, generation, record.valid, id(tokens), len(tokens),
                                   len(record.slots), namespace, True, binding)):
                    scope.disable("unsupported_record")
                else:
                    scope.entries[group] = (record, frozen, row, record.binding, record.slots)
        namespaces = {record.namespace for record in records}
        self._validated_paths = validated_paths
        if len(namespaces) > 1:
            raise _Unknown("observer_namespace_ambiguous")
        if retained is not None:
            self._reclaim_record_cache = retained
        if current is not None:
            from sglang.srt.mem_cache.full_factor.reclaim_validation import ReclaimValidation

            reuse.validation = ReclaimValidation(current, transaction, topology)
            self._stats["reclaim_shared_producer_captures"] += 1
        if incremental:
            self._stats["records_incremental_hits"] += 1
        if scope is not None:
            scope.finish()
        return records, real_records

    def _capture_demand(self, planner, epoch):
        if self._demand is None or self._demand_token != epoch[0]:
            frozen_demand = []
            weighted_demand, posterior_reports = {}, {}
            journal = getattr(self.store, "change_journal", None)
            old_demand = ({group: prefix for group, prefix, _ in self._demand}
                          if self._demand is not None else {})
            if journal is not None:
                for group, prefix in sorted(old_demand.items()):
                    if group not in planner.families:
                        journal.append(DemandGroupRemoved(group, prefix))
            for group, family in sorted(planner.families.items()):
                source_prefix = getattr(family, "planning_prefix", None) or family.common_prefix
                prefix = tuple(source_prefix)
                native_sequence = getattr(self.store, "use_native_sequence_identity", False)
                integer_prefix = (native_sequence and
                                  getattr(family, "_integer_planning_prefix", None) is source_prefix)
                old = next((p for g, p, _ in self._demand or () if g == group), None)
                if old == prefix:
                    prefix = old
                    # Equality alone must not certify a previously unknown tuple.
                    integer_prefix = integer_prefix and getattr(family, "_integer_frozen_prefix", None) is old
                if getattr(self.store, "use_ready_prefix_inheritance", False):
                    inherited = (integer_prefix and old is not None and prefix is not old
                                 and len(prefix) > len(old)
                                 and getattr(family, "_integer_frozen_prefix", None) is old
                                 and getattr(family, "_ready_identity_source", None) is source_prefix)
                    family._ready_identity_previous_prefix = old if inherited else None
                    family._ready_identity_source = source_prefix if integer_prefix else None
                if native_sequence:
                    family._integer_frozen_prefix = prefix if integer_prefix else None
                demand = family.demand_profile.snapshot()
                predicted = self._posterior_builder(
                    demand, len(prefix), config=self.demand_config,
                    prompt_lengths=tuple(getattr(family, "prompt_lengths", ())))
                weighted_rows = predicted.weighted_rows
                previous_weighted_rows = self._weighted_demand.get(group)
                # Preserve the producer-owned immutable tuple when the
                # posterior values did not change. GroupRows uses this object
                # identity as part of its existing reuse key.
                if (previous_weighted_rows is not None
                        and previous_weighted_rows == weighted_rows):
                    weighted_rows = previous_weighted_rows
                weighted_demand[group] = weighted_rows
                posterior_reports[group] = predicted.report()
                frozen_demand.append((group, prefix, demand))
                if journal is not None and group not in old_demand:
                    journal.append(DemandGroupAdded(group, prefix))
                elif journal is not None and old is not None and old is not prefix:
                    journal.append(DemandPrefixChanged(group, old, prefix))
            self._demand = tuple(frozen_demand)
            self._weighted_demand, self._posterior_reports = weighted_demand, posterior_reports
            self._demand_token = epoch[0]
            self._stats["demand_captures"] += 1

    def _capture_ready(self, runtime):
        get_inventory = getattr(runtime, "ready_state_inventory", None)
        inventory = (get_inventory() if callable(get_inventory)
                     else runtime.planner_inventory())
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

    @staticmethod
    def reclaim_prefix_supported(prefix):
        """Immutable prefix contract used by prepare-local row reuse."""
        return type(prefix) is tuple

    def _valuation_facts(self):
        get_facts = getattr(self.store, "valuation_facts", None)
        return get_facts() if get_facts is not None else None

    def _ready_positions(self, facts, group, prefix, ready, live_hashes):
        lightweight_delta = None
        if getattr(self.store, "use_lightweight_withdraw_delta", False):
            get_delta = getattr(self.store, "lightweight_withdraw_delta", None)
            lightweight_delta = get_delta() if callable(get_delta) else None
        if lightweight_delta is not None and lightweight_delta["valid"]:
            cached = lightweight_delta["ready_positions"].get(group)
            if (lightweight_delta["ready_key"] == tuple(ready)
                    and cached is not None and cached[0] is prefix):
                live_hashes.update(cached[2])
                self._stats["lightweight_withdraw_ready_reuses"] += 1
                return list(cached[1])
        snapshot_scope = getattr(self, "_snapshot_scope_reuse", None)
        if snapshot_scope is not None:
            inherited = snapshot_scope.ready_positions(group, prefix, live_hashes)
            if inherited is not None:
                return inherited
        ready_reuse = getattr(self, "_ready_position_reuse", None)
        ready_delta = None
        if (ready_reuse is not None
                and getattr(self.store, "use_ready_position_reuse", False)):
            ready_delta = ready_reuse.delta(
                self._stats, group, prefix, ready)
            if (ready_delta is not None and not ready_delta.changed
                    and not ready_delta.removed):
                live_hashes.update(ready_delta.receipt.hashes)
                self._stats["ready_position_reuses"] += 1
                self._stats["ready_position_entries_reused"] += len(
                    ready_delta.receipt.inventory)
                return list(ready_delta.receipt.matching)
            elif ready_delta is not None:
                live_hashes.update(ready_delta.receipt.hashes)
        matching_states = []
        matched_pairs = []
        for position, identity in ready:
            ready_pair = position, identity
            if (ready_delta is not None
                    and ready_pair in ready_delta.unchanged_pairs):
                if ready_pair in ready_delta.inherited_matches:
                    matching_states.append(position)
                    matched_pairs.append(ready_pair)
                continue
            if not 0 < position <= len(prefix):
                continue
            key = group, position
            cached = live_hashes.get(key, self._hashes.get(key))
            compatible = getattr(facts, "token_identity_compatible", False)
            if (compatible and cached is not None and cached[0] is not prefix
                    and getattr(self.store, "use_ready_prefix_inheritance", False)):
                planner = getattr(self.store.runtime, "_online_planner", None)
                family = getattr(planner, "families", {}).get(group)
                previous = getattr(family, "_ready_identity_previous_prefix", None)
                if (previous is not None and previous is cached[0] and getattr(family, "_integer_frozen_prefix", None) is prefix
                        and position <= len(previous)):
                    cached = prefix, cached[1]
                    self._stats["ready_prefix_identity_reuses"] += 1
                    self._stats["ready_prefix_identity_tokens_avoided"] += position
            if compatible and cached is not None and cached[0] is prefix:
                live_hashes[key] = cached
                self._stats["tree_fact_identity_cache_hits"] += 1
                if identity == cached[1]:
                    matching_states.append(position)
                    matched_pairs.append(ready_pair)
                continue
            prefix_identity = (facts.prefix_identity(prefix, position)
                               if facts is not None else None)
            if prefix_identity is not None:
                self._stats["tree_fact_identities"] += 1
                if compatible:
                    live_hashes[key] = prefix, prefix_identity
                if identity == prefix_identity:
                    matching_states.append(position)
                    matched_pairs.append(ready_pair)
                continue
            self._stats["tree_fact_identity_fallbacks"] += 1
            if cached is None or cached[0] is not prefix:
                if self._source_mapped_detail:
                    self._stats["identity_fallback_cache_misses"] += 1
                    self._stats[f"identity_fallback_position_{position}"] += 1
                    self._stats["identity_fallback_prefix_tokens"] += len(prefix)
                    self._source_mapped_identity_groups[group] += 1
                if getattr(self.store, "use_native_sequence_identity", False):
                    planner = getattr(self.store.runtime, "_online_planner", None)
                    family = getattr(planner, "families", {}).get(group)
                    trusted = getattr(family, "_integer_frozen_prefix", None) is prefix
                    cached = prefix, (self.store._hash_prefix(prefix, position, integer_tokens=True, source="ready")
                                      if trusted else _identity(prefix[:position]))
                else:
                    cached = prefix, _identity(prefix[:position])
                self._stats["identity_hashes"] += 1
            live_hashes[key] = cached
            if identity == cached[1]:
                matching_states.append(position)
                matched_pairs.append(ready_pair)
        if lightweight_delta is not None and lightweight_delta["valid"]:
            hashes = {key: live_hashes[key]
                      for position, _ in tuple(ready)
                      if (key := (group, position)) in live_hashes}
            lightweight_delta["ready_positions"][group] = (prefix,
                                                             tuple(matching_states),
                                                             hashes)
        if snapshot_scope is not None:
            snapshot_scope.remember_positions(group, prefix, matching_states, live_hashes)
        if (ready_reuse is not None
                and getattr(self.store, "use_ready_position_reuse", False)):
            ready_reuse.remember(
                self._stats, group, prefix, ready, matching_states,
                matched_pairs, live_hashes)
        return matching_states

    def _capture(self, runtime, planner, epoch):
        reuse = self._reclaim_reuse
        try:
            return self._capture_snapshot(runtime, planner, epoch)
        except BaseException:
            if self._incremental_records_scope is not None:
                self._incremental_records_scope.disable("capture_exception")
            # Direct callers need the same source lifetime as refresh callers.
            if reuse is not None and getattr(self.store, "use_cross_transaction_group_rows", False) is True:
                reuse.clear()
            elif reuse is not None and reuse.active and (reuse.cold_summary or reuse.shared_validation):
                if reuse.shared_validation:
                    reuse.clear()
                else:
                    reuse.release_contexts()
            raise

    def _capture_snapshot(self, runtime, planner, epoch):
        if self._incremental_records_scope is not None:
            self._incremental_records_scope.capture_epoch(epoch)
            if (not self._incremental_records_scope.disabled
                    and not self._incremental_records_scope.supported()):
                self._incremental_records_scope.disable("capture_callbacks")
        if self._record_input_capture is not None:
            self._record_input_capture.invalidate()
            self._record_input_capture = None
        if self.use_record_input_proof:
            if self._incremental_records_scope is not None:
                self._incremental_records_scope.disable("record_input_proof")
            from sglang.srt.mem_cache.full_factor.reclaim_validation import native_record_input_source, record_input_scope

            if (native_record_input_source(self) and getattr(
                    self._capture_records_body, "__func__", None) is _NATIVE_CAPTURE_RECORDS_BODY):
                # Run callbacks before the native producer's non-interleaved proof scope.
                if self._reclaim_reuse is not None:
                    self._reclaim_reuse.release_contexts()
                self._valuation_contexts = {}
                costs = self._calibration(planner)
                if (not self.use_record_input_proof or not native_record_input_source(self)
                        or getattr(self._capture_records_body, "__func__", None)
                        is not _NATIVE_CAPTURE_RECORDS_BODY):
                    self._stats["record_input_proof_fallbacks"] += 1
                    return self._capture_snapshot_body(runtime, planner, epoch, _costs=costs)
                with record_input_scope(self) as input_capture:
                    return self._capture_snapshot_body(runtime, planner, epoch,
                                                       _input_capture=input_capture, _costs=costs)
            self._stats["record_input_proof_fallbacks"] += 1
        return self._capture_snapshot_body(runtime, planner, epoch)

    def _capture_snapshot_body(self, runtime, planner, epoch, *, _input_capture=None, _costs=None):
        if getattr(self.store, "reclaim_snapshot_diagnostics", False):
            for name in ("scope_dense_output_ms", "scope_dense_index_ms",
                         "scope_dense_distribution_ms", "scope_dense_output_captures"):
                self._stats.setdefault(name, 0)
        event_scope = self._incremental_records_scope
        event_revision = (event_scope.input_revision if event_scope is not None
                          and event_scope.events and not event_scope.disabled else None)
        if self._reclaim_reuse is not None:
            self._reclaim_reuse.validation = None
        facts = self._valuation_facts()
        if facts is not None:
            self._stats["tree_fact_snapshots"] += 1
            if hasattr(facts, "static_cache_hits"):
                self._stats["tree_static_cache_hits"] += facts.static_cache_hits
                self._stats["tree_static_cache_misses"] += facts.static_cache_misses
                self._stats["tree_static_cache_peak_tokens"] = max(
                    self._stats["tree_static_cache_peak_tokens"], facts.static_cache_tokens)
        if _input_capture is None and _costs is None:
            if self._reclaim_reuse is not None:
                # Release old sources before local.prepare mutates coverage owners.
                self._reclaim_reuse.release_contexts()
            self._valuation_contexts = {}
            costs = self._calibration(planner)
            records, real_records = self._capture_records(facts)
        else:
            costs = _costs
            try:
                if _input_capture is None:
                    records, real_records = self._capture_records(facts)
                else:
                    records, real_records = self._capture_records(facts, _input_capture=_input_capture)
            finally:
                if _input_capture is not None:
                    _input_capture.invalidate()
        self._capture_demand(planner, epoch)
        reuse = (self._reclaim_reuse if self.use_reclaim_group_reuse
                 and self.use_coverage_summary and self._reclaim_reuse is not None
                 and self._reclaim_reuse.active else None)
        # Registration epochs do not include pool liveness/refcounts. READY
        # inventory must be read even when all registration fields match.
        ready = self._capture_ready(runtime)
        if getattr(self, "cold_branch_coverage", False):
            self._cold_branch_capture = (facts, real_records, ready)
        snapshot_scope = getattr(self, "_snapshot_scope_reuse", None)
        lightweight_delta = None
        if getattr(self.store, "use_lightweight_withdraw_delta", False):
            get_delta = getattr(self.store, "lightweight_withdraw_delta", None)
            lightweight_delta = get_delta() if callable(get_delta) else None
        if lightweight_delta is not None and lightweight_delta["valid"]:
            ready_key = tuple(ready)
            if lightweight_delta["ready_key"] is None:
                lightweight_delta["ready_key"] = ready_key
            elif lightweight_delta["ready_key"] != ready_key:
                lightweight_delta["valid"] = False
                lightweight_delta["ready_positions"].clear()
        if snapshot_scope is not None:
            snapshot_scope.ready_inventory(ready)
        if reuse is not None:
            reuse.retain_groups(self._demand)
        dense_diagnostics = getattr(self.store, "reclaim_snapshot_diagnostics", False)
        dense_started = time.perf_counter() if dense_diagnostics else None
        indexed = [() for _ in records]
        if dense_started is not None:
            self._stats["scope_dense_output_ms"] += (time.perf_counter() - dense_started) * 1000
        rows, mass, pairs, unavailable = 0, 0.0, 0, 0
        if sum(len(rows) for rows in self._weighted_demand.values()) > self.limits.rows:
            raise _Unknown("snapshot_row_bound")
        if len(records) * len(self._demand) > self.limits.pairs:
            raise _Unknown("snapshot_geometry_bound")
        track_local = reuse is not None and reuse.local_coverage
        cold_summary = reuse is not None and reuse.cold_summary
        local = reuse.local if track_local else None
        shadow_ledger = getattr(self.store, "change_shadow_ledger", None)
        journal = getattr(self.store, "change_journal", None)
        change_events, change_dropped = (), 0
        if journal is not None and local is not None:
            change_events, change_dropped = journal.take()
        if shadow_ledger is not None and local is not None:
            shadow_ledger.observe_before(local.groups, self.store.records.items())
        local_prepared = local is not None and local.prepare(
            self, records, real_records, facts,
            change_events=change_events, change_dropped=change_dropped)
        if not local_prepared:
            local = None
        live_geometry = self._geometry if local is not None and local.retain_geometry else {}
        live_hashes = {}
        for group, prefix, demand in self._demand:
            unavailable += demand.unavailable
            matching_states = self._ready_positions(facts, group, prefix, ready, live_hashes)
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
            proven_summary_key = coverage.summary_by_key() if coverage is not None else None
            proven_summary = None
            if proven_summary_key is not None:
                maximum, max_count, runner_up, winner_group = proven_summary_key
                proven_summary = (maximum, max_count, runner_up,
                                  local.indices[winner_group] if winner_group is not None else None)
            if self._capture_valuation_context:
                if track_local and coverage is None:
                    self._stats["reclaim_local_matches_materializations"] += 1
                    self._stats["reclaim_local_matches_record_scans"] += len(records)
                if cold_summary and coverage is not None and prefix and records:
                    context = dict(prefix=prefix, demand=demand, matches=coverage.matches,
                                   ready=tuple(sorted(set(matching_states))),
                                   coverage_summary=proven_summary, record_count=len(records))
                    if coverage.matches is None:
                        from sglang.srt.mem_cache.full_factor.reclaim_local_coverage import ValuationMatchesSource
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
                result = reuse.rows_for_group(self, group, prefix, matches, matching_states,
                                          records, costs, rows, pairs,
                                          proven_summary_key=proven_summary_key)
                if result is not None:
                    for count in result.masses:
                        rows += 1
                        mass += count
                        pairs += len(records)
                    if result.rows:
                        winner = (local.indices[result.winner_group] if local is not None else
                                  next(index for index, record in enumerate(records)
                                       if record.group == result.winner_group))
                        dense_started = time.perf_counter() if dense_diagnostics else None
                        # Borrow the current immutable contribution until another
                        # group needs the same output row. Never mutate GroupRows.
                        if not indexed[winner] and type(result.rows) is tuple:
                            indexed[winner] = result.rows
                        else:
                            if type(indexed[winner]) is tuple:
                                indexed[winner] = list(indexed[winner])
                            indexed[winner].extend(result.rows)
                        if dense_started is not None:
                            self._stats["scope_dense_distribution_ms"] += (time.perf_counter() - dense_started) * 1000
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
                        if type(indexed[winner]) is tuple:
                            indexed[winner] = list(indexed[winner])
                        indexed[winner].append(DemandCostRow(group, endpoint, suffix, count,
                                                            best, second, source, covered,
                                                            fallback))
                else:
                    for index, depth in enumerate(depths):
                        if depth > 0 and depth == best and winners == 1:
                            if type(indexed[index]) is tuple:
                                indexed[index] = list(indexed[index])
                            indexed[index].append(DemandCostRow(group, endpoint, suffix, count,
                                                               depth, second, source, covered,
                                                               fallback))
        if shadow_ledger is not None and journal is not None:
            trailing_events, trailing_dropped = journal.take()
            if trailing_events:
                change_events = tuple(change_events) + trailing_events
            change_dropped = trailing_dropped
            shadow_ledger.observe_after(
                local.groups if local is not None else {},
                change_events,
                dropped=change_dropped,
                fallback=not local_prepared,
            )
        if event_revision is not None and not event_scope.capture_input_unchanged(event_revision):
            event_scope.disable("event_capture_changed")
            raise _Unknown("records_changed_during_capture")
        self._geometry, self._hashes = live_geometry, live_hashes
        if not rows and not self._allow_empty_demand:
            raise _Unknown("empty_empirical_demand")
        self._stats["records_full_outputs"] += 1
        self._stats["records_output_records"] += len(records)
        dense_started = time.perf_counter() if dense_diagnostics else None
        snapshot = FactorCostSnapshot(epoch, tuple(records), tuple(tuple(r) for r in indexed),
                                      mass, rows, len(ready), costs=costs, unavailable=unavailable)
        if dense_started is not None:
            self._stats["scope_dense_output_ms"] += (time.perf_counter() - dense_started) * 1000
            self._stats["scope_dense_output_captures"] += 1
        if reuse is not None and reuse.validation is not None:
            reuse.validation.snapshot = snapshot
        if local is not None and local.event_coverage:
            local.summary_changes.clear()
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
        frozen = self.snapshot_record(record.group)
        if frozen is None:
            return self._reject("record_not_in_snapshot")
        if (record.generation != frozen.generation or record.tokens != frozen.tokens
                or not record.valid or self._binding(record.binding) != frozen.binding
                or _primitive(getattr(record, "_extra_key", None)) != frozen.namespace):
            return self._reject("stale_record")
        key = self._indices[record.group], keep_tokens
        if key in self._loss_cache:
            self._stats["loss_cache_hits"] += 1
            self.last_reason = self._loss_cache[key][1]
            return self._loss_cache[key][0]
        losses, reason = [], None
        for row in self.snapshot_rows(record.group):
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
                     "coverage_summary_record_scans_avoided",
                     "prefix_validation_inherited", "prefix_validation_scans",
                     "prefix_validation_inherited_tokens", "prefix_validation_scanned_tokens"):
            stats.setdefault(name, 0)
        for name in ("registration_scans", "registration_visits", "full_scans",
                     "full_scan_visits", "capture_visits", "static_checks", "dynamic_checks",
                     "full_outputs", "output_records", "index_rebuilds", "index_entries",
                     "incremental_hits", "incremental_records", "incremental_fallbacks",
                     "witness_checks", "live_checks", "withdraw_events", "capture_ms",
                     "static_map_builds", "static_map_entries"):
            stats.setdefault("records_" + name, 0)
        for name in ("registration_reuses", "registration_visits_avoided",
                     "registration_materializations", "registration_materialized_entries",
                     "event_static_reuses", "event_record_writes", "event_directory_writes"):
            stats.setdefault("records_" + name, 0)
        for name in ("initial", "dirty", "capture_error", "epoch_unknown",
                     "epoch_unchanged", *(f"epoch_{name}"
                                          for name in self._REFRESH_EPOCH_PARTS)):
            stats.setdefault("refresh_reason_" + name, 0)
        stats["records_witness_failures"] = list(self._record_witness_failures)
        stats.setdefault("records_native_guards", 0)
        if self.use_reclaim_group_reuse:
            for name in ("reclaim_reuse_group_hits", "reclaim_reuse_group_misses",
                         "reclaim_reuse_groups_rebuilt"):
                stats.setdefault(name, 0)
        result = dict(stats, unknown_reasons=dict(self._unknown),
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
        if self._source_mapped_detail:
            result["identity_fallback_groups"] = dict(self._source_mapped_identity_groups)
        ledger = getattr(self.store, "change_shadow_ledger", None)
        if ledger is not None:
            result["reclaim_change_shadow"] = ledger.report()
        return result


_MISSING_RECORD_NAMESPACE = object()
_NATIVE_CAPTURE_RECORDS_BODY = FactorReclaimValueAdapter._capture_records_body
ValueAdapter = FactorReclaimValueAdapter
