"""Opt-in GroupRows/predictor diagnostics, with bounded strong ownership.

JSONL schema 1: kind=group/demand/reset. Changes are true/false/null (unknown).
Identity changes never participate in input_values_equal. Geometry is a
separate current-budget check, not a semantic input. Output equality covers
the complete winner, ordered cost rows and ordered masses, without hashing.
raw_ns and adjusted_ns both include generic source-probe overhead; adjusted
only removes measured diagnostic metadata inside that call envelope.
"""

from array import array
from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import fields, is_dataclass
import json
import time

import source_mapped_management_probe as base
from snapshot_assembly_probe import AssemblyProbe


UNKNOWN = object()
GROUP_VALUES = ("prefix", "weighted", "ready_matching", "semantic_summary",
                "winner", "costs", "limits", "mode")
TIMING_NOTE = "includes generic probe overhead; adjusted removes measured metadata only"


def freeze(value):
    """Snapshot known CPU values; never invoke a foreign equality/hash API."""
    if value is UNKNOWN:
        return UNKNOWN
    if value is None or type(value) in (bool, int, float, str):
        return value
    if type(value) in (list, tuple, array):
        result = tuple(freeze(item) for item in value)
        if any(item is UNKNOWN for item in result):
            return UNKNOWN
        if type(value) is tuple and all(old is new for old, new in zip(value, result)):
            return value
        return result
    if is_dataclass(value) and not isinstance(value, type):
        # Only the frozen native interfaces used by this probe are supported.
        if type(value).__name__ not in (
                "CostCalibration", "SnapshotLimits", "DemandSnapshot",
                "DemandPosteriorConfig", "DemandCostRow", "GroupRows"):
            return UNKNOWN
        if not value.__dataclass_params__.frozen:
            return UNKNOWN
        result = tuple((item.name, freeze(vars(value).get(item.name, UNKNOWN)))
                       for item in fields(value))
        return UNKNOWN if any(v is UNKNOWN for _, v in result) else result
    return UNKNOWN


def changed(previous, current):
    if previous is UNKNOWN or current is UNKNOWN:
        return None
    return False if previous is current else previous != current


def all_equal(changes):
    if any(value is True for value in changes):
        return False
    return None if any(value is None for value in changes) else True


class GroupRowsTransitionProbe(AssemblyProbe):
    def __init__(self, entry):
        super().__init__(entry)
        self.transition_rows = []
        self.transition_counts = Counter(errors=0, metadata_ns=0, groups=0,
                                         demands=0, resets=0, timing_anomalies=0)
        self.previous_groups, self.previous_demand = {}, {}
        self.adapter = None
        self.reuse_epoch = 0
        self.scope_serial = 0
        self.scope_owner = None
        self.current_scope_id = None
        self.reset_reason = "first"
        self.demand_context = ContextVar("transition_demand", default=None)
        self.calculate_context = ContextVar("transition_calculate", default=None)
        self.was_enabled = False

    def enabled(self):
        enabled = super().enabled()
        if self.was_enabled and not enabled:
            # A disabled interval can hide arbitrary producer resets.
            self.previous_groups.clear()
            self.previous_demand.clear()
            self.scope_owner = None
            self.reset_reason = "unobserved"
        self.was_enabled = enabled
        return enabled

    def metadata(self, function, *args):
        started = time.perf_counter_ns()
        try:
            return function(*args)
        except Exception:
            self.transition_counts["errors"] += 1
            return None
        finally:
            self.transition_counts["metadata_ns"] += time.perf_counter_ns() - started

    def metadata_total(self):
        return (self.transition_counts["metadata_ns"]
                + self.assembly_counts["metadata_ns"]
                + self.counts["metadata_wall_ns"])

    def reset(self, reason):
        self.previous_groups.clear()
        self.previous_demand.clear()
        self.scope_owner = None
        self.current_scope_id = None
        self.reset_reason = reason
        self.transition_rows.append(dict(kind="reset", schema_version=1,
            rank=self.hooks.rank(), capture_id=self.capture_id, reason=reason))
        self.transition_counts["resets"] += 1

    def select_adapter(self, adapter):
        if self.adapter is not adapter:
            if self.adapter is not None:
                self.reset("adapter_switch")
            self.adapter = adapter

    def common(self, adapter, group, previous):
        self.select_adapter(adapter)
        reuse = getattr(adapter, "_reclaim_reuse", None)
        transaction = getattr(adapter.store, "_reclaim_tree_facts", None)
        active = bool(getattr(reuse, "active", False))
        if transaction is not None or active:
            owner = self.scope_owner
            if (owner is None or owner[0] is not transaction or owner[1] is not reuse
                    or owner[2] != self.reuse_epoch):
                self.scope_serial += 1
                self.scope_owner = (transaction, reuse, self.reuse_epoch)
            self.current_scope_id = self.scope_serial
        else:
            self.current_scope_id = None
        context = self.assembly_context.get()
        scope = context.get("scope", "external")
        before = previous["scope_id"] if previous is not None else None
        current = self.current_scope_id
        return dict(schema_version=1, rank=self.hooks.rank(), scope=scope,
            business={"business": True, "control": False}.get(scope),
            rids=list(context.get("rids", ())), scope_id=current,
            capture_id=self.capture_id, group=group, previous_scope_id=before,
            cross_scope=(before != current if before is not None and current is not None else None),
            observation="observed" if previous is not None else self.reset_reason,
            timing_note=TIMING_NOTE)

    @contextmanager
    def enter(self, source_id, values):
        stage = self.sources[source_id]["stage"]
        token = None
        if self.enabled():
            if stage == "transition.adapter_clear":
                def clear():
                    if self.adapter is values["self"]:
                        self.reset("adapter_clear")
                self.metadata(clear)
            elif stage == "transition.reuse_clear":
                if self.adapter is not None and values["self"] is self.adapter._reclaim_reuse:
                    self.reuse_epoch += 1
            elif stage == "demand.capture":
                self.metadata(self.select_adapter, values["self"])
                token = self.demand_context.set((values["self"], values["planner"]))
        try:
            with super().enter(source_id, values):
                yield
        finally:
            if token is not None:
                self.demand_context.reset(token)

    def note(self, label, values):
        super().note(label, values)
        if label == "capture_end" and self.enabled():
            def prune():
                live = {g for g, _, _ in values["self"]._demand or ()}
                for history in (self.previous_groups, self.previous_demand):
                    for group in list(history):
                        if group not in live:
                            del history[group]
            self.metadata(prune)

    def compile(self, original, stage, *, calls=True, loops=False):
        saved = dict(base.CALL_STAGES)
        if stage == "demand.capture":
            base.CALL_STAGES["self._posterior_builder"] = "demand.predictor"
        try:
            return super().compile(original, stage, calls=calls, loops=loops)
        finally:
            base.CALL_STAGES.clear()
            base.CALL_STAGES.update(saved)

    @staticmethod
    def arguments(names, args, kwargs):
        result = dict(zip(names, args))
        result.update(kwargs)
        return result

    def group_before(self, function, args, kwargs):
        values = self.arguments(("adapter", "group", "prefix", "matches", "matching_states",
            "records", "costs", "rows_before", "pairs_before"), args, kwargs)
        adapter, group = values["adapter"], values["group"]
        self.select_adapter(adapter)
        previous = self.previous_groups.get(group) if type(group) is str else None
        reuse = function.__self__
        refs = dict(prefix=values["prefix"], weighted=adapter._weighted_demand[group], costs=values["costs"])
        # The producer has already certified these native integer tuples. Keep
        # the immutable object, avoiding a token walk/copy on every capture.
        planner = getattr(getattr(adapter.store, "runtime", None), "_online_planner", None)
        family = getattr(planner, "families", {}).get(group)
        prefix = refs["prefix"]
        certified = (type(prefix) is tuple and
                     getattr(family, "_integer_frozen_prefix", UNKNOWN) is prefix)
        weighted = refs["weighted"]
        weighted_value = (previous["values"]["weighted"] if previous is not None
                          and previous["refs"]["weighted"] is weighted
                          and previous["values"]["weighted"] is weighted else freeze(weighted))
        cost_value = (previous["values"]["costs"] if previous is not None
                      and previous["refs"]["costs"] is refs["costs"]
                      and previous["values"]["costs"] is not UNKNOWN else freeze(refs["costs"]))
        frozen = dict(prefix=prefix if certified else UNKNOWN,
                      weighted=weighted_value, costs=cost_value)
        frozen.update(ready_matching=freeze(values["matching_states"]), limits=freeze(adapter.limits),
                      mode=freeze((adapter.use_coverage_summary, reuse.active, reuse.reuse_validation,
                          reuse.local_coverage, reuse.cold_summary, reuse.shared_validation,
                          getattr(adapter.store, "use_reclaim_snapshot_reuse", None),
                          getattr(adapter.store, "use_lightweight_withdraw_delta", None))))
        geometry = dict(rows_before=values["rows_before"], pairs_before=values["pairs_before"],
                        record_count=len(values["records"]))
        return dict(adapter=adapter, group=group, reuse=reuse, previous=previous, refs=refs,
            values=frozen, geometry=geometry,
            hit=adapter._stats.get("reclaim_reuse_group_hits", 0),
            row=dict(kind="group", **self.common(adapter, group, previous)))

    def group_after(self, before, result, calculate, timing, error):
        row, values, previous = before["row"], before["values"], before["previous"]
        cached = before["reuse"].groups.get(before["group"])
        # The current generated key is authoritative only for this result.
        summary = cached[0][8] if cached is not None and cached[3] is result else UNKNOWN
        values.update(semantic_summary=freeze(summary),
                      winner=freeze(result.winner_group) if result is not None else UNKNOWN)
        changes = {name + "_value" if name in ("prefix", "weighted", "costs") else name:
                   changed(previous["values"][name] if previous else UNKNOWN, values[name])
                   for name in GROUP_VALUES}
        for name, ref in before["refs"].items():
            changes[name + "_identity"] = previous["refs"][name] is not ref if previous else None
        geometry = before["geometry"]
        changes["geometry"] = changed(previous["geometry"] if previous else UNKNOWN, freeze(geometry_values(geometry)))
        count = result.count if result is not None else None
        geometry.update(result_count=count, eligible=(
            geometry["rows_before"] + count <= before["adapter"].limits.rows
            and geometry["pairs_before"] + count * geometry["record_count"] <= before["adapter"].limits.pairs
            if count is not None else None))
        output = freeze(result) if result is not None else UNKNOWN
        output_change = changed(previous["output"] if previous else UNKNOWN, output)
        equal = all_equal([changes[name + "_value" if name in ("prefix", "weighted", "costs") else name]
                           for name in GROUP_VALUES])
        output_equal = None if output_change is None else not output_change
        unknown = [name for name, value in changes.items() if value is None and name != "geometry"]
        row.update(changes=changes, comparison_known=not unknown and output_equal is not None,
            unknown_fields=unknown + (["output_equal"] if output_equal is None else []),
            input_values_equal=equal, output_equal=output_equal,
            changed_inputs_same_output=(not equal and output_equal if equal is not None and output_equal is not None else None),
            cache_hit=before["adapter"]._stats.get("reclaim_reuse_group_hits", 0) > before["hit"],
            calculated=bool(calculate), weighted_rows=known_len(before["refs"]["weighted"]),
            mass_rows=len(result.masses) if result is not None else None,
            cost_rows=len(result.rows) if result is not None else None, geometry=geometry,
            calculate_timing={"calls": len(calculate), **{key: sum(v[key] for v in calculate)
                for key in ("raw_ns", "metadata_ns", "adjusted_ns")}}, **timing)
        if error is not None:
            row["error_type"] = type(error).__name__
        self.transition_rows.append(row)
        self.transition_counts["groups"] += 1
        self.retain(self.previous_groups, before["group"], dict(refs=before["refs"], values=values,
            output=output, result=result, scope_id=row["scope_id"],
            geometry=freeze(geometry_values(geometry))))
        return row

    def retain(self, history, group, value):
        if type(group) is str and (group in history or len(history) < self.adapter.limits.groups):
            history[group] = value

    def demand_before(self, args, kwargs):
        context = self.demand_context.get()
        if context is None:
            return None
        adapter, planner = context
        values = self.arguments(("demand", "prefix_limit"), args, kwargs)
        demand = values.get("demand", UNKNOWN)
        candidates = [g for g, family in planner.families.items()
                      if demand is not UNKNOWN and getattr(getattr(family, "demand_profile", None),
                                                         "_snapshot_cache", UNKNOWN) is demand]
        group = candidates[0] if len(candidates) == 1 else None
        previous = self.previous_demand.get(group) if group is not None else None
        refs = dict(demand=demand, config=values.get("config", UNKNOWN))
        frozen = {key: (previous["values"][key] if previous is not None
                       and previous["refs"][key] is value
                       and previous["values"][key] is not UNKNOWN
                       and is_dataclass(value) and value.__dataclass_params__.frozen
                       else freeze(value)) for key, value in refs.items()}
        frozen.update(prefix_limit=freeze(values.get("prefix_limit", UNKNOWN)),
                      prompt_lengths=freeze(values.get("prompt_lengths", UNKNOWN)))
        return dict(adapter=adapter, group=group, previous=previous, refs=refs, values=frozen,
            row=dict(kind="demand", actual_call=True,
                group_source="snapshot_cache_identity" if group is not None else "unknown",
                **self.common(adapter, group, previous)))

    def demand_after(self, before, result, timing, error):
        refs, values, previous, row = before["refs"], before["values"], before["previous"], before["row"]
        refs["weighted"] = getattr(result, "weighted_rows", UNKNOWN)
        values["weighted"] = freeze(refs["weighted"])
        changes = {name + "_value" if name in refs else name:
                   changed(previous["values"][name] if previous else UNKNOWN, value)
                   for name, value in values.items()}
        for name, ref in refs.items():
            changes[name + "_identity"] = (None if previous is None or ref is UNKNOWN or previous["refs"][name] is UNKNOWN
                                           else previous["refs"][name] is not ref)
        unknown = [name for name, value in changes.items() if value is None]
        row.update(changes=changes, comparison_known=not unknown, unknown_fields=unknown,
            demand_mode=getattr(refs["config"], "mode", None),
            prefix_limit=None if values["prefix_limit"] is UNKNOWN else values["prefix_limit"],
            weighted_rows=known_len(refs["weighted"]), **timing)
        if error is not None:
            row["error_type"] = type(error).__name__
        self.transition_rows.append(row)
        self.transition_counts["demands"] += 1
        self.retain(self.previous_demand, before["group"],
                    dict(refs=refs, values=values, scope_id=row["scope_id"]))
        return row

    def call(self, source_id, function, *args, **kwargs):
        if not self.enabled():
            return function(*args, **kwargs)
        stage = self.sources[source_id]["stage"]
        if stage not in ("snapshot.group_rows", "group.calculate", "demand.predictor"):
            return super().call(source_id, function, *args, **kwargs)
        comparison_start = self.transition_counts["metadata_ns"]
        before = (self.metadata(self.group_before, function, args, kwargs) if stage == "snapshot.group_rows" else
                  self.metadata(self.demand_before, args, kwargs) if stage == "demand.predictor" else None)
        calculate = []
        token = self.calculate_context.set(calculate) if stage == "snapshot.group_rows" else None
        metadata_start = self.metadata_total()
        started = time.perf_counter_ns()
        result, error = None, None
        try:
            result = super().call(source_id, function, *args, **kwargs)
            return result
        except BaseException as caught:
            error = caught
            raise
        finally:
            raw = time.perf_counter_ns() - started
            metadata = self.metadata_total() - metadata_start
            timing = self.timing(raw, metadata)
            if token is not None:
                self.calculate_context.reset(token)
            if stage == "group.calculate":
                collector = self.calculate_context.get()
                if collector is not None:
                    self.metadata(collector.append, timing)
            elif before is not None:
                row = (self.metadata(self.group_after, before, result, calculate, timing, error)
                       if stage == "snapshot.group_rows" else
                       self.metadata(self.demand_after, before, result, timing, error))
                if row is not None:
                    row["comparison_metadata_ns"] = self.transition_counts["metadata_ns"] - comparison_start

    def install(self):
        from factor_reclaim_value import FactorReclaimValueAdapter
        from reclaim_group_reuse import ReclaimGroupReuse
        super().install()
        try:
            for function, stage in (
                    (FactorReclaimValueAdapter._capture_demand, "demand.capture"),
                    (FactorReclaimValueAdapter.clear, "transition.adapter_clear"),
                    (ReclaimGroupReuse.clear, "transition.reuse_clear")):
                old = function.__code__
                code = self.compile(function, stage, calls=stage == "demand.capture")
                namespace = function.__globals__
                if base._HELPER not in namespace:
                    namespace[base._HELPER] = self
                    self.globals.append(namespace)
                else:
                    base.require(namespace[base._HELPER] is self, "Helper collision")
                function.__code__ = code
                self.codes.append((function, old, code))
            return self
        except BaseException:
            self.uninstall()
            raise

    def report(self):
        return dict(super().report(), group_rows_transition=dict(self.transition_counts,
            buffered_rows=len(self.transition_rows), retained_groups=len(self.previous_groups),
            retained_demands=len(self.previous_demand), timing_note=TIMING_NOTE))

    def flush(self):
        super().flush()
        if not self.enabled() and not self.transition_rows:
            return
        # Draining diagnostic logs is not a business/warmup reset. Explicit
        # reset("flush"), adapter.clear(), or an unobserved interval is one.
        self.output.mkdir(parents=True, exist_ok=True)
        payload = "".join(json.dumps(row, allow_nan=False) + "\n" for row in self.transition_rows)
        with (self.output / f"group_rows_transition_rank{self.hooks.rank()}.jsonl").open("a") as stream:
            stream.write(payload)
        self.transition_rows.clear()

    def timing(self, raw, metadata):
        adjusted = raw - metadata
        if adjusted < 0:
            self.transition_counts["timing_anomalies"] += 1
        return dict(raw_ns=raw, metadata_ns=metadata, adjusted_ns=adjusted)

    def uninstall(self):
        super().uninstall()
        self.previous_groups.clear()
        self.previous_demand.clear()
        self.adapter = self.scope_owner = None


def geometry_values(geometry):
    return tuple(geometry[name] for name in ("rows_before", "pairs_before", "record_count"))


def known_len(value):
    return len(value) if type(value) in (tuple, list, array) else None


def install(entry):
    if getattr(entry.base.budget.hooks, "_source_mapped_probe", None) is not None:
        raise ValueError("Install only one source probe")
    return GroupRowsTransitionProbe(entry).install()
