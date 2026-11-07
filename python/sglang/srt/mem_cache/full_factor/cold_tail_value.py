"""Bounded cold-tail value for reclamation, without adding planner demand rows."""

from bisect import bisect_right
from collections import Counter
from contextlib import contextmanager
from dataclasses import replace
import math
import os
import time

from sglang.srt.mem_cache.convreplay_demand_profile import DemandSnapshot, GroupDemandProfile
from sglang.srt.mem_cache.full_factor.factor_reclaim_value import FactorReclaimValueAdapter
from sglang.srt.mem_cache.full_factor.reclaim_local_coverage import (
    ValuationMatchesSource,
    materialize_valuation_matches,
)


_NATIVE_DEMAND_SNAPSHOT = GroupDemandProfile.snapshot


class ColdTailValueAdapter(FactorReclaimValueAdapter):
    def __init__(self, store, *, cold_enabled=None, cold_strength=None,
                 cold_branch_coverage=False, **kwargs):
        super().__init__(store, **kwargs)
        mode = os.environ.get("DEFERIX_COLD_TAIL_MODE", "off")
        if cold_enabled is None:
            if mode not in ("off", "on"):
                raise ValueError("Cold-tail mode must be off or on")
            cold_enabled = mode == "on"
        if type(cold_enabled) is not bool:
            raise ValueError("Cold-tail enabled must be boolean")
        if cold_strength is None:
            cold_strength = float(os.environ.get("DEFERIX_COLD_TAIL_STRENGTH", "1"))
        if (isinstance(cold_strength, bool) or not isinstance(cold_strength, (int, float))
                or not math.isfinite(cold_strength) or cold_strength < 0):
            raise ValueError("Cold-tail strength must be finite and nonnegative")
        if cold_enabled and self.demand_config.mode != "frequency":
            raise ValueError("Cold-tail experiment requires frequency demand")
        self.cold_enabled, self.cold_strength = cold_enabled, float(cold_strength)
        self._capture_valuation_context = self._allow_empty_demand = bool(cold_enabled and cold_strength)
        self._cold_entries = {}
        self._cold_results = {}
        self._cold_stats = Counter()
        self._reclaim_cold_inputs = None
        if type(cold_branch_coverage) is not bool:
            raise ValueError("Cold branch coverage must be boolean")
        if cold_branch_coverage and not self._capture_valuation_context:
            raise ValueError("Cold branch coverage requires enabled positive cold strength")
        self.cold_branch_coverage = cold_branch_coverage
        self._cold_branch_capture = None
        self._branch_denominators = None
        self._branch_ready = {}
        self._branch_unknown_records = set()

    @contextmanager
    def cold_reuse_scope(self):
        """Reuse cold preparation inputs within one reclaim transaction only."""
        from sglang.srt.mem_cache.full_factor.reclaim_cold_inputs import ReclaimColdInputs

        if self._reclaim_cold_inputs is None:
            self._reclaim_cold_inputs = ReclaimColdInputs()
        previous = self._branch_denominators
        if self.cold_branch_coverage:
            self._branch_denominators = {}
            # The prior domain belongs to this transaction, not the last one.
            self.coverage_changed()
        try:
            with self._reclaim_cold_inputs.scope(self):
                yield
        finally:
            self._branch_denominators = previous
            if self.cold_branch_coverage:
                self.coverage_changed()

    def clear(self):
        super().clear()
        self._cold_entries.clear()
        self._cold_results.clear()
        self._cold_stats.clear()
        self._cold_branch_capture = None
        self._branch_denominators = None
        self._branch_ready.clear()
        self._branch_unknown_records.clear()
        if self._reclaim_cold_inputs is not None:
            self._reclaim_cold_inputs.clear()

    def cold_entries_for(self, group):
        """Read current cold entries; a missing snapshot group raises KeyError."""
        if self.snapshot is None:
            raise KeyError(group)
        return self._cold_entries.get(self._indices[group], ())

    def add_cold_entry(self, group, entry):
        """Append to the current dense storage through its stable group key."""
        if self.snapshot is None:
            raise KeyError(group)
        self._cold_entries.setdefault(self._indices[group], []).append(entry)

    def coverage_record_removed(self, record):
        self._branch_ready.pop(record.group, None)
        super().coverage_record_removed(record)

    def branch_ready_positions(self, record, ready, *, facts=None, identities=None):
        """Compare current READY identities with this Record's own content."""
        store = self.store
        boundary = {}
        excludes_identity = getattr(facts, "excludes_identity", None)
        if (getattr(store, "use_boundary_identity_reuse", False)
                and store._has_boundary_receipt(record)):
            boundary = store._boundary_memo(record.tokens, record.ref)[1]
        identities = {} if identities is None else identities
        positions = set()
        for position, expected in ready:
            if not 0 < position <= len(record.tokens):
                continue
            actual = identities.get(position)
            if actual is None:
                actual = boundary.get(position)
                if actual is not None:
                    self._cold_stats["branch_ready_boundary_hits"] += 1
                elif facts is not None:
                    actual = facts.prefix_identity(record.tokens, position)
                    if actual is not None:
                        self._cold_stats["branch_ready_fact_hits"] += 1
                if actual is None:
                    if excludes_identity is not None and excludes_identity(
                        record.tokens, position, expected
                    ):
                        self._cold_stats["branch_ready_fact_rejections"] += 1
                        continue
                    before = store.stats.get("ready_identity_cache_misses", 0)
                    actual = store._restore_identity(record, position, source="ready")
                    self._stats["identity_hashes"] += store.stats.get("ready_identity_cache_misses", 0) - before
                identities[position] = actual
            if actual == expected:
                positions.add(position)
        return tuple(sorted(positions))

    def refresh(self):
        changed = super().refresh()
        capture, self._cold_branch_capture = self._cold_branch_capture, None
        if not changed:
            return False
        self._cold_entries.clear()
        self._cold_results.clear()
        if not self._capture_valuation_context or self.snapshot.reason:
            self._branch_ready.clear()
            if self._reclaim_cold_inputs is not None:
                self._reclaim_cold_inputs.clear()
            return True
        started = time.perf_counter()
        reuse = self._reclaim_cold_inputs
        try:
            if self.cold_branch_coverage:
                from .cold_branch_inputs import prepare_branch_entries

                reason = prepare_branch_entries(self, capture)
                if reason is not None:
                    self._cold_entries.clear()
                    self.snapshot = replace(self.snapshot, reason=reason)
                    self._cold_stats[reason] += 1
            elif reuse is not None and reuse.active:
                reuse.prepare(self)
            else:
                for group, context in self._valuation_contexts.items():
                    self._prepare_cold_group(group, context)
        except BaseException:
            # The parent published its snapshot before cold preparation. Block
            # partial scores and force an unchanged-input retry to recapture.
            self.coverage_changed()
            self._cold_entries.clear()
            self._cold_results.clear()
            if reuse is not None:
                reuse.clear()
            if self._reclaim_reuse is not None:
                self._reclaim_reuse.clear()
            self._valuation_contexts.clear()
            raise
        self._cold_stats["prepare_ms"] += (time.perf_counter() - started) * 1000
        self._cold_stats["prepared_snapshots"] += 1
        self._cold_stats["prepared_entries"] += sum(map(len, self._cold_entries.values()))
        return True

    @staticmethod
    def _cold_coverage(matches):
        best = max(matches)
        winners = matches.count(best)
        second = max((depth for depth in matches if depth < best), default=0)
        return best, winners, second

    def _cold_context_coverage(self, context):
        """Use only a summary proven by this capture; preserve full fallback."""
        summary = context.get("coverage_summary")
        if summary is not None:
            count = context["record_count"]
            self._cold_stats["reclaim_cold_summary_hits"] += 1
            self._cold_stats["reclaim_cold_summary_record_scans_avoided"] += count
            return summary[:3], count
        if context.get("_cold_summary_requested"):
            self._cold_stats["reclaim_cold_summary_fallbacks"] += 1
            reason = "empty" if not context["prefix"] or not context["matches"] else "missing_proof"
            self._cold_stats["reclaim_cold_summary_fallback_" + reason] += 1
        matches = context["matches"]
        count = len(matches)
        if not context["prefix"] or not count:
            return None, count
        return self._cold_coverage(matches), count

    def _current_cold_source(self, group, context):
        reuse = self._reclaim_reuse
        source = context.get("_matches_source")
        if (self._dirty or self.snapshot is None
                or self._valuation_contexts.get(group) is not context
                or reuse is None or not reuse.active or not reuse.shared_validation
                or reuse.validation is None or not reuse.validation.local_checked
                or reuse.validation.snapshot is not self.snapshot
                or type(source) is not ValuationMatchesSource or source.value is None
                or reuse.local is None or reuse.local.groups.get(group) is not source.value
                or source.order is not reuse.local.order):
            return None
        return source

    def _native_cold_demand(self, group, demand):
        # Provenance comes from the existing producer cache, not field annotations.
        if type(demand) is not DemandSnapshot:
            return False
        planner = getattr(self.store.runtime, "_online_planner", None)
        family = getattr(planner, "families", {}).get(group)
        profile = getattr(family, "demand_profile", None)
        return (type(profile) is GroupDemandProfile
                and getattr(profile.snapshot, "__func__", None) is _NATIVE_DEMAND_SNAPSHOT
                and profile._snapshot_cache is demand)

    def _prepare_cold_group(self, group, context, retain=None):
        """Return scanned records for native inputs, or None for custom iterables."""
        # Reuse the existing group/record geometry and READY identities. Top-two
        # matches give the alternative prefix in O(1) for each potential victim.
        matches = context["matches"]
        prefix, demand = context["prefix"], context["demand"]
        source = None
        if context.get("_cold_summary_requested"):
            summary, record_count = self._cold_context_coverage(context)
            if not prefix or not record_count:
                return 0
            if matches is None:
                if self._native_cold_demand(group, demand):
                    source = self._current_cold_source(group, context)
                if source is None:
                    matches = materialize_valuation_matches(context)
            best, winners, second = summary
        else:
            if not prefix or not matches:
                return 0
            best, winners, second = self._cold_coverage(matches)
        snapshot = self.snapshot
        observed = max((endpoint for (endpoint, _), count in demand.joint_counts
                        if count > 0 and 0 < endpoint <= len(prefix)), default=0)
        evidence = max(0.0, demand.observed_mass - getattr(demand, "seed_miss_mass", 0.0))
        totals = [total for total, count in getattr(demand, "prompt_length_counts", ())
                  if count > 0 and total > 0]
        if not totals:
            totals = [e + s for (e, s), count in demand.joint_counts if count > 0]
        total = max(totals, default=0)
        group_mass = self.cold_strength / (1.0 + evidence)
        if matches is None:
            if (best <= observed and self.snapshot is snapshot
                    and self._current_cold_source(group, context) is source):
                # matched <= best <= observed makes start >= stop for every record.
                # Keep the source live for diagnostics; normal scope expiry still applies.
                self._cold_stats["reclaim_cold_empty_groups"] += 1
                self._cold_stats["reclaim_cold_record_scans_avoided"] += record_count
                self._cold_stats["reclaim_cold_matches_materializations_avoided"] += 1
                self._cold_stats["reclaim_cold_matches_record_scans_avoided"] += record_count
                return 0
            matches = materialize_valuation_matches(context)
        for frozen, matched in self.snapshot_matches(matches):
            record = self.store.records[frozen.group]
            span_start = getattr(record, "span_start", None)
            span_stop = getattr(record, "span_stop", None)
            if (type(span_start) is not int or type(span_stop) is not int
                    or not 0 <= span_start < span_stop <= len(frozen.tokens)):
                continue
            start = max(span_start, min(observed, matched))
            stop = min(span_stop, matched)
            if start >= stop:
                continue
            alternative = second if matched == best and winners == 1 else best
            entry = dict(group=group, start=start, stop=stop, total=total,
                         ready=context["ready"], alternative=alternative,
                         evidence=evidence, group_mass=group_mass, group_length=len(prefix))
            self.add_cold_entry(frozen.group, entry)
            if retain is not None:
                retain(frozen.group, record, matched, entry)
        return len(matches) if type(matches) in (tuple, list) else None

    def loss(self, record, keep_tokens):
        if (self.cold_branch_coverage and type(keep_tokens) is int
                and record.group in self._branch_unknown_records):
            self._cold_results[record.group, record.generation, keep_tokens] = dict(
                empirical_ms=None, cold_ms=None, total_ms=None,
                reason="branch_family_evidence_unavailable", witnesses=[])
            return self._reject("branch_family_evidence_unavailable")
        empirical = super().loss(record, keep_tokens)
        if type(keep_tokens) is not int:
            return empirical
        key = record.group, record.generation, keep_tokens
        if empirical is None:
            self._cold_results[key] = dict(empirical_ms=None, cold_ms=None, total_ms=None,
                                           reason=self.last_reason, witnesses=[])
            return None
        cached = self._cold_results.get(key)
        if cached is not None and (cached["total_ms"] is not None
                                   or str(cached.get("reason") or "").startswith("cold_")):
            self._cold_stats["cache_hits"] += 1
            self.last_reason = cached["reason"]
            return cached["total_ms"]
        started = time.perf_counter()
        witnesses, contributions = [], []
        if self._capture_valuation_context:
            for entry in self.cold_entries_for(record.group):
                start, stop = max(entry["start"], keep_tokens), entry["stop"]
                if start >= stop:
                    continue
                point = (start + stop + 1) // 2
                ready = entry["ready"]
                source_index = bisect_right(ready, point) - 1
                source = ready[source_index] if source_index >= 0 else 0
                alternative = min(point, max(entry["alternative"], keep_tokens))
                weight = entry["group_mass"] * (stop - start) / entry["group_length"]
                row = {name: entry[name] for name in ("group", "total", "evidence", "group_mass", "group_length")}
                row.update(start=start, stop=stop, point=point, source=source,
                           alternative=alternative, weight=weight, delta_ms=None, contribution_ms=0.0)
                if source >= point or alternative >= point:
                    row.update(status="already_covered", delta_ms=0.0)
                elif entry["total"] < point:
                    row["status"] = "missing_observed_total"
                    self._cold_stats["unsupported_length"] += 1
                else:
                    before = self._service(self.snapshot.costs, entry["total"], point, source)
                    after = self._service(self.snapshot.costs, entry["total"], alternative, source)
                    self._cold_stats["service_queries"] += 2
                    if before is None or after is None:
                        row["status"] = "uncalibrated_cost"
                        self._cold_stats["unsupported_cost"] += 1
                    else:
                        delta = max(0.0, after - before)
                        contribution = weight * delta
                        row.update(status="evaluated", before_ms=before, after_ms=after,
                                   delta_ms=delta, contribution_ms=contribution)
                        contributions.append(contribution)
                witnesses.append(row)
        if self.snapshot.demand_rows == 0 and (not witnesses or any(
                row["status"] not in ("already_covered", "evaluated")
                or row["total"] < row["point"] for row in witnesses)):
            reason = "cold_empty_evidence_unavailable"
            self._cold_results[key] = dict(empirical_ms=None, cold_ms=None, total_ms=None,
                                           reason=reason, witnesses=witnesses)
            self._cold_stats["loss_ms"] += (time.perf_counter() - started) * 1000
            return self._reject(reason)
        cold = math.fsum(contributions)
        total = empirical + cold
        self._cold_results[key] = dict(empirical_ms=empirical, cold_ms=cold,
                                      total_ms=total, reason=None, witnesses=witnesses)
        self._cold_stats["evaluations"] += 1
        self._cold_stats["positive_adjustments"] += int(cold > 0)
        self._cold_stats["loss_ms"] += (time.perf_counter() - started) * 1000
        return total

    def cached_loss_details(self, record, keep_tokens):
        if type(keep_tokens) is not int:
            return None
        return self._cold_results.get((record.group, record.generation, keep_tokens))

    def loss_details(self, record, keep_tokens):
        self.loss(record, keep_tokens)
        return self.cached_loss_details(record, keep_tokens)

    def cold_report(self):
        return dict(enabled=self.cold_enabled, strength=self.cold_strength,
                    branch_coverage=self.cold_branch_coverage,
                    stats=dict(self._cold_stats), cached_scores=len(self._cold_results),
                    interval_groups=sum(map(len, self._cold_entries.values())),
                    estimator="one midpoint per unobserved owned tail and supporting group",
                    mass=("strength/(1+effective observed mass excluding seed miss) * tail_length/transaction_family_edge_length"
                          if self.cold_branch_coverage else
                          "strength/(1+effective observed mass excluding seed miss) * tail_length/group_length"),
                    total_length=("longest published request total supporting this family/edge"
                                  if self.cold_branch_coverage else
                                  "longest actually observed total in the frozen group snapshot"),
                    limitations=["Unobserved tail only, not arbitrary histogram holes",
                                 "Single-point cost approximation; no exact future demand probability",
                                 "Unsupported cold probes retain the empirical loss and record their reason"])

    def report(self):
        result = super().report()
        result["cold_tail"] = self.cold_report()
        if self._capture_valuation_context:
            result["score_units"] = "empirical weighted ms plus bounded cold-tail weighted ms"
        return result
