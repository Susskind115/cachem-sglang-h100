"""Offline attribution of the unchanged B1 reclaim scorer, using host values.

Batch API: SnapshotClassifier(hydrated_snapshot).classify(action). Hydration
supplies records[].tokens, demand[].prefix and a CostCalibration asdict in
costs. Geometry is prepared once, never inferred from a live tree or future
requests. Cost/delta/contribution fields use ms (contribution is count * ms).
tags/mixed_tags describe related positive-count rows; row_counts/row_weights
include unrelated rows too. The primary zero tag has greatest related weight,
then row count, then taxonomy order. P, X and U take precedence over zero tags.
Tree availability and runtime route correctness remain separate evidence.
"""

from collections import Counter
import math
from numbers import Real

from factor_reclaim_value import CostCalibration, FactorReclaimValueAdapter, SnapshotLimits


TOLERANCE = 1e-9
ORDER = ("Z1", "Z2a", "Z2b", "Z3", "Z4", "Z5", "Z6", "P", "X", "U")


class _EvidenceError(ValueError):
    def __init__(self, reason, tag="U"):
        super().__init__(reason)
        self.tag = tag


def _real(value):
    if isinstance(value, bool) or not isinstance(value, Real):
        raise _EvidenceError("invalid_numeric_value", "X")
    value = float(value)
    if not math.isfinite(value) or value < 0:
        raise _EvidenceError("invalid_numeric_value", "X")
    return value


def _integer(value, minimum=0):
    if type(value) is not int or value < minimum:
        raise _EvidenceError("invalid_integer")
    return value


def _path(values, limit):
    if len(values) > limit:
        raise _EvidenceError("snapshot_prefix_bound")
    result = tuple(values)
    if any(type(v) is not int or v < 0 for v in result):
        raise _EvidenceError("invalid_token_path")
    return result


def _identity(value):
    return tuple(_identity(v) for v in value) if isinstance(value, (list, tuple)) else value


def _lcp(left, right):
    # Same bounded binary prefix comparison as the existing adapter.
    low, high = 0, min(len(left), len(right))
    if left[:high] == right[:high]:
        return high
    while low < high:
        mid = (low + high + 1) // 2
        if left[:mid] == right[:mid]:
            low = mid
        else:
            high = mid - 1
    return low


class SnapshotClassifier:
    """Prepare geometry once per snapshot; classify many recorded score calls.

    Only copied, bounded CPU values are retained. The service cache is bounded
    by SnapshotLimits.pairs. Cache hits in the collector never become a cause.
    No tree, inventory, file, environment, tensor or future request is read.
    """

    def __init__(self, snapshot):
        self.limits = SnapshotLimits()
        self.snapshot_id = snapshot.get("id")
        self.reason = snapshot.get("reason")
        self.records, self.geometry = {}, {}
        self.costs = None
        self._services = {}
        self.prepare_error = None
        self.unavailable = 0
        try:
            if self.reason:
                raise _EvidenceError(str(self.reason))
            self._prepare(snapshot)
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            self.prepare_error = (exc.tag, str(exc)) if isinstance(exc, _EvidenceError) else (
                "U", "invalid_or_incomplete_snapshot")

    def _prepare(self, snapshot):
        records, demand, indexed = (snapshot[name] for name in
                                    ("records", "demand", "rows_by_record"))
        limits = self.limits
        if len(records) > limits.records or len(demand) > limits.groups:
            raise _EvidenceError("snapshot_registration_bound")
        if len(indexed) != len(records):
            raise _EvidenceError("unaligned_rows_by_record")
        if sum(len(d["joint_counts"]) for d in demand) > limits.rows:
            raise _EvidenceError("snapshot_row_bound")
        if len(records) * len(demand) > limits.pairs:
            raise _EvidenceError("snapshot_geometry_bound")
        namespaces = set()
        stored = []
        for record, rows in zip(records, indexed):
            group = record["group"]
            if not isinstance(group, str) or group in self.records:
                raise _EvidenceError("invalid_record_group")
            tokens = _path(record["tokens"], limits.prefix_tokens)
            generation = _integer(record["generation"])
            binding = _identity(record["binding"])
            if binding[:4] != (group, 0, len(tokens), generation):
                raise _EvidenceError("unaligned_record_binding")
            namespaces.add(_identity(record["namespace"]))
            self.records[group] = dict(group=group, generation=generation, tokens=tokens)
            if len(rows) > limits.rows:
                raise _EvidenceError("snapshot_row_bound")
            by_key = {}
            for row in rows:
                key = row["group"], row["endpoint"], row["suffix"]
                if key in by_key:
                    raise _EvidenceError("duplicate_stored_row")
                by_key[key] = dict(row)
            stored.append(by_key)
            self.geometry[group] = []
        if len(namespaces) > 1:
            raise _EvidenceError("observer_namespace_ambiguous")
        if snapshot.get("costs") is not None:
            try:
                self.costs = CostCalibration(**snapshot["costs"])
            except (TypeError, ValueError) as exc:
                raise _EvidenceError("invalid_cost_calibration", "X") from exc
        seen_groups = set()
        positive_rows = 0
        for item in demand:
            group = item["group"]
            if not isinstance(group, str) or group in seen_groups:
                raise _EvidenceError("invalid_demand_group")
            seen_groups.add(group)
            prefix = _path(item["prefix"], limits.prefix_tokens)
            self.unavailable += _integer(item["unavailable"])
            _integer(item["arrivals"])
            _integer(item["version"])
            matches = [_lcp(prefix, record["tokens"]) for record in self.records.values()]
            seen_pairs = set()
            for (endpoint, suffix), weight in item["joint_counts"]:
                count = _real(weight)
                if not count:
                    continue
                _integer(endpoint, 1)
                _integer(suffix)
                if endpoint > len(prefix) or (endpoint, suffix) in seen_pairs:
                    raise _EvidenceError("unaligned_empirical_path")
                seen_pairs.add((endpoint, suffix))
                positive_rows += 1
                if positive_rows * len(records) > limits.pairs:
                    raise _EvidenceError("snapshot_geometry_bound")
                depths = [min(endpoint, match) for match in matches]
                best = max(depths, default=0)
                winners = depths.count(best)
                second = max((depth for depth in depths if depth < best), default=0)
                for i, (victim, depth) in enumerate(zip(self.records, depths)):
                    alternative = max((d for j, d in enumerate(depths) if j != i), default=0)
                    row = dict(group=group, endpoint=endpoint, suffix=suffix, count=count,
                               victim_depth=depth, best_depth=best, winners=winners,
                               alternative_depth=alternative, ready_source=None,
                               before_ms=None, after_ms=None, raw_delta=0.0, contribution=0.0)
                    key = group, endpoint, suffix
                    saved = stored[i].pop(key, None)
                    unique = depth > 0 and depth == best and winners == 1
                    if unique:
                        if saved is None:
                            raise _EvidenceError("missing_unique_winner_row")
                        if (saved["depth"] != depth or saved["alternative_depth"] != second
                                or _real(saved["count"]) != count):
                            raise _EvidenceError("stored_row_geometry_mismatch", "X")
                        source = _integer(saved["ready_source"])
                        if source > endpoint:
                            raise _EvidenceError("invalid_ready_source")
                        row.update(ready_source=source, before_ms=saved["covered_ms"],
                                   fallback_ms=saved["fallback_ms"])
                        for field in ("before_ms", "fallback_ms"):
                            if row[field] is not None:
                                row[field] = _real(row[field])
                    elif saved is not None:
                        raise _EvidenceError("stored_nonwinner_row", "X")
                    self.geometry[victim].append(row)
        if not positive_rows:
            raise _EvidenceError("empty_empirical_demand")
        if any(stored):
            raise _EvidenceError("stored_row_without_demand", "X")

    def _service(self, total, coverage, source):
        key = total, coverage, source
        if key not in self._services:
            value = FactorReclaimValueAdapter._service(self.costs, total, coverage, source)
            if value is not None:
                value = _real(value)
            if len(self._services) >= self.limits.pairs:
                self._services.clear()
            self._services[key] = value
        return self._services[key]

    def _row(self, original, keep):
        row = dict(original)
        depth, alternative = row["victim_depth"], row["alternative_depth"]
        row["after_depth"] = max(min(depth, keep), alternative)
        row["related"] = depth > 0
        row["ready_source_from_stored_row"] = row["ready_source"] is not None
        if depth == 0:
            row["tag"] = "Z1"
        elif depth < row["best_depth"]:
            row["tag"] = "Z2a"
        elif row["winners"] > 1:
            row["tag"] = "Z2b"
        elif row["after_depth"] == depth or row["after_depth"] >= row["endpoint"]:
            row["tag"] = "Z3"
            row["after_ms"] = row["before_ms"]
        elif row["ready_source"] >= depth:
            row["tag"] = "Z4"
            row["after_ms"] = row["before_ms"]
        else:
            source, after = row["ready_source"], row["after_depth"]
            total = row["endpoint"] + row["suffix"]
            if self.costs is None:
                raise _EvidenceError("missing_cost_calibration")
            row["after_ms"] = row["fallback_ms"] if after <= source else self._service(total, after, source)
            if row["before_ms"] is None or row["after_ms"] is None:
                row.update(tag="U", raw_delta=None, contribution=None,
                           error="uncalibrated_service_cost")
                return row
            row["raw_delta"] = row["after_ms"] - row["before_ms"]
            row["contribution"] = _real(row["count"] * max(0.0, row["raw_delta"]))
            row["tag"] = "P" if row["raw_delta"] > 0 else ("Z6" if row["raw_delta"] < 0 else "Z5")
            if row["raw_delta"] > 0 and row["contribution"] == 0:
                row.update(tag="X", error="positive_contribution_underflow")
            # Validate copied costs without replacing the scorer's stored values.
            expected_before = self._service(total, depth, source)
            expected_after = self._service(total, after, source)
            row.update(calibrated_before_ms=expected_before, calibrated_after_ms=expected_after)
            if (expected_before is None or expected_after is None
                    or abs(expected_before - row["before_ms"]) > TOLERANCE
                    or abs(expected_after - row["after_ms"]) > TOLERANCE):
                row.update(tag="X", error="stored_service_cost_mismatch")
        row.pop("fallback_ms", None)
        return row

    def classify(self, action):
        """Return independent JSON-compatible diagnostics for one logged action."""
        result = dict(snapshot_id=self.snapshot_id, group=action.get("group"),
                      primary="U", tags=["U"], rows=[], computed_loss=None,
                      score_match=None, no_local_demand=None, related_weight=None,
                      score_error=None, logged_loss=action.get("loss_ms"),
                      source_flags=dict(observed_joint_counts_only=True,
                                        future_requests_used=False, tree_verified=False,
                                        runtime_exact=False, cache_hit_is_root_reason=False,
                                        bounded_host_snapshot=True))
        try:
            if self.prepare_error:
                raise _EvidenceError(self.prepare_error[1], self.prepare_error[0])
            if "snapshot_id" not in action or action["snapshot_id"] != self.snapshot_id:
                raise _EvidenceError("snapshot_id_mismatch")
            record = self.records.get(action["group"])
            if record is None:
                raise _EvidenceError("record_not_in_snapshot")
            if action["generation"] != record["generation"]:
                raise _EvidenceError("stale_record")
            keep = _integer(action["keep_tokens"])
            length = len(record["tokens"])
            if keep > length:
                raise _EvidenceError("invalid_keep_tokens")
            geometry = self.geometry[action["group"]]
            related = [r for r in geometry if r["victim_depth"] > 0]
            max_depth = max((r["victim_depth"] for r in related), default=0)
            result.update(no_local_demand=not related,
                          related_weight=math.fsum(r["count"] for r in related),
                          max_observed_depth=max_depth, victim_length=length,
                          unobserved_tail_tokens=length-max_depth,
                          unavailable_observations=self.unavailable,
                          alternative_coverage=any(r["alternative_depth"] >= r["victim_depth"] for r in related))
            rows = [self._row(row, keep) for row in geometry]
            result["rows"] = rows
            counts = Counter(r["tag"] for r in rows)
            weights = {tag: math.fsum(r["count"] for r in rows if r["tag"] == tag) for tag in counts}
            local_counts = Counter(r["tag"] for r in rows if r["related"])
            local_weights = {tag: math.fsum(r["count"] for r in rows if r["related"] and r["tag"] == tag)
                             for tag in local_counts}
            tags = [tag for tag in ORDER if tag in local_counts] if related else ["Z1"]
            result.update(tags=tags, mixed_tags=len(tags) > 1, row_counts=dict(counts),
                          row_weights=weights, related_row_counts=dict(local_counts),
                          related_row_weights=local_weights, related_row_count=len(related),
                          unrelated_weight=math.fsum(r["count"] for r in rows if not r["related"]))
            unknown = any(r["contribution"] is None for r in rows)
            computed = None if unknown else _real(math.fsum(r["contribution"] for r in rows))
            logged = action.get("loss_ms")
            if logged is not None:
                logged = _real(logged)
            match = computed is None and logged is None
            error = None
            if computed is not None and logged is not None:
                error = computed - logged
                match = abs(error) <= TOLERANCE
            result.update(computed_loss=computed, score_match=match, score_error=error)
            if "X" in tags or (logged is not None and not match):
                primary = "X"
            elif "U" in tags or logged is None or action.get("reason"):
                primary = "U"
            elif computed > 0:
                primary = "P"
            elif not related:
                primary = "Z1"
            else:
                primary = max(tags, key=lambda tag: (local_weights[tag], local_counts[tag], -ORDER.index(tag)))
            result["primary"] = primary
            if primary not in result["tags"]:
                result["tags"] = result["tags"] + [primary]
            if primary == "X":
                result["error"] = "numeric_inconsistency"
            elif primary == "U":
                result["error"] = action.get("reason") or "unknown_score_or_service"
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            tag, reason = (exc.tag, str(exc)) if isinstance(exc, _EvidenceError) else (
                "U", "invalid_or_incomplete_action")
            result.update(primary=tag, tags=[tag], error=reason)
        return result


def classify(snapshot, action):
    """Convenience API; use SnapshotClassifier for multiple actions per snapshot."""
    return SnapshotClassifier(snapshot).classify(action)


def prepare_snapshot(snapshot):
    return SnapshotClassifier(snapshot)
