"""Prepare-local FIRST STAGE memoization; registrations remain the authority.

One current entry per demand group is retained. READY is captured afresh. Only
strict immutable weighted-row validation can be reused, when opted in. No
record validation or loss results are memoized. Optional local coverage uses
the transaction's fresh facts to prove withdrawals before updating owners.
Native service numbers may also be reused within a shared-validation scope.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import math

from factor_reclaim_value import CostCalibration, FactorReclaimValueAdapter


_NATIVE_SERVICE = FactorReclaimValueAdapter._service
_NATIVE_PREFILL = CostCalibration.prefill
_NATIVE_RESTORE = CostCalibration.restore
_NATIVE_LOOKUP = CostCalibration._lookup
_SERVICE_FIELDS = ("prefill_buckets", "restore_buckets", "physical_state_ms",
                   "graph_grid", "eager_grid", "chain_values")


def _immutable_service_field(value):
    if type(value) is tuple:
        return all(_immutable_service_field(item) for item in value)
    if type(value) is float:
        return math.isfinite(value) and value >= 0
    return value is None or type(value) is int


class _ServiceQueryMemo:
    """One strongly owned calibration, at most limits.rows numeric entries."""

    def __init__(self):
        self.owner = None
        self.fields = None
        self.entries = {}
        self.limit = 0
        self.stats = None

    def clear(self):
        self.owner = None
        self.fields = None
        self.entries.clear()
        self.limit = 0
        self.stats = None

    def bind(self, adapter, costs):
        stats = adapter._stats
        # Never compare arbitrary field values for equality. Strong references
        # keep both the owner and the proven immutable field objects alive.
        fields = None
        try:
            supported = (type(costs) is CostCalibration
                         and adapter._service is _NATIVE_SERVICE
                         and getattr(costs.prefill, "__func__", None) is _NATIVE_PREFILL
                         and getattr(costs.restore, "__func__", None) is _NATIVE_RESTORE
                         and costs._lookup is _NATIVE_LOOKUP)
            if supported:
                fields = tuple(getattr(costs, name) for name in _SERVICE_FIELDS)
        except AttributeError:
            supported = False
        limit = adapter.limits.rows
        supported = supported and type(limit) is int and limit > 0
        same = (supported and self.owner is costs and self.limit == limit
                and all(old is new for old, new in zip(self.fields, fields)))
        if not same:
            if self.owner is not None:
                stats["reclaim_reuse_service_invalidations"] += 1
            self.clear()
            if not supported:
                return None
            stats["reclaim_reuse_service_scans"] += 1
            try:
                if not all(_immutable_service_field(v) for v in fields):
                    return None
            except RecursionError:
                return None
            self.owner, self.fields, self.limit = costs, fields, limit
        self.stats = stats
        return self.query

    def query(self, costs, total, coverage, source):
        # Preserve the original arguments, including negative/out-of-range ints.
        # Non-native CPU keys bypass memoization without hashing or coercion.
        if (costs is not self.owner or type(total) is not int
                or type(coverage) is not int or type(source) is not int):
            # An unsupported numeric object can have arithmetic side effects.
            # Do not lend earlier entries after calling into that code.
            self.clear()
            try:
                return _NATIVE_SERVICE(costs, total, coverage, source)
            except BaseException:
                self.clear()
                raise
        stats = self.stats
        stats["reclaim_reuse_service_queries"] += 1
        key = total, coverage, source
        if key in self.entries:
            stats["reclaim_reuse_service_hits"] += 1
            return self.entries[key]
        stats["reclaim_reuse_service_misses"] += 1
        try:
            result = _NATIVE_SERVICE(costs, total, coverage, source)
        except BaseException:
            self.clear()
            raise
        if len(self.entries) < self.limit:
            self.entries[key] = result
        else:
            stats["reclaim_reuse_service_sizebound"] += 1
        return result


@dataclass(frozen=True)
class GroupRows:
    winner_group: str | None
    rows: tuple
    masses: tuple

    @property
    def count(self):
        return len(self.masses)


def calculate_group_rows(adapter, group, prefix, weighted, matching_states,
                         summary, winner_group, costs, record_count, rows_before, pairs_before,
                         query=None):
    """Use the original summary-row arithmetic and validation/query order."""
    from factor_reclaim_value import DemandCostRow, _Unknown, _number

    maximum, max_count, runner_up, _ = summary
    result, masses = [], []
    rows, pairs = rows_before, pairs_before
    summary_built = False
    for endpoint, suffix, raw_count in weighted:
        count = _number(raw_count)
        if not count:
            continue
        if (type(endpoint) is not int or type(suffix) is not int
                or not 0 < endpoint <= len(prefix) or suffix < 0):
            raise _Unknown("unaligned_empirical_path")
        rows += 1
        pairs += record_count
        if rows > adapter.limits.rows or pairs > adapter.limits.pairs:
            raise _Unknown("snapshot_geometry_bound")
        masses.append(count)
        source = max((p for p in matching_states if p <= endpoint), default=0)
        if not summary_built:
            summary_built = True
            adapter._stats["coverage_summary_builds"] += 1
        best, second = min(endpoint, maximum), min(endpoint, runner_up)
        adapter._stats["coverage_summary_rows"] += 1
        adapter._stats["coverage_summary_record_scans_avoided"] += record_count
        if query is None:
            covered = adapter._service(costs, endpoint + suffix, best, source)
            fallback = adapter._service(costs, endpoint + suffix, 0, source)
        else:
            covered = query(costs, endpoint + suffix, best, source)
            fallback = query(costs, endpoint + suffix, 0, source)
        if best > 0 and max_count == 1 and endpoint > runner_up:
            result.append(DemandCostRow(group, endpoint, suffix, count, best, second,
                                       source, covered, fallback))
    return GroupRows(winner_group, tuple(result), tuple(masses))


class ReclaimGroupReuse:
    def __init__(self):
        self.active = False
        self.reuse_validation = False
        self.groups = {}
        self.validation_memo = {}
        self.service_memo = _ServiceQueryMemo()
        self.local = None
        self.local_coverage = False
        self.cold_summary = False
        self.shared_validation = False
        self.validation = None
        self.sources = None

    def release_contexts(self):
        if self.sources is not None:
            for source in self.sources:
                source.release()
            self.sources = None

    def clear(self):
        self.release_contexts()
        self.validation = None
        self.groups.clear()
        self.validation_memo.clear()
        self.service_memo.clear()
        if self.local is not None:
            self.local.clear()

    @contextmanager
    def scope(self, reuse_validation=False, local_coverage=False, cold_summary=False,
              shared_validation=False):
        # Nested scopes also start/end empty. The outer scope resumes active,
        # but cannot recover stale entries from before the nested operation.
        previous = (self.active, self.reuse_validation, self.local_coverage,
                    self.cold_summary, self.shared_validation)
        if local_coverage and self.local is None:
            from reclaim_local_coverage import ReclaimLocalCoverage
            self.local = ReclaimLocalCoverage()
        self.clear()
        self.active = True
        self.reuse_validation = reuse_validation
        self.local_coverage = local_coverage
        self.cold_summary = cold_summary
        self.shared_validation = shared_validation
        try:
            yield
        finally:
            self.clear()
            (self.active, self.reuse_validation, self.local_coverage,
             self.cold_summary, self.shared_validation) = previous

    def retain_groups(self, demand):
        live = {group for group, _, _ in demand}
        self.groups = {group: value for group, value in self.groups.items() if group in live}
        self.validation_memo = {group: value for group, value in self.validation_memo.items()
                                if group in live}

    @staticmethod
    def _valid_weighted_rows(weighted, prefix_length, stats=None):
        for row in weighted:
            if stats is not None:
                stats["reclaim_validation_rows_checked"] += 1
            if type(row) is not tuple or len(row) != 3:
                return False
            endpoint, suffix, count = row
            if (type(endpoint) is not int or type(suffix) is not int
                    or type(count) not in (int, float) or count < 0):
                return False
            try:
                finite = math.isfinite(float(count))
            except (OverflowError, ValueError):
                return False
            if not finite or (count and (not 0 < endpoint <= prefix_length or suffix < 0)):
                return False
        return True

    def group_rows(self, adapter, group, prefix, matches, matching_states,
                   records, costs, rows_before, pairs_before, *, proven_summary=None):
        from factor_reclaim_value import CostCalibration, _coverage_summary

        weighted = adapter._weighted_demand[group]
        reuse_validation = self.active and self.reuse_validation
        # Unsupported/invalid rows run the full baseline, preserving its error
        # ordering (including zero-weight malformed paths) and CPU number API.
        if (type(costs) is not CostCalibration or type(prefix) is not tuple
                or type(weighted) is not tuple or type(group) is not str):
            if reuse_validation:
                adapter._stats["reclaim_validation_checks"] += 1
                adapter._stats["reclaim_validation_fallbacks"] += 1
                self.validation_memo.pop(group, None)
            return None
        # Checks count full validation attempts; hits count attempts avoided.
        # Rows checked counts visits, including a row that rejects the input.
        validated = self.validation_memo.get(group) if reuse_validation else None
        validation_hit = (validated is not None and validated[0] is weighted
                          and validated[1] == len(prefix))
        if reuse_validation and not validation_hit:
            adapter._stats["reclaim_validation_checks"] += 1
            self.validation_memo.pop(group, None)
        if validation_hit:
            adapter._stats["reclaim_validation_hits"] += 1
        else:
            stats = adapter._stats if reuse_validation else None
            if not self._valid_weighted_rows(weighted, len(prefix), stats):
                if reuse_validation:
                    adapter._stats["reclaim_validation_fallbacks"] += 1
                return None
            if reuse_validation:
                # Strong ownership prevents id reuse; native tuple/scalars
                # cannot change after validation. Path bounds depend on length.
                self.validation_memo[group] = weighted, len(prefix)
        summary = (_coverage_summary(matches) if proven_summary is None else proven_summary)
        if proven_summary is None and self.local_coverage:
            adapter._stats["reclaim_local_summary_record_scans"] += len(records)
        winner = records[summary[3]].group if summary[3] is not None else None
        semantic_summary = (*summary[:3], winner)
        # Provenance: freshly validated records/current geometry produce the
        # semantic summary; freshly captured READY produces matching_states.
        # Keep prefix/cost objects alive as well as comparing their identities.
        key = (group, id(prefix), weighted, tuple(matching_states), id(costs), costs,
               adapter.limits, adapter.use_coverage_summary, semantic_summary)
        cached = self.groups.get(group)
        if cached is not None and cached[0] == key and cached[1] is prefix and cached[2] is costs:
            result = cached[3]
            # Changed record counts can change the global geometry budget even
            # when the semantic summary is unchanged. Rebuild on overflow so
            # baseline validation and query order remain intact.
            if (rows_before + result.count <= adapter.limits.rows
                    and pairs_before + result.count * len(records) <= adapter.limits.pairs):
                adapter._stats["reclaim_reuse_group_hits"] += 1
                if result.count:
                    adapter._stats["coverage_summary_builds"] += 1
                adapter._stats["coverage_summary_rows"] += result.count
                adapter._stats["coverage_summary_record_scans_avoided"] += result.count * len(records)
                return result
        adapter._stats["reclaim_reuse_group_misses"] += 1
        query = (self.service_memo.bind(adapter, costs)
                 if self.active and self.shared_validation else None)
        result = calculate_group_rows(adapter, group, prefix, weighted, matching_states,
                                      summary, winner, costs, len(records), rows_before, pairs_before,
                                      query=query)
        self.groups[group] = key, prefix, costs, result
        adapter._stats["reclaim_reuse_groups_rebuilt"] += 1
        return result
