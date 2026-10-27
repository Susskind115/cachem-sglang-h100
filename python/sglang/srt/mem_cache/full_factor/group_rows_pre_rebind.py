"""Selected pre-rebind GroupRows body, retained for exact mode selection.

The startup adapter installs this code with reclaim_group_reuse globals.
No independent cache, class or registry is created here.
"""

from .reclaim_group_reuse import calculate_group_rows

def group_rows(self, adapter, group, prefix, matches, matching_states,
               records, costs, rows_before, pairs_before, *, proven_summary=None,
               proven_summary_key=None):
    from sglang.srt.mem_cache.full_factor.factor_reclaim_value import CostCalibration, _coverage_summary

    weighted = adapter._weighted_demand[group]
    source_mapped_detail = getattr(adapter, "_source_mapped_detail", False)
    self._source_mapped_detail = self._source_mapped_detail or source_mapped_detail
    source_mapped_seen_before = self._source_mapped_scope_seen_capture
    if source_mapped_detail:
        self._source_mapped_scope_seen_capture = True
    snapshot_reuse = (self.active and
                      getattr(getattr(adapter, "store", None),
                              "use_reclaim_snapshot_reuse", False) is True)
    lightweight_withdraw = (self.active and
                            getattr(getattr(adapter, "store", None),
                                    "use_lightweight_withdraw_delta", False) is True)
    reuse_validation = self.active and self.reuse_validation
    change = (self.local.summary_changes.get(group)
              if (snapshot_reuse or lightweight_withdraw)
              and self.local_coverage and self.local is not None else None)
    cached = self.groups.get(group)
    if (lightweight_withdraw and change is not None and change[0] == change[1]
            and cached is not None):
        old_key, old_prefix, old_costs, result = cached
        matching_key = old_key[3]
        same_matching = (type(matching_states) in (list, tuple)
                         and len(matching_key) == len(matching_states)
                         and all(old == current for old, current in
                                 zip(matching_key, matching_states)))
        if (old_prefix is prefix and old_costs is costs
                and old_key[2] is weighted
                and old_key[8] == change[1]
                and same_matching
                and rows_before + result.count <= adapter.limits.rows
                and pairs_before + result.count * len(records) <= adapter.limits.pairs):
            adapter._stats["lightweight_withdraw_group_rows_reuses"] += 1
            adapter._stats["scope_reuse_unchanged_groups"] += 1
            adapter._stats["reclaim_reuse_group_hits"] += 1
            if result.count:
                adapter._stats["coverage_summary_builds"] += 1
            adapter._stats["coverage_summary_rows"] += result.count
            adapter._stats["coverage_summary_record_scans_avoided"] += (
                result.count * len(records))
            return result
    # Unsupported/invalid rows run the full baseline, preserving its error
    # ordering (including zero-weight malformed paths) and CPU number API.
    if (type(costs) is not CostCalibration or not adapter.reclaim_prefix_supported(prefix)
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
    if (change is not None and proven_summary_key is not None
            and change[1] == proven_summary_key):
        # Only local.prepare's proven deletion supplies this transition.
        summary = semantic_summary = change[1]
        winner = summary[3]
        adapter._stats["scope_reuse_summary_transitions"] += 1
    elif proven_summary_key is not None:
        summary = semantic_summary = proven_summary_key
        winner = summary[3]
    else:
        summary = (_coverage_summary(matches) if proven_summary is None else proven_summary)
        if proven_summary is None and self.local_coverage:
            adapter._stats["reclaim_local_summary_record_scans"] += len(records)
        winner = records[summary[3]].group if summary[3] is not None else None
        semantic_summary = (*summary[:3], winner)
    # Provenance: freshly validated records/current geometry produce the
    # semantic summary; freshly captured READY produces matching_states.
    # Keep prefix/cost objects alive as well as comparing their identities.
    transition_seen = False
    if (snapshot_reuse or lightweight_withdraw) and cached is not None and change is None:
        old_summary = cached[0][8]
        if old_summary == semantic_summary:
            adapter._stats["scope_reuse_unchanged_groups"] += 1
        else:
            adapter._stats["scope_reuse_changed_groups"] += 1
        transition_seen = True
    elif (snapshot_reuse or lightweight_withdraw) and change is not None:
        transition_seen = True
    same = False
    if snapshot_reuse and cached is not None:
        old_key = cached[0]
        # Native READY lists/tuples need no new tuple on the common hit.
        # Other sequence/numeric APIs retain the original key semantics.
        same = (cached[1] is prefix and cached[2] is costs
                and old_key[2] is weighted
                and type(matching_states) in (list, tuple)
                and len(old_key[3]) == len(matching_states)
                and all(type(value) is int and old == value
                        for old, value in zip(old_key[3], matching_states))
                and old_key[6] == adapter.limits
                and old_key[7] == adapter.use_coverage_summary
                and old_key[8] == semantic_summary)
    if same:
        key = cached[0]
        adapter._stats["scope_reuse_group_key_reuses"] += 1
    else:
        key = (group, id(prefix), weighted, tuple(matching_states), id(costs), costs,
               adapter.limits, adapter.use_coverage_summary, semantic_summary)
        if snapshot_reuse:
            adapter._stats["scope_reuse_group_keys_built"] += 1
    if cached is not None and cached[0] == key and cached[1] is prefix and cached[2] is costs:
        result = cached[3]
        # Changed record counts can change the global geometry budget even
        # when the semantic summary is unchanged. Rebuild on overflow so
        # baseline validation and query order remain intact.
        if (rows_before + result.count <= adapter.limits.rows
                and pairs_before + result.count * len(records) <= adapter.limits.pairs):
            adapter._stats["reclaim_reuse_group_hits"] += 1
            if snapshot_reuse:
                adapter._stats["scope_reuse_group_rows_reused"] += len(result.rows)
            if result.count:
                adapter._stats["coverage_summary_builds"] += 1
            adapter._stats["coverage_summary_rows"] += result.count
            adapter._stats["coverage_summary_record_scans_avoided"] += result.count * len(records)
            return result
        miss_reason = "geometry_budget"
    elif cached is None:
        miss_reason = "cache_absent"
    else:
        old_key, old_prefix, old_costs, _ = cached
        if old_prefix is not prefix:
            miss_reason = "prefix"
        elif old_costs is not costs:
            miss_reason = "costs"
        elif old_key[2] is not weighted:
            miss_reason = "weighted_demand"
        elif tuple(old_key[3]) != tuple(matching_states):
            miss_reason = "ready_matching"
        elif old_key[6] != adapter.limits or old_key[7] != adapter.use_coverage_summary:
            miss_reason = "limits_or_summary_mode"
        elif old_key[8] != semantic_summary:
            miss_reason = "coverage_summary"
        else:
            miss_reason = "key_or_identity"
    adapter._stats["reclaim_reuse_group_misses"] += 1
    if getattr(adapter, "_source_mapped_detail", False):
        adapter._stats["reclaim_reuse_group_miss_" + miss_reason] += 1
        if miss_reason == "cache_absent":
            absent_reason = ("scope_first" if not source_mapped_seen_before
                             else "after_clear" if self._source_mapped_clear_count
                             > self._source_mapped_scope_clear_count
                             else "new_group_after_first")
            adapter._stats["reclaim_reuse_group_miss_cache_absent_" + absent_reason] += 1
    query = (self.service_memo.bind(adapter, costs)
             if self.active and self.shared_validation else None)
    result = calculate_group_rows(adapter, group, prefix, weighted, matching_states,
                                  summary, winner, costs, len(records), rows_before, pairs_before,
                                  query=query)
    self.groups[group] = key, prefix, costs, result
    adapter._stats["reclaim_reuse_groups_rebuilt"] += 1
    if snapshot_reuse:
        adapter._stats["scope_reuse_groups_rebuilt"] += 1
        adapter._stats["scope_reuse_new_rows"] += len(result.rows)
        if not transition_seen:
            adapter._stats["scope_reuse_new_groups"] += 1
        if cached is not None and cached[3] != result:
            adapter._stats["scope_reuse_contributions_changed"] += 1
    return result
