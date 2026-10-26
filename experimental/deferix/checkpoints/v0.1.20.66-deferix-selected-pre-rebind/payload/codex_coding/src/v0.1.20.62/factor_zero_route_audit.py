"""Pure, read-only witnesses for the normal UnifiedTree FULL/MAMBA lookup.

Inputs are hydrated ZeroCapture.tree()/registry() snapshots, never live trees.
Both a tree container and a bare node list/id mapping are accepted. Bare nodes
assume page_size=1. Keys must be ordinary token edge lists, not whole paths.

Exactness is conditional on a complete, coherent device-only FULL/MAMBA tree,
page_size=1, no bigrams, no sessions/HiCache/other components, and normal lookup
(req=None, cow_mamba=False, no explicit restore endpoint). This models validator
acceptance, not ensure_logical_factor_view/restore success or planner cost.
Registry valid/length must describe the live FullFactorCache record at capture
time; source_states.valid must be runtime.has_source_state(binding) at that time.
READY inventory by itself is not a tree route, and is not synthesized here.

Source of rules (paths relative to the project root):
* main_lib/sglang/python/sglang/srt/mem_cache/unified_cache/
  unified_tree_core.py: UnifiedTreeNode.evicted, _match_prefix_helper (root is
  the zero-depth default; dead FULL stops traversal; in-edge matching splits).
* main_lib/sglang/python/sglang/srt/mem_cache/unified_cache/components/
  full_component.py: FullComponent.create_match_validator.
* main_lib/sglang/python/sglang/srt/mem_cache/unified_cache/components/
  mamba_component.py: MambaComponent.create_match_validator,
  _node_prefix_len, redistribute_on_node_split. Only current logical_span is
  tested; dependencies are ownership evidence, never fallback routes. A valid
  source_state also accepts; other bindings can override physical Mamba.
* codex_coding/src/v0.1.20.61/full_factor_cache.py: FullFactorCache.valid
  (group, live valid record, generation, 0 < depth <= record length). It does
  NOT validate binding.stop/source as a range; the registry length is decisive.
  Nonzero source/source_generation requires the richer runtime and is unsupported.

Unresolved results retain witnessed lower bounds/facts but never assert an exact
served depth or that all sources are absent. No matching, splitting, allocation,
GPU imports, or snapshot mutation takes place in this module.
"""

from collections.abc import Mapping
from copy import deepcopy


_OTHER_METADATA = frozenset((
    "replayssm_prefix_state_binding", "replayssm_deferred_prefix_binding",
    "replayssm_factor_span", "replayssm_recovery_bundle", "replayssm_virtual_state",
))


def _rows(snapshot, field):
    if isinstance(snapshot, Mapping):
        snapshot = snapshot.get(field, snapshot)
        if isinstance(snapshot, Mapping):
            return list(snapshot.values())
    return list(snapshot)


def _id(value):
    if type(value) is int:
        return value
    if isinstance(value, str) and value.isdecimal():
        return int(value)
    raise ValueError("node IDs must be integers or decimal strings")


def _integer(value):
    return type(value) is int


def _registry(records):
    result = {}
    for record in _rows(records, "records"):
        if not isinstance(record, Mapping):
            raise ValueError("invalid registry row")
        group = record.get("group")
        if (not isinstance(group, str) or not group or group in result
                or not _integer(record.get("generation"))
                or type(record.get("valid")) is not bool
                or not _integer(record.get("length")) or record["length"] < 0):
            raise ValueError("incomplete or duplicate registry record")
        result[group] = record
    return result


def _sources(node, records, depth, reasons):
    """Return acceptance witnesses and raw state facts at a real endpoint."""
    sources = []
    logical = node.get("logical_span")
    logical_valid = False
    if "logical_span" not in node:
        reasons.append("missing_logical_span")
        logical_valid = None
    elif logical is not None:
        fields = ("source", "stop", "generation", "source_generation")
        if (not isinstance(logical, Mapping)
                or not isinstance(logical.get("group"), str)
                or any(not _integer(logical.get(name)) for name in fields)):
            reasons.append("unknown_logical_binding_metadata")
            logical_valid = None
        elif logical["source"] != 0 or logical["source_generation"] != 0:
            reasons.append("non_full_factor_logical_binding")
            logical_valid = None
        else:
            record = records.get(logical["group"])
            if record is None and not logical["group"].startswith("fullfactor-"):
                reasons.append("logical_binding_not_in_full_factor_registry")
                logical_valid = None
            else:
                logical_valid = bool(record and record["valid"]
                                     and record["generation"] == logical["generation"]
                                     and 0 < depth <= record["length"])
            if logical_valid:
                sources.append(dict(kind="logical_span", binding=deepcopy(logical)))

    state_rows = node.get("source_states")
    if not isinstance(state_rows, list):
        reasons.append("missing_or_invalid_source_states")
        state_rows = []
    valid_states = []
    for state in state_rows:
        binding = state.get("binding") if isinstance(state, Mapping) else None
        if (not isinstance(binding, Mapping)
                or not isinstance(binding.get("group"), str)
                or not _integer(binding.get("generation"))
                or not _integer(binding.get("endpoint"))
                or type(state.get("valid")) is not bool):
            reasons.append("unknown_source_state_metadata")
            continue
        if state["valid"]:
            valid_states.append(deepcopy(binding))
            sources.append(dict(kind="source_state", binding=deepcopy(binding)))

    metadata = node.get("metadata_keys", [])
    if not isinstance(metadata, list) or any(not isinstance(key, str) for key in metadata):
        reasons.append("invalid_metadata_keys")
        metadata = []
    other = node.get("other_binding")
    if type(other) is not bool:
        reasons.append("missing_other_binding_flag")
    unknown_keys = sorted(key for key in metadata
                          if key in _OTHER_METADATA or key.endswith("_binding"))
    if other or unknown_keys:
        reasons.append("unsupported_binding_metadata")
    if node.get("bigram", False):
        reasons.append("bigram_key")
    if node.get("host_mamba", False):
        reasons.append("host_mamba_not_supported")
    physical = node.get("mamba")
    if type(physical) is not bool:
        reasons.append("missing_physical_mamba_flag")
    # Other bindings may reject before the physical-value fallback is reached.
    if physical is True and other is False and not unknown_keys:
        sources.append(dict(kind="physical_mamba", binding=None))
    return sources, dict(
        logical_span=deepcopy(logical), logical_valid=logical_valid,
        physical_mamba=physical, source_states=deepcopy(state_rows),
        valid_source_bindings=valid_states, other_binding=other,
        unsupported_metadata_keys=unknown_keys,
        dependencies=deepcopy(node.get("dependencies", [])),
    )


def audit_route(nodes, records, prefix, namespace) -> dict:
    """Audit one query; status='resolved' means exact under module assumptions.

    served_depth/bindings are null when unresolved; witnessed_served_depth and
    reachable_routes are known endpoint witnesses only, not a custom matcher.
    full_kv_depth is the contiguous device edge depth observed before stopping.
    state_facts concerns this query path only, never global READY availability.
    """
    reasons, path, routes = [], [], []
    result = dict(status="unresolved", reasons=reasons, reason=None,
                  namespace=namespace, query_depth=None, endpoint_node=None,
                  served_depth=None, served_bindings=None, served_sources=None,
                  best_match_node=None, boundary=None,
                  witnessed_served_depth=0, witnessed_served_bindings=[],
                  witnessed_served_sources=[],
                  full_kv_depth=0, full_kv_continuous_to_query=False,
                  all_sources_none=None, reachable_routes=routes, path=path,
                  state_facts=[], stop_reason="unsupported",
                  exact_under_assumptions=False)

    def finish():
        reasons[:] = list(dict.fromkeys(reasons))
        result["reason"] = "; ".join(reasons) or None
        if not reasons:
            result.update(status="resolved", exact_under_assumptions=True,
                          served_depth=result["witnessed_served_depth"],
                          served_bindings=deepcopy(result["witnessed_served_bindings"]),
                          served_sources=deepcopy(result["witnessed_served_sources"]),
                          best_match_node=best_id, all_sources_none=not routes)
        result["state_facts"] = [deepcopy(row) for row in path]
        return result

    try:
        prefix = list(prefix)
        result["query_depth"] = len(prefix)
        if any(not _integer(token) for token in prefix):
            raise ValueError("query must be ordinary integer tokens")
        registry = _registry(records)
        if isinstance(nodes, Mapping) and "nodes" in nodes:
            if nodes.get("reason") is not None:
                reasons.append("tree_snapshot: " + str(nodes["reason"]))
            if nodes.get("page_size") != 1:
                reasons.append("unsupported_or_unknown_page_size")
        rows = _rows(nodes, "nodes")
        by_id, children = {}, {}
        for row in rows:
            if not isinstance(row, Mapping):
                raise ValueError("invalid node row")
            nid = _id(row["id"])
            if nid in by_id:
                raise ValueError("duplicate node ID")
            by_id[nid] = row
        roots = [nid for nid, row in by_id.items() if row.get("parent") is None]
        if len(roots) != 1:
            raise ValueError("snapshot must have exactly one root")
        root_id = roots[0]
        if (isinstance(nodes, Mapping) and "root_id" in nodes
                and _id(nodes["root_id"]) != root_id):
            raise ValueError("root_id disagrees with parent edges")
        if by_id[root_id].get("key") != []:
            raise ValueError("root must have an empty hydrated key")
        for nid, row in by_id.items():
            if nid == root_id:
                continue
            parent = _id(row["parent"])
            if parent not in by_id:
                raise ValueError("missing parent")
            edge = row.get("key")
            if (not isinstance(edge, list) or not edge
                    or any(not _integer(token) for token in edge)
                    or "extra_key" not in row):
                raise ValueError("unhydrated or invalid token edge/namespace")
            children.setdefault(parent, []).append(nid)
        # Check parent chains even for disconnected cycles: completeness matters.
        connected = {root_id}
        for nid in by_id:
            trail, current = set(), nid
            while current not in connected:
                if current in trail:
                    raise ValueError("cycle in parent edges")
                trail.add(current)
                current = _id(by_id[current]["parent"])
            connected.update(trail)
    except (KeyError, TypeError, ValueError) as error:
        reasons.append("invalid_snapshot: " + str(error))
        return finish()

    best_id, current, depth, visited = root_id, root_id, 0, {root_id}
    if reasons:
        return finish()
    result["stop_reason"] = "query_endpoint" if not prefix else "tree_end"
    if not prefix:
        result["endpoint_node"] = root_id
    while depth < len(prefix):
        candidates = [nid for nid in children.get(current, ())
                      if by_id[nid]["extra_key"] == namespace
                      and by_id[nid]["key"][0] == prefix[depth]]
        if not candidates:
            result["stop_reason"] = "tree_end_or_namespace_miss"
            break
        if len(candidates) != 1:
            reasons.append("ambiguous_child_edge")
            break
        nid = candidates[0]
        if nid in visited:
            reasons.append("cycle_in_query_path")
            break
        visited.add(nid)
        row = by_id[nid]
        edge = row["key"]
        if row.get("bigram", False):
            reasons.append("bigram_key")
            break
        if type(row.get("full")) is not bool:
            reasons.append("missing_full_kv_flag")
            break
        if not row["full"]:
            path.append(dict(node_id=nid, depth=depth + len(edge),
                             tokens=prefix[:depth] + edge, full=False,
                             reachable=False, state=deepcopy(row)))
            result["stop_reason"] = "full_kv_gap"
            break
        common = 0
        for left, right in zip(edge, prefix[depth:]):
            if left != right:
                break
            common += 1
        if common < len(edge):
            reasons.append("boundary_inside_edge: node=" + str(nid))
            result["boundary"] = dict(node_id=nid, edge_start_depth=depth,
                                      edge_end_depth=depth + len(edge),
                                      common_depth=depth + common)
            result["stop_reason"] = ("query_inside_edge" if depth + common == len(prefix)
                                     else "divergence_inside_edge")
            break
        depth += len(edge)
        local_reasons = []
        sources, facts = _sources(row, registry, depth, local_reasons)
        reasons.extend(reason + ": node=" + str(nid) for reason in local_reasons)
        path.append(dict(node_id=nid, depth=depth, tokens=prefix[:depth], full=True,
                         reachable=True, sources=sources, state=facts))
        # Unknown metadata cannot provide a certified acceptance witness.
        if sources and not local_reasons:
            route = dict(node_id=nid, depth=depth, sources=deepcopy(sources))
            routes.append(route)
            best_id = nid
            result["witnessed_served_depth"] = depth
            result["witnessed_served_sources"] = deepcopy(sources)
            result["witnessed_served_bindings"] = [deepcopy(source["binding"])
                                                    for source in sources
                                                    if source["binding"] is not None]
        current = nid
        result["full_kv_depth"] = depth
        if depth == len(prefix):
            result["endpoint_node"] = nid
            result["stop_reason"] = "query_endpoint"
    result["full_kv_continuous_to_query"] = depth == len(prefix)
    return finish()


def compare_routes(before_tree, after_tree, before_records, after_records,
                   prefix, namespace) -> dict:
    """Compare a query witness and infer changed-record victim candidates.

    The six-argument interface carries no selected action. changed_records and
    replacement_to_victims are per affected group/generation; the caller must
    join the selected victim from its action, rather than guess if several change.
    Ancestor routes are replacements at their own depth, not at the lost endpoint.
    verdict='valid' means no served-depth regression at exact query endpoints;
    'wrong' means a confirmed regression there, not a policy/cost-model judgment.
    Other boundaries/unsupported metadata return 'unresolved'. state_facts and
    boundary retain internal-node depths even when a verdict is unavailable.
    """
    prefix = list(prefix)
    before = audit_route(before_tree, before_records, prefix, namespace)
    after = audit_route(after_tree, after_records, prefix, namespace)
    resolved = before["status"] == after["status"] == "resolved"
    changes, replacements = [], []
    try:
        old, new = _registry(before_records), _registry(after_records)
    except (TypeError, ValueError):
        old, new = {}, {}
    for group, record in old.items():
        following = new.get(group)
        if (following is None or following["generation"] != record["generation"]
                or (record["valid"] and not following["valid"])
                or following["length"] < record["length"]):
            changes.append(dict(group=group, generation=record["generation"],
                                before=deepcopy(record), after=deepcopy(following)))
            victim_depths = [route["depth"] for route in before["reachable_routes"]
                             if any(source["kind"] == "logical_span"
                                    and source["binding"]["group"] == group
                                    and source["binding"]["generation"] == record["generation"]
                                    for source in route["sources"])]
            alternatives = []
            for route in after["reachable_routes"]:
                sources = [source for source in route["sources"]
                           if not (source["kind"] == "logical_span"
                                   and source["binding"]["group"] == group
                                   and source["binding"]["generation"] == record["generation"])]
                if sources:
                    alternatives.append(dict(node_id=route["node_id"], depth=route["depth"],
                                             sources=deepcopy(sources)))
            previous_depth = max(victim_depths, default=0)
            replacements.append(dict(
                group=group, generation=record["generation"],
                victim_served_depth_before=previous_depth, routes=alternatives,
                reachable_replacement=bool(alternatives) if after["status"] == "resolved" else None,
                replacement_at_previous_depth=(any(route["depth"] >= previous_depth
                                                    for route in alternatives)
                                               if after["status"] == "resolved" and previous_depth else None),
            ))
    delta = after["served_depth"] - before["served_depth"] if resolved else None
    exact_endpoints = before["endpoint_node"] is not None and after["endpoint_node"] is not None
    verdict = ("unresolved" if not resolved or not exact_endpoints else
               "wrong" if delta < 0 else "valid")
    return dict(
        status="resolved" if resolved else "unresolved", verdict=verdict,
        verdict_reason=("unresolved_route" if not resolved else
                        "query_not_exact_endpoint" if not exact_endpoints else
                        "served_depth_decreased" if delta < 0 else "served_depth_preserved"),
        before=before, after=after,
        served_depth_before=before["served_depth"], served_depth_after=after["served_depth"],
        served_bindings_before=before["served_bindings"], served_bindings_after=after["served_bindings"],
        served_sources_before=before["served_sources"], served_sources_after=after["served_sources"],
        served_depth_delta=delta, route_regressed=delta < 0 if resolved else None,
        lost_all_sources=(before["served_depth"] > 0 and after["all_sources_none"]
                          if resolved else None),
        changed_records=changes, replacement_to_victims=replacements,
        reasons=dict(before=before["reasons"], after=after["reasons"]),
    )
