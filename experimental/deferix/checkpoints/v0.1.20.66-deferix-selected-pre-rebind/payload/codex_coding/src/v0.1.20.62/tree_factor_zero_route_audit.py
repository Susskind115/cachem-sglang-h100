"""CPU-only normal FULL/MAMBA route witnesses for TreeFullFactorCache.

API: compare_routes(before, after, before_records, after_records, query,
namespace). Trees use the hydrated ZeroCapture shape (edge-token ``key``);
registries additionally capture node_id, span_start, span_stop. Entries without
node_id are pending/request refs and never provide canonical interval ownership.
namespace and pages are retained unchanged; pages are ownership evidence, not a
pool-liveness or numerical-content certificate.

The legacy auditor supplies traversal, source-state/physical-state handling and
unsupported metadata rules. This adapter masks logical bindings unless their
actual owner's ancestry has valid, namespace-consistent canonical intervals and
FullKV from source zero. Dependencies and unbound inventory are never routes.
Canonical geometry is checked against tree edges as well as the runtime _path
rules: an inconsistent snapshot cannot certify surviving Factor coverage.

For page_size=1 ordinary-token queries, an in-edge boundary is simulated on a
private snapshot. MambaComponent.redistribute_on_node_split inherits Factor
only, not physical/host Mamba or source_states. TreeFullFactorCache.on_node_split
then installs a left canonical owner. Its synthetic ID/group/generation are
audit labels, NOT predictions of runtime allocation IDs. origin_binding records
the pre-split identity for victim joins. Allocation failures, page data, restore
execution, policy cost and TTFT are outside this witness. Other legacy
unsupported cases remain unresolved. No live tree, torch or GPU imports.
"""

from collections.abc import Mapping
from copy import deepcopy

import factor_zero_route_audit as legacy


def _registry(records):
    registry = legacy._registry(records)
    for record in registry.values():
        if "node_id" not in record:
            raise ValueError("missing node_id (use null for noncanonical refs)")
        if record["node_id"] is None:
            continue
        legacy._id(record["node_id"])
        if (any(not legacy._integer(record.get(field))
                for field in ("span_start", "span_stop"))
                or not 0 <= record["span_start"] < record["span_stop"]
                or "namespace" not in record or not isinstance(record.get("pages"), list)):
            raise ValueError("incomplete canonical interval registry row")
    return registry


def _ownership(rows, registry):
    by_id = {legacy._id(row["id"]): row for row in rows}
    owners = {}
    for record in registry.values():
        if record["node_id"] is not None and record["valid"]:
            owners.setdefault(legacy._id(record["node_id"]), []).append(record)
    return by_id, owners


def _factor_path(record, endpoint, by_id, owners):
    """Independent registry/edge witness for source-zero canonical coverage."""
    failures, chain = [], []
    if not record["valid"] or not 0 < endpoint <= record["length"]:
        return False, ["invalid_record_or_endpoint"], chain
    if record["node_id"] is None:
        return False, ["record_without_tree_node"], chain
    current = legacy._id(record["node_id"])
    seen = set()
    while current in by_id and by_id[current]["parent"] is not None:
        if current in seen:
            return False, ["cycle_in_factor_ancestry"], chain
        seen.add(current)
        node = by_id[current]
        candidates = owners.get(current, [])
        if len(candidates) != 1:
            return False, ["missing_or_ambiguous_ancestor_factor: node=" + str(current)], chain
        segment = candidates[0]
        if current == legacy._id(record["node_id"]) and segment["group"] != record["group"]:
            failures.append("record_is_not_node_owner")
        if node.get("full") is not True:
            failures.append("missing_ancestor_full_kv: node=" + str(current))
        if segment["namespace"] != node.get("extra_key") or segment["namespace"] != record["namespace"]:
            failures.append("factor_namespace_mismatch: node=" + str(current))
        chain.append(dict(node_id=current, group=segment["group"],
                          generation=segment["generation"],
                          span_start=segment["span_start"], span_stop=segment["span_stop"]))
        current = legacy._id(node["parent"])
    if current not in by_id:
        failures.append("factor_owner_node_not_in_tree")
    chain.reverse()
    cursor = 0
    for segment in chain:
        nid = segment["node_id"]
        stop = cursor + len(by_id[nid]["key"])
        if segment["span_start"] != cursor or segment["span_stop"] != stop:
            failures.append("noncanonical_or_noncontiguous_interval: node=" + str(nid))
        owner = owners[nid][0]
        if owner["length"] != segment["span_stop"]:
            failures.append("record_length_interval_mismatch: node=" + str(nid))
        cursor = stop
    if cursor < endpoint:
        failures.append("factor_path_does_not_cover_endpoint")
    return not failures, failures, chain


def _simulate_split(snapshot, registry, boundary):
    rows = snapshot["nodes"]
    nid, middle = boundary["node_id"], boundary["common_depth"]
    child = next(row for row in rows if legacy._id(row["id"]) == nid)
    by_id, owners = _ownership(rows, registry)
    parent_id = min([0] + list(by_id)) - 1
    offset = middle - boundary["edge_start_depth"]
    parent = deepcopy(child)
    parent.update(id=parent_id, key=child["key"][:offset], mamba=False,
                  host_mamba=False, source_states=[], other_binding=False,
                  logical_span=None, dependencies=[], metadata_keys=[])
    child.update(parent=parent_id, key=child["key"][offset:])
    origins = {}
    candidates = owners.get(nid, [])
    if len(candidates) == 1:
        record = candidates[0]
        # on_node_split is an ownership operation, even if the child's current
        # logical binding was absent. It cannot repair an existing interval hole.
        if record["span_start"] == boundary["edge_start_depth"] and record["span_stop"] == boundary["edge_end_depth"]:
            group = "fullfactor-audit-split-" + record["group"]
            while group in registry:
                group += "-split"
            left = deepcopy(record)
            left.update(group=group, node_id=parent_id, span_stop=middle, length=middle)
            # Partial pages belong to both edges. Retain only the left view.
            left["pages"] = left["pages"][:(middle + 15) // 16 - record["span_start"] // 16]
            record["span_start"] = middle
            registry[group] = left
            parent["logical_span"] = dict(group=group, source=0, stop=middle,
                                          generation=left["generation"], source_generation=0)
            parent["metadata_keys"] = ["convreplay_logical_span"]
            origins[parent_id] = dict(group=record["group"], source=0,
                                      stop=record["span_stop"], generation=record["generation"],
                                      source_generation=0)
    else:
        # Component-only inheritance cannot turn a stale binding into an owner.
        logical = child.get("logical_span")
        if (isinstance(logical, Mapping) and legacy._integer(logical.get("source"))
                and legacy._integer(logical.get("stop"))
                and logical["source"] < middle <= logical["stop"]):
            parent["logical_span"] = deepcopy(logical)
    rows.append(parent)
    return dict(**boundary, simulated=True, parent_node_id=parent_id), origins


def audit_route(nodes, records, query, namespace):
    """Read-only route audit; exactness is conditional on complete CPU snapshots."""
    query = list(query)
    initial = legacy.audit_route(nodes, records, query, namespace)
    try:
        registry = deepcopy(_registry(records))
    except (TypeError, ValueError) as error:
        initial["reasons"].append("invalid_tree_registry: " + str(error))
        initial.update(status="unresolved", reason="; ".join(initial["reasons"]),
                       served_depth=None, served_bindings=None, served_sources=None,
                       best_match_node=None, all_sources_none=None, exact_under_assumptions=False)
        return initial
    # The legacy parser validates parent chains, hydration and global support.
    if any(reason.startswith(("invalid_snapshot:", "tree_snapshot:",
                              "unsupported_or_unknown_page_size", "bigram_key",
                              "missing_full_kv_flag", "ambiguous_child_edge"))
           for reason in initial["reasons"]):
        return initial
    snapshot = dict(nodes=deepcopy(legacy._rows(nodes, "nodes")), page_size=1,
                    root_id=(nodes.get("root_id") if isinstance(nodes, Mapping) and "root_id" in nodes
                             else next(row["id"] for row in legacy._rows(nodes, "nodes") if row["parent"] is None)),
                    reason=None)
    split, origins = None, {}
    if initial["boundary"] is not None:
        child = next(row for row in snapshot["nodes"]
                     if legacy._id(row["id"]) == initial["boundary"]["node_id"])
        split_reasons = []
        legacy._sources(child, registry, initial["boundary"]["edge_end_depth"], split_reasons)
        if split_reasons:
            initial["reasons"].append("unsupported_split_metadata")
            initial["reason"] = "; ".join(initial["reasons"])
            return initial
        split, origins = _simulate_split(snapshot, registry, initial["boundary"])
    by_id, owners = _ownership(snapshot["nodes"], registry)
    facts = {}
    originals = {legacy._id(row["id"]): deepcopy(row) for row in snapshot["nodes"]}
    for row in snapshot["nodes"]:
        nid = legacy._id(row["id"])
        logical = row.get("logical_span")
        if not isinstance(logical, Mapping):
            continue
        fields = ("source", "stop", "generation", "source_generation")
        # Keep malformed/non-FullFactor metadata for legacy unsupported handling.
        if (not isinstance(logical.get("group"), str)
                or any(not legacy._integer(logical.get(field)) for field in fields)
                or logical["source"] != 0 or logical["source_generation"] != 0):
            continue
        record = registry.get(logical["group"])
        if record is None:
            continue
        depth, cursor = 0, row
        while cursor["parent"] is not None:
            depth += len(cursor["key"])
            cursor = by_id[legacy._id(cursor["parent"])]
        valid, failures, chain = _factor_path(record, depth, by_id, owners)
        if logical["generation"] != record["generation"]:
            failures.append("binding_generation_mismatch")
        if depth > logical["stop"]:
            failures.append("binding_stop_before_endpoint")
        if record.get("namespace") != row.get("extra_key"):
            failures.append("binding_namespace_mismatch")
        valid = valid and not failures
        facts[nid] = dict(logical_valid=valid, factor_path=chain, factor_path_reasons=failures)
        if not valid:
            row["logical_span"] = None
    # has_device_state returns on a valid logical span or source state before
    # consulting prefix/deferred bindings. Remove those only in that proven
    # early-return case, and restore their raw metadata in the evidence below.
    precedence = {}
    for row in snapshot["nodes"]:
        nid = legacy._id(row["id"])
        if facts.get(nid, {}).get("logical_valid") is True:
            precedence[nid] = "logical_span"
        else:
            states = row.get("source_states")
            if isinstance(states, list) and any(
                    isinstance(state, Mapping) and state.get("valid") is True
                    and isinstance(state.get("binding"), Mapping)
                    and isinstance(state["binding"].get("group"), str)
                    and legacy._integer(state["binding"].get("generation"))
                    and legacy._integer(state["binding"].get("endpoint")) for state in states):
                precedence[nid] = "source_state"
        metadata = row.get("metadata_keys")
        normalization_reasons = []
        legacy._sources(row, registry, 0, normalization_reasons)
        if (nid in precedence and isinstance(metadata, list)
                and all(isinstance(key, str) for key in metadata)
                and type(row.get("mamba")) is bool
                and type(row.get("other_binding")) is bool
                and isinstance(row.get("source_states"), list)
                and all(reason == "unsupported_binding_metadata" for reason in normalization_reasons)):
            row["other_binding"] = False
            row["metadata_keys"] = [key for key in metadata
                                    if key not in legacy._OTHER_METADATA and not key.endswith("_binding")]
            row["mamba"] = False
            if precedence[nid] == "logical_span":
                row["source_states"] = []
    result = legacy.audit_route(snapshot, list(registry.values()), query, namespace)
    for field in ("path", "state_facts"):
        for row in result[field]:
            nid = row["node_id"]
            if row.get("reachable"):
                original = originals[nid]
                row["state"].update(logical_span=deepcopy(original.get("logical_span")),
                                     physical_mamba=original.get("mamba"),
                                     source_states=deepcopy(original.get("source_states")),
                                     other_binding=original.get("other_binding"),
                                     metadata_keys=deepcopy(original.get("metadata_keys", [])))
                row["state"].update(deepcopy(facts.get(nid, {})))
                row["state"]["acceptance_priority"] = precedence.get(nid)

    def annotate(sources, nid):
        if nid in origins:
            for source in sources:
                if source["kind"] == "logical_span":
                    source["origin_binding"] = deepcopy(origins[nid])

    for route in result["reachable_routes"]:
        annotate(route["sources"], route["node_id"])
    for field in ("path", "state_facts"):
        for row in result[field]:
            annotate(row.get("sources", []), row["node_id"])
    if result["reachable_routes"]:
        nid = result["reachable_routes"][-1]["node_id"]
        annotate(result["witnessed_served_sources"], nid)
        if result["served_sources"] is not None:
            annotate(result["served_sources"], nid)
    if split is not None:
        result["boundary"] = split
        result["simulated_split"] = deepcopy(split)
    return result


def compare_routes(before, after, before_records, after_records, query, namespace):
    """Legacy core fields; valid means served depth preserved, not zero cost.

    A surviving ancestor is a reachable replacement at its own depth. Changed
    groups are inferred, never selected: join the chosen action separately.
    """
    query = list(query)
    old_route = audit_route(before, before_records, query, namespace)
    new_route = audit_route(after, after_records, query, namespace)
    resolved = old_route["status"] == new_route["status"] == "resolved"
    changes, replacements = [], []
    try:
        old, new = _registry(before_records), _registry(after_records)
    except (TypeError, ValueError):
        old, new = {}, {}

    def belongs(source, group, generation):
        binding = source.get("origin_binding", source["binding"])
        return (source["kind"] == "logical_span" and binding is not None
                and binding["group"] == group and binding["generation"] == generation)

    for group, record in old.items():
        following = new.get(group)
        fields = ("generation", "valid", "length", "node_id", "span_start", "span_stop", "namespace", "pages")
        if following is not None and all(record.get(field) == following.get(field) for field in fields):
            continue
        changes.append(dict(group=group, generation=record["generation"],
                            before=deepcopy(record), after=deepcopy(following)))
        depths = [route["depth"] for route in old_route["reachable_routes"]
                  if any(belongs(source, group, record["generation"]) for source in route["sources"])]
        alternatives = []
        for route in new_route["reachable_routes"]:
            sources = [source for source in route["sources"]
                       if not belongs(source, group, record["generation"])]
            if sources:
                alternatives.append(dict(node_id=route["node_id"], depth=route["depth"], sources=deepcopy(sources)))
        previous = max(depths, default=0)
        replacements.append(dict(group=group, generation=record["generation"],
                                 victim_served_depth_before=previous, routes=alternatives,
                                 reachable_replacement=bool(alternatives) if new_route["status"] == "resolved" else None,
                                 replacement_at_previous_depth=(any(route["depth"] >= previous for route in alternatives)
                                                                if new_route["status"] == "resolved" and previous else None)))
    delta = new_route["served_depth"] - old_route["served_depth"] if resolved else None
    # A FullKV gap/tree miss still has an exact normal-match outcome. Unlike
    # the legacy comparator, it need not have a node at the query endpoint.
    verdict = "unresolved" if not resolved else "wrong" if delta < 0 else "valid"
    return dict(status="resolved" if resolved else "unresolved", verdict=verdict,
                verdict_reason="unresolved_route" if not resolved else "served_depth_decreased" if delta < 0 else "served_depth_preserved",
                before=old_route, after=new_route,
                served_depth_before=old_route["served_depth"], served_depth_after=new_route["served_depth"],
                served_bindings_before=old_route["served_bindings"], served_bindings_after=new_route["served_bindings"],
                served_sources_before=old_route["served_sources"], served_sources_after=new_route["served_sources"],
                served_depth_delta=delta, route_regressed=delta < 0 if resolved else None,
                lost_all_sources=old_route["served_depth"] > 0 and new_route["all_sources_none"] if resolved else None,
                changed_records=changes, replacement_to_victims=replacements,
                reasons=dict(before=old_route["reasons"], after=new_route["reasons"]))
