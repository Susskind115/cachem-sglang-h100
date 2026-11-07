"""Cold priors over published canonical edges, using the current tree facts."""


def owner_alternatives(facts, records):
    """Find each owner's best alternative prefix without an all-pairs LCP."""
    edges = getattr(facts, "_edges", None)
    if edges is None:
        return None
    owners, counts = {}, [0] * len(edges)
    for record in records:
        fact = facts._record(record)
        if (fact is None or not fact.valid or type(fact.edge) is not int
                or not 0 <= fact.edge < len(edges) or fact.edge in owners):
            return None
        edge = edges[fact.edge]
        if (edge.start, edge.stop) != (record.span_start, record.span_stop):
            return None
        owners[fact.edge] = record.group
        counts[fact.edge] += 1
    for index in range(len(edges) - 1, -1, -1):
        parent = edges[index].parent
        if not -1 <= parent < index:
            return None
        if parent >= 0:
            counts[parent] += counts[index]
    outside, result = [0] * len(edges), {}
    for index, edge in enumerate(edges):
        if edge.parent >= 0:
            outside[index] = (edges[edge.parent].stop
                              if counts[edge.parent] > counts[index] else outside[edge.parent])
        if index in owners:
            result[owners[index]] = edge.stop if counts[index] > 1 else outside[index]
    return result


def prepare_branch_entries(adapter, capture):
    """Use only this capture's validated owners and content-compatible States."""
    if capture is None:
        return "branch_capture_unavailable"
    facts, records, ready = capture
    alternatives = owner_alternatives(facts, records)
    if alternatives is None:
        return "branch_topology_unavailable"
    demands = {group: demand for group, _, demand in adapter._demand}
    totals, memberships = {}, []
    adapter._branch_unknown_records.clear()
    for record in records:
        evidence = getattr(record, "_cold_branch_evidence", ())
        if not evidence:
            adapter._branch_unknown_records.add(record.group)
            continue
        seen = set()
        for family, observed, total in evidence:
            if (family in seen or family not in demands
                    or type(total) is not int
                    or (observed is not None and (type(observed) is not int or not 0 <= observed <= total))
                    or total < record.span_stop):
                return "branch_evidence_unavailable"
            seen.add(family)
            totals[family] = totals.get(family, 0) + record.span_stop - record.span_start
            if observed is None:
                adapter._branch_unknown_records.add(record.group)
                continue
            memberships.append((record, family, observed, total))
    if len(memberships) > adapter.limits.pairs:
        return "branch_membership_bound"
    denominators = adapter._branch_denominators
    if denominators is None:
        denominators = totals
    else:
        # A withdrawal must not redistribute the deleted interval's mass.
        # New publication can extend the domain at an existing mutation boundary.
        for group, total in totals.items():
            denominators[group] = max(total, denominators.get(group, 0))
    ready_key = tuple(ready)
    live_ready = {}
    entries = 0
    for record, family, observed, total in memberships:
        start, stop = max(record.span_start, observed), record.span_stop
        if start >= stop:
            continue
        if alternatives[record.group] >= stop:
            continue
        cached = live_ready.get(record.group, adapter._branch_ready.get(record.group))
        cached = update_branch_ready(adapter, record, ready, ready_key, facts, cached)
        positions = cached[2]
        live_ready[record.group] = cached
        demand = demands[family]
        mass = adapter.cold_strength / (1 + max(
            0.0, demand.observed_mass - getattr(demand, "seed_miss_mass", 0.0)))
        adapter.add_cold_entry(record.group, dict(
            group=family, start=start, stop=stop, total=total,
            ready=cached[2], alternative=alternatives[record.group],
            evidence=max(0.0, demand.observed_mass - getattr(demand, "seed_miss_mass", 0.0)),
            group_mass=mass, group_length=denominators[family]))
        entries += 1
    adapter._branch_ready = live_ready
    adapter._cold_stats["branch_owner_visits"] += len(records)
    adapter._cold_stats["branch_memberships"] += len(memberships)
    adapter._cold_stats["branch_entries"] += entries
    adapter._cold_stats["branch_missing_evidence"] += len(adapter._branch_unknown_records)
    return None


def update_branch_ready(adapter, record, ready, ready_key, facts, cached):
    """Reuse per-position Record identities across partial READY changes."""
    tokens = record.tokens
    identity_context = record.generation, getattr(record, "_extra_key", None)
    compatible = (cached is not None and len(cached) == 5
                  and cached[0] is tokens and cached[3] == identity_context)
    if compatible and cached[1] == ready_key:
        adapter._cold_stats["branch_ready_reuses"] += 1
        return cached

    identities = cached[4] if compatible else {}
    in_range = tuple((position, expected) for position, expected in ready
                     if 0 < position <= len(tokens))
    missing = [(position, expected) for position, expected in in_range
               if position not in identities]
    missing_positions = {position for position, _ in missing}
    if len(identities) + len(missing_positions) > adapter.limits.states:
        identities = {}
        missing = list(in_range)
        adapter._cold_stats["branch_ready_identity_resets"] += 1
    if missing:
        adapter.branch_ready_positions(record, missing, facts=facts,
                                       identities=identities)
        adapter._cold_stats["branch_ready_identity_misses"] += len(missing)
    positions = tuple(sorted(
        position for position, expected in in_range
        if identities.get(position) == expected))
    if compatible:
        adapter._cold_stats["branch_ready_incremental_updates"] += 1
    else:
        adapter._cold_stats["branch_ready_builds"] += 1
    return tokens, ready_key, positions, identity_context, identities
