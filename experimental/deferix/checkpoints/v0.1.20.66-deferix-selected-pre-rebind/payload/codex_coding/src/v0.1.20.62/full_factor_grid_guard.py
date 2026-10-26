"""Read-only State-grid diagnostics for frozen asynchronous allocations.

No runtime imports, persistent grid, revision checks, or apply operations live
here. Callers must keep a detached inventory snapshot: retaining mutable live
metadata cannot detect an earlier value that has already been overwritten.
"""

from __future__ import annotations

import hashlib

from sglang.srt.mem_cache.convreplay_identity import (
    canonical_prefix_identity, prefix_identity_mode,
)


def _verdict(conflicts):
    return dict(valid=not conflicts, requires_replan=bool(conflicts),
                conflicts=conflicts)


def _cells(runtime):
    """Build an ephemeral index, including occupied but unroutable references."""
    if runtime is None:
        return {}
    ready = set(runtime.states)
    pending = set(runtime.pending_states)
    cells = {}
    for actual in sorted(ready | pending | set(runtime.state_ids)):
        cells.setdefault((actual + 63) // 64 * 64, {})[actual] = (
            "ready_pending" if actual in ready and actual in pending else
            "ready" if actual in ready else
            "pending" if actual in pending else "protected_occupied"
        )
    return cells


def assess_grid_inventory(snapshot_inventory, current_inventory, allocation):
    """Assess a future full State replacement within each allocation group.

    Inventory mappings contain UnifiedRuntimeFamily values; allocation values
    are LayoutOption objects with positive, unique actual State endpoints and
    no Factors. Nonaligned endpoints must exist in the frozen ready/pending
    inventory. Each selected ceil64 cell may have only one actual endpoint.
    If the frozen cell has a ready/pending actual b, the proposal must request
    b rather than its replaced aligned edge a. A state_ids-only entry is
    occupied, but never a reusable representative.

    All cells in an allocated group matter because applying its replacement
    can retire unselected States. Groups absent from allocation are untouched.
    Reference *values* (pool identity plus slot/generation) are compared, not
    Python `is`: snapshots may cross a pickle boundary. Missing references
    fail closed. A pending->ready promotion is benign only with the same
    reference and cached prefix identity. This does not make pending routable.

    The JSON-safe verdict diagnoses inventory conflicts only; valid is neither
    permission to apply nor a capacity, capture, Factor, or routing check.
    """
    conflicts = []
    for group, option in allocation.items():
        def conflict(kind, cell=None, actual=None, **detail):
            record = dict(kind=kind, group=str(group))
            if cell is not None:
                record["cell"] = int(cell)
                record["selected"] = cell in selected
            if actual is not None:
                record["actual"] = int(actual)
            record.update(detail)
            conflicts.append(record)

        old = snapshot_inventory.get(group)
        new = current_inventory.get(group)
        frozen_active = set(old.states) | set(old.pending_states) if old else set()
        requested = tuple(option.states)
        selected = set()
        if (any(isinstance(s, bool) or not isinstance(s, int) or s <= 0
                or (s % 64 and s not in frozen_active) for s in requested)
                or len(set(requested)) != len(requested)):
            conflict("invalid_grid_selection")
            continue
        selected = {(s + 63) // 64 * 64 for s in requested}
        if len(selected) != len(requested):
            conflict("duplicate_selected_cell")
            continue
        if option.factors:
            conflict("unsupported_factors")
            continue
        before, after = _cells(old), _cells(new)
        requested_by_cell = {(s + 63) // 64 * 64: s for s in requested}
        for cell in sorted(set(before) | set(after) | selected):
            left, right = before.get(cell, {}), after.get(cell, {})
            frozen_representatives = [a for a, phase in left.items()
                                      if phase != "protected_occupied"]
            if (cell in selected and len(frozen_representatives) == 1
                    and requested_by_cell[cell] != frozen_representatives[0]):
                conflict("replacement_mismatch", cell,
                         requested_by_cell[cell],
                         expected_actual=int(frozen_representatives[0]))
            for source, occupants in (("snapshot", left), ("current", right)):
                active = sorted(a for a, status in occupants.items()
                                if status != "protected_occupied")
                if len(active) > 1:
                    conflict("multiple_ready_pending", cell, inventory=source,
                             actuals=active)
                for actual, status in occupants.items():
                    if status == "ready_pending":
                        conflict("ambiguous_readiness", cell, actual,
                                 inventory=source)
                    if cell in selected and status == "protected_occupied":
                        conflict("protected_occupied", cell, actual,
                                 inventory=source)
            for actual in sorted(set(left) - set(right)):
                conflict("removed_actual", cell, actual, before=left[actual])
            for actual in sorted(set(right) - set(left)):
                conflict("new_actual", cell, actual, after=right[actual])
            for actual in sorted(set(left) & set(right)):
                old_ref = old.state_ids.get(actual)
                new_ref = new.state_ids.get(actual)
                if old_ref is None or new_ref is None:
                    conflict("missing_reference", cell, actual)
                elif old_ref != new_ref:
                    conflict("reference_changed", cell, actual)
                old_identity = old.state_prefix_identities.get(actual)
                new_identity = new.state_prefix_identities.get(actual)
                if old_identity != new_identity:
                    conflict("identity_changed", cell, actual)
                if left[actual] != right[actual] and (
                    left[actual], right[actual]
                ) != ("pending", "ready"):
                    conflict("readiness_changed", cell, actual,
                             before=left[actual], after=right[actual])
                elif (left[actual], right[actual]) == ("pending", "ready") and (
                    old_identity is None or new_identity is None
                ):
                    conflict("missing_prefix_identity", cell, actual)
    return _verdict(conflicts)


def verify_frozen_prefix_identities(job):
    """Validate cached State identities against optional frozen job prefixes.

    job['inputs'] maps group to (FamilyPlanInput, UnifiedRuntimeFamily).
    If job['prefixes'] is missing/None, explicitly return checked=False and
    skipped=True with skip_reason='missing_frozen_prefixes'. Its empty-conflict
    valid=True is not a provenance claim: callers must require checked AND
    valid to claim verification. Provided prefixes return checked=True and
    skipped=False, including when verification finds conflicts.
    Otherwise each ready/pending State eligible for this job (0 < actual <=
    data.current_prefix_limit) needs a cached identity and a supplied frozen
    prefix covering its actual endpoint. Out-of-limit States and state_ids-only
    references are excluded from prefix verification; occupied-reference
    conflicts remain the inventory guard's responsibility. Factors are out of
    scope.

    Hash tokens once per group up to its longest required endpoint, saving
    SHA256 checkpoints at the requested actual endpoints in legacy mode.
    Native mode uses the canonical producer at each endpoint. Both match the
    process-wide runtime identity mode. No live prefix lookup or tree scan occurs.
    """
    prefixes = job.get("prefixes")
    if prefixes is None:
        return dict(_verdict([]), checked=False, skipped=True,
                    skip_reason="missing_frozen_prefixes")
    conflicts = []
    for group, (data, runtime) in job["inputs"].items():
        positions = sorted(s for s in set(runtime.states) | set(runtime.pending_states)
                           if 0 < s <= data.current_prefix_limit)
        if not positions:
            continue
        tokens = prefixes.get(group)
        if tokens is None:
            conflicts.append(dict(kind="missing_frozen_prefix", group=str(group)))
            continue
        digest = hashlib.sha256()
        hashed = 0
        for actual in positions:
            def conflict(kind, **detail):
                conflicts.append(dict(kind=kind, group=str(group),
                                      actual=int(actual), **detail))

            if actual <= 0 or actual > len(tokens):
                conflict("frozen_prefix_too_short" if actual > 0
                         else "invalid_actual")
                continue
            try:
                if prefix_identity_mode() == "sglang_uint32":
                    expected = canonical_prefix_identity(tokens[:actual])
                else:
                    while hashed < actual:
                        digest.update(int(tokens[hashed]).to_bytes(8, "little", signed=False))
                        hashed += 1
                    expected = "sha256:" + digest.hexdigest()
            except (ValueError, OverflowError, TypeError):
                conflict("invalid_frozen_token")
                break
            cached = runtime.state_prefix_identities.get(actual)
            if cached is None:
                conflict("missing_prefix_identity")
            elif cached != expected:
                conflict("frozen_prefix_identity_mismatch",
                         cached_identity=str(cached), expected_identity=expected)
    return dict(_verdict(conflicts), checked=True, skipped=False)
