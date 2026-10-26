"""CPU semantic validation of seven metadata-only withdrawals on frozen inputs.

Only the first candidate store is reconstructed. Independent reconstructions
are reference oracles, never evidence of online Python object identity. Dormant
tree nodes remain in the original flattened partition. No pages are reclaimed.
"""

import argparse
from collections import Counter
import hashlib
import inspect
import json
import os
from pathlib import Path
import re
import shlex
import sys
import traceback
from types import SimpleNamespace as NS
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
INPUT = RESULTS / "cpu_inputs_req84_r2/state_plain/cpu_inputs/cpu_inputs_rank0.pkl"
SUMMARY = RESULTS / "reclaim_capture_deltas_20261016/summary_final.json"
OUTPUT = RESULTS / "reclaim_local_stage5_20261016"
THREAD_ENV = ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS",
              "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "BLIS_NUM_THREADS")
EXTRA_FIELDS = {"epoch", "index", "context", "expected", "capture_overhead_ms",
                "online_wall_ms", "online_cpu_ms"}


def require(condition, message):
    if not condition:
        raise AssertionError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def equal(actual, expected, label):
    from audit_snapshot_cpu_inputs import digest

    require(digest(actual) == digest(expected),
            f"{label}: actual_sha256={digest(actual)} expected_sha256={digest(expected)}")


def keyed(rows, field):
    result = {r[field]: r for r in rows}
    require(len(result) == len(rows), f"Duplicate {field}")
    return result


def inventory(capsule):
    result = {}
    for group, endpoints, identities in capsule["ready"]:
        require(group not in result and len(set(endpoints)) == len(endpoints),
                "Duplicate READY group/endpoint")
        require(all(type(e) is int and e > 0 and identities.get(e) for e in endpoints),
                "Unsupported READY position/identity")
        result[group] = NS(states=dict.fromkeys(endpoints),
                           state_prefix_identities=identities.copy())
    return result


def check_epochs(capsules):
    """Keep original opaque epoch values; check group/id correspondence explicitly.

    _capture compares epoch[0] to _demand_token. It neither dereferences the
    recorded profile ids nor recomputes registrations. Never substitute ids of
    the reconstructed profiles: that could change the demand refresh branch.
    Batch values are frozen registration inputs; refresh cadence is not captured.
    """
    profile_ids, owners, token_ids, rows = {}, {}, {}, []
    for c in capsules:
        epoch = c["epoch"]
        require(type(epoch) is tuple and len(epoch) == 7, "Unsupported epoch shape")
        family_rows = keyed(c["families"], "group")
        current, cached = epoch[0], c["adapter_cache"]["_demand_token"]
        for token in (current, cached):
            if token is None:
                continue
            require(type(token) is tuple and len(token) == 6, "Unsupported demand token")
            groups = [g for g, _, _ in token[4]]
            require(groups == sorted(set(groups)), "Duplicate/unsorted demand token groups")
            for group, object_id, batch in token[4]:
                require(group in family_rows and type(object_id) is int and object_id > 0
                        and type(batch) is int and batch >= 0, "Unsupported profile registration")
                require(profile_ids.setdefault(group, object_id) == object_id,
                        f"Historical profile id changed for {group}")
                require(owners.setdefault(object_id, group) == group,
                        "Historical profile id assigned to different groups")
            equal(token[5], tuple(c["demand_config"].items()), "Demand config registration")
        require([g for g, _, _ in current[4]] == sorted(family_rows),
                "Demand epoch does not register every family")
        for group, _, batch in current[4]:
            require(batch <= family_rows[group]["profile"]["arrivals"],
                    "Demand batch exceeds observed arrivals")
        records = keyed(c["records"], "group")
        require([r[0] for r in epoch[1]] == sorted(records), "Record epoch group mismatch")
        for row in epoch[1]:
            require(type(row) is tuple and len(row) == 9, "Unsupported record epoch")
            group, generation, valid, object_id, length, slots, namespace, has_tree, binding = row
            record = records[group]
            equal((generation, valid, length, slots, namespace, has_tree, binding),
                  (record["generation"], record["valid"], len(record["tokens"]),
                   record["slots_length"], record["extra_key"], True, record["binding"]),
                  f"Record epoch {group}")
            require(type(object_id) is int and object_id > 0, "Invalid historical token id")
            require(token_ids.setdefault(group, object_id) == object_id,
                    "Historical surviving record token registration changed")
        rows.append(dict(index=c["index"],
                         refresh_demand=c["adapter_cache"]["_demand"] is None or cached != current,
                         registered_profiles=len(current[4]),
                         profile_ids_preserved_as_opaque_values=True))
    equal([c["epoch"][0] for c in capsules], [capsules[0]["epoch"][0]] * 8,
          "Current demand token changed across withdrawal sequence")
    equal([c["epoch"][2:] for c in capsules], [capsules[0]["epoch"][2:]] * 8,
          "READY registration epoch changed")
    return rows


def check_pair(a, b):
    """Accept one exact record withdrawal and its captured ancestor projection."""
    ra, rb = keyed(a["records"], "group"), keyed(b["records"], "group")
    removed = set(ra) - set(rb)
    require(len(removed) == 1 and not set(rb) - set(ra), "Not a single pure withdrawal")
    group = removed.pop()
    equal(b["records"], [r for r in a["records"] if r["group"] != group],
          "Surviving record binding/interval/content/order changed")
    equal(b["canonical"], [(n, g) for n, g in a["canonical"] if g != group],
          "Canonical owners changed beyond withdrawal")
    for field in ("ownership_version", "cost_version"):
        require(b[field] == a[field] + 1, f"Unsupported {field} increment")
    na, nb = keyed(a["nodes"], "id"), keyed(b["nodes"], "id")
    closure = set()
    for r in b["records"]:
        node, seen = r["node_id"], set()
        while node is not None:
            require(node in na and node not in seen, "Missing/cyclic captured ancestor")
            seen.add(node)
            closure.add(node)
            node = na[node]["parent"]
    require(closure == set(nb), "Node difference is not exactly the surviving ancestor closure")
    for node_id, node in nb.items():
        projected = dict(na[node_id])
        projected["children"] = [(k, n) for k, n in projected["children"] if n in closure]
        equal(node, projected, f"Live tree node changed: {node_id}")
    changing = {"records", "canonical", "nodes", "ownership_version", "cost_version",
                "topology_proof", "adapter_cache", "families"} | EXTRA_FIELDS
    equal({k: v for k, v in a.items() if k not in changing},
          {k: v for k, v in b.items() if k not in changing}, "Other capture dependencies")
    equal(a["context"], b["context"], "Capture request/phase changed")
    fa, fb = keyed(a["families"], "group"), keyed(b["families"], "group")
    equal({g: {k: v for k, v in r.items() if k != "profile_snapshot"} for g, r in fa.items()},
          {g: {k: v for k, v in r.items() if k != "profile_snapshot"} for g, r in fb.items()},
          "Demand family changed beyond snapshot cache refresh")
    return dict(indices=[a["index"], b["index"]], removed=group,
                captured_closure_nodes_omitted=sorted(set(na) - set(nb)),
                actual_tree_nodes_removed=0)


def check_prestate(context, capsule):
    """Validate natural cache advancement instead of resetting the candidate."""
    from audit_snapshot_cpu_inputs import input_components
    from snapshot_cpu_capture import freeze_inputs

    frozen = freeze_inputs(context.adapter, context.runtime, context.planner, capsule["epoch"])
    equal(frozen.pop("epoch"), capsule["epoch"], "Prestate epoch")
    expected = {k: v for k, v in capsule.items() if k not in EXTRA_FIELDS}
    require(set(frozen) == set(expected),
            f"Unknown/missing capsule dependency fields: {set(frozen) ^ set(expected)}")
    for key in expected:
        equal(frozen[key], expected[key], f"Capture {capsule['index']} dependency {key}")
    # These are within-state alias relations only, not cross-pickle object ids.
    equal(input_components(dict(frozen, epoch=capsule["epoch"]))["cache_aliases"],
          input_components(capsule)["cache_aliases"], "Cache alias relations")
    return dict(all_dependency_fields_equal=True, natural_cache_refresh_equal=True,
                within_capture_aliases_equal=True, dependency_fields=sorted(expected))


def strict_capture(context, capsule):
    from snapshot_cpu_capture import semantic_snapshot

    adapter = context.adapter
    before = adapter._stats.copy()
    require(len(adapter.store.records) <= adapter.limits.records
            and len(context.planner.families) <= adapter.limits.groups,
            "Registration bounds exceeded")
    require(all(len(r.tokens) <= adapter.limits.prefix_tokens
                for r in adapter.store.records.values()), "Record prefix bound exceeded")
    require(all(len(f.planning_prefix or f.common_prefix) <= adapter.limits.prefix_tokens
                and len(f.demand_profile._bins) <= adapter.limits.rows
                for f in context.planner.families.values()), "Demand registration bounds exceeded")
    with patch.object(adapter.store, "valid", side_effect=AssertionError("Unsupported validation fallback")), \
            patch.object(adapter, "_capture_ready", wraps=adapter._capture_ready) as ready:
        snapshot = adapter._capture(context.runtime, context.planner, capsule["epoch"])
    require(ready.call_count == 1, "READY was not captured exactly once")
    require(snapshot.reason is None, f"Unknown semantic snapshot: {snapshot.reason}")
    stats = {k: v - before[k] for k, v in adapter._stats.items() if v != before[k]}
    require(stats.get("tree_fact_validations", 0) == len(adapter.store.records),
            "Not every live record received current tree-fact validation")
    require(stats.get("tree_fact_geometry_fallbacks", 0) == 0, "Unsupported geometry fallback")
    require(snapshot.token == capsule["epoch"], "Opaque original epoch not preserved")
    actual = semantic_snapshot(snapshot)
    equal(actual, capsule["expected"], f"Capture {capsule['index']} original expected")
    return actual, stats


def run(result, mode="reuse_local"):
    from analyze_reclaim_capture_deltas import load_input
    from audit_snapshot_cpu_inputs import digest
    from snapshot_cpu_capture import freeze_inputs
    from snapshot_cpu_replay import reconstruct
    import tree_factor_facts

    payload, receipt = load_input(INPUT)
    result["input"] = receipt
    capsules = payload["snapshots"]
    summary = json.loads(SUMMARY.read_text())
    require(summary["status"] == "passed", "Reference delta analysis did not pass")
    equal(summary["input"], receipt, "Reference analysis receipt")
    equal([r["expected_sha256"] for r in summary["captures"]],
          [digest(c["expected"]) for c in capsules], "Reference analysis expected digests")
    result["epoch_checks"] = check_epochs(capsules)
    result["pairs"] = [check_pair(a, b) for a, b in zip(capsules, capsules[1:])]
    equal([p["removed"] for p in result["pairs"]],
          [p["removed"][0] for p in summary["pairs"]], "Reference deletion order")
    tree_factor_facts.use_record_fact_cache = False
    references = []
    result["references"] = []
    for c in capsules:
        reference = reconstruct(c)
        reference.adapter.use_reclaim_group_reuse = False
        check_prestate(reference, c)
        actual, stats = strict_capture(reference, c)
        references.append(actual)
        result["references"].append(dict(index=c["index"], original_expected_equal=True,
                                         sha256=digest(actual), stats=stats))
    final_reference_inputs = freeze_inputs(reference.adapter, reference.runtime, reference.planner,
                                          capsules[-1]["epoch"])

    context = reconstruct(capsules[0])
    adapter, store = context.adapter, context.adapter.store
    require("local_coverage" in inspect.signature(adapter.reclaim_reuse_scope).parameters,
            "Adapter interface reclaim_reuse_scope(local_coverage=True) is not available")
    # reconstruct intentionally omits construction-only serving fields.
    initializers = dict(reclaim_context=mode, reclaim_fact_stats=Counter(), value_adapter=adapter)
    result["reconstructed_store_initialization"] = sorted(initializers)
    for key, value in initializers.items():
        require(not hasattr(store, key), f"Reconstruction now initializes {key}; recheck fixture")
        setattr(store, key, value)
    original_records = dict(store.records)
    original_nodes = dict(next(iter(store.records.values())).tree.tree_core._node_arena)
    result["continuous"] = []
    with store.reclaim_scope():
        require(adapter._reclaim_reuse.active and adapter._reclaim_reuse.local_coverage,
                "Local reclaim group scope is inactive")
        require(store._reclaim_tree_facts is not None, "TransactionTreeFacts scope inactive")
        require(adapter._reclaim_record_cache is not None, "Record reuse scope inactive")
        for i, c in enumerate(capsules):
            if i:
                pair = result["pairs"][i - 1]
                group = pair["removed"]
                removed = store.records.pop(group)
                require(store._node_records.pop(removed.node_id) is removed,
                        "Canonical removal did not remove the current record")
                store._ownership_version += 1
                store._cost_version += 1
                adapter.coverage_changed()
                require(store._ownership_version == c["ownership_version"]
                        and store._cost_version == c["cost_version"], "Metadata version mismatch")
                require(capsules[i - 1]["ready"] == c["ready"], "Unsupported READY change")
            # Fresh wrapper each step; values come from the CURRENT frozen inventory.
            ready_inventory = inventory(c)
            context.runtime.planner_inventory = lambda current=ready_inventory: current
            first_rows = keyed(capsules[0]["records"], "group")
            require(all(record is original_records[g] and record.tokens is first_rows[g]["tokens"]
                        for g, record in store.records.items()),
                    "Candidate record/token identity changed")
            core = next(iter(store.records.values())).tree.tree_core
            require(core._node_arena == original_nodes
                    and all(core._node_arena[n] is node for n, node in original_nodes.items()),
                    "Actual tree nodes were replaced/removed")
            dependencies = check_prestate(context, c)
            actual, stats = strict_capture(context, c)
            equal(actual, references[i], f"Capture {i} independent reference")
            result["continuous"].append(dict(index=i, records=len(store.records),
                original_expected_equal=True, independent_reference_equal=True,
                sha256=digest(actual), surviving_objects_preserved=True,
                current_ready_read=True, dependencies=dependencies, stats=stats))
            print(json.dumps(dict(capture=i, records=len(store.records), expected_equal=True,
                                  local_stats={k: v for k, v in stats.items() if "local" in k})), flush=True)
    require(not adapter._reclaim_reuse.active and not adapter._reclaim_reuse.groups,
            "Group scope did not clean up")
    require(store._reclaim_tree_facts is None and adapter._reclaim_record_cache is None,
            "Tree/record scope did not clean up")
    helper = adapter._reclaim_reuse.local
    require(helper is None or (not helper.groups and not helper.records and helper.topology is None),
            "Local coverage scope did not clean up")
    equal(freeze_inputs(adapter, context.runtime, context.planner, capsules[-1]["epoch"]),
          final_reference_inputs, "Post-scope dependencies including geometry/hash cache")
    result["post_scope_reference_cache_equal"] = True
    result["tree_fact_stats"] = dict(store.reclaim_fact_stats)
    result["adapter_stats"] = dict(adapter._stats)
    local = {k: v for k, v in adapter._stats.items() if "local" in k}
    require(local.get("reclaim_local_deletions") == 7 and local.get("reclaim_local_fallbacks", 0) == 0,
            "Expected seven proven local deletions without fallback")
    for row in result["continuous"][1:]:
        stats = row["stats"]
        require(stats.get("reclaim_local_hits") == 8
                and stats.get("reclaim_local_deletions") == 1
                and stats.get("reclaim_local_deletion_updates") == 8
                and stats.get("reclaim_local_builds", 0) == 0,
                f"Capture {row['index']} did not exercise all eight local deletion updates")
    require(store.reclaim_fact_stats["reclaim_tree_reuse_captures"] == 7,
            "Not all seven withdrawals reused the retained tree partition")
    result["statistics"] = dict(independent_references=8, continuous_captures=8,
        metadata_only_withdrawals=7, expected_matches=16, reference_matches=8,
        actual_tree_nodes_removed=0, physical_releases=0, local_counters=local,
        scope_cleanup_verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--mode", choices=("reuse_local", "reuse_local_cold", "reuse_shared"),
                        default="reuse_local")
    parser.add_argument("--output-dir", type=Path, default=OUTPUT)
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_-]+", args.tag):
        parser.error("Tag must contain only letters, digits, underscores or hyphens")
    output = args.output_dir.resolve()
    if not output.is_relative_to(RESULTS.resolve()):
        parser.error("Output must be inside this development's results directory")
    path = output / f"real_{args.tag}.json"
    if path.exists():
        parser.error("Result already exists; choose a fresh tag")
    for name in THREAD_ENV:
        os.environ[name] = "1"
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
    sys.dont_write_bytecode = True
    import snapshot_cpu_replay  # noqa: F401
    import torch

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    source_names = (Path(__file__).name, "analyze_reclaim_capture_deltas.py",
                    "audit_snapshot_cpu_inputs.py", "snapshot_cpu_capture.py", "snapshot_cpu_replay.py",
                    "factor_reclaim_value.py", "reclaim_group_reuse.py", "reclaim_local_coverage.py",
                    "reclaim_tree_facts.py", "tree_factor_facts.py", "tree_factor_cache.py",
                    "full_factor_cache.py", "full_factor_paged_cache.py", "factor_reclaim_candidates.py")
    sources = []
    for name in source_names:
        current = Path(__file__).with_name(name)
        sources.append(current if current.is_file() else ROOT / "codex_coding/src/v0.1.20.61" / name)
    shared_source = Path(__file__).with_name("reclaim_validation.py")
    if shared_source.is_file():
        sources.append(shared_source)
    result = dict(status="running", mode=args.mode, command=shlex.join([sys.executable, *sys.argv]), cwd=str(Path.cwd()),
        resources=dict(python=sys.executable, affinity=sorted(os.sched_getaffinity(0)),
                       affinity_changed=False, torch_threads=torch.get_num_threads(),
                       torch_interop_threads=torch.get_num_interop_threads(),
                       thread_env={k: os.environ[k] for k in THREAD_ENV},
                       cuda_visible_devices=os.environ["CUDA_VISIBLE_DEVICES"]),
        source_hashes={str(p): sha(p) for p in sources},
        reference_summary=dict(path=str(SUMMARY), sha256=sha(SUMMARY)),
        limits=["One request, rank 0, eight frozen inventory captures and seven adjacent withdrawals.",
                "Only empirical FactorCostSnapshot semantics are checked; no ColdTailValueAdapter integration.",
                "Surviving record identity exists only in this reconstructed model, not proven online identity.",
                "Captured immutable token tuples are retained; original epoch ids stay opaque and are not reinterpreted as current Python ids.",
                "Captured nodes are ancestor closures. Metadata deletion retains the actual reconstructed tree and flattened partition.",
                "READY inventory producer, physical pages, cold_tail, allocator, release safety and full reclaim loop are excluded.",
                "B1 service cost fields are calibrated estimates, not timings. No benchmark or GPU/service is run."])
    try:
        run(result, args.mode)
        result["status"] = "passed"
    except Exception as exc:
        result["status"] = "failed"
        result["error"] = dict(type=type(exc).__name__, message=str(exc), traceback=traceback.format_exc())
    # Record the actual imported project sources too; imports never write pyc.
    imported = {str(Path(module.__file__).resolve()) for module in tuple(sys.modules.values())
                if getattr(module, "__file__", None) and str(module.__file__).endswith(".py")
                and Path(module.__file__).is_absolute() and Path(module.__file__).is_file()
                and Path(module.__file__).resolve().is_relative_to(ROOT)}
    result["imported_source_hashes"] = {p: sha(Path(p)) for p in sorted(imported)}
    changed = [p for p, old in result["source_hashes"].items() if sha(Path(p)) != old]
    result["source_changes_during_run"] = changed
    if changed:
        result["status"] = "failed"
        result["source_consistency_error"] = "Project sources changed during verification; rerun with a fresh tag"
    output.mkdir(parents=True, exist_ok=True)
    with path.open("x") as stream:
        stream.write(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(dict(status=result["status"], output=str(path),
                          statistics=result.get("statistics"), error=result.get("error", {}).get("message"))))
    return 0 if result["status"] == "passed" else 1


if __name__ == "__main__":
    raise SystemExit(main())
