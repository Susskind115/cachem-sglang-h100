"""CPU-only zero-score diagnosis using unchanged policy and recorded cost files.

Synthetic host inventory separates possible mechanisms. It does not replay
missing historical per-decision witnesses or certify actual tree reachability.
"""

import argparse
from dataclasses import asdict
import hashlib
import json
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from factor_reclaim_value import FactorReclaimValueAdapter
from test_factor_reclaim_value import Store, family, record


HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
RUN = ROOT / "codex_coding/results/v0.1.20.62/cost32768_r3"
TOKENS = tuple(range(8192))


def score(name, records, families, *, state_phase=None):
    store = Store(records, families)
    store.runtime._online_planner._ab_planner = SimpleNamespace(buckets=())
    if state_phase:
        store.runtime.state("ready", 4096, TOKENS, phase=state_phase)
    adapter = FactorReclaimValueAdapter(store)
    adapter.refresh()
    victim = store.records["victim"]
    value = adapter.loss(victim, 0)
    index = adapter._indices.get("victim")
    rows = adapter.snapshot.rows_by_record[index] if index is not None else ()
    return dict(name=name, loss=value, reason=adapter.last_reason,
                global_demand_rows=adapter.snapshot.demand_rows,
                unique_best_rows=[asdict(row) for row in rows],
                ready_states=adapter.snapshot.ready_states), adapter


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="factor_zero_diagnosis_r1")
    parser.add_argument("--fail-on-unobserved-zero", action="store_true",
                        help="Diagnostic guard: exit nonzero if missing local evidence scores zero")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    output = ROOT / "codex_coding/results/v0.1.20.62" / args.tag
    output.mkdir(parents=True, exist_ok=False)
    configuration = json.loads((RUN / "configuration.json").read_text())
    environment = configuration["launch_templates"]["full_factor_cost"]["environment"]
    keys = ("PREFILL_CHUNK_COST", "FACTOR_CHAIN_COST", "FACTOR_AWARE_RECOVERY_COST")
    probes = []

    def observed(endpoint=4096):
        return {"observed": family(TOKENS, ((endpoint, 64, 1),))}

    with patch.dict(os.environ, {key: environment[key] for key in keys}):
        positive, adapter = score("sole_factor_observed", [record("victim", TOKENS)], observed())
        probes.append(positive)
        duplicate, _ = score("same_demand_duplicate_coverage",
                             [record("victim", TOKENS), record("alternate", TOKENS)], observed())
        probes.append(duplicate)
        probes.append(score("same_demand_ready_state", [record("victim", TOKENS)],
                            observed(), state_phase="ready")[0])
        probes.append(score("same_demand_pending_state", [record("victim", TOKENS)],
                            observed(), state_phase="captured")[0])
        other = family(tuple(t + 100000 for t in TOKENS), ((4096, 64, 1),))
        missing, _ = score("no_local_demand_but_other_family_observed",
                           [record("victim", TOKENS)], {"other": other})
        probes.append(missing)
        probes.append(score("add_one_local_observation", [record("victim", TOKENS)],
                            {"other": other, **observed()})[0])
        probes.append(score("globally_empty_demand", [record("victim", TOKENS)],
                            {"empty": family(TOKENS, ())})[0])
        probes.append(score("deep_unique_tail_but_only_shallow_demand",
                            [record("victim", TOKENS), record("alternate", TOKENS[:256])],
                            observed(256))[0])
        probes.append(score("same_inventory_add_deep_demand",
                            [record("victim", TOKENS), record("alternate", TOKENS[:256])],
                            {"observed": family(TOKENS, ((256, 64, 1), (4096, 64, 1)))})[0])
        costs = adapter.snapshot.costs
        negative = None
        for endpoint in (16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192):
            for suffix in (16, 17, 31, 32, 33, 63, 64, 65, 127, 128, 129,
                           255, 256, 257, 512, 1024, 2048, 4096):
                before = adapter._service(costs, endpoint + suffix, endpoint, 0)
                after = adapter._service(costs, endpoint + suffix, 0, 0)
                if before is not None and after is not None and after < before:
                    result, _ = score("measured_cost_negative_difference",
                                      [record("victim", TOKENS)],
                                      {"observed": family(TOKENS, ((endpoint, suffix, 1),))})
                    probes.append(result)
                    negative = dict(endpoint=endpoint, suffix=suffix, before_ms=before,
                                    after_ms=after, raw_delta_ms=after-before,
                                    final_loss=result["loss"])
                    break
            if negative:
                break
    by_name = {row["name"]: row for row in probes}
    assert positive["loss"] > 0
    assert duplicate["loss"] == 0 and not duplicate["unique_best_rows"]
    assert by_name["same_demand_ready_state"]["loss"] == 0
    assert by_name["same_demand_pending_state"]["loss"] == positive["loss"]
    assert missing["loss"] == 0 and missing["global_demand_rows"] == 1
    assert by_name["add_one_local_observation"]["loss"] == positive["loss"]
    assert by_name["globally_empty_demand"]["loss"] is None
    assert by_name["deep_unique_tail_but_only_shallow_demand"]["loss"] == 0
    assert by_name["same_inventory_add_deep_demand"]["loss"] > 0
    raw = json.loads((RUN / "rate8/full_factor_cost_r1/state_plain/memory_rank0_stop.json").read_text())
    events = raw["full_factor"]["cost_reclaim_events"]
    result = dict(
        scope="Controlled CPU mechanisms, not attribution of the 69 historical zero decisions",
        unchanged_policy=True, calibration_files={key: environment[key] for key in keys},
        historical=dict(events=len(events), zeros=sum(e["loss_ms"] == 0 for e in events),
                        positives=sum(e["loss_ms"] > 0 for e in events),
                        all_whole=all(e["keep_tokens"] == 0 for e in events),
                        all_deferred=all(e["deferred"] for e in events)),
        token_recipe="tuple(range(8192)); unrelated path adds 100000 to each token",
        probes=probes, negative_cost_example=negative,
        source_hashes={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in
                       (Path(__file__), HERE / "factor_reclaim_value.py",
                        HERE / "test_factor_reclaim_value.py", *(Path(environment[k]) for k in keys))},
        guard_unobserved_zero_triggered=missing["loss"] == 0,
    )
    (output / "summary.json").write_text(json.dumps(result, indent=2) + "\n")
    for row in probes:
        print(row["name"], "loss=", row["loss"], "unique_rows=", len(row["unique_best_rows"]),
              "reason=", row["reason"])
    print("result:", output / "summary.json")
    if args.fail_on_unobserved_zero and result["guard_unobserved_zero_triggered"]:
        print("DIAGNOSTIC GUARD: missing local evidence is represented as zero")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
