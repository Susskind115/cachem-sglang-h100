"""Small CPU mechanism probe using recorded costs, not an E2E benchmark.

Writes a fresh results/v0.1.20.62/cold_tail_minimal_r1/summary.json by default.
Use the same CPU environment as test_cold_tail_value.py.
"""

import argparse
import hashlib
import json
from pathlib import Path

from test_cold_tail_value import (
    CALIBRATION_FILES, HERE, RESULTS, family, i2_case, make_case,
    measured_costs, owned_record, record,
)


WITNESS_FIELDS = ("group", "start", "stop", "point", "total", "source",
                  "alternative", "weight", "delta_ms", "cost_without_ms",
                  "cost_with_ms", "before_ms", "after_ms", "status", "reason")


def score(name, store, adapter, keep=0):
    detail = adapter.loss_details(store.records["victim"], keep)
    witnesses = [{key: witness[key] for key in WITNESS_FIELDS if key in witness}
                 for witness in detail["witnesses"]]
    reason = detail.get("cold_reason") or detail.get("reason") or adapter.last_reason
    if reason is None:
        reason = next((w["status"] for w in witnesses
                       if w.get("status") in ("missing_observed_total", "uncalibrated_cost")), None)
    return dict(name=name, keep=keep, empirical_ms=detail["empirical_ms"],
                cold_ms=detail["cold_ms"], total_ms=detail["total_ms"],
                reason=reason, witnesses=witnesses,
                empirical_rows=adapter.snapshot.demand_rows,
                ready_states=adapter.snapshot.ready_states)


def run_probe():
    probes = []
    for count in (1, 2, 8, 32):
        store, adapter = i2_case(count=count)
        probes.append(score(f"I2_shallow_count_{count}", store, adapter))
    for enabled in (False, True):
        store, adapter = i2_case(enabled=enabled)
        probes.append(score("I2_on" if enabled else "I2_off", store, adapter))
    tokens = tuple(range(5981))
    store, adapter = make_case(tokens=tokens, start=33, stop=5981,
        counts=((33, 6012, 1),), costs=measured_costs(),
        records=[owned_record(tokens=tokens, start=33, stop=5981),
                 record("alternate", tokens)])
    probes.append(score("I2_duplicate_factor", store, adapter))
    for position, phase in ((3007, "ready"), (5981, "ready"), (3007, "captured")):
        store, adapter = i2_case()
        store.runtime.state("g", position, tokens, phase=phase)
        adapter.refresh()
        probes.append(score(f"I2_state_{position}_{phase}", store, adapter))
    for length in (128, 256):
        store, adapter = make_case(tokens=tuple(range(length)), start=32, stop=96)
        probes.append(score(f"density_prefix_{length}", store, adapter))
    store, adapter = make_case(counts=((32, 32, 1),))
    probes.append(score("no_observed_total_reaches_midpoint", store, adapter))
    for name, overlaps in (("seed_miss", (0,)), ("genuine_miss", (0, 0)),
                           ("unavailable_overlap_known_length", (None,))):
        observed = family(counts=())
        for overlap in overlaps:
            observed.demand_profile.observe(overlap, 320)
        store, adapter = make_case(families={"g": observed})
        probes.append(score(name, store, adapter))
    for start, stop in ((32, 128), (32, 80), (80, 128)):
        store, adapter = make_case(start=start, stop=stop)
        probes.append(score(f"owned_span_{start}_{stop}", store, adapter))

    by_name = {row["name"]: row for row in probes}
    checks = {
        "I2_positive": by_name["I2_on"]["cold_ms"] > 0,
        "absolute_bonus_decay": all(by_name[f"I2_shallow_count_{a}"]["cold_ms"]
            > by_name[f"I2_shallow_count_{b}"]["cold_ms"] for a, b in ((1, 2), (2, 8), (8, 32))),
        "off_zero_bonus": by_name["I2_off"]["cold_ms"] == 0,
        "duplicate_zero_bonus": by_name["I2_duplicate_factor"]["cold_ms"] == 0,
        "ready_at_point_zero_bonus": by_name["I2_state_3007_ready"]["cold_ms"] == 0,
        "deeper_ready_does_not_cover_point": by_name["I2_state_5981_ready"]["cold_ms"]
            == by_name["I2_on"]["cold_ms"],
        "pending_not_source": by_name["I2_state_3007_captured"]["cold_ms"]
            == by_name["I2_on"]["cold_ms"],
        "short_group_higher_density": by_name["density_prefix_128"]["cold_ms"]
            > by_name["density_prefix_256"]["cold_ms"],
        "no_invented_total": by_name["no_observed_total_reaches_midpoint"]["cold_ms"] == 0,
    }
    weights = {name: sum(w["weight"] for w in by_name[name]["witnesses"])
               for name in ("owned_span_32_128", "owned_span_32_80", "owned_span_80_128")}
    checks["split_weight_conserved"] = abs(weights["owned_span_32_128"]
        - weights["owned_span_32_80"] - weights["owned_span_80_128"]) < 1e-12
    sources = (Path(__file__), HERE / "test_cold_tail_value.py", HERE / "cold_tail_value.py",
               HERE / "factor_reclaim_value.py", HERE / "test_factor_reclaim_value.py",
               *CALIBRATION_FILES.values())
    return dict(
        scope="Controlled CPU value mechanisms; measured B1 costs with fake tree-owned spans",
        limitations=["No E2E/TTFT evidence", "No actual tree reachability certification",
                     "Density and mass controls use synthetic costs",
                     "Split weight is conserved; midpoint costs need not be equal"],
        configuration=dict(mode="frequency", cold_strength=1.0,
            I2=dict(span=[33, 5981], observed_overlap=33, observed_total=6045),
            token_recipe="tuple(range(prefix_length))"),
        calibration_files={key: str(path) for key, path in CALIBRATION_FILES.items()},
        source_sha256={str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in sources},
        checks=checks, probes=probes,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="cold_tail_minimal_r1")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    output = RESULTS / args.tag
    if output.exists():
        parser.error(f"refusing to overwrite existing results: {output}")
    result = run_probe()
    output.mkdir(parents=True, exist_ok=False)
    destination = output / "summary.json"
    destination.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    for row in result["probes"]:
        print(f"{row['name']}: empirical={row['empirical_ms']} cold={row['cold_ms']} "
              f"total={row['total_ms']} reason={row['reason']}")
    print(f"result: {destination}")
    failed = [name for name, passed in result["checks"].items() if not passed]
    if failed:
        raise SystemExit("Failed mechanism checks: " + ", ".join(failed))


if __name__ == "__main__":
    main()
