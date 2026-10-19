"""Record State-only lifecycle witnesses and optionally a cold serving smoke."""

import argparse
import asyncio
import json
import re
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "main_lib/sglang/python"))
sys.path.insert(0, str(ROOT / "main_lib/sglang/test/registered/unit/mem_cache"))
for version in ("55", "57", "58", "59", "60"):
    sys.path.insert(0, str(ROOT / f"codex_coding/src/v0.1.20.{version}"))

from test_convreplay_plan_transition import coordinator, complete

OUT = ROOT / "codex_coding/results/v0.1.20.60/p2_step5_state_transition"


def record_verification():
    tests = ET.parse(OUT / "tests.xml").getroot()
    base = ET.parse(OUT / "base_known_failure.xml").getroot()
    cases = tests.findall(".//testcase")
    assert all(c.find("failure") is None and c.find("error") is None for c in cases)
    known = base.findall(".//testcase[failure]")
    assert len(known) == 1
    report = {
        "stage": "v0.1.20.60",
        "base_engine_commit": "4955731d2",
        "step": "State-only desired/inventory/pending installation and retirement",
        "tests_passed": len(cases),
        "new_lifecycle_tests_passed": sum(
            "plan_transition" in c.get("classname", "") for c in cases
        ),
        "preexisting_test_failure": known[0].get("name"),
        "preexisting_failure_reason": "Old Factor test fixture omits _state_pool; reproduced at base commit with PYTHONPATH pointing to the isolated base checkout.",
        "preexisting_lint_failure": "F821 group in _begin_selected_captures; pre-existing Factor branch, unchanged.",
        "serving_completed_requests": 130,
        "serving_validation": str(OUT / "serving_validation.json"),
        "lifecycle_witness": str(OUT / "validation.json"),
        "limits": [
            "State-only lifecycle controls DefeRix materialized State registrations; ordinary UnifiedTree-owned Mamba slots are not imported into its inventory.",
            "Factor plan-membership gating and lifecycle reconciliation remain Step6 work.",
            "CPU pool/tree tests exercise retirement under readers and capacity pressure; this serving workload did not request retirement.",
            "Kmax remains a per-batch capture capacity; excess or unreachable installs wait for another natural producer without changing planner placements or restoration depths.",
            "Single serving smoke is not a fair baseline comparison or a numerical correctness certification.",
        ],
    }
    (OUT / "verification.json").write_text(json.dumps(report, indent=2) + "\n")


def cpu_witness():
    transition, pool, events = coordinator(capacity=2)
    rows = []

    def record(label):
        rows.append(
            {
                "event": label,
                "used_slots": pool.capacity - pool.available_size(),
                "objects": [
                    {
                        "group": t.route[0],
                        "endpoint": t.route[1],
                        "phase": t.phase,
                        "cache_refs": pool.ref_counts(t.ref)[0],
                        "readers": pool.ref_counts(t.ref)[1],
                    }
                    for t in transition.entries.values()
                ],
            }
        )

    transition.update(0, {("g", 320): "prefix320"})
    old = transition.reserve(("g", 320), "prefix320", "r1")
    complete(transition, old)
    pool.acquire(old.ref)
    record("320 installed and in use")
    transition.update(1, {("g", 448): "prefix448"})
    new = transition.reserve(("g", 448), "prefix448", "r2")
    record("448 reserved; 320 remains available")
    complete(transition, new, bind=False)
    record("448 payload captured; waiting for Full-KV binding")
    transition.publish(new)
    record("448 READY; 320 rejects new readers but retains its payload")
    pool.release_reader(old.ref)
    transition.settle()
    record("last old reader released; only 448 remains")
    assert rows[2]["objects"][0]["phase"] == "ready"
    assert rows[3]["objects"][0]["phase"] == "retiring"
    assert rows[-1]["used_slots"] == 1
    report = {
        "stage": "v0.1.20.60",
        "step": "P2 step5 State-only transition",
        "trace": rows,
        "actions": events,
        "counts": transition.counts,
        "limits": [
            "CPU lifecycle witness, not an end-to-end speed measurement.",
            "Factor reconciliation and ordinary UnifiedTree-owned Mamba inventory are outside this step.",
        ],
    }
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2), flush=True)


async def serving_smoke():
    import run_e107h15_family_b_cold as baseline

    baseline.OUT = OUT / "serving"
    baseline.OUT.mkdir(parents=True, exist_ok=True)
    workload = baseline.make_workload()
    (baseline.OUT / "workload.json").write_text(json.dumps(workload, indent=2) + "\n")
    await baseline.run_point("state_only", workload)
    analyze_serving()


def analyze_serving():
    serving = OUT / "serving"
    result = json.loads((serving / "state_only/result.json").read_text())
    window = result["server_log_window"]
    log = (
        (serving / "state_only/server/server.log")
        .read_bytes()[window["start"] : window["end"]]
        .decode(errors="replace")
    )
    actions = re.findall(
        r"TP0\] ConvReplay State lifecycle action=(\w+) group=(\S+) endpoint=(\d+) owner=(\S+) slot=(\d+) generation=(\d+) entries=(\d+)",
        log,
    )
    counts = dict(Counter(row[0] for row in actions))
    assert counts.get("ready", 0) > 0
    assert counts.get("reserved") == counts.get("captured") == counts.get("ready")
    assert max(int(row[-1]) for row in actions) <= 96
    report = {
        "summary": result["summary"],
        "prefill_tokens": result["prefill_tokens"],
        "lifecycle_counts_tp0": counts,
        "events_tp0": actions,
        "retirement_observed_in_serving": counts.get("released", 0) > 0,
        "limits": [
            "One cold State-only serving smoke, not a fair three-system performance comparison.",
            "This workload retained its installed States; replacement and retirement are tested separately on the real CPU pool and tree.",
            "The first analysis incorrectly required retirement in this unchanged workload; analysis was corrected without rerunning serving.",
            "Existing output precision discrepancies remain deferred.",
        ],
    }
    (OUT / "serving_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(
        json.dumps({k: v for k, v in report.items() if k != "events_tp0"}, indent=2),
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--serving", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    cpu_witness()
    if args.analyze_only:
        analyze_serving()
        record_verification()
    elif args.serving:
        asyncio.run(serving_smoke())
