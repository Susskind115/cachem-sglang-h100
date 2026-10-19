"""Final source and TP-plan consistency audit for the fixed experiment."""

import hashlib
import json
from pathlib import Path

from analyze_prefill_admission import previous
import run_quality_full_baseline as runner


def main():
    base = runner.BASE
    config = json.loads((base / "configuration.json").read_text())
    assert runner.contract() == config, "Code/configuration changed during the experiment"
    original = runner.load_jobs()
    control = runner.control_job(original)
    assert all(r["tokens"][0] != control["tokens"][0] for r in original)
    rows = []
    for point in runner.schedule():
        lane = base / f"rate{point['rate']}" / f"{point['method']}_r{point['round']}" / "state_plain"
        summary, requests, events = previous.analyze_host(lane)
        launch = json.loads((lane / "server/launch.json").read_text())
        assert launch["head"] == config["receipt"]["sglang_head"]
        assert hashlib.sha256(launch["diff"].encode()).hexdigest() == config["receipt"]["sglang_tracked_diff_sha256"]
        assert requests[0]["cached_tokens"] == 0
        ranks = [json.loads((lane / f"memory_rank{i}_stop.json").read_text()) for i in range(4)]
        for key in ("planned_states_per_family", "occupied_state_slots", "peak_state_slots", "budget_accounting"):
            assert all(r[key] == ranks[0][key] for r in ranks), (lane, key)
        if point["method"] == "full_factor":
            assert summary["async"]["tp_versions_and_layouts_match"]
            for key in ("captured_tokens", "restored_requests", "replay_tokens", "published", "evicted", "used_tokens"):
                assert all(r["full_factor"][key] == ranks[0]["full_factor"][key] for r in ranks), (lane, key)
        rows.append(dict(point, first_request_cached_tokens=0,
                         ranks_agree=True, async_plans=summary.get("async"),
                         source_unchanged=True))
    result = dict(validated=True, runs=len(rows), rows=rows,
                  limits="Checks metadata and planner agreement; not State tensor or output numerical certification.")
    (base / "final_audit.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(dict(validated=True, runs=len(rows)), indent=2))


if __name__ == "__main__":
    main()
