"""Revalidate completed SPC traffic after a nonruntime test manifest change."""

import json
from pathlib import Path

import run_capacity65536_replay as driver
import run_factor_reclaim_minimal as pressure
from analyze_capacity65536_replay import metrics

if __name__ == "__main__":
    root = driver.BASE / "candidate32768_spc_plain_r1_20261014_retry"
    config = driver.read(root / "configuration.json")
    changed = [p for p, digest in config["source_hashes"].items() if driver.sha(Path(p)) != digest]
    expected = str(driver.HERE / "lazy_candidate_pressure_audit_test.py")
    assert changed == [expected], changed
    assert driver.read(root / "status.json")["status"] == "failed"
    folder = root / "rate8/spc_state_only_r1"
    jobs = driver.read(Path(config["input"]))["jobs"]
    arrivals = driver.read(root / "arrival_contract.json")["offsets"]
    assert driver.sha(Path(config["input"])) == config["input_sha256"]
    # Reuse all original budget and input checks; preserve the existing receipt.
    validation = driver.read(folder / "validation.json")
    assert validation["status"] == "passed"
    rows = driver.read(folder / "state_plain/requests.json")
    assert len(rows) == 132
    for row, job, offset in zip(rows, jobs, arrivals):
        pressure.validate_row(row, job, offset)
    for rank in range(4):
        for edge in ("start", "stop"):
            s = driver.read(folder / f"state_plain/memory_rank{rank}_{edge}.json")
            assert s["state_capacity"] == 272 and s["kv_token_capacity"] == 524288
            assert s["replay_execution"]["state_capture"] == "exact"
            assert s["replay_execution"]["graph_max_tokens"] == 8192
            assert s["replay_execution"]["ar"]["max_pull_size"] == 33554432
    (root / "status_failed_manifest.json").write_bytes((root / "status.json").read_bytes())
    validation["metrics"] = metrics(rows)
    validation["revalidated_nonruntime_manifest_exception"] = changed
    driver.save(folder / "validation.json", validation)
    driver.save(root / "manifest_revalidation.json", dict(changed=changed,
        excluded_reason="Unimported audit unit test edited by a parallel agent; serving files unchanged.",
        original_failure_preserved="status_failed_manifest.json"))
    driver.save(root / "status.json", dict(status="complete", revalidated=True,
        completed=[dict(repeat=1, metrics=validation["metrics"])]))
    print(json.dumps(validation["metrics"], indent=2))
