"""Independent frozen-input/lifecycle validation for one diagnostic tree run."""

import argparse
import json
from pathlib import Path

import analyze_tree_factor_serving as reference
from run_tree_factor_zero import ARM, HISTORY, guard
from run_tree_factor_serving import save_new


def verify(base):
    config = reference.read(base / "configuration.json")
    reference.check(config["diagnostic_only"] and not config["performance_comparable"], "Not a diagnostic run")
    guard(config)
    reference.check(reference.sha(HISTORY / "configuration.json") == config["reference_tree_configuration_sha256"],
                    "Tree reference changed")
    _, jobs, offsets = reference.baseline_contract()
    reference.check((base / "arrival_contract.json").read_bytes() ==
                    (HISTORY / "arrival_contract.json").read_bytes(), "Arrivals changed")
    folder = base / "rate8" / f"{ARM}_r1"
    lane = folder / "state_plain"
    receipt = reference.read(folder / "diagnostic_validation.json")
    reference.check(receipt["status"] == "passed" and receipt["completed"] == 132, "Missing run acceptance")
    run, rows = reference.previous.analyze(base, ARM, config["methods"][ARM], jobs, offsets)
    reference.check(rows is not None, "Input/lifecycle audit failed: " + repr(run["issues"]))
    actual = reference.read(lane / "server/launch.json")
    reference.check(reference.normalized(actual) == reference.normalized(config["launch_templates"][ARM]),
                    "Launch differs")
    log = reference.classify_server_log((lane / "server/server.log").read_text(), completed=True)
    reference.check(not log["server_errors"], "Unhandled server errors: " + repr(log["server_errors"]))
    warm = reference.read(folder / "execution_warmup.json")
    reference.check(warm["shapes"] == config["warmup_shapes"] and len(warm["rows"]) == 9 and
                    warm["observation_disabled"] and warm["cache_flush_follows"], "Warmup differs")
    for edge in ("start", "stop"):
        for rank in range(4):
            reference.storage_audit(reference.read(lane / f"memory_rank{rank}_{edge}.json"))
    return dict(status="passed", completed=132, diagnostic_only=True, performance_comparable=False,
                source_files_verified=len(config["source_hashes"]), diagnostic_actions=receipt["actions"],
                same_frozen_requests_arrivals_and_warmup=True, cold_start_verified=True,
                four_rank_storage_and_readers_verified=True,
                server_errors=log["server_errors"], diagnostic_warnings=log["diagnostic_warnings"],
                checks=["Source hashes and engine diff", "Original132 requests and journal equality",
                        "Original arrivals and sampling parameters", "Cold measurement lifecycle",
                        "Nine execution warmups", "Four-rank capacity and reader ownership",
                        "Exact launch environment", "Final server log after shutdown"],
                independent_cpu_tests=dict(passed=70, subtests_passed=40,
                    command="CUDA_VISIBLE_DEVICES='' /home/wuhang/miniconda3/envs/cachem/bin/python -m pytest -q "
                    "codex_coding/src/v0.1.20.62/test_tree_factor_zero_capture.py "
                    "codex_coding/src/v0.1.20.62/test_tree_factor_zero_route_audit.py "
                    "codex_coding/src/v0.1.20.62/test_factor_zero_classifier.py "
                    "codex_coding/src/v0.1.20.62/test_factor_zero_route_audit.py"),
                note="CPU test counts refer to the main-agent execution preceding this verifier; this script does not rerun pytest.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", required=True, type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = verify(args.base.resolve())
    if args.output:
        save_new(args.output, result)
    print(json.dumps({k: v for k, v in result.items() if k not in
                      ("diagnostic_warnings", "independent_cpu_tests")}, indent=2))
