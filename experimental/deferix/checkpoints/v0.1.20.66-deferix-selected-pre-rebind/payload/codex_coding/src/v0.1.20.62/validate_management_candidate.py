"""Exact hash parity on real inputs and existing CPU tree ownership contracts."""

import argparse
import ast
import hashlib
import json
import os
from pathlib import Path
import statistics
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"


def main(args):
    from factor_management_candidate import fast_identity, install

    output = RESULTS / args.tag
    output.mkdir(exist_ok=False)
    source = ROOT / "main_lib/sglang/python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py"
    module = ast.parse(source.read_text())
    function = next(node for node in module.body if isinstance(node, ast.FunctionDef)
                    and node.name == "_token_prefix_identity")
    namespace = {"hashlib": hashlib}
    exec(compile(ast.Module(body=[function], type_ignores=[]), str(source), "exec"), namespace)
    original = namespace["_token_prefix_identity"]
    config = json.loads((RESULTS / "custom_ar32_serving_acceptance_r1/configuration.json").read_text())
    workload = Path(config["input"])
    assert hashlib.sha256(workload.read_bytes()).hexdigest() == config["input_sha256"]
    jobs = json.loads(workload.read_text())["jobs"]
    inputs = [tuple(job["tokens"]) for job in jobs]
    for tokens in inputs:
        for stop in (0, 1, 16, 64, len(tokens)//2, len(tokens)):
            selected = tokens[:stop]
            assert original(selected) == fast_identity(original, selected)
    functions = {"baseline": original, "candidate": lambda tokens: fast_identity(original, tokens)}
    for fn in functions.values():
        for tokens in inputs:
            fn(tokens)
    timings = {name: [] for name in functions}
    for repeat in range(3):
        order = ("baseline", "candidate") if repeat % 2 == 0 else ("candidate", "baseline")
        results = {}
        for name in order:
            started = time.perf_counter_ns()
            results[name] = [functions[name](tokens) for tokens in inputs]
            timings[name].append((time.perf_counter_ns()-started)/1e6)
        assert results["baseline"] == results["candidate"]
    contracts = None
    if args.contracts:
        assert os.environ.get("CUDA_VISIBLE_DEVICES") == "", "CPU contracts require hidden GPUs"
        import pytest

        class ActivateCandidate:
            def pytest_collection_finish(self, session):
                import tree_factor_cache
                import full_factor_paged_cache

                install(None)

        contracts = pytest.main(["-q", str(HERE / "test_tree_factor_cache.py"),
                                 str(HERE / "test_tree_factor_tail_reclaim.py")], plugins=[ActivateCandidate()])
        assert contracts == 0
    medians = {name: statistics.median(values) for name, values in timings.items()}
    result = dict(status="passed", input=str(workload), input_sha256=config["input_sha256"],
        tested_prefixes=len(inputs)*6, requests=len(inputs), real_token_count=sum(map(len, inputs)),
        timings_ms=timings, median_ms=medians, speedup=medians["baseline"]/medians["candidate"],
        cpu_tree_contracts_exit_code=contracts, source=str(source),
        source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),
        candidate_sha256=hashlib.sha256((HERE / "factor_management_candidate.py").read_bytes()).hexdigest(),
        limits="Hash microbenchmark only, not TTFT. CPU tree tests do not certify GPU arithmetic.")
    (output / "validation.json").write_text(json.dumps(result, indent=2)+"\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="management_hash_validation_r1")
    parser.add_argument("--contracts", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a directory name")
    main(args)
