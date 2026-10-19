"""Three stages: read-only check, exclusive CPU freeze, main-agent serial GPU run."""

import argparse
import asyncio
from copy import deepcopy
import json
from pathlib import Path
import sys
from types import FunctionType

sys.dont_write_bytecode = True
import analyze_tail_reclaim_serving as analysis
import run_sequential_reclaim_serving as sequential


def build_config(output, old, jobs, offsets, verify_runtime=True):
    paths = set(old["source_hashes"]) | set(analysis.REQUIRED)
    analysis.check(all(Path(p).is_file() for p in paths), "Missing required sources: " +
                   str(sorted(p for p in paths if not Path(p).is_file())))
    sources = {p: analysis.sha(Path(p)) for p in sorted(paths)}
    changes = analysis.source_changes(old, sources)
    if verify_runtime:
        analysis.runtime_interface()
    engine = analysis.tree.engine_record()
    analysis.engine_guard(old, engine)
    pairs = analysis.analyze_history(old, jobs, offsets)
    return dict({k: deepcopy(old[k]) for k in analysis.tree.MATCHED_KEYS}, **engine,
        name=output.name, ports=analysis.PORTS, methods=analysis.methods(old),
        selected_arms=list(analysis.ARMS), serial_order=list(analysis.ARMS),
        launch_templates={a: analysis.expected_template(old, sources, a) for a in analysis.ARMS},
        source_hashes=sources, source_exceptions=list(analysis.EXCEPTIONS), required_sources=list(analysis.REQUIRED),
        engine_exceptions=list(analysis.ENGINE_FILES), historical_sources_changed=changes,
        historical_reference=str(analysis.HISTORICAL),
        historical_contract_sha256=analysis.sha(analysis.HISTORICAL / "configuration.json"),
        historical_evidence_sha256=analysis.historical_evidence(old, pairs),
        lane_timeout_seconds=analysis.cold.LANE_TIMEOUT_SECONDS)


# Bind the proven prepare/run driver to this contract, leaving historical globals intact.
_bindings = dict(sequential.__dict__, analysis=analysis, build_config=build_config)
fresh_run = FunctionType(sequential.fresh_run.__code__, _bindings)
_bindings["fresh_run"] = fresh_run
prepare = FunctionType(sequential.prepare.__code__, _bindings, argdefs=sequential.prepare.__defaults__)
run_pair = FunctionType(sequential.run_pair.__code__, _bindings)


async def main(args):
    output, config, jobs, offsets = prepare(args, write=not args.check_contract)
    if not args.run_prepared:
        pairs = analysis.analyze_history(analysis.baseline_contract()[0], jobs, offsets)
        print(json.dumps(dict(status="checked" if args.check_contract else "prepared", output=str(output),
            serial_order=list(analysis.ARMS), ports=analysis.PORTS, gpu_launched=False,
            historical_mean_ttft_ms={r["comparison_key"]: r["metrics"]["ttft_ms"]["mean"] for r, _ in pairs},
            historical_sources_changed=config["historical_sources_changed"])), flush=True)
        return
    await run_pair(output, config, jobs, offsets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=analysis.BASE.name)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-contract", action="store_true", help="Read-only CPU check; no GPU probing")
    mode.add_argument("--prepare-only", action="store_true", help="Exclusive CPU freeze; refuse overwrite")
    mode.add_argument("--run-prepared", action="store_true", help="Main agent only: whole then tail on GPUs4567")
    args = parser.parse_args()
    try:
        asyncio.run(main(args))
    except analysis.ERRORS as error:
        print(json.dumps(dict(status="blocked", error=str(error),
            gpu_launched=False if not args.run_prepared else None)), file=sys.stderr)
        sys.exit(1)
