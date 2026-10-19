"""Freeze and run the predefined six serial same-source lanes."""

import argparse
import asyncio
import json
import sys
from types import FunctionType

sys.dont_write_bytecode = True
import analyze_reclaim_strategy_confirmation as analysis
import run_tail_headroom_serving as headroom
import run_sequential_reclaim_serving as sequential


_build_globals = dict(headroom.__dict__, analysis=analysis)
_build = FunctionType(headroom.build_config.__code__, _build_globals, argdefs=headroom.build_config.__defaults__)


def build_config(output, old, jobs, offsets):
    result = _build(output, old, jobs, offsets)
    result["decision_contract"] = analysis.DECISION
    return result


_bindings = dict(sequential.__dict__, analysis=analysis, build_config=build_config)
fresh_run = FunctionType(sequential.fresh_run.__code__, _bindings)
_bindings["fresh_run"] = fresh_run
prepare = FunctionType(sequential.prepare.__code__, _bindings, argdefs=sequential.prepare.__defaults__)
run_pair = FunctionType(sequential.run_pair.__code__, _bindings)


async def main(args):
    output, config, jobs, offsets = prepare(args, write=not args.check_contract)
    if not args.run_prepared:
        print(json.dumps(dict(status="checked" if args.check_contract else "prepared", output=str(output),
              lanes=list(analysis.ARMS), ports=analysis.PORTS, decision=config["decision_contract"], gpu_launched=False)))
        return
    await run_pair(output, config, jobs, offsets)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default=analysis.BASE.name)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--check-contract", action="store_true")
    mode.add_argument("--prepare-only", action="store_true")
    mode.add_argument("--run-prepared", action="store_true")
    args = parser.parse_args()
    try:
        asyncio.run(main(args))
    except analysis.ERRORS as error:
        import traceback
        traceback.print_exc()
        print(json.dumps(dict(status="blocked", error=str(error))), file=sys.stderr)
        sys.exit(1)
