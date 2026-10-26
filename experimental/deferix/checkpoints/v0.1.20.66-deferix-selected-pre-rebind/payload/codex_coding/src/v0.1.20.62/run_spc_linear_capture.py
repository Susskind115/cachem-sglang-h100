"""One frozen-workload diagnostic trial for offline SPC linear profiling."""

import argparse
import asyncio
from pathlib import Path
import signal
import sys

import run_spc_relax_linear as previous


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", required=True)
    parser.add_argument("--child", action="store_true")
    args = parser.parse_args()
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a new directory name")
    output = previous.BASE / args.tag

    def interrupted(signum, frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM, interrupted)
    if args.child:
        asyncio.run(previous.run_trial(output))
        return
    previous.guard.require_idle(previous.guard.resource_snapshot())
    config = previous.prepare_trial(output, "linear")
    config["launch_templates"]["spc_state_only"]["argv"][1] = str(
        previous.HERE / "launch_spc_linear_capture.py")
    config.update(diagnostic=True, scope="Capture frozen menu inputs and global selections; not plain performance")
    previous.driver.save(output / "configuration.json", config)
    command = [sys.executable, "-B", str(Path(__file__).resolve()), "--tag", args.tag, "--child"]
    previous.driver.save(output / "command.json", dict(argv=command, cwd=str(previous.ROOT)))
    try:
        with (output / "diagnostic.log").open("x") as stream:
            code = previous.guard.run_owned_child(command, stream)
        if code:
            raise RuntimeError(f"Diagnostic failed: {code}")
        snapshot = output / "rate8/spc_state_only_r1/state_plain/spc_linear_snapshots_rank0.json"
        data = previous.driver.read(snapshot)
        assert data["rows"] and data["decisions"]
        print(dict(status="complete", snapshot=str(snapshot), builds=len(data["rows"]),
                   decisions=len(data["decisions"])))
    except BaseException as error:
        previous.driver.save(output / "status.json", dict(status="failed", error=repr(error)))
        raise
    finally:
        previous.driver.save(output / "resources_after.json", previous.guard.resource_snapshot())


if __name__ == "__main__":
    main()
