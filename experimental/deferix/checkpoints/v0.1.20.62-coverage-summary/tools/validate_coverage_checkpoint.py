"""Validate packaged tools/import entrypoints and seal a checkpoint receipt."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

ROOT=Path(__file__).resolve().parents[3]
CHECKPOINT=ROOT/"main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-coverage-summary"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def call(command,env=None,timeout=60):
    result=subprocess.run(command,cwd=ROOT,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,
                          text=True,timeout=timeout,check=False)
    if result.returncode:
        raise RuntimeError(result.stdout)
    return dict(command=command,exit_code=result.returncode,output=result.stdout)


def main(args):
    checkpoint=args.checkpoint.resolve()
    manifest=json.loads((checkpoint/"manifest.json").read_text())
    tool=checkpoint/"tools/restore_deferix_checkpoint.py"
    prefix=[sys.executable,"-B",str(tool),"--checkpoint",str(checkpoint),"--workspace",str(ROOT)]
    before={name:sha(Path(name)) for name in json.loads((ROOT/"codex_coding/results/v0.1.20.62/accepted_coverage_exact_replay_r1/contract.json").read_text())["historical_manifest"]}
    verify=call([*prefix,"--verify"])
    backup=ROOT/"codex_coding/results/v0.1.20.62/coverage_checkpoint_validation_dryrun_backup"
    assert not backup.exists()
    dry=call([*prefix,"--restore","--dry-run","--backup",str(backup)])
    assert not backup.exists()
    env=dict(os.environ,CUDA_VISIBLE_DEVICES="",PYTHONDONTWRITEBYTECODE="1")
    runner=call([sys.executable,"-B",str(checkpoint/"payload"/manifest["benchmark_entrypoint"]),"--help"],env)
    launch=json.loads((checkpoint/"launch.json").read_text())
    launch_env={**env,**launch["environment"],"CUDA_VISIBLE_DEVICES":""}
    # Only --help reaches argparse; no model/service is started.
    server=call([sys.executable,"-B",str(checkpoint/"payload"/manifest["entrypoint"]),"--help"],launch_env)
    tests=call([sys.executable,"-B","-m","pytest","-q","-p","no:cacheprovider",
                str(checkpoint/"tools/test_restore_deferix_checkpoint.py")],env)
    after={name:sha(Path(name)) for name in before}
    assert before==after
    result=dict(status="passed",verify=json.loads(verify["output"]),
        restore_dry_run=json.loads(dry["output"]),runner_import_help=runner,
        server_import_help=dict(command=server["command"],exit_code=server["exit_code"],
                                output_sha256=hashlib.sha256(server["output"].encode()).hexdigest()),
        restore_tool_tests=tests,active_workspace_unchanged=True,
        active_workspace_sha256=after,backup_created=False,gpu_experiments_run=False)
    if args.seal:
        relative=checkpoint.relative_to(ROOT/"main_lib/sglang")
        assert not subprocess.check_output(["git","ls-files","--",str(relative)],cwd=ROOT/"main_lib/sglang")
        receipt=checkpoint/"validation.json"
        receipt.write_text(json.dumps(result,indent=2)+"\n")
        manifest["ancillary_sha256"]["validation.json"]=sha(receipt)
        (checkpoint/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
        call([*prefix,"--verify"])
    print(json.dumps(dict(status="passed",payload_files=len(manifest["payload_sha256"]),
        ancillary_files=len(manifest["ancillary_sha256"]),tests=tests["output"],
        sealed=args.seal,workspace_unchanged=True),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    packaged="checkpoints" in Path(__file__).resolve().parts
    parser.add_argument("--checkpoint",type=Path,
                        default=Path(__file__).resolve().parents[1] if packaged else CHECKPOINT)
    parser.add_argument("--workspace",type=Path)
    parser.add_argument("--seal",action="store_true")
    args=parser.parse_args()
    if packaged and args.workspace is None:
        parser.error("Packaged validator requires --workspace")
    ROOT=(args.workspace or ROOT).resolve()
    main(args)
