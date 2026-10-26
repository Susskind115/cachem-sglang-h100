"""Three interleaved ordinary comparisons of scoped valuation reuse."""

import argparse
import hashlib
import json
from pathlib import Path
import shlex
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
RESULTS=ROOT/"codex_coding/results/v0.1.20.62"


def save(path,value):
    path.write_text(json.dumps(value,indent=2)+"\n")


def main(args):
    output=RESULTS/args.tag
    trials=[]
    counts=dict(off=0,on=0)
    for mode in ("off","on","on","off","off","on"):
        counts[mode]+=1
        folder=RESULTS/f"{args.tag}_{mode}{counts[mode]}"
        if folder.exists():
            raise FileExistsError(folder)
        command=[sys.executable,"-B",str(HERE/"run_focused_tail.py"),
            "--tree-facts","on","--coverage-summary","on","--record-facts-cache","off",
            "--reclaim-group-reuse",mode,"--no-observer","--tag",folder.name]
        trials.append(dict(mode=mode,round=counts[mode],folder=str(folder),command=command,shell=shlex.join(command)))
    output.mkdir(exist_ok=False)
    sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in
        (Path(__file__),HERE/"factor_reclaim_value.py",HERE/"reclaim_group_reuse.py",
         HERE/"reclaim_group_reuse_install.py",HERE/"launch_factor_management.py",HERE/"run_focused_tail.py")}
    save(output/"contract.json",dict(trials=trials,sources=sources,
        scope="First-stage within-prepare READY/group cost-row reuse; full tree/record validation and candidate sequence retained",
        controls="Frozen ToolMind132,8req/s,Qwen3.5-35B-A3B TP4 GPUs4-7,State16+Factor32768 KV524288,seeds25402/42,nine warmups+coldflush,AR32/6K+8K",
        ordinary=True,stopping="Three pairs; no default adoption unless correctness and online evidence support it"))
    done=[]
    for trial in trials:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in sources.items())
        label=f"{trial['mode']}{trial['round']}"
        print("Starting "+label,flush=True)
        with (output/f"{label}.log").open("w") as log:
            run=subprocess.run(trial["command"],cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
        if run.returncode:
            save(output/"status.json",dict(status="failed",failed=label,done=done))
            raise RuntimeError(f"Failed {label}")
        valid=json.loads((Path(trial["folder"])/"validation.json").read_text())
        assert valid["status"]=="passed" and not valid["diagnostic"]
        done.append(dict(label=label,metrics=valid["metrics"]))
        save(output/"status.json",dict(status="running",done=done))
        print(f"Completed {label}: mean TTFT {valid['metrics']['ttft_ms']['mean']:.3f}ms",flush=True)
    assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest()==h for p,h in sources.items())
    save(output/"status.json",dict(status="complete",done=done))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="reclaim_group_reuse_r1")
    args=parser.parse_args()
    if Path(args.tag).name!=args.tag or args.tag in (".",".."):
        parser.error("fresh single tag required")
    main(args)
