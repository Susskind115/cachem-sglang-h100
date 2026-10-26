"""Three fresh-process ordinary serving runs with a frozen execution contract."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
HERE = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save(path, value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def main(tag):
    base = RESULTS / tag
    base.mkdir(exist_ok=False)
    previous = json.loads((RESULTS / "custom_ar32_serving_acceptance_r1/configuration.json").read_text())
    sources = {path:digest(path) for path in previous["sources"]}
    assert sources == previous["sources"], "Serving source changed since accepted configuration"
    sources[str(Path(__file__).resolve())] = digest(__file__)
    input_path = Path(previous["input"])
    assert digest(input_path) == previous["input_sha256"]
    round_dirs = [RESULTS / f"{tag}_round{i}" for i in (1,2,3)]
    assert not any(folder.exists() for folder in round_dirs)
    commands = [[sys.executable,"-B",str(HERE / "run_custom_ar32_serving_acceptance.py"),
                 "--tag",folder.name] for folder in round_dirs]
    save(base / "configuration.json",dict(model=previous["model"],tp=4,gpus=[4,5,6,7],rate=8,
        rounds=3,requests_per_round=132,output_tokens=1,arrival_seed=25402,server_seed=42,
        state_capacity=16,factor_tokens=32768,kv_tokens=524288,chunk_tokens=8192,
        warmup="nine execution shapes then flush cache; cold planner and cache each fresh server",
        input=str(input_path),input_sha256=digest(input_path),source_hashes=sources,
        round_dirs=list(map(str,round_dirs)),commands=commands,engine=previous["engine"],
        acceptance_reference=str(RESULTS / "custom_ar32_serving_acceptance_r1"),
        scope="Three complete online runs of current defaults; no snapshot replay, profiling, or source changes"))
    env = dict(os.environ,CUDA_VISIBLE_DEVICES="4,5,6,7",PYTHONDONTWRITEBYTECODE="1")
    for index,(folder,command) in enumerate(zip(round_dirs,commands),1):
        assert all(digest(path) == expected for path,expected in sources.items()), "Source drift"
        print(f"BEGIN round{index}",flush=True)
        with (base / f"round{index}.log").open("x") as log:
            process = subprocess.Popen(command,env=env,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                                       start_new_session=True)
            try:
                code = process.wait(timeout=2000)
            except BaseException:
                os.killpg(process.pid,signal.SIGTERM)
                try:
                    process.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid,signal.SIGKILL)
                    process.wait()
                raise
        if code:
            save(base / f"round{index}_failure.json",dict(returncode=code,log=f"round{index}.log"))
            raise RuntimeError(f"Round{index} failed; preserve raw evidence and inspect its log")
        result = json.loads((folder / "analysis/summary.json").read_text())
        assert result["status"] == "passed"
        assert all(result["runtime_snapshots"][f"rank{rank}_stop"]["shared_storage"]["ownership"]["reader_refs"] == 0 for rank in range(4))
        print(json.dumps(dict(round=index,metrics=result["current"])),flush=True)
    assert all(digest(path) == expected for path,expected in sources.items()), "Source drift"
    save(base / "completed.json",dict(rounds=3,requests=396,status="completed"))


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="custom_ar32_ttft_r1")
    args=parser.parse_args()
    if Path(args.tag).name!=args.tag or args.tag in (".",".."):
        raise ValueError("Invalid tag")
    main(args.tag)
