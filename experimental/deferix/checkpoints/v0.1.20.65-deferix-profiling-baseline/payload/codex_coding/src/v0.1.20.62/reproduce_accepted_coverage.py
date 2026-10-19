"""Temporarily restore exact recorded sources, replay three runs, restore workspace."""

import argparse
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import platform
import shlex
import signal
import subprocess
import sys

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
ENGINE=ROOT/"main_lib/sglang"
BASE=ROOT/"codex_coding/results/v0.1.20.62"
HISTORY=BASE/"coverage_summary_plain_r1_candidate1"
REPLACEABLE={"factor_reclaim_value.py","run_focused_tail.py","focused_tail_observer.py",
             "launch_factor_management.py","factor_management_observer.py","tree_factor_facts.py"}


def sha_bytes(data):
    return hashlib.sha256(data).hexdigest()


def sha(path):
    return sha_bytes(path.read_bytes())


def read(path):
    return json.loads(path.read_text())


def save(path,value):
    path.write_text(json.dumps(value,indent=2)+"\n")


def replace_verified(path,expected,replacement):
    """Mechanical byte restoration, refusing concurrent edits."""
    if sha(path)!=expected:
        raise RuntimeError(f"Concurrent source change preserved: {path}")
    temporary=path.with_name(path.name+".historical-replay-tmp")
    with temporary.open("xb") as stream:
        stream.write(replacement)
    os.chmod(temporary,path.stat().st_mode)
    os.replace(temporary,path)


def restore_workspace(output):
    contract=read(output/"contract.json")
    restored,conflicts=[],[]
    for item in contract["replacements"]:
        path=Path(item["path"])
        current=sha(path)
        original=(output/"current_sources"/path.name).read_bytes()
        assert sha_bytes(original)==item["current_sha256"]
        if current==item["current_sha256"]:
            restored.append(str(path))
        elif current==item["historical_sha256"]:
            replace_verified(path,current,original)
            assert sha(path)==item["current_sha256"]
            restored.append(str(path))
        else:
            conflicts.append(str(path))
    receipt=dict(restored=restored,conflicts=conflicts,all_restored=not conflicts)
    save(output/"workspace_restoration.json",receipt)
    if conflicts:
        raise RuntimeError(f"Unexpected edits preserved; use backup to reconcile: {conflicts}")
    return receipt


def check_manifest(manifest):
    failures=[path for path,expected in manifest.items() if sha(Path(path))!=expected]
    if failures:
        raise RuntimeError(f"Historical manifest mismatch: {failures}")


def run_child(command, log):
    process=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT,
                             start_new_session=True)
    try:
        return process.wait()
    except BaseException:
        import psutil

        try:
            parent=psutil.Process(process.pid)
            owned=[*parent.children(recursive=True),parent]
        except psutil.NoSuchProcess:
            owned=[]
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
        try:
            process.wait(timeout=30)
        except subprocess.TimeoutExpired:
            pass
        for item in owned:
            try:
                item.terminate()
            except psutil.NoSuchProcess:
                pass
        _,alive=psutil.wait_procs(owned,timeout=10)
        for item in alive:
            try:
                item.kill()
            except psutil.NoSuchProcess:
                pass
        psutil.wait_procs(alive,timeout=10)
        process.wait()
        raise


def main(args):
    output=BASE/args.tag
    if args.restore_only:
        print(json.dumps(restore_workspace(output)))
        return
    historic=read(HISTORY/"configuration.json")
    for i in (2,3):
        other=read(BASE/f"coverage_summary_plain_r1_candidate{i}/configuration.json")
        assert historic==other, "Historical candidate configurations differ"
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ENGINE,text=True).strip()
    assert head==historic["engine"]["head"]
    assert not subprocess.check_output(["git","status","--porcelain"],cwd=ENGINE)
    replacements=[]
    for name,expected in historic["sources"].items():
        path=Path(name)
        actual=sha(path)
        if actual==expected:
            continue
        assert path.parent==HERE and path.name in REPLACEABLE, f"Unexpected source drift: {path}"
        frozen=HISTORY/"diagnostic_sources"/path.name
        assert sha(frozen)==expected
        replacements.append(dict(path=str(path),current_sha256=actual,historical_sha256=expected,
                                 historical_source=str(frozen)))
    assert len(replacements)==6, "Review the exact replacement set before running"
    trials=[]
    for i in (1,2,3):
        folder=BASE/f"{args.tag}_round{i}"
        if folder.exists():
            raise FileExistsError(folder)
        command=[sys.executable,"-B",str(HERE/"run_focused_tail.py"),"--management","--no-observer",
                 "--tree-facts","on","--coverage-summary","on","--tag",folder.name]
        trials.append(dict(round=i,folder=str(folder),command=command,shell=shlex.join(command)))
    for key in os.environ:
        if key.startswith(("DEFERIX_TP_","DEFERIX_FOCUSED_TAIL_","DEFERIX_CPU_","DEFERIX_FACTOR_MANAGEMENT_")):
            raise RuntimeError(f"Unexpected diagnostic environment: {key}")
    output.mkdir(exist_ok=False)
    (output/"current_sources").mkdir()
    (output/"historical_sources").mkdir()
    for item in replacements:
        path=Path(item["path"])
        data=path.read_bytes()
        assert sha_bytes(data)==item["current_sha256"]
        (output/"current_sources"/path.name).write_bytes(data)
        (output/"historical_sources"/path.name).write_bytes(Path(item["historical_source"]).read_bytes())
    packages={}
    for name in ("torch","triton","transformers","sglang","sgl-kernel","flashinfer-python"):
        try:
            packages[name]=importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name]=None
    save(output/"contract.json",dict(history=str(HISTORY),historical_manifest=historic["sources"],
        history_configuration_sha256=sha(HISTORY/"configuration.json"),engine_head=head,
        replacements=replacements,trials=trials,python=sys.executable,python_version=platform.python_version(),
        kernel=platform.release(),packages=packages,runner_sha256=sha(Path(__file__)),
        scope="Exact recorded source replay only, no integration/optimization/commit",
        end="Three ordinary132-request runs then restore all six current files",
        limits=["All147 recorded sources/inputs are verified; transitive installed binaries and model-weight identity were not historically exhaustively captured.",
                "No CPU-frequency/affinity probes or policy changes. Historical performance is a reference, not an enforced target."]))
    completed=[]
    try:
        for item in replacements:
            replace_verified(Path(item["path"]),item["current_sha256"],Path(item["historical_source"]).read_bytes())
        check_manifest(historic["sources"])
        save(output/"historical_activation.json",dict(status="verified",entries=len(historic["sources"]),
            replacements=len(replacements),engine_head=head))
        for trial in trials:
            check_manifest(historic["sources"])
            print(f"Starting historical round{trial['round']}",flush=True)
            with (output/f"round{trial['round']}.log").open("w") as log:
                code=run_child(trial["command"],log)
            if code:
                save(output/"status.json",dict(status="failed",round=trial["round"],completed=completed))
                raise RuntimeError(f"Historical replay failed: {trial['folder']}")
            folder=Path(trial["folder"])
            config=read(folder/"configuration.json")
            assert config==historic, "Restored replay configuration differs from historical configuration"
            assert read(folder/"arrival_contract.json")==read(HISTORY/"arrival_contract.json")
            validation=read(folder/"validation.json")
            assert validation["status"]=="passed" and not validation["diagnostic"]
            check_manifest(historic["sources"])
            completed.append(dict(round=trial["round"],metrics=validation["metrics"]))
            save(output/"status.json",dict(status="running",completed=completed))
            print(f"Completed historical round{trial['round']}: TTFT {validation['metrics']['ttft_ms']['mean']:.3f}ms",flush=True)
        save(output/"status.json",dict(status="complete",completed=completed))
    finally:
        receipt=restore_workspace(output)
        print(f"Restored {len(receipt['restored'])} current source files",flush=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag",default="accepted_coverage_exact_replay_r1")
    parser.add_argument("--restore-only",action="store_true")
    args=parser.parse_args()
    if Path(args.tag).name!=args.tag or args.tag in (".",".."):
        parser.error("single output tag required")
    def interrupted(signum,frame):
        raise KeyboardInterrupt(f"signal {signum}")

    signal.signal(signal.SIGTERM,interrupted)
    main(args)
