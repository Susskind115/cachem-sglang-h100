"""Preserve the adopted tail8 defaults and companion sources without a repo commit."""

import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
SOURCE = RESULTS / "whole_tail_stability_r1/configuration.json"
OUTPUT = RESULTS / "tail8_default_adoption"
CHANGED = {
    "tree_factor_cache.py", "launch_reclaim_strategy_confirmation.py",
    "test_tree_factor_cache.py", "test_tree_factor_tail_reclaim.py",
    "test_tail_reclaim_headroom.py", "test_sequential_tree_reclaim.py",
    "test_whole_common_fastpath.py",
}


def save(path, value):
    with path.open("x") as stream:
        json.dump(value, stream, indent=2)
        stream.write("\n")


def main():
    old = json.loads(SOURCE.read_text())
    changed_paths = {str(HERE/name) for name in CHANGED}
    paths = set(old["source_hashes"]) | changed_paths | {str(Path(__file__).resolve()), str(HERE / "test_tail8_default.py")}
    data = {path:Path(path).read_bytes() for path in sorted(paths)}
    hashes = {path:hashlib.sha256(payload).hexdigest() for path,payload in data.items()}
    changed = {path:dict(before=digest, after=hashes[path])
               for path,digest in old["source_hashes"].items() if hashes[path] != digest}
    assert set(changed) == changed_paths & old["source_hashes"].keys(), changed
    tree = ast.parse((HERE / "tree_factor_cache.py").read_text())
    cls = next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name == "TreeFullFactorCache")
    init = next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name == "__init__")
    defaults = dict(zip([a.arg for a in init.args.kwonlyargs], init.args.kw_defaults))
    assert ast.literal_eval(defaults["tail_reclaim"]) is True
    assert ast.literal_eval(defaults["tail_reclaim_headroom_pages"]) == 8
    from launch_reclaim_strategy_confirmation import parse_experiment
    assert parse_experiment([]) == ("tail8", [])
    engine = ROOT / "main_lib/sglang"
    head = subprocess.check_output(["git","rev-parse","HEAD"],cwd=engine,text=True).strip()
    assert head == old["engine_head"]
    assert not subprocess.check_output(["git","status","--porcelain"],cwd=engine,text=True)
    OUTPUT.mkdir(parents=True,exist_ok=False)
    (OUTPUT / "source_snapshots").mkdir()
    manifest = {}
    for path,payload in data.items():
        relative = "source_snapshots/"+hashes[path]
        target = OUTPUT / relative
        if not target.exists():
            target.write_bytes(payload)
        manifest[path] = dict(sha256=hashes[path],snapshot=relative)
    save(OUTPUT/"source_manifest.json",manifest)
    save(OUTPUT/"acceptance.json",dict(status="adopted_by_user",engine_commit=head,
        default=dict(reclaim_selection="sequential",tail_reclaim=True,tail_reclaim_headroom_pages=8),
        launcher_default="tail8",explicit_controls=["whole","tail0","tail8"],
        prior_measurement=str(SOURCE.parent),prior_configuration_sha256=hashlib.sha256(SOURCE.read_bytes()).hexdigest(),
        changed_sources=changed,source_count=len(manifest),
        additional_sources={p:hashes[p] for p in paths-old["source_hashes"].keys()},
        tests=dict(passed=77,cwd=str(HERE),
            command="CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 /home/wuhang/miniconda3/envs/cachem/bin/python -m unittest test_tail8_default test_tree_factor_cache test_tree_factor_tail_reclaim test_tail_reclaim_headroom test_headroom_allocation_sequence test_sequential_tree_reclaim test_whole_common_fastpath",
            initial_failure="One legacy whole-reclaim test called reclaim_record without selection; its constructor now explicitly selects whole mode. All77 tests then passed."),
        behavior_change="Default policy selection only; explicit whole/tail0/tail8 algorithms unchanged",
        new_gpu_measurements=False,precision_certified=False,engine_changed=False,
        documentation_repository_committed=False,formal_archival_performed=False))
    print(OUTPUT)


if __name__ == "__main__":
    main()
