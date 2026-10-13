"""Build a source-preserving accepted checkpoint without changing active code."""

import argparse
import ast
import hashlib
import json
from pathlib import Path
import subprocess

ROOT=Path(__file__).resolve().parents[3]
ENGINE=ROOT/"main_lib/sglang"
BASE=ROOT/"codex_coding/results/v0.1.20.62"
HISTORY=BASE/"coverage_summary_plain_r1_candidate1"
REPLAY=BASE/"accepted_coverage_exact_replay_r1"
DEST=ENGINE/"experimental/deferix/checkpoints/v0.1.20.62-coverage-summary"
SUPPLEMENT_JSON=(
    "codex_coding/results/v0.1.20.62/custom_ar32_serving_acceptance_r1/configuration.json",
    "codex_coding/results/v0.1.20.62/batch_bucket_probe_r3/configuration.json",
    "codex_coding/results/v0.1.20.62/batch_bucket_probe_r3/arrival_contract.json",
    "codex_coding/results/v0.1.20.62/tail_reclaim_r1/configuration.json",
)
SUPPLEMENT_PY=(
    "codex_coding/src/v0.1.20.54/prefill_graph_log.py",
    "codex_coding/src/v0.1.20.60/prefill_token_metrics.py",
    "codex_coding/src/v0.1.20.61/analyze_online_lifecycle.py",
    "codex_coding/src/v0.1.20.60/analyze_ab_budget_breakdown.py",
    *["codex_coding/src/v0.1.20.62/"+name for name in (
        "test_demand_posterior.py","test_factor_reclaim_value.py",
        "test_chunk_prefill_cost.py","test_chunk_restore_cost.py",
        "test_cold_tail_value.py","test_full_factor_prefix_reclaim.py",
        "test_full_factor_paged_cache.py","test_full_factor_chunk_capture.py")],
)


def sha(data):
    return hashlib.sha256(data).hexdigest()


def read(path):
    return json.loads(path.read_text())


def build(destination,supplements,refresh=False):
    config=read(HISTORY/"configuration.json")
    replay=read(REPLAY/"analysis/summary.json")
    assert replay["status"]=="validated" and replay["workspace_restored"]
    assert not any(replay["historical_round_token_differences"].values())
    head=subprocess.check_output(["git","rev-parse","HEAD"],cwd=ENGINE,text=True).strip()
    assert head==config["engine"]["head"]
    assert not subprocess.check_output(["git","diff","--name-only","HEAD"],cwd=ENGINE)
    if destination.exists():
        if not refresh:
            raise FileExistsError(destination)
        relative=str(destination.resolve().relative_to(ENGINE))
        assert not subprocess.check_output(["git","ls-files","--",relative],cwd=ENGINE), "Never rewrite a committed checkpoint"
        old=read(destination/"manifest.json")
        for path,digest in old["payload_sha256"].items():
            assert sha((destination/"payload"/path).read_bytes())==digest
        for path,digest in old["ancillary_sha256"].items():
            assert sha((destination/path).read_bytes())==digest
    payload,provenance,core={}, {}, {}
    for name,expected in config["sources"].items():
        original=Path(name)
        if original.is_relative_to(ENGINE):
            assert sha(original.read_bytes())==expected
            core[str(original.relative_to(ENGINE))]=expected
            continue
        relative=str(original.relative_to(ROOT))
        options=[HISTORY/"diagnostic_sources"/original.name,original]
        source=next((p for p in options if p.is_file() and sha(p.read_bytes())==expected),None)
        if source is None:
            raise RuntimeError(f"Exact historical bytes unavailable: {original}")
        payload[relative]=source.read_bytes()
        provenance[relative]=dict(kind="historical_manifest",source=str(source),sha256=expected)
    for relative in (*SUPPLEMENT_JSON,*SUPPLEMENT_PY,*supplements):
        if relative in payload:
            continue
        source=ROOT/relative
        assert source.is_file() and source.is_relative_to(ROOT/"codex_coding")
        payload[relative]=source.read_bytes()
        provenance[relative]=dict(kind="supplemental_dependency_current_capture",
                                 source=str(source),sha256=sha(payload[relative]),
                                 historical_hash_pinned=False)
    for relative,commit in (
        ("codex_coding/src/v0.1.20.54/prefill_graph_log.py","b515d84269e96f3da23825233a6921c7ef877db6"),
        ("codex_coding/src/v0.1.20.60/prefill_token_metrics.py","2b93c9b3d32f17b4d8e0569ac0ec153602a2d336"),
    ):
        blob=subprocess.check_output(["git","show",f"{commit}:{relative}"],cwd=ROOT)
        assert sha(blob)==sha(payload[relative])
        provenance[relative]["matching_root_repository_blob"]=f"{commit}:{relative}"
    evidence={}
    def keep(path,relative):
        evidence[relative]=path.read_bytes()
    for label,parent in (("historical",BASE),("replay",BASE)):
        for i in (1,2,3):
            folder=parent/(f"coverage_summary_plain_r1_candidate{i}" if label=="historical"
                           else f"accepted_coverage_exact_replay_r1_round{i}")
            for name in ("configuration.json","validation.json","arrival_contract.json","execution_warmup.json",
                         "state_plain/requests.json","state_plain/server/launch.json",
                         *[f"state_plain/memory_rank{rank}_{edge}.json" for rank in range(4) for edge in ("start","stop")]):
                keep(folder/name,f"evidence/{label}/round{i}/{name}")
    for path,relative in (
        (BASE/"coverage_summary_plain_r1/summary.json","evidence/historical/summary.json"),
        (REPLAY/"analysis/summary.json","evidence/replay/summary.json"),
        (REPLAY/"contract.json","evidence/replay/contract.json"),
        (REPLAY/"historical_activation.json","evidence/replay/historical_activation.json"),
        (REPLAY/"workspace_restoration.json","evidence/replay/workspace_restoration.json"),
    ):
        keep(path,relative)
    # Package tools separately so they never replace the historical launcher.
    for name in ("restore_deferix_checkpoint.py","test_restore_deferix_checkpoint.py",
                 "save_accepted_coverage_checkpoint.py","validate_coverage_checkpoint.py"):
        keep(Path(__file__).with_name(name),"tools/"+name)
    environment=read(REPLAY/"contract.json")
    evidence["environment.json"]=(json.dumps({key:environment[key] for key in
        ("python","python_version","kernel","packages")},indent=2)+"\n").encode()
    evidence["launch.json"]=(json.dumps({key:config["template"][key] for key in ("argv","environment")},indent=2)+"\n").encode()
    evidence["restore-map.json"]=(json.dumps(provenance,indent=2)+"\n").encode()
    readme="""# Accepted Deferix coverage-summary checkpoint

This immutable checkpoint preserves the accepted tree-facts plus coverage-summary
baseline. It is source preservation, not native runtime integration. The current
workspace and experimental candidates are not changed by creating or verifying it.

Historical three-run mean TTFT: 138.2442113797585 ms. Exact-source replay three-run
mean: 137.77473389354506 ms; P99: 519.237169995904 ms; goodput: 7.307644728690983 req/s.
All 396 replay outputs matched their corresponding historical requests. These are
one-workload results, not universal performance or precision certification.

Configuration: Qwen3.5-35B-A3B, TP4 GPUs4-7, ToolMind four-family132 at8req/s;
State16+Factor32768, KV524288, seeds25402/42, nine execution warmups then cold flush,
tail8, 6144/8192 prefill graphs and32MiB custom all-reduce. Record-static-cache and
group-row-reuse candidates, experimental pinning and extra probes are not enabled.

## Contents and provenance

manifest.json pins the core commit and22 core-file hashes; the original147-entry
manifest contains117 external Python sources and8 data/config files. payload/
preserves their exact historical bytes and explicitly labeled supplemental local
dependencies. restore-map.json distinguishes measured hash-pinned files from
supplements captured now; do not describe supplements as historically hash-pinned.
evidence/ preserves configurations, arrivals, warmup receipts, requests, lifecycle
snapshots and metrics for all six historical/replay runs. environment.json records
the replay environment, not a complete lock of historical native binary contents.

Models and third-party environments remain external. Recorded commands and JSON
contain absolute paths for /home/wuhang/wuhang/cachem_wh and the cachem environment.
This checkpoint targets that layout. Relocation requires deliberate path adaptation;
the restoration tool does not silently rewrite measured source/configuration bytes.
The optional tools preserved from old experiments are not promised to reproduce
every historical experiment; the supported entrypoint is the command below.
Four unconditionally imported runner helpers and additional JSON inputs were absent from
the original manifest and are included as supplements. Eight test fixtures are also
preserved separately from the historical provenance claim. Two runner helpers match
older root-repository Git blobs; all supplements receive immutable hashes here.
The newer test_tree_factor_facts.py (record-cache APIs) is intentionally excluded.

## Verify and restore

Run from the original workspace, with no serving process using files to be restored:

```bash
/home/wuhang/miniconda3/envs/cachem/bin/python -B main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-coverage-summary/tools/restore_deferix_checkpoint.py --checkpoint main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-coverage-summary --workspace /home/wuhang/wuhang/cachem_wh --verify
```

Verification is read-only. Restoration requires explicit --restore and a fresh
--backup directory; inspect --dry-run first. Existing targets are backed up before
replacement. Unexpected concurrent changes are preserved and reported. Core source
files and Git state are never restored by this tool; use the pinned core revision
or a compatible checkpoint-only descendant whose pinned file hashes still match.
Keep the backup manifest until newer experimental work has been recovered.
There is no automatic undo after a successful restore: prior bytes and modes remain
in backup/originals/ with absent-target markers in backup/manifest.json. Failure
rollback touches only files still matching this tool's writes. Never discard the
backup while it is the only copy of newer work. No actual workspace restore was
performed while building this checkpoint; only temporary-fixture tests and dry-run.

After creation, validation.json records packaged tool tests, import/help checks,
hash verification and a read-only restoration plan. These checks do not execute a
model or launch a serving process. The builder source is preserved for provenance
and is intended to run from its original codex_coding/src layout.

## Reproduce the accepted run

After restoring and verifying the payload, use a new result tag:

```bash
/home/wuhang/miniconda3/envs/cachem/bin/python -B codex_coding/src/v0.1.20.62/run_focused_tail.py --management --no-observer --tree-facts on --coverage-summary on --tag coverage_checkpoint_fresh_run
```

Repeat with distinct tags for three runs. Do not add newer candidate flags. The
existing runner validates frozen inputs/arrivals, pool capacities, graph buckets,
communication settings and drained reader/chunk state. A checkpoint commit changes
the reported engine HEAD; pinned execution-file hashes remain the compatibility
criterion. Adding this checkpoint does not itself re-run GPU experiments.
"""
    evidence["README.md"]=readme.encode()
    for relative,data in {**payload,**evidence}.items():
        if relative.endswith(".py"):
            ast.parse(data,filename=relative)
    destination.mkdir(parents=True,exist_ok=refresh)
    for relative,data in payload.items():
        path=destination/"payload"/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    for relative,data in evidence.items():
        path=destination/relative
        path.parent.mkdir(parents=True,exist_ok=True)
        path.write_bytes(data)
    manifest=dict(schema_version=2,name="v0.1.20.62-coverage-summary",status="accepted_baseline",
        recorded_workspace=str(ROOT),engine_base_commit=head,engine_source_sha256=core,
        payload_sha256={p:sha(v) for p,v in sorted(payload.items())},
        ancillary_sha256={p:sha(v) for p,v in sorted(evidence.items())},
        entrypoint="codex_coding/src/v0.1.20.62/launch_factor_management.py",
        benchmark_entrypoint="codex_coding/src/v0.1.20.62/run_focused_tail.py",
        original_manifest_entries=len(config["sources"]),original_external_python=117,original_external_data=8,
        supplemental_dependencies=len(payload)-125,provenance=provenance,
        historical_metrics=replay["historical"],replay_metrics=replay["current"],
        restore_scope="payload paths only; no core source or Git mutations",
        external_requirements=dict(model_path="/home/wuhang/models/Qwen3.5-35B-A3B",
            python_environment="/home/wuhang/miniconda3/envs/cachem",
            model_weights_bundled=False,native_dependencies_bundled=False),
        limitations=replay["limits"]+[
            "Supplemental dependencies are captured now and explicitly not claimed to have historical manifest provenance.",
            "Complete reproduction requires the recorded workspace layout and external model/dependency environment."])
    (destination/"manifest.json").write_text(json.dumps(manifest,indent=2)+"\n")
    print(json.dumps(dict(destination=str(destination),payload_files=len(payload),ancillary_files=len(evidence),
                         engine_files=len(core),payload_bytes=sum(map(len,payload.values()))),indent=2))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--destination",type=Path,default=DEST)
    parser.add_argument("--supplements",type=Path,help="JSON array of workspace-relative supplemental files")
    parser.add_argument("--refresh-uncommitted",action="store_true",
                        help="Rebuild only an untracked checkpoint after hash validation")
    args=parser.parse_args()
    build(args.destination,read(args.supplements) if args.supplements else [],args.refresh_uncommitted)
