"""Create a source-preserving SPC exact baseline checkpoint."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess


ROOT = Path(__file__).resolve().parents[3]
ENGINE = ROOT / "main_lib/sglang"
BASE_CHECKPOINT = ENGINE / "experimental/deferix/checkpoints/v0.1.20.62-coverage-summary"
DEST = ENGINE / "experimental/deferix/checkpoints/v0.1.20.62-spc-exact-baseline"
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
STAGE = RESULTS / "stage1_fair_baseline_r2"
REPLAY = RESULTS / "spc_execution_replay_r1"

NEW_SOURCES = (
    "codex_coding/src/v0.1.20.62/launch_stage1_spc.py",
    "codex_coding/src/v0.1.20.62/run_stage1_fair_baseline.py",
    "codex_coding/src/v0.1.20.62/analyze_stage1_fair_baseline.py",
    "codex_coding/src/v0.1.20.62/test_stage1_spc.py",
    "codex_coding/src/v0.1.20.62/test_run_stage1_fair_baseline.py",
    "codex_coding/src/v0.1.20.62/launch_spc_execution_replay.py",
    "codex_coding/src/v0.1.20.62/run_spc_execution_replay.py",
    "codex_coding/src/v0.1.20.62/analyze_spc_execution_replay.py",
    "codex_coding/src/v0.1.20.62/test_run_spc_execution_replay.py",
    "codex_coding/src/v0.1.20.62/test_spc_execution_replay.py",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path: Path, value: object) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def copy_payload_file(relative: str) -> None:
    source = ROOT / relative
    target = DEST / "payload" / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(source.read_bytes())


def copy_evidence_tree(source: Path, relative: str) -> None:
    target = DEST / "evidence" / relative
    if target.exists():
        shutil.rmtree(target)
    shutil.copytree(source, target)


def main() -> None:
    if DEST.exists():
        raise FileExistsError(f"Checkpoint already exists: {DEST}")
    if not BASE_CHECKPOINT.exists():
        raise FileNotFoundError(BASE_CHECKPOINT)
    if json.loads((STAGE / "analysis/summary.json").read_text())["aggregates"]["spc"]["ttft_ms"]["mean"] != 134.14066772193019:
        raise RuntimeError("Stage-1 exact SPC evidence changed")
    if json.loads((REPLAY / "analysis/summary.json").read_text())["aggregates"]["legacy"]["ttft_ms"]["mean"] != 152.35255530922475:
        raise RuntimeError("4K SPC evidence changed")

    shutil.copytree(BASE_CHECKPOINT, DEST)
    for relative in NEW_SOURCES:
        copy_payload_file(relative)
    copy_evidence_tree(STAGE, "spc_exact_stage1_fair_baseline_r2")
    copy_evidence_tree(REPLAY, "spc_execution_replay_r1")

    metadata = {
        "status": "accepted_spc_exact_baseline",
        "development": "v0.1.20.62",
        "engine_head": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=ENGINE, text=True
        ).strip(),
        "official_baseline": {
            "mode": "SPC State-only exact",
            "configuration": "current 6144/8192 prefill graphs + 32 MiB custom all-reduce",
            "mean_ttft_ms": 134.14066772193019,
            "p95_ms": 336.16352500393987,
            "p99_ms": 440.58771105483174,
            "goodput_rps": 7.457242073444806,
            "active_token_total": 912075,
            "result": "stage1_fair_baseline_r2/analysis/summary.json",
        },
        "diagnostic_reference": {
            "mode": "SPC State-only exact, legacy execution",
            "configuration": "4096 prefill graphs + 16 MiB custom all-reduce",
            "mean_ttft_ms": 152.35255530922475,
            "result": "spc_execution_replay_r1/analysis/summary.json",
        },
        "workload": {
            "model": "Qwen3.5-35B-A3B",
            "tp": 4,
            "gpus": [4, 5, 6, 7],
            "requests_per_run": 132,
            "rate": 8,
            "arrival_seed": 25402,
            "server_seed": 42,
            "state_capacity": 272,
            "kv_capacity": 524288,
            "chunked_prefill_size": 8192,
            "state_to_factor_tokens": 128,
        },
        "provenance": [
            "The official baseline is the current-executor 6K/8K exact SPC result.",
            "The 4K/16 MiB result is preserved as a diagnostic execution reference only.",
            "The checkpoint preserves the accepted Deferix source payload as its restore base.",
            "This checkpoint does not enable leftsnap and does not integrate native runtime code.",
            "Model weights and installed native dependencies remain external.",
        ],
    }
    save_json(DEST / "spc_baseline.json", metadata)

    manifest = json.loads((DEST / "manifest.json").read_text())
    manifest.update(
        name="v0.1.20.62-spc-exact-baseline",
        status="accepted_spc_exact_baseline",
        engine_base_commit=metadata["engine_head"],
        entrypoint="codex_coding/src/v0.1.20.62/launch_stage1_spc.py",
        benchmark_entrypoint="codex_coding/src/v0.1.20.62/run_stage1_fair_baseline.py",
        official_baseline=metadata["official_baseline"],
        diagnostic_reference=metadata["diagnostic_reference"],
        restore_scope="payload paths only; no core source or Git mutations",
    )
    payload = manifest["payload_sha256"]
    for relative in NEW_SOURCES:
        payload[relative] = sha(DEST / "payload" / relative)
    ancillary = manifest["ancillary_sha256"]
    for relative in ("README.md", "spc_baseline.json"):
        ancillary[relative] = sha(DEST / relative)
    for path in sorted((DEST / "evidence").rglob("*")):
        if path.is_file():
            ancillary[str(path.relative_to(DEST))] = sha(path)
    manifest["payload_sha256"] = dict(sorted(payload.items()))
    manifest["ancillary_sha256"] = dict(sorted(ancillary.items()))
    save_json(DEST / "manifest.json", manifest)

    readme = f"""# SPC exact baseline checkpoint

This checkpoint preserves the current SPC State-only exact baseline before the
Deferix leftsnap experiment. It is based on the accepted coverage-summary
checkpoint and adds the stage-one SPC runners, tests, contracts, raw evidence,
and analysis reports. It does not enable leftsnap and does not integrate new
runtime behavior.

## Official baseline

Qwen3.5-35B-A3B, TP4 on GPUs 4-7, ToolMind four-family132 at8 req/s,
State272, KV524288, chunked prefill8192, current 6144/8192 prefill graphs,
32 MiB custom all-reduce, nine execution warmups followed by cache flush.

- Mean TTFT: 134.140668 ms
- P95: 336.163525 ms
- P99: 440.587711 ms
- Goodput: 7.457242 req/s
- Active prefill tokens: 912075 across396 requests

The three ordinary runs and all raw evidence are under
`evidence/spc_exact_stage1_fair_baseline_r2/`.

## Diagnostic 4K reference

The same current source family with 4096 maximum prefill graphs and 16 MiB
custom all-reduce is preserved under `evidence/spc_execution_replay_r1/`.
Its pooled three-run mean is 152.352555 ms. It is a diagnostic execution
reference and is not the formal SPC baseline.

## Verify

Run from the original workspace:

```bash
/home/wuhang/miniconda3/envs/cachem/bin/python -B \
  main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-spc-exact-baseline/tools/restore_deferix_checkpoint.py \
  --checkpoint main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-spc-exact-baseline \
  --workspace /home/wuhang/wuhang/cachem_wh --verify
```

The checkpoint manifest pins the core execution files and all added payload and
evidence bytes. `spc_baseline.json` records the official and diagnostic arms.
The restore tool never restores core files or Git state; the accepted coverage
checkpoint payload remains the source-preservation base for the external
runtime files. Models and native dependencies are external.
"""
    (DEST / "README.md").write_text(readme)
    ancillary["README.md"] = sha(DEST / "README.md")
    save_json(DEST / "manifest.json", manifest)
    print(json.dumps({
        "destination": str(DEST),
        "payload_files": len(manifest["payload_sha256"]),
        "ancillary_files": len(manifest["ancillary_sha256"]),
        "official_mean_ttft_ms": metadata["official_baseline"]["mean_ttft_ms"],
        "diagnostic_4k_mean_ttft_ms": metadata["diagnostic_reference"]["mean_ttft_ms"],
    }, indent=2))


if __name__ == "__main__":
    main()
