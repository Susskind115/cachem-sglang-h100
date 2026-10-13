# Accepted Deferix coverage-summary checkpoint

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
