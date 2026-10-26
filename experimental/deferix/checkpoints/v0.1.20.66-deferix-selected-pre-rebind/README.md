# Selected pre-rebind Deferix checkpoint

Development: v0.1.20.66. Selected measurement: 2026-10-23, mean TTFT 107.620 ms.
Core commit: `18de4791e2c6a660bc4fb44e5bf43a8c8bdc5a9b`. This is a preservation commit, not an optimization.
The source/configuration can be restored; latency and numerical equivalence are
not guaranteed by a checkpoint. No new serving measurement was performed.

## Contents and identity

`payload/` preserves the selected external source bytes, cost tables, workload,
and the historical GroupRows method required by key-rebind OFF. Cross-transaction
GroupRows remains ON. Native information all, uint32 identities, boundary reuse,
READY inheritance and lightweight withdraw/split/publish remain ON; heavy records
scope and native-tree no-hash remain OFF. `evidence/` preserves the actual launch,
arrival contract, measurements and four-rank configuration receipts.

Core files are provided by the pinned commit. An independent full-history Git
bundle and a complete recovery archive are saved alongside the validation results
under `/home/wuhang/wuhang/cachem_wh/codex_coding/results/v0.1.20.66/checkpoint_selected_pre_rebind_20261026`. They permit recovery without this original Git repository.
Model weights, native binaries, Conda environment and compiler caches are external.
Environment files describe the environment at preservation time, not a historical
environment match. All source files are checksummed in `manifest.json`.

## Restore in a new workspace

Clone the independent `engine.bundle` into `<workspace>/main_lib/sglang`, then
checkout the pinned commit in detached mode. Use an empty workspace, not the
active development tree. Run this checkpoint's existing guarded restore tool:

```sh
python tools/restore_deferix_checkpoint.py --help
```

The tool verifies the core and payload before applying external files. It does
not checkout Git, restore model weights, or launch serving. The validation receipt
contains the exact exercised restore command and paths.

`verify_selected_deferix_restore.py` verifies restored hashes, authenticates the
old/new GroupRows method, and writes a relocated server launch description without
executing it. Source bytes stay unchanged. The archived historical experiment
runners retain old result/HEAD assertions and are evidence, not a portable rerun
entrypoint. For future E2E use the restored serving entrypoint and frozen workload
and arrival contract, after separately reviewing resources and the client driver.

This checkpoint is immutable baseline material. Develop in a separate checkout;
do not point baseline imports at the active workspace. Do not overwrite evidence.

## Standalone recovery commands

Extract `v0.1.20.66-deferix-selected-pre-rebind-recovery.tar.gz` into a recovery-material directory; it contains
`engine.bundle` and `v0.1.20.66-deferix-selected-pre-rebind/`. Choose a NEW `restore_root` directory. Then:

```sh
git clone /path/to/recovery-material/engine.bundle "$restore_root/main_lib/sglang"
git -C "$restore_root/main_lib/sglang" checkout --detach 18de4791e2c6a660bc4fb44e5bf43a8c8bdc5a9b
python /path/to/recovery-material/v0.1.20.66-deferix-selected-pre-rebind/tools/restore_deferix_checkpoint.py \
  --checkpoint /path/to/recovery-material/v0.1.20.66-deferix-selected-pre-rebind --workspace "$restore_root" \
  --restore --backup /path/to/new-restore-backup
python /path/to/recovery-material/v0.1.20.66-deferix-selected-pre-rebind/tools/verify_selected_deferix_restore.py \
  --checkpoint /path/to/recovery-material/v0.1.20.66-deferix-selected-pre-rebind --workspace "$restore_root" \
  --output /path/to/new-verification-output
```

These commands do not launch a server. The complete Git bundle was cloned into an
independent repository (no worktree or object alternates), and all 3518 pinned
files matched after restoration. The restore tool's 64 tests passed. Exact
commands and initial verification-tool failures are retained in
`evidence/preservation/commands.json`. The relocated server recipe preserves
serving flags but is not a complete benchmark runner; it still requires a
reviewed client using the preserved arrival schedule and resource preflight.
