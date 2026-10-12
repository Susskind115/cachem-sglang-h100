# Deferix v0.1.20.62 AR32 checkpoint

This checkpoint preserves the measured serving source files that live outside the engine Git repository. The active entrypoint remains the workspace launch_reclaim_strategy_confirmation.py; this directory is not a second runtime.

The payload mirrors workspace-relative paths. manifest.json binds every payload file to its SHA256, pins the engine base and tracked execution sources, and references external inputs. launch.json records the accepted ordinary serving command and environment. Restoring a version means restoring this payload to its recorded workspace layout with the pinned engine code; model weights and raw measurement inputs are not bundled.

Defaults: tail8 sequential reclamation; prefill buckets through8192 including6144; V2 pull workspace and graph/eager admission32MiB. --custom-ar-pull-mib 16 selects the previous communication policy. Ordinary eager captures Full Factor. No frozen-batch, dual-graph, or precision-probe hooks are enabled.

Validation before checkpoint:29 launch/config CPU tests and three ordinary132-request serving runs. Pooled mean TTFT156.998ms, P50126.972ms, P99543.981ms; no universal precision or stable speedup claim.

Verify with the included checkpoint_ar32_version.py --verify CHECKPOINT_DIRECTORY from the original workspace.
