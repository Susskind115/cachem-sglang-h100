# U7: explicit selected entry and observation

Local CPU validation passed; E3 GPU integration remains pending. Parent is U6
`f7ee205ad`. Development number remains v0.1.20.66. The normal selected path now
starts with `python -m sglang.launch_deferix`, an explicit JSON profile and normal
ServerArgs. It does not import the historical business launcher chain.

## Changed ownership

- `config.py` owns explicit costs/prior/demand settings; ServerArgs owns model,
  graph, capacity and scheduling parameters. `launch_deferix.configure` applies
  AR32 before communicator imports and fixes uint32 identity. Legacy business
  environment variables cannot silently choose a solver or cache strategy.
- `integration.py` constructs the existing NativeInformationFullFactorCache with
  instance flags, ColdTailValueAdapter and IncrementalCoverageIndex. It binds the
  store only after construction succeeds. No new storage/reclaim manager exists.
- Runtime now explicitly handles store construction, prewarm, logical validity,
  invalidation and match evidence. RadixLinearAttention/GDN graph entrypoints
  explicitly capture Full Factor payload and skip legacy install slots at the
  same execution boundaries. Restore kernels and pool algorithms are unchanged.
- GroupRows pre-rebind selection is an ordinary method call. Normal startup no
  longer rewrites `ReclaimGroupReuse.group_rows.__code__` or loads a method from a
  results directory. Legacy experiment selection keeps strict updated hashes.
- The optional DeferixObserver owns the former observation counters, timelines,
  request/State/planner records and report output. It does not decide cache or
  planner policy. Memory reporting is one flat function over the existing owners.

The original library path remains when deferix_config_path is absent. Legacy
launchers remain available for historical experiments, with updated compatibility
hashes/tests where core method presence or source locations changed. Do not mix
the standalone profile with the old launcher chain in one process.

## Observation contract

Set `observation_output` in JSON to retain benchmark start/stop control records,
memory_rankN_start/stop.json, events_rankN.jsonl and factor_aware_rankN.json.
Without it, detailed request inventories, reclaim receipts and timelines are not
collected; built-in store algorithm counters still exist. Start/stop CUDA sync
and peak-memory reset retain the original measurement boundaries when observing.

The selected native prepare path overrides Tree.prepare, so the old timeline
wrapper did not emit factor_prepare rows for that path. The new observer does
not invent those rows. It retains the active candidate/select/reclaim/restore,
legacy-publication fallback and base value-refresh timing boundaries instead.
Cold-tail/posterior/tail receipt construction preserves its original order when
observing. State/Factor coverage maintenance stays active regardless of whether
observation is enabled.

Fine-grained source-mapped diagnostic scripts remain separate external tools and
their legacy bootstrap regression still passes. They are not silently installed
by the new entry; direct attachment of every historical diagnostic to this new
entry is not certified here. Standard control-boundary reports and lifecycle
timelines are available through the explicit observer. Source mappings now point
to the actual core implementations, including the pre-rebind method.

## Validation and limits

Evidence includes:

- Real CPU store construction with class globals unchanged, same-input prepare,
  same InsertResult publication, split, finish/cancel, repeated finish and clear.
  Old/new receipts are compared in fresh subprocesses so node IDs are comparable.
  Runtime initialization and failed-construction binding are tested separately.
- Flat report differential against the original memory and shared-budget report
  functions: all original fields, byte units, shared backing and deduplication
  agree in the CPU fixture. Added flags reflect actual owners.
- Entry tests cover polluted environment cleanup, AR32/identity, describe CLI,
  16 eager/graph capture condition combinations and request/cache callback order.
  Capture tests stop before kernels; they do not certify GPU execution.
- Explicit pre-rebind dispatch matches old code-selected rows and counters;
  planner/configuration/GroupRows regressions pass. Existing U1-U4 lifecycle and
  profiling bootstrap regressions retain 48 profiling targets.
- Observer doctests cover fake-object lifecycle/control/planner events, errors,
  method timing, and output schemas. GPU serving and numeric precision remain E3.

Failed intermediate tests are retained. Early factory controls omitted the old
ColdTailValueAdapter; another fixture wrongly assumed metadata array length was
the requested batch bound (the original paged implementation always allocates
8192). Sequential in-process tree IDs were incomparable, so differential cases
use separate processes. A cleanup test tried to clear the unused pre-factory
fixture after switching its shared Runtime to the explicit profile. These were
test setup corrections, not changes to allocation or lifecycle algorithms.
The GroupRows old-code test also needed to retain the function's keyword defaults.

## Reproduce

Generate the complete standard server argv plus JSON from the accepted E2 config:

```sh
python -B codex_coding/src/v0.1.20.66/build_deferix_entry_config.py \
  --output codex_coding/results/v0.1.20.66/deferix_entry_recheck --observe
```

That directory contains `deferix.json`, `launch.json` and `launch.sh`. Generating
it starts no server. `--describe-deferix` prints the effective profile without
constructing the model. E3 should use the generated full argv, not profile JSON
alone, and preserve model/workload/arrival/compiler-prebuild/budget contracts.
Generated recipes contain workspace paths; regenerate them in a restored
workspace instead of executing the original workspace's command unchanged.

```sh
bash codex_coding/src/v0.1.20.66/validate_deferix_entry.sh \
  codex_coding/results/v0.1.20.66/u7_recheck
```

Use cachem Python. For recovery, check out this core and apply U1-U7 support
overlays in order to restore external tests and compatibility launchers. The new
serving path itself requires core plus the explicit calibration data/profile,
not the codex business modules. The two small import-neutral legacy startup
helpers remain for old entrypoints; new startup uses their core copies.
Earlier migration-only source-AST tests belong to their pinned stage commits;
use the U7 validation script for the current integrated source.

No GPU server or benchmark was run for U6/U7, no default performance baseline was
replaced, and no formal progress/history archive was updated. E3 is the remaining
whole-system acceptance step; no speedup or full precision certification is made.
