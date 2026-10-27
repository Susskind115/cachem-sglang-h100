# U3: explicit restore entry

Local CPU validation passed; E2 GPU lifecycle acceptance remains pending.
Parent: U2 `2a1466ad03231b88519c1bb5875716cd996d51ae`.

Runtime.restore now owns the former Full Factor wrapper. It uses the existing
instance store, runs store.restore inside ExitStack, drains those readers, then
passes a shallow batch view with owned endpoints masked to the unchanged State
restore body (`_restore_runtime_batch`). With no groups it forwards the original
batch. With no store it directly uses the old Runtime path. Exception-triggered
route releases and finally-cleared original batch markers preserve the old
wrapper order, including repeated releases if inner restoration already failed.
No GPU submission, READY lookup, promotion, stream or pool algorithm is changed.

The external launcher no longer replaces Runtime.restore. The timing adapter
observes `_restore_runtime_batch` for state_restore while retaining its fallback
for frozen old launchers. Factor and State spans remain distinct and ordered.
This removes one business wrapper without adding a manager or validity scan.

## Evidence and limits

- 13 entry/real-host differential tests, 38 subtests: real pinned old wrapper and
  Runtime body; routing, shallow-copy identity, early return, ExitStack and error
  precedence; unchanged old-body AST; READY source at 1024, promotion, reader
  cleanup and destination State for a 4096-token legacy FullFactor fixture.
- 22 restore/timing regressions, 11 subtests: identity memo, promotion failure,
  existing shared-pool restore cases, and explicit State timing boundary.
- U2 suites rerun: 26 tests/149 subtests and 74 existing lifecycle tests passed.
  Profiling on/off and explicit/inherited selected bootstrap paths passed.

CPU restoration uses existing arithmetic/stream/transfer stubs. It validates
host ownership and selection, not GPU numerical results or asynchronous lifetime
safety. The real restoration fixture is legacy FullFactor, not selected native
information E2E. Original counters/CPU metadata tests are not performance claims.

## Restore and reproduce

In an isolated workspace, restore selected checkpoint sources, check out this
core revision, and apply support overlays in order U1, U2, U3. U3 updates the
launcher and timing adapter. Do not mix an old restore wrapper with this core:
that would dispatch Full Factor twice. Preserve frozen checkpoints and baseline
source guards. All external file hashes and prior-overlay hashes are recorded in
validation.json; raw local evidence is in evidence/.

```sh
bash codex_coding/src/v0.1.20.66/validate_restore_integration.sh \
  codex_coding/results/v0.1.20.66/u3_restore_recheck
```

Constructor, publication/split/finish/reset, logical validity dispatch and
instrumentation still have external adapters at this commit. U4 follows next;
this commit does not replace the accepted serving baseline or certify multiple
Runtime instances per serving rank. No GPU or formal progress archive was run.
