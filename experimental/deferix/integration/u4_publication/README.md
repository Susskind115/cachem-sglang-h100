# U4: explicit publication, split and finish entries

Local CPU lifecycle validation passed; E2 GPU serving acceptance remains pending.
Parent: U3 `663942bff`. This unit continues U1/U2/U3's structural migration;
no policy, budget, identity, tree algorithm or pool implementation changes.

## Execution ownership

| Event | Preserved sequence |
| --- | --- |
| Publication | Original Runtime State/legacy span registration; legacy store.publish only when native insert results are not required; selected native store.publish_from_insert receives the same InsertResult at the existing tree call site. |
| Split | Existing tree/component code changes parent/key and propagates metadata; the core callback then invokes store.on_node_split. No new tree walk is introduced. |
| Finish/cancel | Existing request cleanup releases route readers and performs the last insertion; Runtime cancels/settles its State and Factor installs; store.finish cleans unpublished work. |
| Reset | Runtime clears its idle objects; store.clear runs next; scheduler resets the prefix tree afterward, as before. |

The original bodies are retained as `_register_runtime_tree_spans`,
`_finish_runtime_state_installs` and `_reset_runtime_state`. Entry tests compare
their ASTs with the pinned pre-migration core. Normal returns, early returns and
exceptions retain their existing order. In particular, an early State-publication
return still proceeds to legacy Factor publication; an exception does not.

The new core split and insert callbacks use the existing instance store reference
and ownership check. Store capabilities preserve non-tree/non-paged modes. The
existing `requires_native_insert_result` flag prevents duplicate publication and
keeps the native-information publish feature effective. A callback now existing
on the class is not itself evidence that the feature is enabled. The native
information bootstrap therefore no longer treats core-method presence as an
already-installed external callback. Its existing one-bootstrap guard remains.

Five external business replacements are removed: publish, clear, finish, split,
and the native-information insert callback. No registry, ledger, scope controller,
record scan or synchronization is added. The core gains only dispatch/helper
boundaries; all actual storage and valuation implementations remain external.

## Historical profiling boundaries

The old lifecycle annotations were installed before the business wrappers. They
therefore measured only the original Runtime body. Measuring the integrated
public methods would include Factor work and silently change historical spans.
The installer now selects the explicit internal helper for `install_admission`,
`restore`, `tree_bind`, `finish_installs`, and `release_lease`; old cores without
helpers retain the public-method fallback. This also aligns U1/U2/U3's earlier
migrated boundaries. State/Factor timing wrappers and coarse profiling are tested
again after this adjustment. The mapping is applied at instrumentation setup,
not as a new per-record check. No production logging mode is newly enabled.

## Validation

- 7 U4 differential tests, 77 subtests: pinned old methods/wrappers, exceptions,
  optional capabilities, same-result identity and unchanged old bodies; real
  NativeInformationFullFactorCache, native uint32 hash and selected reuse flags.
- Two real CPU tree/pool scenarios match at 13 state points: cold publication,
  real split and subsequent extension, interior endpoint fallback, unpublished
  cancellation, repeated finish and fully drained owners/readers. Snapshots
  compare record ownership, tree shape, refs, payload, candidates and counters.
- 127 existing tree/native-information/production/bootstrap tests and 35 subtests
  passed, including default/off/on publication behavior.
- U1-U3 regression suites passed: 22 restore/timing tests, 13 restore differential
  tests, 26 lease/prepare/bootstrap tests and 74 Runtime/planner tests.
- Final lifecycle-span and profiling-bootstrap validation: 15 tests and 27
  subtests passed, recorded separately
  in validation.json and evidence/. These tests validate the final instrumented
  overlay, including helper-span separation and legacy installation fallback.

The real U4 differential has no online planner or real State transition. Those
have separate CPU regression coverage. GPU restore arithmetic, stream completion,
concurrent serving, E2E accuracy and performance remain unverified for this
integration. The previously deferred E1 precision difference is not resolved by
these tests. No measurements here imply a TTFT improvement.

## Restore and reproduce

Restore the selected checkpoint into an isolated workspace, check out this U4
core, then apply support overlays U1, U2, U3, U4 in that order. Exact source hashes
and source-overlay diffs are versioned here. Core alone is still not the complete
serving configuration. Do not apply overlays to immutable checkpoints or mix old
business wrappers with integrated core entries; this can dispatch operations
twice. Retain frozen replay-driver source guards.

```sh
bash codex_coding/src/v0.1.20.66/validate_publication_integration.sh \
  codex_coding/results/v0.1.20.66/u4_publication_recheck
```

Remaining selected-path Runtime business patches include construction, prewarm,
logical-span validity/view/invalidation, and request-match observation. Layer
capture, planner configuration and observation adapters also remain external.
The disabled native-tree/no-hash launcher still has its own callbacks and has not
been migrated or certified here. Do not interpret U4 as complete de-monkeypatching.

U3 and U4 are independently recoverable local progress commits. The accepted
serving baseline is unchanged. E2 is the next shared lifecycle validation stage;
no GPU workload, full-history bundle or formal progress archive was produced.
