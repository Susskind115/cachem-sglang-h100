# U1: explicit Full Factor prepare entry

Status: E1 completed and accepted by the user for continued integration on
2026-10-27; see `e1_user_acceptance.json` for retained limitations. The immutable
pre-rebind baseline remains available. This is a structural change, not a
performance optimization or full-runtime equivalence certification.

The core Runtime now invokes its unchanged State preparation body and then its
attached Full Factor store. The external constructor binds the existing store
only after construction succeeds; it no longer replaces the prepare method.
State normal early returns still proceed to Factor; State exceptions do not.
The timing adapter observes the new private State boundary, keeping State and
Factor spans separate. No new manager, cache, registry, event ledger or GPU
synchronization is introduced. Other initializer/restore/publication hooks are
not yet migrated. Multiple-runtime support is not claimed for those paths.

## Reconstruct this integration revision

Core commit alone is not a complete serving configuration yet. First restore
the selected baseline checkpoint at its pinned core revision into an ISOLATED
workspace. Then checkout the U1 commit on that isolated core, and copy this
directory's `support/` tree onto the isolated workspace with the same relative
paths. The exact support hashes and baseline adapter hashes are in
`validation.json`; `external-adapters.diff` is for review, not a runtime patch.
Do not apply the overlay to the immutable checkpoint. This small versioned
overlay preserves interim external edits while their implementation is migrated
in later units. It is not imported on the serving path and adds no runtime cost.

The legacy replay drivers still authenticate old core/source hashes. Use a
reviewed candidate E1 driver; do not disable their guards or label the modified
workspace as the frozen baseline.

## Validation

Tests and executable reproductions are in the mirrored `support/codex_coding/src`
paths and should run from their normal workspace locations. CPU runs use
CUDA_VISIBLE_DEVICES='', SGLANG_CONVREPLAY_IDENTITY_MODE=sglang_uint32,
OMP_NUM_THREADS=1, MKL_NUM_THREADS=1, OPENBLAS_NUM_THREADS=1 and MAX_JOBS=1 with
the cachem interpreter on PATH. Example:

```sh
python -B -m pytest -q -p no:cacheprovider \
  codex_coding/src/v0.1.20.66/test_prepare_entry_contract.py \
  codex_coding/src/v0.1.20.66/test_prepare_factor_differential.py
```

The State control-flow test uses the real frozen method and wrapper. The Factor
test compares real CPU page/ref state under pressure using native uint32 hashing;
its recorded counters specify which valuation path was exercised. Neither is a
performance test. One disabled no-hash native-tree test has a pre-existing
descriptor keyword incompatibility, reproduced with the frozen State entry; it
is retained in the report and not fixed as part of U1.

`validation.json`, the JUnit results and `pressure_differential.txt` preserve the
initial local-only acceptance. Later E1 evidence is linked in
`e1_user_acceptance.json`; it does not certify numerical accuracy or stable speedup.
