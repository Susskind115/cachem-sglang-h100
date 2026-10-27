# U5: stable Full Factor management modules

Local validation passed; E3 serving validation remains pending after U5-U7.
Parent is U4 `8bb22b79ee93dd767d963957d0136aed17072130`, whose E2 result the user
accepted for continued work. No core Runtime lifecycle method changes in U5.

## Scope and implementation

33 explicitly inventoried storage, reclamation, valuation and native-information
modules move into `sglang.srt.mem_cache.full_factor`. This is a dependency closure
of selected business implementations, not a copy of an experimental directory.
See the package README for ownership and concrete entry modules. Launch scripts,
experiments, planner selection, instrumentation and tests are not in that package.

All 10,835 original lines retain import-normalized AST equality. Import paths and
five existing dynamic module-name lookups are relocated. Old codex files alias
the canonical module object using sys.modules; they do not copy a namespace or
wrap calls. This preserves global assignment, class switches, ContextVars, pinned
method identities and instrumentation globals across both import spellings.
New class __module__ names identify the actual core implementation. Legacy pickle
names resolve through the shims; canonical pickles work with core imports alone.

The closure includes already-present disabled alternatives (event/incremental
records, topology and snapshot reuse). They were referenced or imported by the
old modules, including import-time method pins. Their switches remain unchanged;
this migration does not enable a manager, scan, scope controller or new policy.

The selected pre-rebind GroupRows method formerly lived only in historical
results. Its exact method body is now `group_rows_pre_rebind.py`, with only its
import relocated. No second ReclaimGroupReuse class/cache is instantiated. The
interim key-rebind launcher now checks the two actual core files with updated
SHA256 values and the same five-line AST difference rule. The method selection
mechanism remains external until configuration/startup consolidation; U5 does
not pretend all monkeypatches have been removed.

## Verification

Final reports are in evidence/final/ and validation.json:

- Module contracts/identity: 3 tests, 36 subtests. Import-normalized AST equality
  for 33 implementations plus the pre-rebind method; old-first/core-first import
  order; 678 global identities, reversible module patches, canonical and legacy
  pickle names, and core-only import without codex dependencies.
- Storage/candidates/valuation/selected reuse: 193 tests, 100 subtests passed.
  One historical byte-oracle test is explicitly deselected, not reported passed.
- Legacy uint64-only tree facts contracts: 25 tests, 4 subtests passed in a
  separate process. Selected-path tests continue using sglang_uint32.
- GroupRows mode selection: 5 tests passed, including on/off behavior, source
  drift rejection and actual parent bootstrap.
- U1-U4 regression chain: 127 publication tests, 7 publication differential
  tests, 22 restore/timing tests, 13 restore differential tests, 26 lease/prepare
  tests, 74 existing Runtime tests and 15 final profiling tests passed.
- Frozen pre-U5 versus migrated code: 13 publication, 9 lease and 5 prepare
  checkpoints match exactly in serial isolated subprocesses. All six import
  audits report no escaped imports. No timing claim is made. Prepare pressure
  uses the documented no-online-observer fixture, not full online estimation.

Profiling still locates 48 targets with on/off and inherited/explicit bootstrap
variants. Actual implementation filenames and source hashes now point to core;
the parent/child timing boundaries and instrumentation uninstall behavior remain
covered by existing tests.

## Failed attempts and limits

The initial broad test command incorrectly ran historical hard-coded uint64
hash expectations in a uint32 process (16 failures). These are separated into
the dedicated legacy-hash suite; production identity settings were not changed.
An old value test also assumes exact bytes from an October20 snapshot. The same
assertion fails against saved pre-U5 source, whose tree-facts code had already
advanced. `preexisting_source_assertion.json` records that reproduction and shows
the migrated AST still equals pre-U5. No production change or broad test waiver
was introduced to hide the failure.

The old startup source guard correctly rejected the newly replaced shim. It now
checks the canonical core source and retained pre-rebind body; checks were not
disabled. Its CPU test fixture had derived a configuration path from the old
source directory; the test now uses the explicit original configuration path.

The initial E2 workspace lacks some CPU-only test helpers and unused modules.
A separate U4 reference worktree fills missing test fixtures, validates all 33
original business-source hashes and copies generated _version metadata locally
to avoid editable-install fallback. The original E2 workspace is untouched.
Early differential attempts also exposed a missing MAX_JOBS=1 setting and an
overly restrictive primitive-pickle reader rejecting the existing lifecycle
enum. The final reader preserves that enum's type tag/value and rejects other
unknown classes. All attempts and final raw receipts remain under the U5 results
directory; final equivalence and import-audit summaries are versioned here.

GPU kernels, concurrent serving and E2E performance were not exercised for U5.
The known disabled no-hash native-tree descriptor issue remains outside scope.
Neither equal CPU receipts nor the previous E2 result establishes full precision
certification. The accepted serving baseline was not automatically replaced.

## Restore and reproduce

In an isolated workspace, restore the selected checkpoint and this core revision;
apply support overlays U1, U2, U3, U4 and U5 in order. U5 supplies the compatibility
imports, the startup/test adapter update, and reproducible test scripts. Validate
hashes using validation.json. Do not modify immutable checkpoints or use new
shims with an old core that lacks this package.

`source_before.tar.gz` contains only the 33 original external implementation
files needed by the migration tests, not Git history, model data or a full repo.
Extract it into the U5 results directory before rerunning module contracts:

```sh
tar -xzf main_lib/sglang/experimental/deferix/integration/u5_modules/source_before.tar.gz \
  -C codex_coding/results/v0.1.20.66/u5_stable_modules_20261027
bash codex_coding/src/v0.1.20.66/validate_factor_modules.sh \
  codex_coding/results/v0.1.20.66/u5_recheck
python -B codex_coding/src/v0.1.20.66/prepare_factor_module_reference.py
python -B codex_coding/src/v0.1.20.66/test_factor_module_differential.py \
  --reference codex_coding/results/v0.1.20.66/u5_stable_modules_20261027/reference_workspace \
  --output codex_coding/results/v0.1.20.66/u5_recheck_differential
```

Use cachem Python with its bin directory on PATH. Checkpoint fixtures and the
referenced U4 commit remain prerequisites for full reproduction. Reference
preparation can resume its own partially built directory; experiment outputs
must use fresh paths. U6 planner/configuration and U7 remaining startup/reporting
work have not been started, and no formal progress/history archive was updated.
