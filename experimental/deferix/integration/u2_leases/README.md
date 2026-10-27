# U2: explicit Factor lease entry

Status: local CPU validation passed; E2 lifecycle validation remains pending.
This is a structural migration on top of U1, not a performance optimization.
The accepted serving baseline is not replaced by this local integration commit.

## Change and ownership

`ReplaySSMConvReplayRuntimeManager.acquire_route_lease` dispatches owned groups
to the existing `_full_factor_store`. Nonowned groups follow the unchanged
Runtime implementation, now named `_acquire_runtime_lease`. A false result from
Full Factor does not fall through to Runtime. Full Factor dispatch still takes
precedence over an existing Runtime lease with the same request ID.

`release_route_lease` calls the attached store first, then the unchanged Runtime
body `_release_runtime_lease`. Store release is retained for unknown request IDs
because it also drains deferred records. Exceptions propagate in the same order;
there is no new finally cleanup or rollback policy. State acquire failure retains
the original Factor-reader rollback and physical READY State preference.

The external launcher no longer replaces either public lease method. The store
reference is the one already bound during U1 construction. No new manager,
registry, dependency index, validity scan, synchronization or pool algorithm is
introduced. Only 16 lines are added to the core Runtime. Constructor, restore,
publication, invalidation and other unported hooks remain external; multiple
Runtime instances per serving rank are not certified by this migration.

## Version pairing and restoration

Core alone is still not a complete serving configuration. In an isolated
workspace, restore the selected pre-rebind checkpoint, check out this U2 core
revision, apply `../u1_prepare/support/` to the matching workspace-relative paths,
then apply this directory's `support/` last. Do not modify immutable checkpoints.
The U2 diff is against the U1 launcher, not the original selected launcher.
Exact hashes are in `validation.json`; support files are versioned recovery
copies, not modules imported by the serving process.

Never combine a U1 launcher with U2 core: its old release wrapper can invoke
Full Factor release twice. The U2 launcher rejects cores missing the explicit
prepare and lease helpers. No per-request version guard was added. Frozen
baseline drivers retain their source checks; use a reviewed matching integration
driver for E2 rather than bypassing those checks.

## Local validation

- Lease contracts use AST-extracted real U1 methods and launcher wrappers as the
  oracle. Tests cover dispatch, no-store fallback, false/no-fallback, repeated
  request IDs, release order, exceptions and reader rollback.
- Real CPU Factor differential uses native SGLang uint32 hashing and the selected
  reuse flags. Nine snapshots match across serial old/new processes: publication,
  acquire/repeat/rebind, injected acquire failure, withdraw while pinned, release
  and deferred draining, repeat release, final fully drained state.
- U1 prepare contract/pressure differential and coarse profiling bootstrap remain
  covered: 26 tests and 149 subtests passed in the combined suite. The pressure
  fixture exercises the no-online-observer fallback, not a real planner workload.
- Existing Runtime/State/Factor/online-planner tests: 74 passed. The separate CPU
  harness follows `test_tree_factor_cache.cpu_tree`: real tree/pools, CPU device,
  no unused speculative scratch. CUDA initialization is forbidden. This does
  not certify speculative execution, GPU kernels or concurrent serving.

Raw JUnit and logs, including failed harness attempts, are in `evidence/`.
Failures before the final pass were test invocation/fixture issues: empty CUDA
visibility parsing, missing device selection, CUDA-only speculative scratch, and
premature restoration of the test harness's `sys.modules` stub. Production code
was not modified to accommodate these. The known disabled native no-hash mode
failure from U1 is outside this selected uint32-path validation.

After restoring support files into their normal workspace paths, reproduce with:

```sh
bash codex_coding/src/v0.1.20.66/validate_lease_integration.sh \
  codex_coding/results/v0.1.20.66/u2_lease_recheck
```

The result directory must not already exist. The script uses cachem Python,
CPU-only execution, native uint32 identity and single-thread library settings.
No server, GPU workload, TTFT measurement, formal progress archive or full-history
bundle was produced. E2 remains the shared acceptance step after U2 through U4.
