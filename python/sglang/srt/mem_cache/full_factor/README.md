# Full Factor management

This package owns the storage, tree ownership, reclamation and valuation
implementations used by the selected Deferix path. Import a concrete module:

```python
from sglang.srt.mem_cache.full_factor.native_information_full_factor import (
    NativeInformationFullFactorCache,
)
```

Importing the package does not select planner policy, install serving hooks or
allocate a store. `python -m sglang.launch_deferix --deferix-config-path ...`
configures the selected profile before server imports. Runtime creates the store
through `integration.create_store` and supplies explicit `PlannerSettings` to the
spawn worker. Runtime's U1-U4 entries then call that attached store.

```mermaid
flowchart TD
    A["launch_deferix + JSON + ServerArgs"] --> B["Runtime"]
    B --> C["NativeInformationFullFactorCache"]
    B --> D["AsyncABWorker: explicit linear-hull target"]
    C --> E["Coverage snapshot and validation"]
    E --> D
    D --> F["Existing TP broadcast and accept"]
    B --> G["Optional DeferixObserver"]
    G --> H["Flat memory report and lifecycle records"]
```

The planner still has one running job and one replaceable pending job. Coverage
validation occurs on rank zero before the existing TP result broadcast. Detailed
observation is enabled only by a non-null `observation_output` in the profile.
Its start/stop controls retain the benchmark protocol; without it, request
inventories, detailed reclaim receipts and timeline collection are not installed.
The original algorithm counters remain part of the store.

## Implementation map

| Responsibility | Main modules |
| --- | --- |
| Payload ownership, restore and request lifetimes | full_factor_cache, full_factor_paged_cache, token_restore_probe |
| Canonical tree intervals, publication and reclamation | tree_factor_cache, native_information_prepare, native_information_tree, native_information_full_factor |
| Tree reclaim policy and candidate ordering | tree_reclaim_policy, reclaim_candidate_reuse, factor_reclaim_candidates |
| Legacy record policy and retained eligibility helpers | factor_reclaim_policy, factor_leaf_frontier, factor_physical_eligibility |
| Valuation, tree facts and coverage | factor_reclaim_value, tree_factor_facts, reclaim_tree_facts, reclaim_static_facts, cold_tail_value, reclaim_cold_inputs, reclaim_local_coverage, reclaim_group_reuse |
| Coverage and costs | factor_aware_coverage, factor_coverage_view, chunk_prefill_cost, chunk_restore_cost, factor_restore_segments |
| Identity and retained optional paths | native_information_identity, radix_fact_view, reclaim_topology_delta, reclaim_validation, reclaim_fact_events, reclaim_record_events, reclaim_incremental_records, reclaim_snapshot_reuse |

The last row includes disabled experimental alternatives already imported or
referenced by the old implementation. Their definitions and switches are retained
to preserve existing contracts; migration does not enable those alternatives.
`token_restore_probe` is the existing token restore implementation, despite its
historical name. It has no benchmark entrypoint; renaming it is not part of U5.

`group_rows_pre_rebind` retains only the selected pre-rebind method from the old
historical snapshot. The normal entry calls it through the explicit
`ReclaimGroupReuse.rows_for_group` selection, without rewriting a class's code.
The legacy launcher still uses its strict SHA/AST-checked adapter for historical
experiments. Neither path instantiates another cache or class.

## Tree reclaim ownership

The synchronous pressure path has three responsibilities:

1. `PagedFullFactorCache._reclaim_for_pages` and `reclaim_for_state` drive the
   loop. Factor page availability and addressable State slot availability keep
   their distinct stopping conditions.
2. `tree_reclaim_policy` coordinates candidate maintenance, whole-record
   selection and tail selection. It calls the existing valuation adapter and
   candidate table through the store. `ReclaimCandidateReuse.maintain` retains
   its historical name but currently rebuilds candidates; it does not retain
   score proofs or a physical eligibility cache.
3. `TreeFullFactorCache._reclaim_record_runtime` validates the selected action
   and performs retirement or a tree split using the existing ownership code.

The policy module owns no persistent state or duplicate inventory. Candidate
tables, adapters, selected actions and execution snapshots remain on the store.
This first extraction still depends on store internals; it is not a pure
standalone evaluator or an asynchronous policy. Existing store method entries
remain available for overrides and profiling. Selection still supports a
zero-yield leaf with no ordinary `ReclaimAction`, so that its withdrawal can
expose a parent candidate. No new refresh, scan or validation is introduced by
the extraction; the forwarding functions add a normal Python call boundary.

Within a reclaim scope, candidate maintenance builds the structural Factor leaf
collection once. A completed whole withdrawal removes its record and checks only
its direct parent, using the native parent pointer and existing owner map. The
existing canonical order supplies stable tie ordering. Zero-yield and pinned
leaves remain in this collection; page yield, readers and losses are evaluated
again on each maintenance, and selection/execution retain their guards.
Publication, split, external invalidation, clear and exceptions discard the
collection. Nested scope entry/exit also discards it rather than restoring an old
view. Outside a scope it is rebuilt per call. The generic Factor `settled` event
is not a native-tree commit boundary and does not update this collection.
`reclaim_candidate_leaf_build_records` and `leaf_parent_checks` (with the same
prefix) count construction and withdrawal checks separately. `physical_skipped`
now counts zero-yield leaves in maintenance, not nonleaf records filtered out
before the physical loop. Final selection/execution leaf checks remain separate.

### Selection-to-execution contract

The supported handoff is synchronous and non-reentrant on one store:
`select_reclaim_record(required_pages)` followed by
`reclaim_record(record, required_pages)`. A second selection replaces the first;
the policy functions and `_runtime` methods are internal entry points. The five
existing fields have distinct roles and remain on the store:

| Field | Producer and consumer |
| --- | --- |
| `_selected_action` | Policy chooses the whole/tail action; executor and pre-execution reporting read it. It is `None` for a zero-yield fallback. |
| `_selected_plan` | Policy seals the final action for execution. The executor compares it to `_selected_action`, retaining the guard against replacing the selected action. |
| `_selected_snapshot` | Policy captures record/tree/page/version state; executor compares current state before mutation. A zero-yield fallback still has this snapshot when tail reclaim is enabled. |
| `_selected_whole_action` | Policy retains the whole-record alternative before tail selection; executor bounds the tail target and reports whole-vs-tail loss. |
| `_selected_tail_request` | Policy records `(required_pages, target_pages, headroom_pages)` for a selected tail; executor checks the approved shortage/target and reports the result. |

`_clear_reclaim_selection` only resets these five fields. It does not scan,
refresh valuation, clear candidate inventories or discard diagnostic receipts.
Selection starts empty; a nonpositive shortage or no candidate leaves it empty.
A successful tail-enabled selection is ready only after its final snapshot and
plan are installed. The executor consumes the handoff before split/retirement;
the tail-disabled path also consumes its action before retirement, while keeping
its original direct-retirement contract and avoiding tail validation/refresh.

Both public entry points discard the handoff and mark candidates dirty on any
exception, then re-raise the original exception. Normal validation rejection
keeps its existing rejection accounting and reuse cleanup. A successful cache
clear also discards the handoff; a failed clear is not treated as a successful
reset. `tail_reclaim_reason` and `tail_reclaim_last_trim` retain their diagnostic
lifetimes independently of the five execution fields.

Publish, split, withdraw, reader and valuation changes do not acquire a new
selection invalidation registry. Existing execution checks reject changed
record/page/version state. Scope exit is a reuse-lifetime boundary, not a new
selection token; callers should execute the selection in the same synchronous
pressure loop. There is no cross-request or asynchronous handoff guarantee.

Clearing a failed handoff is not rollback: if a split/retirement callback has
already mutated ownership before raising, the original error remains fatal to
that operation. The executor must not automatically replay the old selection.

## Identity and compatibility

All internal dependencies use qualified imports. Core implementation never adds
an experimental directory to sys.path. The old codex module files are six-line
compatibility imports that alias the canonical module in sys.modules. They do
not copy symbols or wrap calls. Existing class switches, module-global patches,
ContextVars and method identity checks consequently share a single object.

New classes have canonical package `__module__` paths. Old pickle module names
remain readable when the compatibility imports are on sys.path. New canonical
pickles can be loaded with core alone. Arbitrarily replacing a legacy sys.modules
entry is not a supported way to mutate the canonical implementation. The five
existing dynamic module lookups now use their canonical names; no double-name
runtime guard is added.

Source-mapped profiling reports the real core filenames, line numbers and hashes.
Those metadata changes are intentional. Method bodies, algorithms, capacities,
identity modes, container semantics and timing boundaries are preserved.

## Validation boundary

U5 uses import-normalized AST comparisons, both import orders, module patch and
pickle tests, real CPU lifecycle/valuation regressions, and isolated pre-U5/current
state comparisons. U6/U7 add solver/spawn, explicit factory, capture dispatch,
reporting and observation tests. GPU numerical and serving validation remains
the E3 stage. These structural changes are not a performance optimization claim.
