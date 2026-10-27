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
| Candidate selection and physical eligibility | factor_reclaim_candidates, factor_reclaim_policy, factor_leaf_frontier, factor_physical_eligibility, reclaim_candidate_reuse |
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
