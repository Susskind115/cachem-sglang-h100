"""Construct the selected store using existing objects and explicit settings."""

from dataclasses import replace
import hashlib
import logging
from pathlib import Path
import time


STORE_FLAGS = (
    "use_restore_identity_reuse", "use_boundary_identity_reuse",
    "use_lightweight_withdraw_delta", "use_lightweight_split_publish",
    "use_native_sequence_identity", "use_ready_prefix_inheritance",
    "use_ready_position_reuse", "use_withdraw_fact_count_fix",
    "use_cross_transaction_group_rows",
    "use_event_coverage",
)


def create_store(runtime, config):
    from .capture_capacity import capture_mapping_capacity
    from .cold_tail_value import ColdTailValueAdapter
    from .factor_coverage_view import IncrementalCoverageIndex
    from .native_information_full_factor import NativeInformationFullFactorCache

    store_type = NativeInformationFullFactorCache
    if config.factor_capture_policy == "state_suffix":
        from .suffix_factor_cache import SuffixFactorCache
        store_type = SuffixFactorCache
    store = store_type.__new__(store_type)
    store.runtime = runtime
    for flag in STORE_FLAGS:
        setattr(store, flag, True)
    store.use_reclaim_snapshot_reuse = False
    store.group_rows_key_rebind = False
    store.use_native_state = config.tree_state_management == "events"
    adapter = ColdTailValueAdapter(
        store, cold_enabled=True, cold_strength=config.cold_strength,
        cold_branch_coverage=config.cold_branch_coverage,
        demand_config=config.demand_config(), use_reclaim_group_reuse=False,
    )
    adapter.use_record_input_proof = False
    adapter.use_incremental_records = False
    adapter.use_record_events = False
    adapter.use_coverage_summary = True
    adapter.records_check_mode = "off"
    adapter._source_mapped_detail = False
    store.__init__(
        runtime, capacity=runtime._full_factor_token_capacity,
        max_batch_tokens=capture_mapping_capacity(runtime), restore_mode="direct",
        reuse_batch_restore=False, eviction_policy="lru", value_adapter=adapter,
        reclaim_selection=config.reclaim_selection,
        tail_reclaim=config.reclaim_selection != "tree_lru",
        tail_reclaim_headroom_pages=config.tail_headroom_pages,
        reclaim_context=config.reclaim_context,
    )
    store._source_mapped_detail = False
    store.coverage_index = IncrementalCoverageIndex(store)
    store.change_journal = None
    store.change_shadow_ledger = None
    store.reclaim_change_consumer = False
    if config.reclaim_change_journal or config.reclaim_change_consumer:
        from .reclaim_change_journal import (
            LocalCoverageShadowLedger,
            ReclaimChangeJournal,
        )

        store.change_journal = ReclaimChangeJournal()
        if config.reclaim_change_journal:
            store.change_shadow_ledger = LocalCoverageShadowLedger()
        store.reclaim_change_consumer = config.reclaim_change_consumer
    store._demand_reclaims, store._cold_trace, store._tail_trace = [], [], []
    store._demand_reclaims_dropped = store._cold_dropped = store._tail_dropped = 0
    return store


def initialize_runtime(runtime):
    config = runtime._deferix_config
    from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode

    if prefix_identity_mode() != "sglang_uint32":
        raise ValueError("Selected Deferix requires the uint32 identity producer at startup")
    # Load required identity code before serving, without populating any cache.
    from sglang.srt.mem_cache.cpp_utils.native_hash import get_native_hash

    started = time.perf_counter()
    get_native_hash((), None)
    logging.getLogger(__name__).info("Deferix native identity startup_ms=%.3f",
                                     (time.perf_counter() - started) * 1000)
    if runtime.shared_factor_pool is None or runtime._full_factor_token_capacity <= 0:
        raise ValueError("Deferix requires the configured Full Factor pool")
    if runtime._online_planner is not None and runtime._online_planner.enable_factors:
        raise ValueError("Deferix requires State-only online planning")
    store = create_store(runtime, config)
    runtime._full_factor_store = store
    if runtime._online_planner is not None:
        core = runtime._online_planner._unified_planner
        core.config = replace(core.config, max_local_budget_state_equivalents=config.local_state_cap)
    runtime.state_planner = config.state_planner
    runtime.candidate_maintenance = (
        config.state_planner if config.tree_state_planning else "lazy"
    )
    runtime.audited = False
    source = Path(__file__).with_name("group_rows_pre_rebind.py")
    current = source.with_name("reclaim_group_reuse.py")
    baseline_sha = hashlib.sha256(source.read_bytes()).hexdigest()
    runtime.group_rows_key_rebind = dict(
        enabled=False, baseline_sha256=baseline_sha,
        current_sha256=hashlib.sha256(current.read_bytes()).hexdigest(),
        effective_source=str(source), effective_source_sha256=baseline_sha,
    )
    runtime._deferix_observer = None
    if config.tree_state_management == "events":
        runtime._get_tree_state_events()
    elif config.state_planner == "tree_node":
        from .tree_node_state_lru import TreeNodeStateLRU

        runtime._natural_tree_state_planner = TreeNodeStateLRU(
            capacity=config.natural_state_capacity)
    elif config.state_planner == "natural_tree":
        from .natural_tree_state_planner import NaturalTreeStatePlanner

        runtime._natural_tree_state_planner = NaturalTreeStatePlanner(
            capacity=config.natural_state_capacity)
    if config.observation_output is not None:
        from .observation import DeferixObserver

        observer = DeferixObserver(runtime, config.observation_output)
        runtime._deferix_observer = observer
        transition = getattr(runtime, "_state_transition", None)
        if transition is not None:
            transition._deferix_observer = observer
        store.trace_restore = observer.trace_restore
        model = getattr(runtime.model_runner, "model", None)
        if model is not None:
            from sglang.srt.layers.logits_processor import LogitsProcessor

            for module in model.modules():
                if isinstance(module, LogitsProcessor):
                    module._deferix_observer = observer
