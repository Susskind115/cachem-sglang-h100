from __future__ import annotations

import logging
import os
from collections import defaultdict
from typing import TYPE_CHECKING, Callable, Optional, Sequence

import torch

from sglang.srt.mem_cache.base_prefix_cache import (
    DecLockRefParams,
    EvictParams,
    IncLockRefResult,
    InsertParams,
    InsertResult,
    MatchPrefixParams,
    MatchResult,
)
from sglang.srt.mem_cache.hicache_storage import (
    PoolHitPolicy,
    PoolName,
    PoolTransfer,
    PoolTransferResult,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMRadixRetirementResult,
)
from sglang.srt.mem_cache.unified_cache.cache_action import (
    FreeComponentDeviceSlot,
    FreeComponentHostSlot,
    MambaEvictExcessPathStates,
)
from sglang.srt.mem_cache.unified_cache.components.tree_component import (
    CacheTransferPhase,
    ComponentPeekBoundary,
    ComponentType,
    EvictLayer,
    LRURefreshPhase,
    PrepareLoadBackResult,
    PreparePrefetchResult,
    TreeComponent,
    get_and_increase_time_counter,
)
from sglang.srt.runtime_context import get_exec, get_server_args

logger = logging.getLogger(__name__)
_CONVREPLAY_TREE_TRACE = os.environ.get("SGLANG_CONVREPLAY_TREE_TRACE") == "1"

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import Req
    from sglang.srt.mem_cache.cache_init_params import CacheInitParams
    from sglang.srt.mem_cache.unified_cache.cache_action import (
        CacheAction,
        ComponentAction,
    )
    from sglang.srt.mem_cache.unified_radix_cache import (
        NodeId,
        UnifiedRadixCache,
        UnifiedTreeNode,
    )


_REPLAYSSM_FACTOR_SPAN_KEY = "replayssm_factor_span"
_REPLAYSSM_RECOVERY_BUNDLE_KEY = "replayssm_recovery_bundle"
_REPLAYSSM_VIRTUAL_STATE_KEY = "replayssm_virtual_state"
_REPLAYSSM_PREFIX_STATE_BINDING_KEY = "replayssm_prefix_state_binding"
_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY = "replayssm_deferred_prefix_binding"
_CONVREPLAY_LOGICAL_SPAN_KEY = "convreplay_logical_span"
_CONVREPLAY_LOGICAL_SPAN_DEPENDENCIES_KEY = "convreplay_logical_span_dependencies"
_CONVREPLAY_SOURCE_STATES_KEY = "convreplay_source_states"


def _convreplay_trace_context(req: Req) -> tuple[str, str]:
    custom = getattr(getattr(req, "sampling_params", None), "custom_params", None)
    if not isinstance(custom, dict):
        return "", ""
    return (
        str(custom.get("convreplay_trace_role", "")),
        str(custom.get("convreplay_trace_group", "")),
    )


class MambaComponent(TreeComponent):
    component_type = ComponentType.MAMBA

    def __init__(self, cache: UnifiedRadixCache, params: CacheInitParams):
        from sglang.srt.mem_cache.memory_pool import HybridReqToTokenPool

        assert isinstance(params.req_to_token_pool, HybridReqToTokenPool), (
            f"MambaComponent requires HybridReqToTokenPool, got {type(params.req_to_token_pool)}"
        )
        if not params.enable_mamba_extra_buffer:
            assert params.page_size == 1, (
                f"MambaComponent requires page_size=1 when mamba_extra_buffer is disabled, got {params.page_size}"
            )
        super().__init__(cache, params)
        self._evict_replayssm_factor_pages = False
        self.mamba_cache_chunk_size = get_server_args().mamba_cache_chunk_size
        self.mamba_max_states_per_path = get_exec().mamba.mamba_max_states_per_path
        self.enable_replayssm_factor_prefix_cache = (
            get_server_args().enable_linear_replayssm_factor_prefix_cache
        )
        prefix_runtime = getattr(
            params.req_to_token_pool, "replayssm_prefix_runtime", None
        )
        if prefix_runtime is not None:
            prefix_runtime.attach_radix_binding_owner(self)
        # HiCache state
        self._mamba_pool_host = None  # set to host mamba pool when HiCache enabled

    def value_len(self, node: UnifiedTreeNode) -> int:
        cd = node.component_data[self.component_type]
        if (
            cd.metadata.get(_REPLAYSSM_RECOVERY_BUNDLE_KEY) is not None
            or cd.metadata.get(_REPLAYSSM_VIRTUAL_STATE_KEY) is not None
            or cd.metadata.get(_REPLAYSSM_PREFIX_STATE_BINDING_KEY) is not None
            or cd.metadata.get(_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY) is not None
        ):
            return 0
        return len(cd.value) if cd.value is not None else 0

    def detach_planner_state_bindings(self, bindings):
        bindings = tuple(dict.fromkeys(bindings))
        if not bindings:
            return ReplaySSMRadixRetirementResult()
        wanted = set(bindings)
        nodes_by_binding = defaultdict(list)
        lru = self.tree_core.lru_lists[self.component_type]
        for node in tuple(lru.cache.values()):
            metadata = node.component_data[self.component_type].metadata
            binding = metadata.get(_REPLAYSSM_PREFIX_STATE_BINDING_KEY)
            deferred = metadata.get(_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY)
            dependencies = {binding}
            if deferred is not None:
                dependencies.add(deferred.source)
            for dependency in dependencies & wanted:
                nodes_by_binding[dependency].append(node)
        missing = tuple(binding for binding in bindings if binding not in nodes_by_binding)
        blocked = tuple(
            binding
            for binding in bindings
            if any(
                node.component_data[self.component_type].lock_ref > 0
                or node.component_data[self.component_type].session_ref > 0
                for node in nodes_by_binding.get(binding, ())
            )
        )
        if blocked:
            return ReplaySSMRadixRetirementResult(
                blocked=blocked, missing=missing
            )

        device_frees = defaultdict(list)
        host_frees = defaultdict(list)
        detached = set()
        for binding in bindings:
            for node in nodes_by_binding.get(binding, ()):
                if id(node) in detached:
                    continue
                detached.add(id(node))
                self.tree_core._evict_component_and_detach_lru(
                    node,
                    self,
                    device_frees,
                    host_frees,
                    target=EvictLayer.DEVICE,
                )
        return ReplaySSMRadixRetirementResult(
            retired=tuple(
                binding for binding in bindings if binding in nodes_by_binding
            ),
            missing=missing,
        )

    def _inc_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        cd = leaf.component_data[self.component_type]
        cd.session_ref += 1
        if cd.session_ref == 1:
            self._refresh_session_partition(leaf)

    def _dec_session_coverage(self, session_id: str, leaf: UnifiedTreeNode) -> None:
        cd = leaf.component_data[self.component_type]
        assert cd.session_ref > 0
        cd.session_ref -= 1
        if cd.session_ref == 0:
            self._refresh_session_partition(leaf)

    def _advance_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        old_ancestor: Optional[UnifiedTreeNode],
    ) -> None:
        self._inc_session_coverage(session_id, leaf)
        if old_ancestor is not None:
            self._dec_session_coverage(session_id, old_ancestor)

    def _recede_session_coverage(
        self,
        session_id: str,
        leaf: UnifiedTreeNode,
        fallback: Optional[UnifiedTreeNode],
    ) -> None:
        self._dec_session_coverage(session_id, leaf)
        if fallback is not None:
            self._inc_session_coverage(session_id, fallback)

    def refresh_lru(
        self,
        phase: LRURefreshPhase,
        node: UnifiedTreeNode,
        root_node: UnifiedTreeNode,
    ) -> None:
        # A match consumes only best_match_node's mamba state (cf. inc_lock_ref,
        # which locks just this node's mamba value), unlike Full whose whole matched
        # path is reused as prefix. Refreshing ancestors would keep a whole session's
        # states adjacent in the mamba LRU and evict cold sessions wholesale, so touch
        # only the used state. New leaf states enter the LRU via
        # commit_insert_component_data, so the insert walk (WALKDOWN) is a no-op here.
        ct = self.component_type
        match phase:
            case LRURefreshPhase.WALKDOWN:
                return
            case LRURefreshPhase.MATCH_END:
                if node.component_data[ct].value is not None:
                    self.tree_core.lru_lists[ct].reset_node_mru(node)
            case LRURefreshPhase.INSERT_END:
                return
            case _:
                raise ValueError(f"Unknown LRURefreshPhase: {phase}")

    def create_match_validator(
        self, match_device_only: bool = False
    ) -> Callable[[UnifiedTreeNode], bool]:
        ct = self.component_type

        def has_device_state(node: UnifiedTreeNode) -> bool:
            cd = node.component_data[ct]
            logical_span = cd.metadata.get(_CONVREPLAY_LOGICAL_SPAN_KEY)
            if logical_span is not None:
                runtime = getattr(
                    self.cache.req_to_token_pool, "_convreplay_runtime_manager", None
                )
                if runtime is not None and runtime.has_logical_span(
                    logical_span, self._node_prefix_len(node)
                ):
                    return True
            source_states = cd.metadata.get(_CONVREPLAY_SOURCE_STATES_KEY)
            if source_states:
                runtime = getattr(
                    self.cache.req_to_token_pool, "_convreplay_runtime_manager", None
                )
                if runtime is not None and any(
                    runtime.has_source_state(binding)
                    for binding in source_states.values()
                ):
                    return True
            binding = cd.metadata.get(_REPLAYSSM_PREFIX_STATE_BINDING_KEY)
            if binding is not None:
                runtime = getattr(
                    self.cache.req_to_token_pool, "replayssm_prefix_runtime", None
                )
                return runtime is not None and runtime.has_state_binding(binding)
            deferred = cd.metadata.get(_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY)
            if deferred is not None:
                runtime = getattr(
                    self.cache.req_to_token_pool, "replayssm_prefix_runtime", None
                )
                planner = (
                    None if runtime is None else getattr(runtime, "online_planner", None)
                )
                validate = getattr(planner, "validate_deferred_prefix_binding", None)
                return validate is not None and validate(deferred)
            return cd.value is not None

        if match_device_only:
            return has_device_state

        # HiCache: evicted + backuped (host_value present) is also a valid match
        return lambda node: (
            has_device_state(node) or node.component_data[ct].host_value is not None
        )

    def peek_match_boundary(
        self, child: UnifiedTreeNode, boundary: int, *, virtual_split: bool
    ) -> ComponentPeekBoundary:
        """Whether a read-only Mamba boundary is valid and provably exact."""
        cd = child.component_data[self.component_type]
        if not virtual_split:
            return super().peek_match_boundary(
                child, boundary, virtual_split=False
            )

        runtime = getattr(
            self.cache.req_to_token_pool, "_convreplay_runtime_manager", None
        )
        handled_metadata = {
            _CONVREPLAY_LOGICAL_SPAN_KEY,
            _CONVREPLAY_LOGICAL_SPAN_DEPENDENCIES_KEY,
        }
        if set(cd.metadata) - handled_metadata:
            return ComponentPeekBoundary(
                valid=False,
                exact=False,
                unsupported_reason="mamba-unhandled-split-metadata",
            )
        bindings = list(
            cd.metadata.get(_CONVREPLAY_LOGICAL_SPAN_DEPENDENCIES_KEY, {}).values()
        )
        logical_span = cd.metadata.get(_CONVREPLAY_LOGICAL_SPAN_KEY)
        if logical_span is not None:
            bindings.append(logical_span)
        if bindings and runtime is None:
            return ComponentPeekBoundary(
                valid=False,
                exact=False,
                unsupported_reason="mamba-runtime-unavailable",
            )
        valid = any(
            binding.source < boundary <= binding.stop
            and runtime.has_logical_span(binding, boundary)
            for binding in bindings
        )
        return ComponentPeekBoundary(valid=valid, exact=True)

    def finalize_match_result_in_tree_core(
        self,
        result: MatchResult,
        params: MatchPrefixParams,
        value_chunks: list[torch.Tensor],
        best_value_len: int,
    ) -> MatchResult:
        last_node = result.best_match_node

        mamba_boundary_len = len(result.device_indices) + result.host_hit_length

        # Full KV may extend beyond the latest reusable Mamba state. The branching
        # point is the last Mamba-cache-chunk-aligned position within the Full-KV hit
        # that lies beyond the current Mamba boundary.
        aligned_seqlen = (
            result.full_kv_hit_length // self.mamba_cache_chunk_size
        ) * self.mamba_cache_chunk_size
        branching_seqlen = (
            aligned_seqlen if aligned_seqlen > mamba_boundary_len else None
        )

        # HiCache: if mamba was evicted from device but has host backup,
        # ensure mamba_host_hit_length >= 1 so load_back is triggered.
        if self.has_host_value_only(last_node):
            result = result._replace(
                mamba_host_hit_length=max(result.mamba_host_hit_length, 1)
            )

        return result._replace(mamba_branching_seqlen=branching_seqlen)

    def finalize_match_result_in_cache(
        self, params: MatchPrefixParams, result: MatchResult
    ) -> MatchResult:
        # Copy-on-write the matched device mamba state into a per-request slot.
        if not params.cow_mamba:
            return result
        if params.convreplay_restore_endpoint is not None:
            req = params.req
            assert req is not None
            if req.mamba_pool_idx is None:
                req.mamba_pool_idx = self._alloc_mamba_slot()[0]
            req.mamba_needs_clear = False
            return result
        node = self.tree_core.node_by_id(result.best_match_node)
        cd = node.component_data[self.component_type]
        logical_span = cd.metadata.get(
            _CONVREPLAY_LOGICAL_SPAN_KEY
        )
        if logical_span is not None and cd.value is None:
            endpoint = len(result.device_indices)
            runtime = getattr(
                self.cache.req_to_token_pool, "_convreplay_runtime_manager", None
            )
            align = getattr(runtime, "align_restore_endpoint", None)
            if align is not None:
                # Tree-node restores stop on the chunk lattice; the tail of
                # the matched Full-KV prefix is recomputed by this request.
                endpoint = align(endpoint)
                if endpoint <= 0:
                    # A sub-chunk Factor hit has no lattice restore point:
                    # report a miss instead of reusing Full KV without State.
                    root = self.cache.root_node_handle(extra_key=params.key.extra_key)
                    return result._replace(
                        device_indices=result.device_indices[:0],
                        last_device_node=root,
                        last_host_node=root,
                        best_match_node=root,
                        mamba_host_hit_length=0,
                        convreplay_restore_accepted=False,
                    )
            if runtime is not None and endpoint > 0 and runtime.has_logical_span(
                logical_span, endpoint
            ):
                if endpoint < len(result.device_indices):
                    result = result._replace(
                        device_indices=result.device_indices[:endpoint]
                    )
                if not runtime.ensure_logical_factor_view(logical_span, endpoint):
                    raise RuntimeError("ConvReplay logical State lost its Factor view")
                req = params.req
                assert req is not None
                if req.mamba_pool_idx is None:
                    req.mamba_pool_idx = self._alloc_mamba_slot()[0]
                req.mamba_needs_clear = False
                custom = req.sampling_params.custom_params
                if not isinstance(custom, dict):
                    custom = {}
                    req.sampling_params.custom_params = custom
                custom["convreplay_restore_endpoint"] = endpoint
                custom["convreplay_restore_group"] = logical_span.group
                logger.info(
                    "ConvReplay tree logical State route group=%s source=%d "
                    "endpoint=%d stop=%d",
                    logical_span.group,
                    logical_span.source,
                    endpoint,
                    logical_span.stop,
                )
                return result._replace(convreplay_restore_accepted=True)
        if cd.value is None:
            source_states = cd.metadata.get(_CONVREPLAY_SOURCE_STATES_KEY)
            runtime = getattr(
                self.cache.req_to_token_pool, "_convreplay_runtime_manager", None
            )
            if source_states and runtime is not None:
                for binding in source_states.values():
                    if not runtime.has_source_state(binding):
                        continue
                    req = params.req
                    assert req is not None
                    if req.mamba_pool_idx is None:
                        req.mamba_pool_idx = self._alloc_mamba_slot()[0]
                    req.mamba_needs_clear = False
                    custom = req.sampling_params.custom_params
                    if not isinstance(custom, dict):
                        custom = {}
                        req.sampling_params.custom_params = custom
                    custom["convreplay_restore_endpoint"] = binding.endpoint
                    custom["convreplay_restore_group"] = binding.group
                    return result._replace(convreplay_restore_accepted=True)
        src_index = self.tree_core.get_component_device_value(
            result.best_match_node, self.component_type
        )
        if src_index is None:
            return result
        req = params.req
        assert req is not None
        recovery_bundle = node.component_data[self.component_type].metadata.get(
            _REPLAYSSM_RECOVERY_BUNDLE_KEY
        )
        virtual_state = node.component_data[self.component_type].metadata.get(
            _REPLAYSSM_VIRTUAL_STATE_KEY
        )
        prefix_state_binding = node.component_data[self.component_type].metadata.get(
            _REPLAYSSM_PREFIX_STATE_BINDING_KEY
        )
        deferred_binding = node.component_data[self.component_type].metadata.get(
            _REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY
        )
        if deferred_binding is not None:
            if req.mamba_pool_idx is None:
                req.mamba_pool_idx = self._alloc_mamba_slot()[0]
            req.replayssm_prefix_state_binding = deferred_binding.target
            req.replayssm_deferred_prefix_binding = deferred_binding
            req.mamba_needs_clear = False
            return result
        if prefix_state_binding is not None:
            if req.mamba_pool_idx is None:
                req.mamba_pool_idx = self._alloc_mamba_slot()[0]
            req.replayssm_prefix_state_binding = prefix_state_binding
            req.mamba_needs_clear = False
            return result
        logical_hit = (
            recovery_bundle is not None or virtual_state is not None
        ) and get_server_args().linear_replayssm_factor_prefix_hit_mode == "logical"
        if logical_hit:
            assert req.mamba_logical_cursor is None
            if virtual_state is not None:
                req.mamba_logical_cursor = (
                    self.cache.req_to_token_pool.acquire_replayssm_virtual_cursor(
                        virtual_state, logical_seq_len=len(result.device_indices)
                    )
                )
            else:
                req.mamba_logical_cursor = (
                    self.cache.req_to_token_pool.acquire_replayssm_logical_cursor(
                        recovery_bundle, logical_seq_len=len(result.device_indices)
                    )
                )
            req.mamba_needs_clear = False
        elif req.mamba_pool_idx is None:
            dst_index = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
            if dst_index is None:
                # Pin the window via inc/dec_lock_ref so evict's SWA release
                # stops at this request's window boundary instead of walking to
                # root and over-decrementing locks held by other requests.
                lock_result = self.cache.inc_lock_ref(result.best_match_node)
                self.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
                dst_index = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
                self.cache.dec_lock_ref(
                    result.best_match_node, lock_result.to_dec_params()
                )
                assert dst_index is not None, "Can not alloc mamba cache"
            req.mamba_pool_idx = dst_index[0]
        if logical_hit:
            pass
        elif recovery_bundle is not None:
            assert req.mamba_recovery_bundle is None
            self.cache.req_to_token_pool.acquire_replayssm_recovery_bundle(
                recovery_bundle
            )
            req.mamba_recovery_bundle = recovery_bundle
            req.mamba_needs_clear = False
        else:
            req.mamba_cow_src_index = src_index
            req.mamba_needs_clear = False
        factor_span = node.component_data[self.component_type].metadata.get(
            _REPLAYSSM_FACTOR_SPAN_KEY
        )
        if (
            factor_span is not None
            and recovery_bundle is None
            and virtual_state is None
        ):
            assert req.mamba_recovery_factor_span is None
            self.cache.req_to_token_pool.acquire_replayssm_factor_span(factor_span)
            req.mamba_recovery_factor_span = factor_span
        if (
            factor_span is None
            and recovery_bundle is None
            and virtual_state is None
            and self.cache.req_to_token_pool.replayssm_recovery_bundle_pool is not None
        ):
            req.mamba_recovery_source_key = ("unified", node.id)
            req.mamba_recovery_source_prefix_len = len(result.device_indices)
        return result

    def commit_insert_component_data(
        self,
        node: UnifiedTreeNode,
        is_new_leaf: bool,
        params: InsertParams,
        result: InsertResult,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        if params.mamba_planner_managed and params.mamba_value is None:
            return
        assert params.mamba_value is not None
        cd = node.component_data[self.component_type]
        physical_size = (
            0
            if params.mamba_recovery_bundle is not None
            or params.mamba_virtual_state is not None
            or params.mamba_prefix_state_binding is not None
            or params.mamba_deferred_prefix_binding is not None
            else len(params.mamba_value)
        )
        if is_new_leaf:
            cd.value = params.mamba_value
            if params.mamba_factor_span is not None:
                cd.metadata[_REPLAYSSM_FACTOR_SPAN_KEY] = params.mamba_factor_span
            if params.mamba_recovery_bundle is not None:
                cd.metadata[_REPLAYSSM_RECOVERY_BUNDLE_KEY] = (
                    params.mamba_recovery_bundle
                )
            if params.mamba_virtual_state is not None:
                cd.metadata[_REPLAYSSM_VIRTUAL_STATE_KEY] = params.mamba_virtual_state
            if params.mamba_prefix_state_binding is not None:
                cd.metadata[_REPLAYSSM_PREFIX_STATE_BINDING_KEY] = (
                    params.mamba_prefix_state_binding
                )
            if params.mamba_deferred_prefix_binding is not None:
                cd.metadata[_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY] = (
                    params.mamba_deferred_prefix_binding
                )
            self.tree_core.lru_lists[self.component_type].insert_mru(node)
            self.tree_core.component_evictable_size_[self.component_type] += (
                physical_size
            )
            self._emit_excess_path_states_eviction(node, cache_actions)
            return
        if cd.value is None:
            cd.value = params.mamba_value
            if params.mamba_factor_span is not None:
                cd.metadata[_REPLAYSSM_FACTOR_SPAN_KEY] = params.mamba_factor_span
            if params.mamba_recovery_bundle is not None:
                cd.metadata[_REPLAYSSM_RECOVERY_BUNDLE_KEY] = (
                    params.mamba_recovery_bundle
                )
            if params.mamba_virtual_state is not None:
                cd.metadata[_REPLAYSSM_VIRTUAL_STATE_KEY] = params.mamba_virtual_state
            if params.mamba_prefix_state_binding is not None:
                cd.metadata[_REPLAYSSM_PREFIX_STATE_BINDING_KEY] = (
                    params.mamba_prefix_state_binding
                )
            if params.mamba_deferred_prefix_binding is not None:
                cd.metadata[_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY] = (
                    params.mamba_deferred_prefix_binding
                )
            # move from host LRU to device LRU
            host_lru = self.tree_core.host_lru_lists[self.component_type]
            if host_lru.in_list(node):
                host_lru.remove_node(node)
            self.tree_core.lru_lists[self.component_type].insert_mru(node)
            self.tree_core.component_evictable_size_[self.component_type] += (
                physical_size
            )
            node.last_access_time = get_and_increase_time_counter()
            self._emit_excess_path_states_eviction(node, cache_actions)
            return
        self.tree_core.lru_lists[self.component_type].reset_node_mru(node)
        node.last_access_time = get_and_increase_time_counter()
        result.mamba_exist = True

    def _emit_excess_path_states_eviction(
        self,
        tail: UnifiedTreeNode,
        cache_actions: list[CacheAction | ComponentAction],
    ) -> None:
        """Defer the path-cap eviction so it runs after the insert's BackupKV."""
        if self.mamba_max_states_per_path < 0:
            return
        cache_actions.append(MambaEvictExcessPathStates(tail.id))

    def _evict_excess_path_states(
        self,
        tail: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
    ) -> None:
        """Evict shallow eligible device checkpoints beyond the path cap.

        Full KV and any existing host backup are retained. The tail, forks,
        locked nodes (including a pending backup chain's write-through locks),
        and device leaves are preserved, so the cap is a best-effort soft
        limit. Freed slots are collected into the caller's dicts.
        """
        cap = self.mamba_max_states_per_path
        if cap < 0:
            return

        ct = self.component_type
        holders = []
        node = tail
        while node is not None and node is not self.tree_core.root_node:
            if node.component_data[ct].value is not None:
                holders.append(node)
            node = node.parent

        excess = len(holders) - cap
        if excess <= 0:
            return

        tracker = {component: 0 for component in self.cache.tree_components}
        for node in reversed(holders):
            if excess <= 0 or node is tail:
                break
            if node.component_data[ct].lock_ref > 0 or len(node.children) != 1:
                continue
            if node in self.tree_core.evictable_device_leaves:
                continue
            self.tree_core._evict_component_and_detach_lru(
                node,
                self,
                device_frees,
                host_frees,
                target=EvictLayer.DEVICE,
                tracker=tracker,
            )
            self.tree_core._cascade_evict(node, self, tracker, device_frees, host_frees)
            excess -= 1

    def can_split_for_maintenance(self, node: UnifiedTreeNode) -> bool:
        # Legacy logical bindings can materialize a parent value during split.
        # The maintenance path preserves the child's existing LRU entry only.
        metadata = node.component_data[self.component_type].metadata
        return not any(
            metadata.get(key) is not None
            for key in (
                _REPLAYSSM_PREFIX_STATE_BINDING_KEY,
                _REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY,
                _REPLAYSSM_RECOVERY_BUNDLE_KEY,
                _REPLAYSSM_VIRTUAL_STATE_KEY,
            )
        )

    def redistribute_on_node_split(
        self, new_parent: UnifiedTreeNode, child: UnifiedTreeNode
    ):
        ct = self.component_type
        parent_cd = new_parent.component_data[ct]
        child_cd = child.component_data[ct]
        parent_cd.value = None
        parent_cd.lock_ref = 0
        parent_cd.session_ref = 0
        parent_cd.session_ids = None
        parent_cd.metadata.pop(_REPLAYSSM_FACTOR_SPAN_KEY, None)
        parent_cd.metadata.pop(_REPLAYSSM_RECOVERY_BUNDLE_KEY, None)
        parent_cd.metadata.pop(_REPLAYSSM_VIRTUAL_STATE_KEY, None)
        parent_cd.metadata.pop(_REPLAYSSM_PREFIX_STATE_BINDING_KEY, None)
        parent_cd.metadata.pop(_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY, None)
        parent_cd.metadata.pop(_CONVREPLAY_LOGICAL_SPAN_KEY, None)
        parent_cd.metadata.pop(_CONVREPLAY_LOGICAL_SPAN_DEPENDENCIES_KEY, None)
        parent_cd.metadata.pop(_CONVREPLAY_SOURCE_STATES_KEY, None)
        parent_length = self._node_prefix_len(new_parent)
        for binding in tuple(
            child_cd.metadata.get(
                _CONVREPLAY_LOGICAL_SPAN_DEPENDENCIES_KEY, {}
            ).values()
        ):
            if binding.source < parent_length <= binding.stop:
                self.cache.track_convreplay_logical_binding(
                    parent_cd.metadata, binding
                )
        logical_span = child_cd.metadata.get(_CONVREPLAY_LOGICAL_SPAN_KEY)
        if (
            logical_span is not None
            and logical_span.source < parent_length
            <= logical_span.stop
        ):
            parent_cd.metadata[_CONVREPLAY_LOGICAL_SPAN_KEY] = logical_span
            self.cache.track_convreplay_logical_binding(child_cd.metadata, logical_span)
            self.cache.track_convreplay_logical_binding(parent_cd.metadata, logical_span)
        runtime = getattr(
            self.cache.req_to_token_pool, "_convreplay_runtime_manager", None
        )
        on_split = getattr(runtime, "on_full_factor_node_split", None)
        if on_split is not None:
            # The tree already changed child.parent/key; the adapter owns the old interval.
            on_split(new_parent, child)
        # HiCache: mamba host_value stays on child (mamba = leaf-only data)
        parent_cd.host_value = None
        parent_cd.host_lock_ref = 0

        bundle = child_cd.metadata.get(_REPLAYSSM_RECOVERY_BUNDLE_KEY)
        child_virtual_state = child_cd.metadata.get(_REPLAYSSM_VIRTUAL_STATE_KEY)
        child_prefix_binding = child_cd.metadata.get(_REPLAYSSM_PREFIX_STATE_BINDING_KEY)
        if child_prefix_binding is not None:
            from sglang.srt.mem_cache.replayssm_prefix_runtime import (
                ReplaySSMLogicalNodeId,
                ReplaySSMPrefixStateBinding,
            )

            runtime = getattr(self.cache.req_to_token_pool, "replayssm_prefix_runtime", None)
            parent_binding = ReplaySSMPrefixStateBinding(
                ReplaySSMLogicalNodeId(
                    child_prefix_binding.node.namespace,
                    self._node_prefix_hash(new_parent),
                    self._node_prefix_len(new_parent),
                ),
                child_prefix_binding.compatibility,
            )
            # Splitting the index must not hide an already resident exact prefix.
            if runtime is not None and runtime.has_state_binding(parent_binding):
                parent_cd.value = child_cd.value.new_zeros(1)
                parent_cd.metadata[_REPLAYSSM_PREFIX_STATE_BINDING_KEY] = parent_binding
            return
        child_deferred = child_cd.metadata.get(
            _REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY
        )
        if child_deferred is not None:
            from sglang.srt.mem_cache.replayssm_prefix_runtime import (
                ReplaySSMDeferredPrefixBinding,
                ReplaySSMLogicalNodeId,
                ReplaySSMPrefixStateBinding,
            )

            parent_length = self._node_prefix_len(new_parent)
            source = child_deferred.source
            if parent_length > source.node.token_length:
                parent_target = ReplaySSMPrefixStateBinding(
                    ReplaySSMLogicalNodeId(
                        namespace=child_deferred.target.node.namespace,
                        prefix_hash=self._node_prefix_hash(new_parent),
                        token_length=parent_length,
                    ),
                    child_deferred.target.compatibility,
                )
                parent_cd.value = child_cd.value.new_zeros(1)
                parent_cd.metadata[_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY] = (
                    ReplaySSMDeferredPrefixBinding(parent_target, source)
                )
            return
        store = getattr(
            self.cache.req_to_token_pool, "replayssm_virtual_state_store", None
        )
        if (
            not getattr(self, "enable_replayssm_factor_prefix_cache", False)
            or (bundle is None and child_virtual_state is None)
            or store is None
            or get_server_args().linear_replayssm_factor_prefix_hit_mode != "logical"
        ):
            return

        from sglang.srt.mem_cache.replayssm_virtual_state import (
            split_replayssm_virtual_state,
            virtual_state_from_recovery_bundle,
        )

        if child_virtual_state is not None:
            descriptor = store.resolve(child_virtual_state)
        else:
            descriptor = virtual_state_from_recovery_bundle(
                bundle, conv_window_length=store.bundle_pool.conv[0].shape[-1]
            )
        checkpoint_seq_len = descriptor.logical_seq_len - descriptor.pending_len
        parent_seq_len = self._node_prefix_len(new_parent)
        prefix_pending_len = parent_seq_len - checkpoint_seq_len
        if 0 <= prefix_pending_len <= descriptor.pending_len:
            # Zero denotes the checkpoint itself; equality denotes the child's
            # endpoint. Both normalize endpoint conv into a cache-owned window.
            parent_descriptor = split_replayssm_virtual_state(
                descriptor, prefix_pending_len=prefix_pending_len
            ).prefix
        else:
            return
        handle = self.cache.req_to_token_pool.publish_replayssm_virtual_state(
            parent_descriptor
        )
        if handle is None:
            return
        assert child_cd.value is not None
        parent_cd.value = child_cd.value.new_tensor([handle.object_id])
        parent_cd.metadata[_REPLAYSSM_VIRTUAL_STATE_KEY] = handle

    @staticmethod
    def _node_prefix_len(node: UnifiedTreeNode) -> int:
        length = 0
        while node.parent is not None:
            length += len(node.key)
            node = node.parent
        return length

    @staticmethod
    def _node_prefix_hash(node: UnifiedTreeNode) -> str:
        import hashlib
        from array import array

        tokens = []
        while node.parent is not None:
            tokens.extend(reversed(node.key.token_ids))
            node = node.parent
        tokens.reverse()
        return hashlib.sha256(array("q", tokens).tobytes()).hexdigest()

    def evict_component(
        self,
        node: UnifiedTreeNode,
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
        target: EvictLayer = EvictLayer.DEVICE,
    ) -> tuple[int, int]:
        cd = node.component_data[self.component_type]
        freed = 0
        host_freed = 0

        # Device layer
        if EvictLayer.DEVICE in target and cd.value is not None:
            factor_span = cd.metadata.get(_REPLAYSSM_FACTOR_SPAN_KEY)
            recovery_bundle = cd.metadata.pop(_REPLAYSSM_RECOVERY_BUNDLE_KEY, None)
            virtual_state = cd.metadata.pop(_REPLAYSSM_VIRTUAL_STATE_KEY, None)
            prefix_state_binding = cd.metadata.pop(
                _REPLAYSSM_PREFIX_STATE_BINDING_KEY, None
            )
            deferred_binding = cd.metadata.pop(
                _REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY, None
            )
            if recovery_bundle is not None:
                self.cache.req_to_token_pool.release_replayssm_recovery_bundle_cache(
                    recovery_bundle
                )
            elif virtual_state is not None:
                self.cache.req_to_token_pool.release_replayssm_virtual_state_cache(
                    virtual_state
                )
            elif prefix_state_binding is None and deferred_binding is None:
                device_frees[self.component_type].append(cd.value)
            physical_freed = (
                0
                if recovery_bundle is not None
                or virtual_state is not None
                or prefix_state_binding is not None
                or deferred_binding is not None
                else len(cd.value)
            )
            if getattr(self, "_evict_replayssm_factor_pages", False) and (
                recovery_bundle is not None
                or virtual_state is not None
                or factor_span is not None
            ):
                freed = 1
            else:
                freed = physical_freed
            self.tree_core.component_evictable_size_[self.component_type] -= (
                physical_freed
            )
            cd.value = None
            factor_span = cd.metadata.pop(_REPLAYSSM_FACTOR_SPAN_KEY, None)
            if factor_span is not None:
                self.cache.req_to_token_pool.release_replayssm_factor_cache(factor_span)

        # Host layer
        host_lru = self.tree_core.host_lru_lists[self.component_type]
        if EvictLayer.HOST in target and cd.host_value is not None:
            host_freed = len(cd.host_value)
            host_frees[self.component_type].append(cd.host_value)
            cd.host_value = None
            if host_lru.in_list(node):
                host_lru.remove_node(node)

        # After device tombstone: if only host_value remains, insert into host LRU
        if (
            target is EvictLayer.DEVICE
            and cd.value is None
            and cd.host_value is not None
        ):
            if not host_lru.in_list(node):
                host_lru.insert_mru(node)

        return freed, host_freed

    def _evict_device_start(self, request_cnt: int) -> None:
        """Begin the device-eviction walk from this component's LRU cursor."""
        self._evict_device_request_cnt = request_cnt
        if self.tree_core.enable_session_radix_cache:
            lru = self.tree_core.lru_lists[self.component_type]
            lru.cursor_begin()
            self._evict_device_cursor = lru.cursor_next()
        else:
            self._evict_device_cursor = self.tree_core.lru_lists[
                self.component_type
            ].get_lru_no_lock()

    def set_replayssm_factor_eviction(self, enabled: bool) -> None:
        self._evict_replayssm_factor_pages = enabled

    def _matches_eviction_resource(self, node: UnifiedTreeNode) -> bool:
        cd = node.component_data[self.component_type]
        recovery_bundle = cd.metadata.get(_REPLAYSSM_RECOVERY_BUNDLE_KEY)
        virtual_state = cd.metadata.get(_REPLAYSSM_VIRTUAL_STATE_KEY)
        prefix_state_binding = cd.metadata.get(_REPLAYSSM_PREFIX_STATE_BINDING_KEY)
        deferred_binding = cd.metadata.get(_REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY)
        factor_span = cd.metadata.get(_REPLAYSSM_FACTOR_SPAN_KEY)
        if getattr(self, "_evict_replayssm_factor_pages", False):
            return (
                recovery_bundle is not None
                or virtual_state is not None
                or factor_span is not None
            )
        if (
            recovery_bundle is not None
            or virtual_state is not None
            or prefix_state_binding is not None
            or deferred_binding is not None
        ):
            return False
        bundle_pool = self.cache.req_to_token_pool.replayssm_recovery_bundle_pool
        return bundle_pool is None or not bundle_pool.has_checkpoint_source(
            ("unified", node.id)
        )

    def _evict_device_next_node(
        self,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
    ) -> Optional[NodeId]:
        """Return the next device-leaf node for the driver to evict, or None.
        Internal nodes are tombstoned inline (no IO). If the previous node's
        eviction removed the cursor, the walk resumes from the partition
        sentinel with session refs on, else it restarts at the LRU tail."""
        ct = self.component_type
        lru = self.tree_core.lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        if self._evict_device_cursor is not None and not lru.in_list(
            self._evict_device_cursor
        ):
            self._evict_device_cursor = (
                lru.cursor_next() if enabled else lru.get_lru_no_lock()
            )
        while (
            tracker[ct] < self._evict_device_request_cnt
            and self._evict_device_cursor is not None
            and lru.in_list(self._evict_device_cursor)
        ):
            x = self._evict_device_cursor
            assert x.component_data[ct].value is not None
            if not self._matches_eviction_resource(x):
                self._evict_device_cursor = (
                    lru.cursor_next() if enabled else lru.get_prev_no_lock(x)
                )
                continue
            if x in self.tree_core.evictable_device_leaves and (
                not enabled or self._can_evict_leaf_atomically(x)
            ):
                self._evict_device_cursor = (
                    lru.cursor_next() if enabled else lru.get_prev_no_lock(x)
                )
                return x.id
            if not enabled:
                x_next = lru.get_prev_no_lock(x)
            self.tree_core._evict_component_and_detach_lru(
                x,
                self,
                target=EvictLayer.DEVICE,
                tracker=tracker,
                device_frees=device_frees,
                host_frees=host_frees,
            )
            self.tree_core._cascade_evict(
                x, self, tracker, device_frees=device_frees, host_frees=host_frees
            )
            self._evict_device_cursor = lru.cursor_next() if enabled else x_next
        return None

    def _evict_device_end(self) -> None:
        """Clear the device-eviction walk cursor state."""
        if self.tree_core.enable_session_radix_cache:
            self.tree_core.lru_lists[self.component_type].cursor_end()
        self._evict_device_cursor = None

    def acquire_component_lock(
        self,
        node: UnifiedTreeNode,
        result: IncLockRefResult,
        lock_host: bool = False,
    ) -> IncLockRefResult:
        ct = self.component_type
        if node is self.tree_core.root_node:
            return result
        cd = node.component_data[ct]
        value = cd.host_value if lock_host else cd.value
        # A node in skip_lock_node_ids was a tombstone when this lock was acquired.
        if value is None:
            result.skip_lock_node_ids.setdefault(ct, set()).add(node.id)
            return result

        if lock_host:
            if cd.host_lock_ref == 0:
                host_lru = self.tree_core.host_lru_lists[ct]
                if host_lru.in_list(node):
                    host_lru.remove_node(node)
            cd.host_lock_ref += 1
        else:
            if cd.lock_ref == 0:
                vlen = self.value_len(node)
                self.tree_core.component_evictable_size_[ct] -= vlen
                self.tree_core.component_protected_size_[ct] += vlen
            cd.lock_ref += 1
        return result

    def release_component_lock(
        self,
        node: UnifiedTreeNode,
        params: Optional[DecLockRefParams],
        lock_host: bool = False,
    ) -> None:
        ct = self.component_type
        if node is self.tree_core.root_node:
            return
        cd = node.component_data[ct]
        skip_lock_node_ids = params.skip_lock_node_ids.get(ct, ()) if params else ()
        if node.id in skip_lock_node_ids:
            return

        if lock_host:
            cd.host_lock_ref -= 1
            if cd.host_lock_ref == 0 and cd.value is None and cd.host_value is not None:
                host_lru = self.tree_core.host_lru_lists[ct]
                if not host_lru.in_list(node):
                    host_lru.insert_mru(node)
            return

        if cd.lock_ref > 0:
            if cd.lock_ref == 1:
                vlen = self.value_len(node)
                self.tree_core.component_evictable_size_[ct] += vlen
                self.tree_core.component_protected_size_[ct] -= vlen
            cd.lock_ref -= 1

    def _alloc_mamba_slot(self) -> torch.Tensor:
        """Allocate one mamba pool slot, evicting if necessary."""
        slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        if slot is None:
            self.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
            slot = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
            assert slot is not None, "Can not alloc mamba cache"
        return slot

    @property
    def int8_ckpt_pool(self):
        return getattr(self.cache.req_to_token_pool, "mamba_ckpt_pool", None)

    def _alloc_int8_ckpt_slot(self) -> torch.Tensor:
        slot = self.int8_ckpt_pool.alloc(1)
        if slot is None:
            self.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
            slot = self.int8_ckpt_pool.alloc(1)
            assert slot is not None, "Can not alloc int8 mamba checkpoint slot"
        return slot

    def _commit_int8_checkpoint(self, active_slots: torch.Tensor) -> torch.Tensor:
        ckpt_slot = self._alloc_int8_ckpt_slot()
        self.int8_ckpt_pool.store_from_active(
            self.cache.req_to_token_pool.mamba_pool,
            active_slots.view(-1),
            ckpt_slot,
        )
        return ckpt_slot

    def _free_mamba_value(self, mamba_value: torch.Tensor) -> None:
        if self.int8_ckpt_pool is not None:
            self.int8_ckpt_pool.free(mamba_value)
        else:
            self.cache.req_to_token_pool.mamba_allocator.free(mamba_value)

    def prepare_for_caching_req(
        self,
        req: Req,
        insert_params: InsertParams,
        token_ids_len: int,
        is_finished: bool,
    ) -> Optional[int]:
        if getattr(get_server_args(), "convreplay_online_cache_budget", None) is not None:
            # Publish Full-KV normally. Selected recurrent payloads are copied
            # and bound by ConvReplay; active/tracking slots stay request-local.
            insert_params.mamba_planner_managed = True
            return token_ids_len
        if req.mamba_logical_cursor is not None:
            if not is_finished:
                # Unfinished logical cursors keep their private tail request-local.
                return 0
            handle = (
                self.cache.req_to_token_pool.try_publish_replayssm_logical_endpoint(
                    req, cache_len=token_ids_len
                )
            )
            if handle is None:
                return 0
            insert_params.mamba_virtual_state = handle
            insert_params.mamba_value = torch.tensor(
                [handle.object_id],
                dtype=torch.int64,
                device=self.cache.req_to_token_pool.device,
            )
            return token_ids_len
        planner_managed = (
            not self.cache.enable_mamba_extra_buffer
            and getattr(
                get_server_args(),
                "linear_replayssm_prefix_static_policy",
                "all_factor",
            )
            in (
                "planner_v2",
                "planner_v3_cluster",
                "planner_v3_cluster_milp_shadow",
                "planner_v3_cluster_milp_advisory",
                "planner_v3_cluster_milp_authoritative",
                "planner_v3_cluster_manual",
            )
        )
        if planner_managed:
            insert_params.mamba_planner_managed = True
            runtime = getattr(
                self.cache.req_to_token_pool, "replayssm_prefix_runtime", None
            )
            binding = getattr(req, "replayssm_prefix_state_binding", None)
            if binding is not None and (
                runtime is None or not runtime.has_state_binding(binding)
            ):
                binding = None
            track_index = getattr(req, "replayssm_seed_track_idx", None)
            track_length = getattr(req, "replayssm_seed_track_length", None)
            should_advance_seed = track_length is not None and (
                binding is None or track_length > binding.node.token_length
            )
            if should_advance_seed and runtime is not None and track_index is not None:
                # Forward has completed and owns a private active State. A
                # full prefix State pool may need to retire this request's old
                # cache source before publishing the captured replacement.
                if (
                    getattr(get_server_args(), "linear_replayssm_planner_recovery_mode", "legacy")
                    == "selected"
                ):
                    self._release_consumed_planner_state_lock(req)
                token_ids = (req.origin_input_ids + req.output_ids)[:token_ids_len]
                previous_binding = binding
                try:
                    active_slot = int(
                        self.cache.req_to_token_pool.translate_mamba_indices(
                            track_index.view(1)
                        )[0].item()
                    )
                    binding = runtime.capture_seed_state(
                        token_ids=token_ids,
                        token_length=track_length,
                        extra_key=req.extra_key,
                        active_slot=active_slot,
                        endpoint=getattr(req, "replayssm_seed_track_endpoint", True),
                    )
                    if binding is None:
                        binding = (
                            previous_binding
                            if previous_binding is not None
                            and runtime.has_state_binding(previous_binding)
                            else None
                        )
                finally:
                    self.cache.req_to_token_pool.release_replayssm_seed_track_slot(req)
            if binding is not None:
                if getattr(req, "replayssm_factor_capture_run", None) is not None:
                    from sglang.srt.mem_cache.replayssm_prefix_capture import (
                        finish_capture_run,
                    )

                    binding = finish_capture_run(
                        req, self.cache.req_to_token_pool, runtime, binding
                    )
                capture_edge = getattr(req, "replayssm_factor_capture_edge", None)
                capture_length = getattr(req, "replayssm_factor_capture_length", None)
                if (
                    runtime is not None
                    and capture_edge is not None
                    and capture_length is not None
                ):
                    layout = runtime.desired_store.get(
                        capture_edge.parent.namespace, binding.compatibility
                    )
                    if (
                        layout is not None
                        and capture_edge in layout.factor_replicas
                        and (
                            capture_edge.parent == binding.node
                            or (
                                runtime.canonical_factor_groups
                                and getattr(req, "replayssm_factor_capture_origin", None) is not None
                                and binding.node.token_length <= capture_edge.parent.token_length
                                and capture_edge.parent.namespace == binding.node.namespace
                            )
                        )
                    ):
                        pool = self.cache.req_to_token_pool
                        span = (
                            pool.freeze_replayssm_factor_page(
                                req, valid_length=capture_length
                            )
                            if is_finished
                            else pool.rotate_replayssm_factor_page(
                                req, valid_length=capture_length
                            )
                        )
                        if span is not None:
                            runtime.offer_factor_block(
                                edge=capture_edge,
                                compatibility=binding.compatibility,
                                spans=(span,),
                                adopt_cache_refs=True,
                                endpoint=capture_edge in layout.endpoint_factors,
                                canonical_origin=getattr(req, "replayssm_factor_capture_origin", None),
                            )
                            runtime.reconcile(layout)
                            logical_binding = type(binding)(
                                capture_edge.child, binding.compatibility
                            )
                            if runtime.has_state_binding(logical_binding):
                                binding = logical_binding
                    req.replayssm_factor_capture_edge = None
                    req.replayssm_factor_capture_length = None
                    req.replayssm_factor_capture_start = 0
                    req.replayssm_factor_capture_origin = None
                segmented_edge = getattr(
                    req, "replayssm_segmented_factor_capture_edge", None
                )
                if (
                    runtime is not None
                    and segmented_edge is not None
                    and segmented_edge.parent == binding.node
                ):
                    logical_binding = type(binding)(
                        segmented_edge.child, binding.compatibility
                    )
                    if runtime.has_state_binding(logical_binding):
                        binding = logical_binding
                    req.replayssm_segmented_factor_capture_edge = None
                planner = (
                    None if runtime is None else getattr(runtime, "online_planner", None)
                )
                prepare_deferred = getattr(
                    planner, "prepare_deferred_prefix_binding", None
                )
                deferred = (
                    None
                    if prepare_deferred is None
                    or binding.node.token_length >= token_ids_len
                    else prepare_deferred(
                        token_ids=req.origin_input_ids + req.output_ids,
                        target_length=token_ids_len,
                        extra_key=req.extra_key,
                    )
                )
                if deferred is not None:
                    req.replayssm_prefix_state_binding = deferred.target
                    req.replayssm_deferred_prefix_binding = deferred
                    insert_params.mamba_deferred_prefix_binding = deferred
                    insert_params.mamba_value = torch.zeros(
                        1,
                        dtype=torch.int64,
                        device=self.cache.req_to_token_pool.device,
                    )
                    return token_ids_len
                req.replayssm_prefix_state_binding = binding
                insert_params.mamba_prefix_state_binding = binding
                insert_params.mamba_value = torch.zeros(
                    1,
                    dtype=torch.int64,
                    device=self.cache.req_to_token_pool.device,
                )
                return min(token_ids_len, binding.node.token_length)
            return 0
        cache_len = token_ids_len
        # A finished ReplaySSM request may publish its active checkpoint plus
        # factor suffix under either scheduler strategy. extra_buffer's tracked
        # ping-pong state remains the deterministic fallback when no bundle can
        # be committed.
        pending_len = 0
        if is_finished:
            write_pos_buf = self.cache.req_to_token_pool.mamba_pool.replayssm_write_pos
            if write_pos_buf is not None:
                pending_len = int(write_pos_buf[req.mamba_pool_idx].item())
                if (
                    pending_len > 0
                    and self.enable_replayssm_factor_prefix_cache
                    and self.cache.req_to_token_pool.replayssm_factor_page_allocator
                    is not None
                ):
                    insert_params.mamba_factor_span = (
                        self.cache.req_to_token_pool.freeze_replayssm_factor_page(
                            req, valid_length=pending_len
                        )
                    )
                else:
                    cache_len -= pending_len
                write_pos_buf[req.mamba_pool_idx] = 0
        if (
            self.cache.enable_mamba_extra_buffer
            and insert_params.mamba_factor_span is None
            and req.mamba_last_track_seqlen is not None
        ):
            cache_len = req.mamba_last_track_seqlen

        if is_finished:
            if cache_len is None:
                cache_len = 0
            if insert_params.mamba_factor_span is not None:
                recovery_bundle = (
                    self.cache.req_to_token_pool.try_commit_replayssm_recovery_bundle(
                        req,
                        factor_span=insert_params.mamba_factor_span,
                        cache_len=cache_len,
                    )
                )
                if recovery_bundle is not None:
                    insert_params.mamba_factor_span = None
                    insert_params.mamba_recovery_bundle = recovery_bundle
                    insert_params.mamba_value = torch.tensor(
                        [recovery_bundle.endpoint_id],
                        dtype=torch.int64,
                        device=self.cache.req_to_token_pool.device,
                    )
                    return cache_len
                if self.cache.enable_mamba_extra_buffer:
                    # A tracked ping-pong slot is a checkpoint only at
                    # mamba_last_track_seqlen. Without a RecoveryBundle, the
                    # pending factor suffix cannot extend that physical state.
                    self.cache.req_to_token_pool.release_replayssm_factor_cache(
                        insert_params.mamba_factor_span
                    )
                    insert_params.mamba_factor_span = None
                    cache_len = req.mamba_last_track_seqlen or 0
            if self.cache.enable_mamba_extra_buffer:
                keep_idx = self.cache.req_to_token_pool.get_mamba_ping_pong_keep_idx(
                    req
                )
                active_value = (
                    req.mamba_ping_pong_track_buffer[keep_idx].unsqueeze(-1).clone()
                )
            else:
                active_value = req.mamba_pool_idx.unsqueeze(-1).clone()
            custom = getattr(getattr(req, "sampling_params", None), "custom_params", None)
            preserve_full_kv = isinstance(custom, dict) and bool(
                custom.get("convreplay_preserve_full_kv")
            )
            kv_keep_end = (
                int(custom.get("convreplay_kv_keep_end") or 0)
                if isinstance(custom, dict)
                else 0
            )
            if cache_len <= 0:
                kv_keep_end = 0
            if (
                (preserve_full_kv or kv_keep_end > cache_len > 0)
                and cache_len < token_ids_len
                and insert_params.mamba_prefix_len is None
            ):
                insert_params.mamba_prefix_len = cache_len
            trace_role, trace_group = _convreplay_trace_context(req)
            if _CONVREPLAY_TREE_TRACE and trace_role:
                logger.info(
                    "ConvReplayTreeTrace event=mamba_prepare role=%s group=%s "
                    "token_ids_len=%d pending_len=%d last_track=%s cache_len=%d "
                    "factor_span=%s extra_buffer=%s",
                    trace_role,
                    trace_group,
                    token_ids_len,
                    pending_len,
                    req.mamba_last_track_seqlen,
                    cache_len,
                    insert_params.mamba_factor_span is not None,
                    self.cache.enable_mamba_extra_buffer,
                )
            if self.int8_ckpt_pool is not None:
                insert_params.mamba_value = self._commit_int8_checkpoint(active_value)
            else:
                insert_params.mamba_value = active_value
            if preserve_full_kv:
                return token_ids_len
            return max(cache_len, min(token_ids_len, kv_keep_end))
        else:
            if cache_len is None:
                return 0
            # Donate the mamba index to the radix cache instead of copying.
            if self.int8_ckpt_pool is not None:
                if self.cache.enable_mamba_extra_buffer:
                    new_slot = self._alloc_mamba_slot()
                    src_active = (
                        self.cache.req_to_token_pool.donate_mamba_ping_pong_slot(
                            req, new_slot
                        )
                    )
                    mamba_value_donated = self._commit_int8_checkpoint(src_active)
                    self.cache.req_to_token_pool.mamba_allocator.free(src_active)
                else:
                    mamba_value_donated = self._commit_int8_checkpoint(
                        req.mamba_pool_idx.view(-1)
                    )
            elif self.cache.enable_mamba_extra_buffer:
                new_slot = self._alloc_mamba_slot()
                mamba_value_donated = (
                    self.cache.req_to_token_pool.donate_mamba_ping_pong_slot(
                        req, new_slot
                    )
                )
            else:
                mamba_value_donated = self._alloc_mamba_slot()
                # mamba_pool is a pure PHYSICAL store; translate both slot ids
                # virtual->physical (identity for the non-unified memory pool) first.
                translate = self.cache.req_to_token_pool.translate_mamba_indices
                self.cache.req_to_token_pool.mamba_pool.copy_from(
                    translate(req.mamba_pool_idx.unsqueeze(0)),
                    translate(mamba_value_donated),
                )
            insert_params.mamba_value = mamba_value_donated
            return cache_len

    def _release_consumed_planner_state_lock(self, req) -> None:
        """Release only this request's consumed State lock, keeping KV pinned."""
        node = self.tree_core.node_by_id(req.last_node)
        ct = self.component_type
        skipped = getattr(req, "skip_lock_node_ids", None) or {}
        if node is self.tree_core.root_node or node.id in skipped.get(ct, ()):
            return
        self.release_component_lock(
            node, DecLockRefParams(skip_lock_node_ids=skipped)
        )
        # The ordinary request cleanup must not release this lock a second
        # time, especially if another request still owns the same State.
        skipped = {kind: set(ids) for kind, ids in skipped.items()}
        skipped.setdefault(ct, set()).add(node.id)
        req.skip_lock_node_ids = skipped

    def cleanup_after_caching_req(
        self,
        req: Req,
        is_finished: bool,
        insert_result: Optional[InsertResult] = None,
        insert_params: Optional[InsertParams] = None,
    ) -> None:
        if insert_params is not None and insert_params.mamba_planner_managed:
            self.cache.req_to_token_pool.release_replayssm_seed_track_slot(req)
            if is_finished:
                self.cache.req_to_token_pool.free_mamba_cache(req)
            return
        if is_finished:
            if req.mamba_logical_cursor is not None:
                mamba_value_inserted = (
                    insert_result is not None and not insert_result.mamba_exist
                )
                if (
                    insert_params is not None
                    and insert_params.mamba_virtual_state is not None
                    and not mamba_value_inserted
                ):
                    self.cache.req_to_token_pool.release_replayssm_virtual_state_cache(
                        insert_params.mamba_virtual_state
                    )
                self.cache.req_to_token_pool.release_replayssm_logical_cursor(
                    req.mamba_logical_cursor
                )
                req.mamba_logical_cursor = None
                self.cache.req_to_token_pool.free_mamba_ping_pong_buffer(req)
                return
            mamba_value_inserted = (
                insert_result is not None and not insert_result.mamba_exist
            )
            pool = self.cache.req_to_token_pool

            if (
                insert_params is not None
                and insert_params.mamba_factor_span is not None
                and not mamba_value_inserted
            ):
                pool.release_replayssm_factor_cache(insert_params.mamba_factor_span)

            if (
                insert_params is not None
                and insert_params.mamba_recovery_bundle is not None
            ):
                if not mamba_value_inserted:
                    pool.release_replayssm_recovery_bundle_cache(
                        insert_params.mamba_recovery_bundle
                    )
                pool.free_mamba_cache(req)
                return

            if self.int8_ckpt_pool is not None:
                insert_value_unused = (
                    not mamba_value_inserted
                    and insert_params is not None
                    and insert_params.mamba_value is not None
                )
                if insert_value_unused:
                    self._free_mamba_value(insert_params.mamba_value)
                pool.free_mamba_cache(req)
                return

            if self.cache.enable_mamba_extra_buffer:
                keep_idx = (
                    pool.get_mamba_ping_pong_keep_idx(req)
                    if mamba_value_inserted
                    else None
                )
                pool.free_mamba_cache(
                    req, mamba_ping_pong_track_buffer_to_keep=keep_idx
                )
                return

            if not mamba_value_inserted:
                pool.free_mamba_cache(req)
        else:
            if insert_params.mamba_value is not None and (
                insert_result is None or insert_result.mamba_exist
            ):
                self._free_mamba_value(insert_params.mamba_value)
            req.mamba_last_track_seqlen = None

    # ---- HiCache Hooks ----

    def prepare_load_back(
        self,
        node_id: NodeId,
        *,
        req: Optional[Req] = None,
    ) -> PrepareLoadBackResult:
        if (
            req is None
            or req.mamba_pool_idx is not None
            or not self.tree_core.component_has_host_value_only(
                node_id, self.component_type
            )
        ):
            return PrepareLoadBackResult()
        dst = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
        if dst is None:
            self.cache.evict(EvictParams(num_tokens=0, mamba_num=1))
            dst = self.cache.req_to_token_pool.mamba_allocator.alloc(1)
            assert dst is not None, "Cannot alloc mamba for load_back"
        req.mamba_pool_idx = dst[0]
        return PrepareLoadBackResult(allocated_mamba_slot=dst)

    def finalize_load_back(
        self, req: Optional[Req], prep: PrepareLoadBackResult, success: bool
    ) -> None:
        # A called-off load-back returns the slot prepare allocated and clears req (the H->D copy never ran).
        if not success and prep.allocated_mamba_slot is not None:
            self.cache.req_to_token_pool.mamba_allocator.free(prep.allocated_mamba_slot)
            req.mamba_pool_idx = None

    def prepare_prefetch(
        self,
        node_id: NodeId,
        *,
        prefetch_tokens: int = 0,
    ) -> PreparePrefetchResult:
        host_indices = self._mamba_pool_host.alloc(1)
        if host_indices is None:
            self.cache.evict_host(1, ComponentType.MAMBA)
            host_indices = self._mamba_pool_host.alloc(1)
        if host_indices is None:
            return PreparePrefetchResult(alloc_failed=True)
        return PreparePrefetchResult(host_indices=host_indices)

    def build_hicache_transfers(
        self,
        node: UnifiedTreeNode,
        phase: CacheTransferPhase,
        *,
        mamba_pool_idx: Optional[torch.Tensor] = None,
        host_indices: Optional[torch.Tensor] = None,
        token_ids: Optional[Sequence[int]] = None,
        prefetch_tokens: int = 0,
        last_hash: Optional[str] = None,
    ) -> Optional[list[PoolTransfer]]:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            cd = node.component_data[ct]
            if cd.value is None or any(
                cd.metadata.get(key) is not None
                for key in (
                    _REPLAYSSM_RECOVERY_BUNDLE_KEY,
                    _REPLAYSSM_VIRTUAL_STATE_KEY,
                    _REPLAYSSM_PREFIX_STATE_BINDING_KEY,
                    _REPLAYSSM_DEFERRED_PREFIX_BINDING_KEY,
                )
            ):
                return None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    device_indices=cd.value,
                )
            ]

        if phase == CacheTransferPhase.LOAD_BACK:
            transfers: list[PoolTransfer] = []

            cd = node.component_data[ct]
            if cd.value is not None:
                return None

            # restore single node if host_value exists
            if cd.host_value is not None and cd.value is None:
                transfers.append(
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        nodes_to_load=[node.id],
                    )
                )

            # Per-request mamba CoW: H→D copy into the request's device slot pre-allocated on the caller side.
            cd = node.component_data[ct]
            if mamba_pool_idx is not None and cd.host_value is not None:
                transfers.append(
                    PoolTransfer(
                        name=PoolName.MAMBA,
                        host_indices=cd.host_value,
                        device_indices=mamba_pool_idx.unsqueeze(0),
                    )
                )

            return transfers if transfers else None

        if phase == CacheTransferPhase.BACKUP_STORAGE:
            cd = node.component_data[ct]
            if cd.host_value is None or not node.hash_value:
                return None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=cd.host_value,
                    keys=[node.hash_value[-1]],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        if phase == CacheTransferPhase.PREFETCH:
            assert host_indices is not None
            return [
                PoolTransfer(
                    name=PoolName.MAMBA,
                    host_indices=host_indices,
                    keys=["__placeholder__"],
                    hit_policy=PoolHitPolicy.TRAILING_PAGES,
                )
            ]

        return None

    def commit_hicache_transfer(
        self,
        node: UnifiedTreeNode,
        phase: CacheTransferPhase,
        transfers: list[PoolTransfer] = (),
        *,
        cache_actions: list[CacheAction | ComponentAction],
        insert_result: Optional[InsertResult] = None,
        pool_storage_result: Optional[PoolTransferResult] = None,
    ) -> None:
        ct = self.component_type

        if phase == CacheTransferPhase.BACKUP_HOST:
            if transfers and transfers[0].host_indices is not None:
                cd = node.component_data[ct]
                if cd.host_value is None:
                    cd.host_value = transfers[0].host_indices.clone()

        elif phase == CacheTransferPhase.LOAD_BACK:
            if not transfers:
                return
            transfer = transfers[0]
            if transfer.device_indices is not None:
                cd = node.component_data[ct]
                cd.value = transfer.device_indices.clone()
                count = len(cd.value)
                # Move from host LRU to device LRU
                host_lru = self.tree_core.host_lru_lists[ct]
                if host_lru.in_list(node):
                    host_lru.remove_node(node)
                self.tree_core.lru_lists[ct].insert_mru(node)
                self.tree_core.component_evictable_size_[ct] += count

        elif phase == CacheTransferPhase.PREFETCH:
            if not transfers:
                return
            transfer = transfers[0]
            host_indices = transfer.host_indices
            loaded = (
                pool_storage_result is not None
                and pool_storage_result.extra_pool_hit_pages.get(PoolName.MAMBA, 0) >= 1
            )
            target_node = (
                self.tree_core.node_by_id(insert_result.inserted_host_node)
                if insert_result is not None
                and insert_result.inserted_host_node is not None
                else None
            )
            if (
                host_indices is None
                or target_node is None
                or not loaded
                or target_node.component_data[ct].host_value is not None
            ):
                cache_actions.append(
                    FreeComponentHostSlot(
                        [host_indices], component_type=ComponentType.MAMBA
                    )
                )
                if insert_result is not None:
                    insert_result.mamba_exist = True
                return

            target_node.component_data[ct].host_value = host_indices.clone()
            if target_node.component_data[ct].value is None:
                host_lru = self.tree_core.host_lru_lists[ct]
                if not host_lru.in_list(target_node):
                    host_lru.insert_mru(target_node)
            if insert_result is not None:
                insert_result.mamba_exist = False

    def drive_host_eviction(
        self,
        num_tokens: int,
        tracker: dict[ComponentType, int],
        device_frees: dict[ComponentType, list[torch.Tensor]],
        host_frees: dict[ComponentType, list[torch.Tensor]],
    ) -> None:
        """Evict mamba host resources.
        Internal nodes: private tombstone (free host mamba only).
        Host leaves: atomic eviction via _evict_host_leaf."""
        ct = self.component_type
        host_lru = self.tree_core.host_lru_lists[ct]
        enabled = self.tree_core.enable_session_radix_cache
        if enabled:
            host_lru.cursor_begin()
            x = host_lru.cursor_next(host_lock=True)
        else:
            x = host_lru.get_lru_no_host_lock()
        while tracker[ct] < num_tokens and x is not None and host_lru.in_list(x):
            if not enabled:
                x_next = host_lru.get_prev_no_host_lock(x)
            cd = x.component_data[ct]
            if x in self.tree_core.evictable_host_leaves and (
                not enabled or self._can_evict_leaf_atomically(x)
            ):
                # Host leaf: atomic eviction (all components host + delete)
                self.tree_core._evict_host_leaf(x, tracker, device_frees, host_frees)
            else:
                # Internal (or a leaf a session still pins): tombstone Mamba + cascade
                assert cd.host_value is not None
                self.tree_core._evict_component_and_detach_lru(
                    x,
                    self,
                    target=EvictLayer.HOST,
                    tracker=tracker,
                    device_frees=device_frees,
                    host_frees=host_frees,
                )
                self.tree_core._cascade_evict(
                    x,
                    self,
                    tracker,
                    device_frees=device_frees,
                    host_frees=host_frees,
                    target=EvictLayer.HOST,
                )
                self.tree_core._update_evictable_leaf_sets(x)
            if enabled:
                x = host_lru.cursor_next(host_lock=True)
            else:
                x = x_next
        if enabled:
            host_lru.cursor_end()

    def free_host_values(self, host_values: list[torch.Tensor]) -> None:
        if self._mamba_pool_host is None:
            return
        for host_value in host_values:
            self._mamba_pool_host.free(host_value)

    def apply_component_action(self, action: ComponentAction) -> None:
        if isinstance(action, MambaEvictExcessPathStates):
            device_frees: dict[ComponentType, list[torch.Tensor]] = defaultdict(list)
            host_frees: dict[ComponentType, list[torch.Tensor]] = defaultdict(list)
            # Drain even if the walk raises so tombstoned slots are not leaked;
            # the walk runs behind the tree-core interface (Rust runs it natively).
            try:
                self.tree_core.evict_excess_path_states(
                    action.tail_node_id, device_frees, host_frees
                )
            finally:
                self.cache._free_values(device_frees, host_frees)
            return
        if isinstance(action, FreeComponentDeviceSlot):
            for indices in action.indices:
                self._free_mamba_value(indices)
            return
        if isinstance(action, FreeComponentHostSlot):
            for host_indices in action.host_indices:
                if host_indices is not None and host_indices.numel() > 0:
                    self.cache.cache_controller.append_host_mem_release(
                        extra_pools=[
                            PoolTransfer(name=PoolName.MAMBA, host_indices=host_indices)
                        ]
                    )
            return
        raise AssertionError(
            f"MambaComponent: unhandled ComponentAction {type(action).__name__}"
        )
