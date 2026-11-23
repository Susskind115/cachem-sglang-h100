"""Runtime glue for ConvReplay smoke and endpoint State staging."""

from __future__ import annotations

import logging
import json
import time
import os
import contextlib
import copy
from array import array
from collections import Counter, defaultdict
from dataclasses import dataclass, replace

import torch
from sglang.srt.mem_cache.replayssm_convreplay_capture import (
    ReplaySSMConvReplayLiveCaptureSession,
    _gdn_gating,
)
from sglang.srt.mem_cache.convreplay_runtime_plan import (
    ConvReplayPlanCatalog,
    envelope_from_dict,
)
from sglang.srt.mem_cache.convreplay_identity import canonical_prefix_identity
from sglang.srt.mem_cache.convreplay_online_planner import (
    ConvReplayOnlinePlanner,
)
from sglang.srt.mem_cache.convreplay_plan_transition import StatePlanTransition
from sglang.srt.mem_cache.convreplay_factor_transition import (
    FactorEntryMap,
    FactorInstall,
    FactorPlanTransition,
)
from sglang.srt.mem_cache.convreplay_unified_value import FactorRuntime, UnifiedRuntimeFamily
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    state_hot_frame_count,
)
from sglang.srt.mem_cache.replayssm_convreplay_shared_storage import (
    ConvReplaySharedStorage,
    SharedStorageConfig,
)
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorDescriptor,
    ReplaySSMConvReplayFactorRef,
    ReplaySSMConvReplayLifecycle,
    ReplaySSMConvReplayPhysicalFactorPool,
    ReplaySSMConvReplayTensorSpec,
)
from sglang.srt.mem_cache.replayssm_convreplay_install_graph import (
    ReplaySSMConvReplayInstallGraphState,
    capture_staging_scatter_graph,
    install_staging_to_pool,
)
from sglang.srt.mem_cache.replayssm_convreplay_catalog import (
    ReplaySSMConvReplayEndpointCatalog,
)
from sglang.srt.mem_cache.replayssm_convreplay_staging import (
    broadcast_state_to_slots,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.mem_cache.base_prefix_cache import (
    ConvReplayLogicalSpanBinding,
    ConvReplaySourceStateBinding,
    PrefixMatchEvidence,
    PrefixPeekParams,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMPrefixStateBinding,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.environ import envs
from sglang.srt.model_executor.gdn_convreplay_restore_graph import (
    ReplaySSMConvReplayRestoreGraphLibrary,
    canonical_convreplay_restore_lengths,
    split_convreplay_restore_segments,
    run_grouped_convreplay_restore,
)
from sglang.srt.utils.nvtx_utils import profile_range

logger = logging.getLogger(__name__)


def _token_prefix_identity(token_ids) -> str:
    return canonical_prefix_identity(token_ids)


@dataclass
class _PendingConvReplayGraphInstall:
    group: str
    source: int
    stop: int
    endpoints: tuple[int, ...]
    materialize_endpoints: tuple[int, ...]
    ref: ReplaySSMConvReplayFactorRef
    profile_cpu_started: float | None
    profile_gpu_started: torch.cuda.Event | None
    state: ReplaySSMConvReplayInstallGraphState | None = None
    scatter_graph: torch.cuda.CUDAGraph | None = None
    prefix_identity: str | None = None
    ticket: FactorInstall | None = None


_ReadyConvReplayFactor = FactorInstall


class ReplaySSMConvReplayRuntimeManager:
    """Stage materialized endpoint States into active per-request slots."""

    RouteKey = tuple[str, int]
    use_plan_identity_reuse = False

    @property
    def active_cache(self):
        native = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
        if not getattr(self, "is_kda", False):
            return native
        previous = getattr(self, "_canonical_active_cache", None)
        if previous is None or previous[0] is not native:
            canonical = replace(native, conv=[tensor.transpose(-1, -2) for tensor in native.conv])
            self._canonical_active_cache = (native, canonical)
        return self._canonical_active_cache[1]

    @staticmethod
    def _route_key(group: str | None, endpoint: int) -> tuple[str, int]:
        return (group or f"endpoint:{int(endpoint)}", int(endpoint))

    def has_logical_span(
        self, binding: ConvReplayLogicalSpanBinding, endpoint: int
    ) -> bool:
        store = getattr(self, "_full_factor_store", None)
        if store is not None and store.owns(binding.group):
            return store.valid(binding, endpoint)
        if not binding.source < endpoint <= binding.stop:
            return False
        route = self._route_key(binding.group, binding.stop)
        record = self._factors.get(route)
        source_route = self._route_key(binding.group, binding.source)
        state_ref = self._state_replica_refs.get(source_route)
        return bool(
            record is not None
            and getattr(record, "phase", "ready") == "ready"
            and record.ref.pages[0].generation == binding.generation
            and record.pool.is_live(record.ref)
            and source_route in self._states
            and state_ref is not None
            and (
                not binding.source_generation
                or state_ref.generation == binding.source_generation
            )
            and self.materialized_state_pool is not None
            and self.materialized_state_pool.is_live(state_ref)
        )

    def has_source_state(self, binding: ConvReplaySourceStateBinding) -> bool:
        route = self._route_key(binding.group, binding.endpoint)
        transition = getattr(self, "_state_transition", None)
        if transition is not None:
            ticket = transition.entries.get(route)
            if ticket is None or ticket.phase != "ready":
                return False
            native = getattr(self, "_native_state", None)
            if native is not None and not native.ready(ticket):
                return False
        state_ref = self._state_replica_refs.get(route)
        return bool(
            route in self._states
            and state_ref is not None
            and state_ref.generation == binding.generation
            and self.materialized_state_pool is not None
            and self.materialized_state_pool.is_live(state_ref)
        )

    def invalidate_source_state(
        self, binding: ConvReplaySourceStateBinding
    ) -> None:
        transition = getattr(self, "_state_transition", None)
        if transition is not None:
            factors = getattr(self, "_factor_transition", None)
            if factors is not None:
                for route, record in tuple(self._factors.items()):
                    if route[0] == binding.group and record.ref.source.token_length == binding.endpoint:
                        factors.retire(route, record)
            ticket = transition.entries.get((binding.group, binding.endpoint))
            if ticket is not None and ticket.ref.generation == binding.generation:
                transition.retire(ticket)
            return
        if not self.has_source_state(binding):
            return
        for route, record in tuple(self._factors.items()):
            if (
                route[0] == binding.group
                and record.ref.source.token_length == binding.endpoint
            ):
                self._retire_factor_family(
                    pool=record.pool,
                    group=binding.group,
                    source=binding.endpoint,
                    stop=record.ref.stop.token_length,
                )
        route = self._route_key(binding.group, binding.endpoint)
        state_ref = self._state_replica_refs.pop(route)
        self._states.pop(route, None)
        self._state_prefix_identities.pop(route, None)
        self._state_prefix_targets.pop(route, None)
        self._state_ready_events.pop(route, None)
        entry = self._materialized_entries_by_route.pop(route, None)
        if entry is not None and self.endpoint_catalog is not None:
            self.endpoint_catalog.invalidate(entry.binding)
        self.materialized_state_pool.release_cache(state_ref)

    def align_restore_endpoint(self, endpoint: int) -> int:
        """Tree-node restores stop at floor(endpoint) on the State chunk lattice."""
        config = getattr(self, "_deferix_config", None)
        if config is None or config.state_planner != "tree_node":
            return endpoint
        chunk = int(self.model_runner.server_args.mamba_cache_chunk_size)
        return endpoint // chunk * chunk

    def ensure_logical_factor_view(
        self, binding: ConvReplayLogicalSpanBinding, endpoint: int
    ) -> bool:
        store = getattr(self, "_full_factor_store", None)
        if store is not None and store.owns(binding.group):
            return store.valid(binding, endpoint)
        if not self.has_logical_span(binding, endpoint):
            return False
        if endpoint == binding.stop:
            return True
        route = self._route_key(binding.group, endpoint)
        existing = self._factors.get(route)
        if existing is not None:
            return (
                existing.ref.source.token_length == binding.source
                and existing.ref.pages[0].generation == binding.generation
                and existing.pool.is_live(existing.ref)
            )
        parent = self._factors[self._route_key(binding.group, binding.stop)]
        view = parent.pool.publish_view(
            parent.ref,
            ReplaySSMLogicalNodeId(
                parent.ref.source.namespace,
                f"group-{binding.group}:state-{endpoint}",
                endpoint,
            ),
        )
        self._factors[route] = _ReadyConvReplayFactor(
            pool=parent.pool,
            ref=view,
            ready_event=parent.ready_event,
            prefix_identity=(parent.prefix_identity if parent.prefix_tokens is None
                             else _token_prefix_identity(parent.prefix_tokens[:endpoint])),
            prefix_tokens=parent.prefix_tokens,
            source_generation=parent.source_generation,
        )
        return True

    def invalidate_logical_span(
        self, binding: ConvReplayLogicalSpanBinding
    ) -> None:
        store = getattr(self, "_full_factor_store", None)
        if store is not None and store.owns(binding.group):
            return store.invalidate(binding)
        record = self._factors.get(self._route_key(binding.group, binding.stop))
        if (
            record is None
            or record.ref.pages[0].generation != binding.generation
            or not record.pool.is_live(record.ref)
        ):
            return
        if getattr(self, "_factor_transition", None) is not None:
            pages = set(record.ref.pages)
            for route, item in tuple(self._factors.items()):
                if route[0] == binding.group and pages.intersection(item.ref.pages):
                    self._factor_transition.retire(route, item)
            self._state_transition.settle()
            return
        self._retire_factor_family(
            pool=record.pool,
            group=binding.group,
            source=binding.source,
            stop=binding.stop,
        )

    def acquire_route_lease(
        self, request_id, group: str | None, endpoint: int
    ) -> bool:
        """Dispatch owned Full Factor routes before the Runtime lease path."""
        store = getattr(self, "_full_factor_store", None)
        if store is not None and store.owns(group):
            return store.acquire(request_id, group, endpoint)
        return self._acquire_runtime_lease(request_id, group, endpoint)

    def _acquire_runtime_lease(
        self, request_id, group: str | None, endpoint: int
    ) -> bool:
        if request_id in self._active_route_leases:
            return True
        route = self._route_key(group, endpoint)
        record = self._factors.get(route)
        transition = getattr(self, "_state_transition", None)
        if transition is not None:
            physical = transition.entries.get(route)
            if physical is not None and physical.phase == "ready":
                # Restore already prefers a resident physical State at this
                # endpoint; protect that same payload when both forms exist.
                record = None
            source = record.ref.source.token_length if record is not None else endpoint
            ticket = transition.entries.get(self._route_key(group, source))
            if ticket is None or (record is None and ticket.phase != "ready"):
                return False
            if record is not None and record.phase != "ready":
                return False
        source = record.ref.source.token_length if record is not None else endpoint
        state_ref = self._state_replica_refs.get(self._route_key(group, source))
        if record is None and state_ref is None:
            return False
        if record is not None:
            record.pool.acquire(record.ref)
        try:
            if state_ref is not None:
                self.materialized_state_pool.acquire(state_ref)
        except Exception:
            if record is not None:
                record.pool.release_reader(record.ref)
            raise
        self._active_route_leases[request_id] = (
            record.pool if record is not None else None,
            record.ref if record is not None else None,
            state_ref,
        )
        return True

    def release_route_lease(self, request_id) -> None:
        """Release Full Factor readers before Runtime readers and transitions."""
        store = getattr(self, "_full_factor_store", None)
        if store is not None:
            store.release(request_id)
        return self._release_runtime_lease(request_id)

    def _release_runtime_lease(self, request_id) -> None:
        lease = self._active_route_leases.pop(request_id, None)
        if lease is None:
            return
        factor_pool, factor_ref, state_ref = lease
        if factor_ref is not None:
            factor_pool.release_reader(factor_ref)
        if state_ref is not None:
            self.materialized_state_pool.release_reader(state_ref)
        if getattr(self, "_factor_transition", None) is not None:
            self._factor_transition.settle_released()
            for route in tuple(self._factor_binding_waiters):
                record = self._factors.get(route)
                if record is not None:
                    self._bind_online_factor(self._factor_tree_caches[route], route, record,
                                             record.prefix_tokens, record.extra_key)
        if getattr(self, "_state_transition", None) is not None:
            self._state_transition.settle()

    def register_tree_spans_for_request(
        self, tree_cache, request, token_ids, *, insert_result=None
    ) -> None:
        self._register_runtime_tree_spans(
            tree_cache, request, token_ids, insert_result=insert_result
        )
        store = getattr(self, "_full_factor_store", None)
        if store is not None and not getattr(
            store, "requires_native_insert_result", False
        ):
            store.publish(tree_cache, request, token_ids)

    def on_full_factor_insert_result(self, tree_cache, request, token_ids, result):
        store = getattr(self, "_full_factor_store", None)
        if (
            store is not None
            and store.runtime is self
            and getattr(store, "requires_native_insert_result", False)
        ):
            store.publish_from_insert(tree_cache, request, token_ids, result)

    def on_full_factor_request_match(self, tree_cache, request, result):
        config = getattr(self, "_deferix_config", None)
        if config is not None and (config.tree_node_state_spacing or self._tree_events_enabled()):
            # Tree-node spacing reads this request's State neighbourhood later.
            request._convreplay_tree_cache = tree_cache
        store = getattr(self, "_full_factor_store", None)
        if store is not None and store.runtime is self:
            observe = getattr(store, "observe_match", None)
            if observe is not None:
                observe(tree_cache, request, result)

    def on_full_factor_node_split(self, new_parent, child):
        store = getattr(self, "_full_factor_store", None)
        if store is not None and store.runtime is self:
            on_split = getattr(store, "on_node_split", None)
            if on_split is not None:
                on_split(new_parent, child)

    def _register_runtime_tree_spans(
        self, tree_cache, request, token_ids, *, insert_result=None
    ) -> None:
        custom = getattr(request.sampling_params, "custom_params", None)
        if not isinstance(custom, dict):
            return
        if self._online_planner is not None or self._tree_events_enabled():
            self._register_tree_states_for_request(
                tree_cache, request, token_ids, insert_result=insert_result
            )
        server_args = getattr(getattr(self, "model_runner", None), "server_args", None)
        if (
            getattr(server_args, "convreplay_online_cache_budget", None) is not None
        ):
            from sglang.srt.mem_cache.unified_cache.unified_tree_core import (
                ComponentType,
            )

            native = (
                tree_cache.tree_core.component_evictable_size_[ComponentType.MAMBA]
                + tree_cache.tree_core.component_protected_size_[ComponentType.MAMBA]
            )
            logger.info("ConvReplay bounded publication native_states=%d", native)
        if getattr(self, "_factor_transition", None) is not None:
            self._register_online_factor_spans(tree_cache, request, token_ids)
            return
        group = custom.get("convreplay_online_group")
        plan = self._runtime_plan_catalog.plans.get(group)
        if plan is None or not plan.factors:
            return
        from sglang.srt.mem_cache.radix_cache import RadixKey

        for factor in plan.factors:
            route = self._route_key(group, factor.stop)
            record = self._factors.get(route)
            source_ref = self._state_replica_refs.get(
                self._route_key(group, factor.source)
            )
            if (
                record is None
                or record.prefix_identity is None
                or source_ref is None
                or len(token_ids) < factor.stop
                or (group, factor.stop, record.ref.pages[0].generation)
                in self._tree_registered_factor_routes
                or not self.has_logical_span(
                    ConvReplayLogicalSpanBinding(
                        group,
                        factor.source,
                        factor.stop,
                        record.ref.pages[0].generation,
                        source_ref.generation,
                    ),
                    factor.stop,
                )
                or record.prefix_identity
                != _token_prefix_identity(token_ids[: factor.stop])
            ):
                continue
            if tree_cache.register_convreplay_logical_span(
                RadixKey(token_ids[: factor.stop], request.extra_key),
                group=group,
                source=factor.source,
                stop=factor.stop,
                generation=record.ref.pages[0].generation,
                source_generation=source_ref.generation,
            ):
                self._tree_registered_factor_routes.add(
                    (group, factor.stop, record.ref.pages[0].generation)
                )
                logger.info(
                    "ConvReplay tree logical span registered group=%s source=%d "
                    "stop=%d generation=%d",
                    group, factor.source, factor.stop,
                    record.ref.pages[0].generation,
                )

    def _register_tree_states_for_request(
        self, tree_cache, request, token_ids, *, insert_result=None
    ):
        native = getattr(self, "_native_state", None)
        if native is not None:
            return native.register(tree_cache, request, token_ids, insert_result)
        from sglang.srt.mem_cache.radix_cache import RadixKey

        custom = request.sampling_params.custom_params
        routes = {
            self._route_key(item["group"], int(item["boundary"]))
            for item in custom.get("convreplay_multi_state_captures", ()) or ()
        }
        endpoint = custom.get("convreplay_capture_endpoint")
        if endpoint is not None:
            routes.add(self._route_key(custom.get("convreplay_capture_group"), endpoint))
        transition = getattr(self, "_state_transition", None)
        if transition is not None:
            routes.update(
                ticket.route for ticket in transition.entries.values()
                if ticket.owner == request.rid and ticket.phase == "captured"
            )
        for group, endpoint in sorted(routes):
            ref = self._state_replica_refs.get((group, endpoint))
            if ref is None or endpoint <= 0 or endpoint > len(token_ids):
                continue
            key = (group, endpoint, ref.generation)
            if key in self._tree_registered_state_routes:
                continue
            binding = ConvReplaySourceStateBinding(group, endpoint, ref.generation)
            ticket = transition.entries.get((group, endpoint)) if transition else None
            if (
                not (
                    ticket is not None and transition.current(ticket)
                    and ticket.phase == "captured"
                    or self.has_source_state(binding)
                )
                or self._state_prefix_identities.get((group, endpoint))
                != _token_prefix_identity(token_ids[:endpoint])
            ):
                continue
            if tree_cache.register_convreplay_source_state(
                RadixKey(token_ids[:endpoint], request.extra_key),
                group=group, endpoint=endpoint, generation=ref.generation,
            ):
                self._tree_registered_state_routes.add(key)
                if ticket is not None:
                    self._state_tree_caches[ticket.route] = tree_cache
                    self._publish_shared_lru_state(ticket.route)
                    self._register_value_state(
                        route=ticket.route, tree=tree_cache,
                        key=RadixKey(token_ids[:endpoint], request.extra_key))
                    transition.publish(ticket)
                logger.info(
                    "ConvReplay tree physical State registered group=%s "
                    "endpoint=%d generation=%d",
                    group, endpoint, ref.generation,
                )

    def _tree_manages_endpoint(self, group: str, endpoint: int) -> bool:
        plan = self._runtime_plan_catalog.plans.get(group)
        if plan is None:
            return False
        for factor in getattr(plan, "factors", ()):
            if not factor.source < endpoint <= factor.stop:
                continue
            record = self._factors.get(self._route_key(group, factor.stop))
            if record is None:
                continue
            binding = ConvReplayLogicalSpanBinding(
                group, factor.source, factor.stop,
                record.ref.pages[0].generation,
            )
            if (
                (group, factor.stop, binding.generation)
                in self._tree_registered_factor_routes
                and self.has_logical_span(binding, endpoint)
            ):
                return True
        return False

    @staticmethod
    def _capture_namespace(base: str, group: str | None) -> str:
        return base if group is None else f"{base}:group={group}"

    def _touch_group(self, group: str | None) -> None:
        key = group or "endpoint:legacy"
        self._group_access_tick += 1
        self._group_access[key] = self._group_access_tick

    def __init__(self, model_runner) -> None:
        self.model_runner = model_runner
        config = getattr(getattr(model_runner, "model_config", None), "hf_text_config", None)
        self.is_kda = getattr(config, "model_type", None) == "kimi_linear"
        self.kimi_backend = None
        self._state_transition = None
        self._factor_transition = None
        self._factor_tree_caches = {}
        self._factor_binding_waiters = set()
        self._state_tree_caches = {}
        self._state_tree_nodes = {}
        self._tree_registered_state_routes: set[tuple[str, int, int]] = set()
        self._states: dict[
            ReplaySSMConvReplayRuntimeManager.RouteKey,
            tuple[torch.Tensor, torch.Tensor],
        ] = {}
        self._state_prefix_identities: dict[tuple[str, int], str | None] = {}
        self._state_prefix_targets: dict[tuple[str, int], object] = {}
        self._state_ready_events: dict[
            ReplaySSMConvReplayRuntimeManager.RouteKey, torch.cuda.Event
        ] = {}
        self._factors: dict[
            ReplaySSMConvReplayRuntimeManager.RouteKey, _ReadyConvReplayFactor
        ] = FactorEntryMap()
        self._tree_registered_factor_routes: set[tuple[str, int, int]] = set()
        self._active_route_leases: dict[object, tuple[object, object, object]] = {}
        self.capture_count = 0
        self.restore_count = 0
        self.restored_requests = 0
        self._staging_warmed = False
        self.shared_factor_pool = None
        self.shared_storage = None
        self._full_factor_store = None
        self._full_factor_shared_budget = 0
        self._full_factor_space_reclaimer = None
        self._natural_tree_state_planner = None
        self._tree_node_capture_stats = Counter()
        self._shared_lru_tick = 0
        self._state_shared_lru_ticks = {}
        self._factor_shared_lru_ticks = {}
        # Shared-pool value eviction: GreedyDual inflation level, and per State
        # route [level at the last use, accumulated saving us] and its prefix key.
        self.value_level = 0.0
        self._state_values = {}
        self._state_value_keys = {}
        self.hot_arena = None
        self.conv_window_pool = None
        self.install_graph_state = None
        self.install_graph_states: list[ReplaySSMConvReplayInstallGraphState] = []
        self._install_scatter_graphs: list[torch.cuda.CUDAGraph] = []
        self._pending_graph_install = None
        self._pending_graph_installs: list[_PendingConvReplayGraphInstall] = []
        self._native_payload_audit_endpoint = None
        self._native_payload_prefix_len = 0
        self._native_payload_rows = {}
        self.materialized_state_pool = None
        self.hot_state_store = None
        self._state_replica_refs = {}
        self.endpoint_catalog = None
        self._materialized_entries_by_route = {}
        self._runtime_plan_catalog = ConvReplayPlanCatalog()
        server_args = getattr(model_runner, "server_args", None)
        self._deferix_config = None
        config_path = getattr(server_args, "deferix_config_path", None)
        if config_path is not None:
            from sglang.srt.mem_cache.full_factor.config import DeferixConfig

            self._deferix_config = DeferixConfig.load(config_path)
            self._deferix_config.validate_server(server_args)
            self.use_plan_identity_reuse = True
        self._online_planner = (
            ConvReplayOnlinePlanner(
                async_planning=getattr(server_args, "convreplay_online_async_planner", False),
                ab_cost_path=getattr(server_args, "convreplay_online_ab_cost_path", None),
                global_allocator=str(
                    getattr(server_args, "convreplay_online_global_allocator", "dp")
                ),
                refresh_interval=int(
                    getattr(server_args, "convreplay_online_refresh_interval", 1)
                ),
                refresh_warmup_requests=int(
                    getattr(server_args, "convreplay_online_refresh_warmup_requests", 8)
                ),
                budget_state_equivalents=(
                    getattr(server_args, "convreplay_online_cache_budget", None) or 96
                ),
                max_factor_tokens=int(
                    getattr(server_args, "convreplay_install_max_tokens", 256)
                ),
                min_join_tokens=int(
                    getattr(
                        server_args,
                        "convreplay_online_min_join_tokens",
                        512,
                    )
                ),
                enable_factors=not getattr(
                    server_args,
                    "convreplay_online_state_only",
                    False,
                ),
                policy=str(
                    getattr(
                        server_args,
                        "convreplay_online_planner_policy",
                        "conservative",
                    )
                ),
                runtime_plan_reuse=self._deferix_config is not None,
                demand_config=(self._deferix_config.demand_config()
                               if self._deferix_config is not None else None),
            )
            if getattr(
                server_args,
                "enable_convreplay_online_planner",
                False,
            ) and not self._tree_events_enabled()
            else None
        )
        self._group_access = {}
        if self._deferix_config is not None and self._online_planner is not None:
            self._online_planner._deferix_runtime = self
            self._online_planner.use_native_sequence_identity = True
            self._online_planner.use_ready_prefix_inheritance = True
        self._group_access_tick = 0
        self._async_worker = None
        self._async_work = False
        natural_tree_mode = self._tree_state_planning()
        if (
            self._online_planner is not None
            and self._online_planner.async_planning
            and not natural_tree_mode
        ):
            if model_runner.tp_group.rank_in_group == 0:
                from sglang.srt.mem_cache.convreplay_async_planner import AsyncABWorker

                worker_kwargs = {}
                if self._deferix_config is not None:
                    from functools import partial
                    from sglang.srt.mem_cache.full_factor.planner_worker import worker

                    worker_kwargs["worker_target"] = partial(
                        worker, settings=self._deferix_config.planner_settings()
                    )
                self._async_worker = AsyncABWorker(
                    self._online_planner._unified_planner.config,
                    self._online_planner.ab_cost_path,
                    **worker_kwargs,
                )
        self._planned_install_attempts = 0
        self._planned_install_attempts_by_group: dict[str, int] = {}
        self._planned_install_successes = 0
        self._planned_install_inflight = False
        self._mixed_capture_skips = 0
        self._matched_state_intent_count = 0
        self._matched_state_duplicate_count = 0
        self._matched_state_waiting_count = 0
        self._matched_state_pool_full_count = 0
        self._matched_state_capture_count = 0
        self._state_capture_audit_references: dict[
            int, tuple[torch.Tensor, torch.Tensor]
        ] = {}
        self.natural_route_count = 0
        self._install_conv_weights = None
        self._install_conv_bias = None
        self._grouped_conv_weights = None
        self._grouped_conv_bias = None
        self._install_scatter_graph = None
        self._restore_graph_library = None
        self._paged_restore_graph_library = None
        self._restore_graph_library_init_ms = 0.0
        self._restore_graph_canonical_warmed = False
        self._mixed_row_capture_enabled = bool(
            getattr(server_args, "convreplay_mixed_row_capture", False)
        )
        if server_args is not None and getattr(
            server_args, "enable_convreplay_install_graph", False
        ):
            cache = self.active_cache
            layers, _slots, heads, head_dim, _columns = cache.temporal.shape
            conv_dim, conv_window = cache.conv[0].shape[-2:]
            spec = ReplaySSMConvReplayTensorSpec(
                layers=int(layers),
                conv_dim=int(conv_dim),
                heads_v=int(heads),
                head_dim=int(head_dim),
                conv_window=int(conv_window),
                beta_dtype=torch.float32,
                gate_dim=int(head_dim) if self.is_kda else None,
            )
            hot_frame_capacity = (
                int(server_args.convreplay_factor_pool_pages)
                + state_hot_frame_count(spec)
                * int(server_args.convreplay_materialized_state_capacity)
            )
            bounded_budget = getattr(server_args, "convreplay_online_cache_budget", None)
            full_factor_capacity = int(getattr(
                server_args, "convreplay_full_factor_token_capacity", 0
            ))
            self._full_factor_token_capacity = full_factor_capacity
            shared_budget = int(getattr(
                server_args, "convreplay_full_factor_shared_budget", 0
            ))
            self._full_factor_shared_budget = shared_budget
            if bounded_budget is not None and not full_factor_capacity:
                hot_frame_capacity = bounded_budget * state_hot_frame_count(spec)
            if shared_budget:
                hot_frame_capacity = shared_budget * state_hot_frame_count(spec)
            self.shared_storage = ConvReplaySharedStorage(
                SharedStorageConfig(
                    frame_capacity=hot_frame_capacity,
                    state_capacity=int(server_args.convreplay_materialized_state_capacity),
                    factor_page_capacity=int(server_args.convreplay_factor_pool_pages),
                    protected_state_slots=0 if shared_budget or (
                        bounded_budget is not None and not full_factor_capacity
                    ) else int(server_args.convreplay_materialized_state_capacity),
                ),
                spec=spec,
                active_temporal=cache.temporal,
                active_conv=cache.conv,
            )
            # Keep the typed interfaces and graph addresses shared by all callers.
            self.hot_arena = self.shared_storage.arena
            self.conv_window_pool = self.shared_storage.windows
            self.shared_factor_pool = self.shared_storage.factors
            self.hot_state_store = self.shared_storage.state_store
            self.materialized_state_pool = self.shared_storage.states
            if getattr(server_args, "enable_convreplay_transfer_graph", False):
                from sglang.srt.model_executor.convreplay_transfer_graph import ConvReplayTransferGraph

                if self.is_kda:
                    from sglang.srt.mem_cache.full_factor.kimi_backend import KimiStateTransfer
                    self.materialized_state_pool.transfer_graph = KimiStateTransfer(cache.temporal, cache.conv[0])
                else:
                    self.materialized_state_pool.transfer_graph = ConvReplayTransferGraph(cache.temporal, cache.conv[0])
            self.endpoint_catalog = ReplaySSMConvReplayEndpointCatalog(
                pool=self.shared_factor_pool,
                state_pool=self.materialized_state_pool,
            )
            install_slot_count = 4 if self._mixed_row_capture_enabled else 1
            self.install_graph_states = [
                ReplaySSMConvReplayInstallGraphState.allocate(
                    spec=spec,
                    max_tokens=int(server_args.convreplay_install_max_tokens),
                    device=cache.temporal.device,
                )
                for _ in range(install_slot_count)
            ]
            self.install_graph_state = self.install_graph_states[0]
            scatter_started = time.perf_counter()
            if cache.temporal.is_cuda:
                self._install_scatter_graphs = [
                    capture_staging_scatter_graph(
                        state=state,
                        pool=self.shared_factor_pool,
                    )
                    for state in self.install_graph_states
                ]
                self._install_scatter_graph = self._install_scatter_graphs[0]
            logger.info(
                "Initialized ConvReplay install Graph storage pages=%d "
                "pool_bytes=%d hot_frames=%d hot_bytes=%d "
                "conv_window_slots=%d conv_window_bytes=%d "
                "staging_bytes=%d metadata_bytes=%d "
                "scatter_graph_build_ms=%.3f",
                self.shared_factor_pool.page_capacity,
                self.shared_factor_pool.capacity_bytes,
                self.hot_arena.frame_capacity,
                self.hot_arena.backing.numel(),
                self.conv_window_pool.capacity,
                self.conv_window_pool.windows.numel()
                * self.conv_window_pool.windows.element_size(),
                sum(state.staging_bytes for state in self.install_graph_states),
                sum(state.metadata_bytes for state in self.install_graph_states),
                (
                    (time.perf_counter() - scatter_started) * 1000
                    if self._install_scatter_graph is not None
                    else 0.0
                ),
            )
        runtime_plan_path = getattr(
            server_args, "convreplay_runtime_plan_path", None
        )
        if runtime_plan_path:
            with open(runtime_plan_path, encoding="utf-8") as handle:
                plan_document = json.load(handle)
            envelope = envelope_from_dict(plan_document["wire"])
            self._runtime_plan_catalog.apply(envelope)
            logger.info(
                "Loaded ConvReplay runtime plans generation=%d groups=%d "
                "factor_groups=%d path=%s",
                envelope.generation,
                len(envelope.plans),
                sum(bool(plan.factors) for plan in envelope.plans),
                runtime_plan_path,
            )

        if self._deferix_config is not None:
            if self.is_kda:
                if (self._deferix_config.state_planner != "tree_node"
                        or self._deferix_config.tree_state_management != "events"):
                    raise ValueError("Kimi Full Factor requires tree_node State planning and events")
                from sglang.srt.mem_cache.full_factor.kimi_backend import KimiFactorBackend
                self.kimi_backend = KimiFactorBackend(self)
            from sglang.srt.mem_cache.full_factor.integration import initialize_runtime

            initialize_runtime(self)

    def record_install_layer_weights(
        self,
        *,
        layer_index: int,
        conv_weights: torch.Tensor,
        conv_bias: torch.Tensor | None,
    ) -> None:
        state = self.install_graph_state
        if state is None:
            return
        if self.install_weights_complete:
            return
        if not 0 <= layer_index < state.spec.layers:
            raise ValueError("ConvReplay install layer index is out of range")
        if self._install_conv_weights is None:
            self._install_conv_weights = [None] * state.spec.layers
            self._install_conv_bias = [None] * state.spec.layers
        existing = self._install_conv_weights[layer_index]
        if existing is not None and existing.data_ptr() != conv_weights.data_ptr():
            raise RuntimeError("ConvReplay install convolution weights changed")
        self._install_conv_weights[layer_index] = conv_weights
        self._install_conv_bias[layer_index] = conv_bias

    @property
    def install_weights_complete(self) -> bool:
        return self._install_conv_weights is not None and all(
            weight is not None for weight in self._install_conv_weights
        )

    def _grouped_install_weights(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self._grouped_conv_weights is not None:
            return self._grouped_conv_weights, self._grouped_conv_bias
        state = self.install_graph_state
        if state is None or self._install_conv_weights is None:
            raise RuntimeError("ConvReplay install weights were not observed")
        if any(weight is None for weight in self._install_conv_weights):
            raise RuntimeError("ConvReplay install weights are incomplete")
        weights = torch.stack(self._install_conv_weights)
        bias_rows = []
        for weight, bias in zip(
            self._install_conv_weights, self._install_conv_bias
        ):
            bias_rows.append(
                torch.zeros(
                    weight.shape[0],
                    dtype=weight.dtype,
                    device=weight.device,
                )
                if bias is None
                else bias
            )
        self._grouped_conv_weights = weights
        self._grouped_conv_bias = torch.stack(bias_rows)
        return self._grouped_conv_weights, self._grouped_conv_bias

    def install_source_conv(self, layer_index: int) -> torch.Tensor:
        """Return the materialized State Conv pool slice used by install capture."""
        if self.materialized_state_pool is None:
            raise RuntimeError("ConvReplay materialized State pool is unavailable")
        layer_index = int(layer_index)
        if not 0 <= layer_index < self.materialized_state_pool.conv[0].shape[0]:
            raise ValueError("ConvReplay install source layer is out of range")
        return self.materialized_state_pool.conv[0][layer_index]

    def _single_request_lengths(self, forward_batch):
        if forward_batch.batch_size != 1 or forward_batch.extend_seq_lens is None:
            return None
        if forward_batch.extend_prefix_lens_cpu is not None:
            prefix = int(forward_batch.extend_prefix_lens_cpu[0])
        elif forward_batch.extend_prefix_lens is not None:
            prefix = int(forward_batch.extend_prefix_lens[0])
        else:
            prefix = 0
        return prefix, int(forward_batch.extend_seq_lens[0])

    def _request_lengths(self, forward_batch, row: int) -> tuple[int, int]:
        if forward_batch.extend_seq_lens is None:
            raise RuntimeError("ConvReplay capture requires extend lengths")
        if not 0 <= row < forward_batch.batch_size:
            raise ValueError("ConvReplay capture row is outside the batch")
        if forward_batch.extend_prefix_lens_cpu is not None:
            prefix = int(forward_batch.extend_prefix_lens_cpu[row])
        elif forward_batch.extend_prefix_lens is not None:
            prefix = int(forward_batch.extend_prefix_lens[row])
        else:
            prefix = 0
        return prefix, int(forward_batch.extend_seq_lens[row])

    def _capture_row_start(self, forward_batch, row: int) -> int:
        if forward_batch.extend_start_loc is not None:
            return int(forward_batch.extend_start_loc[row])
        return int(forward_batch.extend_seq_lens[:row].sum().item())

    def _frontier_plan_active(self) -> bool:
        return any(
            plan.group_id.startswith("online-frontier-")
            for plan in self._runtime_plan_catalog.plans.values()
        )

    def _maybe_begin_planned_capture(self, forward_batch) -> None:
        if forward_batch.extend_seq_lens is None:
            return
        if os.environ.get("CONVREPLAY_SKIP_FACTOR_INSTALL") == "1":
            return
        prefix_tokens = getattr(forward_batch, "convreplay_prefix_tokens", None)
        online_groups = getattr(forward_batch, "convreplay_online_groups", None)
        if online_groups is None and forward_batch.batch_size != 1:
            return
        use_row_groups = online_groups is not None and (
            self._mixed_row_capture_enabled or forward_batch.batch_size > 1
        )
        candidates = []
        for row in range(forward_batch.batch_size):
            prefix, extend = self._request_lengths(forward_batch, row)
            token_length = prefix + extend
            if not use_row_groups:
                group_ids = tuple(self._runtime_plan_catalog.plans)
            else:
                if len(online_groups) != forward_batch.batch_size:
                    raise RuntimeError("ConvReplay online groups are not row-aligned")
                group_id = online_groups[row]
                group_ids = () if group_id is None else (group_id,)
            if getattr(self, "_factor_transition", None) is not None:
                group_ids = tuple(dict.fromkeys((*group_ids, *(
                    group for group in self._runtime_plan_catalog.plans
                    if group.startswith("online-frontier-")
                ))))
            for group_id in group_ids:
                plan = self._runtime_plan_catalog.plans.get(group_id)
                if plan is None:
                    continue
                for factor in plan.factors:
                    factor_route = self._route_key(plan.group_id, factor.stop)
                    source_route = self._route_key(plan.group_id, factor.source)
                    if (
                        factor_route in self._factors
                        or source_route not in self._states
                        or source_route not in self._state_replica_refs
                    ):
                        continue
                    if prefix_tokens is not None and (
                        len(prefix_tokens) != forward_batch.batch_size
                        or len(prefix_tokens[row]) < factor.stop
                        or self._state_prefix_identities.get(source_route)
                        != _token_prefix_identity(
                            prefix_tokens[row][: factor.source]
                        )
                    ):
                        continue
                    if token_length < factor.stop or prefix > factor.source:
                        continue
                    if getattr(
                        self, "_online_planner", None
                    ) is not None and not self._online_planner.capture_prefix_matches(
                        group_id,
                        prefix_tokens[row] if prefix_tokens is not None else None,
                        factor.stop,
                    ):
                        continue
                    if extend < factor.length:
                        continue
                    candidates.append((row, plan, factor, prefix, extend))

        if not candidates:
            return
        first_by_group: dict[str, tuple[int, object, object, int, int]] = {}
        for candidate in candidates:
            group_id = candidate[1].group_id
            first_by_group.setdefault(group_id, candidate)

        slot_count = max(1, len(self.install_graph_states))
        selected = sorted(
            first_by_group.values(),
            key=lambda item: (
                self._planned_install_attempts_by_group.get(item[1].group_id, 0),
                item[0],
            ),
        )[:slot_count]

        groups: list[str] = []
        rows: list[int] = []
        sources: list[int] = []
        stops: list[int] = []
        endpoint_rows: list[list[int]] = []
        for row, plan, factor, _prefix, _extend in selected:
            endpoints = tuple(
                dict.fromkeys(
                    (
                        view.factor_stop
                        for view in plan.endpoint_views
                        if view.factor_id == factor.factor_id
                        and view.factor_stop is not None
                    )
                )
            ) or (factor.stop,)
            groups.append(plan.group_id)
            rows.append(row)
            sources.append(int(factor.source))
            stops.append(int(factor.stop))
            endpoint_rows.append([int(endpoint) for endpoint in endpoints])
            self._planned_install_attempts_by_group[plan.group_id] = (
                self._planned_install_attempts_by_group.get(plan.group_id, 0) + 1
            )

        forward_batch.convreplay_capture_group = groups[0]
        forward_batch.convreplay_capture_source = sources[0]
        forward_batch.convreplay_capture_stop = stops[0]
        forward_batch.convreplay_capture_endpoints = endpoint_rows[0]
        forward_batch.convreplay_capture_row = rows[0]
        forward_batch.convreplay_capture_groups = groups
        forward_batch.convreplay_capture_rows = rows
        forward_batch.convreplay_capture_sources = sources
        forward_batch.convreplay_capture_stops = stops
        forward_batch.convreplay_capture_endpoint_rows = endpoint_rows
        self._planned_install_attempts += len(selected)
        self._planned_install_inflight = True
        row, plan, factor, prefix, extend = selected[0]
        logger.info(
            "ConvReplay planned natural install begin plan=%s "
            "group=%s source=%d stop=%d endpoints=%s row=%d/%d "
            "prefix=%d extend=%d eligible_rows=%d selected=%s",
            plan.plan_id,
            plan.group_id,
            factor.source,
            factor.stop,
            endpoints,
            row,
            forward_batch.batch_size,
            prefix,
            extend,
            len({item[0] for item in candidates}),
            tuple(groups),
        )

    def _maybe_capture_planned_state(self, forward_batch) -> None:
        lengths = self._single_request_lengths(forward_batch)
        if lengths is None:
            return
        prefix, extend = lengths
        token_length = prefix + extend
        for plan in self._runtime_plan_catalog.plans.values():
            route = self._route_key(plan.group_id, token_length)
            needed = set(plan.selected_lattice_states)
            needed.update(
                factor.source
                for factor in plan.factors
                if self._route_key(plan.group_id, factor.stop)
                not in self._factors
            )
            if token_length not in needed or route in self._states:
                continue
            forward_batch.convreplay_capture_group = plan.group_id
            forward_batch.convreplay_capture_endpoint = token_length
            logger.info(
                "ConvReplay planned natural State capture plan=%s group=%s endpoint=%d",
                plan.plan_id,
                plan.group_id,
                token_length,
            )
            return

    def _capture_matched_prefix_state(self, forward_batch) -> None:
        """Materialize a matched prefix State before its suffix forward."""
        rows = getattr(forward_batch, "convreplay_state_capture_rows", None)
        endpoints = getattr(
            forward_batch, "convreplay_state_capture_endpoints", None
        )
        groups = getattr(forward_batch, "convreplay_state_capture_groups", None)
        if rows is not None or endpoints is not None or groups is not None:
            if not (
                len(rows or ()) == len(endpoints or ())
                == len(groups or ())
            ):
                raise RuntimeError(
                    "ConvReplay mixed State capture rows are not aligned"
                )
            intents = tuple(
                zip(rows or (), endpoints or (), groups or ())
            )
        else:
            endpoint = forward_batch.convreplay_capture_endpoint
            if endpoint is None:
                return
            intents = ((0, int(endpoint), None),)

        if not intents:
            return

        slots = None
        forward_batch.convreplay_capture_endpoint = None
        forward_batch.convreplay_capture_group = None
        forward_batch.convreplay_state_capture_rows = None
        forward_batch.convreplay_state_capture_endpoints = None
        forward_batch.convreplay_state_capture_groups = None

        batch_captured = 0
        batch_duplicate = 0
        batch_waiting = 0
        batch_pool_full = 0
        for row, endpoint, group in intents:
            self._matched_state_intent_count += 1
            row, endpoint = int(row), int(endpoint)
            if not 0 <= row < forward_batch.batch_size:
                raise ValueError("ConvReplay State capture row is outside the batch")
            prefix, extend = self._request_lengths(forward_batch, row)
            if endpoint > prefix + extend:
                # The request-level intent remains alive until a forward covers
                # the source. In the common non-chunked path this is the first
                # producer pass itself.
                self._matched_state_waiting_count += 1
                batch_waiting += 1
                continue

            route = self._route_key(group, endpoint)
            if route in self._states and route in self._state_replica_refs:
                self._matched_state_duplicate_count += 1
                batch_duplicate += 1
                continue

            if slots is None:
                # Graph metadata can be a reused static view shorter than the
                # real mixed batch. Resolve producer slots from request rows.
                slots = self._restore_slots(forward_batch)
            slot = int(slots[row])
            state_ref = self.materialized_state_pool.capture(active_slot=slot)
            if state_ref is None and self._evict_coldest_group(exclude=group):
                state_ref = self.materialized_state_pool.capture(active_slot=slot)
            if state_ref is None:
                self._matched_state_pool_full_count += 1
                batch_pool_full += 1
                logger.warning(
                    "ConvReplay matched-prefix State pool full endpoint=%d "
                    "group=%s row=%d",
                    endpoint,
                    route[0],
                    row,
                )
                continue

            storage_slot = self.materialized_state_pool.storage_index(state_ref)
            self._states[route] = (
                self.materialized_state_pool.temporal[:, storage_slot].detach(),
                self.materialized_state_pool.conv[0][:, storage_slot].detach(),
            )
            self._state_replica_refs[route] = state_ref
            tokens = getattr(forward_batch, "convreplay_prefix_tokens", None)
            if tokens is not None and len(tokens[row]) >= endpoint:
                self._state_prefix_identities[route] = _token_prefix_identity(
                    tokens[row][:endpoint]
                )
            if self.conv_window_pool is not None:
                self.conv_window_pool.publish_state_window_at_state_slot(
                    namespace=self._capture_namespace(
                        self._convreplay_namespace(), group
                    ),
                    token_length=endpoint,
                    state_slot_id=state_ref.slot_id,
                    window=self._states[route][1],
                )
            if (
                self.model_runner.req_to_token_pool.mamba_pool.mamba_cache.temporal.is_cuda
            ):
                ready_event = torch.cuda.Event()
                ready_event.record()
                self._state_ready_events[route] = ready_event
            self._touch_group(group)
            self.capture_count += 1
            self._matched_state_capture_count += 1
            batch_captured += 1
            logger.info(
                "ConvReplay matched-prefix State captured endpoint=%d group=%s "
                "row=%d prefix=%d extend=%d slot=%d states=%d",
                endpoint,
                route[0],
                row,
                prefix,
                extend,
                slot,
                len(self._states),
            )
            self._log_pool_usage("matched_prefix_state_captured")

        logger.info(
            "ConvReplay matched-prefix State batch intents=%d captured=%d "
            "duplicate=%d waiting=%d pool_full=%d totals=%d/%d/%d/%d/%d",
            len(intents),
            batch_captured,
            batch_duplicate,
            batch_waiting,
            batch_pool_full,
            self._matched_state_intent_count,
            self._matched_state_capture_count,
            self._matched_state_duplicate_count,
            self._matched_state_waiting_count,
            self._matched_state_pool_full_count,
        )

    def maybe_route_request(
        self, request, prefix_len: int, *, restore_accepted: bool = False
    ) -> bool:
        custom = getattr(request.sampling_params, "custom_params", None)
        if not isinstance(custom, dict):
            if self._online_planner is None:
                return False
            custom = {}
            request.sampling_params.custom_params = custom
        if custom.get("convreplay_disable_natural_route"):
            return False
        if self._online_planner is not None:
            online_group = custom.get("convreplay_online_group")
            if online_group is not None and not getattr(
                request, "_convreplay_tree_observed", False
            ):
                native_depth = int(
                    getattr(
                        request,
                        "replayssm_planner_lexical_matched_tokens",
                        0,
                    )
                )
                self._online_planner.record_native_depth(
                    str(online_group), native_depth
                )
        input_ids = getattr(request, "origin_input_ids", None)
        self._filter_online_state_capture_intents(
            custom, int(prefix_len), len(input_ids) if input_ids is not None else 0
        )
        if custom.get("convreplay_restore_endpoint") is not None:
            if restore_accepted:
                self._touch_group(custom.get("convreplay_restore_group"))
                self.natural_route_count += 1
            return False
        if self._get_state_transition() is not None:
            return False
        if self._online_planner is not None and input_ids:
            event = getattr(
                request, "_convreplay_online_event", self._online_planner.last_event
            )
            if event is not None:
                source = int(event["source"])
                route = self._route_key(event["family_id"], source)
                if (
                    source > 0
                    and prefix_len >= source
                    and route not in self._states
                    and self._online_planner.capture_prefix_matches(
                        event["family_id"], input_ids, source
                    )
                ):
                    custom["convreplay_capture_endpoint"] = source
                    custom["convreplay_capture_group"] = event["family_id"]
                    logger.info(
                        "ConvReplay matched-prefix State intent group=%s "
                        "source=%d prefix=%d",
                        event["family_id"],
                        source,
                        prefix_len,
                    )
                    return False
        if self._online_planner is not None:
            return False
        for plan in self._runtime_plan_catalog.plans.values():
            for view in plan.endpoint_views:
                if (
                    view.route_method.value
                    not in ("CONVREPLAY_THEN_RECOMPUTE", "MATERIALIZED_STATE")
                    or view.endpoint != prefix_len
                ):
                    continue
                if self._tree_manages_endpoint(plan.group_id, view.endpoint):
                    continue
                if (
                    view.route_method.value == "CONVREPLAY_THEN_RECOMPUTE"
                    and self._route_key(plan.group_id, view.endpoint)
                    not in self._factors
                ):
                    continue
                if (
                    view.route_method.value == "MATERIALIZED_STATE"
                    and self._route_key(plan.group_id, view.endpoint)
                    not in self._states
                ):
                    continue
                identity_length = (
                    plan.anchor
                    if getattr(plan, "objective_mode", None) == "strict-online-unified"
                    else view.endpoint
                )
                if plan.prefix_identity != _token_prefix_identity(
                    input_ids[:identity_length]
                ):
                    continue
                custom["convreplay_restore_endpoint"] = view.endpoint
                custom["convreplay_restore_group"] = plan.group_id
                self._touch_group(plan.group_id)
                self.natural_route_count += 1
                logger.info(
                    "ConvReplay natural route plan=%s group=%s endpoint=%d "
                    "factor_stop=%s total_routes=%d",
                    plan.plan_id,
                    plan.group_id,
                    view.endpoint,
                    view.factor_stop,
                    self.natural_route_count,
                )
                return True

        return False

    def peek_prefill_coverage(self, request, tree_cache):
        """Build a side-effect-free prefill estimate for admission policy."""
        from sglang.srt.managers.schedule_batch import DeferixPrefillProbe

        origin_ids = getattr(request, "origin_input_ids", None)
        if origin_ids is None:
            return None
        full_ids = getattr(request, "full_untruncated_fill_ids", None)
        output_ids = getattr(request, "output_ids", None)
        if full_ids is not None and len(full_ids) >= len(origin_ids):
            token_ids = full_ids
            prompt_length = len(token_ids)
        else:
            token_ids = origin_ids + output_ids if output_ids else origin_ids
            prompt_length = len(token_ids)
        if prompt_length <= 0 or getattr(
            request, "positional_embed_overrides", None
        ) is not None:
            return DeferixPrefillProbe(
                prompt_length=prompt_length,
                estimated_coverage=0,
                estimated_extend=prompt_length,
                group=None,
                route_kind="miss",
                inventory_generation=self._inventory_generation(),
            )

        key_limit = request._compute_max_prefix_len(prompt_length)
        reprefill_tail = tree_cache.swa_reprefill_tail_tokens()
        if reprefill_tail:
            capped = max(0, prompt_length - reprefill_tail)
            key_limit = capped if key_limit is None else min(key_limit, capped)

        coverage = 0
        peek_exact = True
        unsupported_reason = None
        if key_limit > 0 and not envs.SGLANG_RADIX_FORCE_MISS.get():
            key = RadixKey(
                token_ids=token_ids,
                extra_key=request.extra_key,
                limit=key_limit,
            )
            peek = getattr(tree_cache, "peek_prefix", None)
            if peek is not None:
                peek_result = peek(PrefixPeekParams(key=key))
                coverage = peek_result.device_match_length
                peek_exact = peek_result.exact
                unsupported_reason = peek_result.unsupported_reason
            else:
                coverage = tree_cache.peek_prefix_len(key)
                peek_exact = False
                unsupported_reason = "structured-tree-peek-unavailable"
            coverage = min(max(coverage, 0), key_limit)
        elif envs.SGLANG_RADIX_FORCE_MISS.get():
            # A forced miss is deterministic, but keep the explicit reason for
            # shadow diagnostics.
            unsupported_reason = "radix-force-miss"

        custom = getattr(getattr(request, "sampling_params", None), "custom_params", None)
        route_kind = "tree"
        group = None
        if isinstance(custom, dict):
            endpoint = custom.get("convreplay_restore_endpoint")
            if endpoint is not None:
                endpoint = int(endpoint)
                if 0 < endpoint <= key_limit and coverage >= endpoint:
                    coverage = endpoint
                    group = custom.get("convreplay_restore_group")
                    route_kind = "restore"
                else:
                    route_kind = "invalid_restore"

        return DeferixPrefillProbe(
            prompt_length=prompt_length,
            estimated_coverage=coverage,
            estimated_extend=max(0, prompt_length - coverage),
            group=str(group) if group is not None else None,
            route_kind=route_kind,
            inventory_generation=self._inventory_generation(),
            exact=peek_exact,
            unsupported_reason=unsupported_reason,
        )

    def _inventory_generation(self) -> int:
        planner = getattr(self, "_online_planner", None)
        if planner is not None:
            return int(getattr(planner, "generation", 0))
        return int(getattr(getattr(self, "_runtime_plan_catalog", None), "generation", 0))

    def planner_inventory(self, *, states_only: bool = False) -> dict[str, UnifiedRuntimeFamily]:
        """Copy CPU-owned registration metadata once per planning update.

        Published objects may still carry stream-wait dependencies. No event is
        queried here and no GPU payload, tree, or pool-capacity array is scanned.
        Reserved or captured objects are charged as owned but are not routable.
        """
        inventory = {}

        def family(group):
            if group not in inventory:
                inventory[group] = UnifiedRuntimeFamily(family_id=group)
            return inventory[group]

        states = getattr(self, "_states", {})
        refs = getattr(self, "_state_replica_refs", {})
        pool = getattr(self, "materialized_state_pool", None)
        identities = getattr(self, "_state_prefix_identities", {})
        for (group, endpoint), ref in refs.items():
            if pool is None or not pool.is_live(ref):
                continue
            item = family(group)
            item.state_ids[endpoint] = (id(pool), ref)
            item.state_prefix_identities[endpoint] = identities.get((group, endpoint))
            native = getattr(self, "_native_state", None)
            if native is not None:
                item.state_prefix_targets[endpoint] = self._state_prefix_targets.get(
                    (group, endpoint)
                )
            cache_refs, readers = pool.ref_counts(ref)
            ticket = (
                self._state_transition.entries.get((group, endpoint))
                if self._state_transition is not None else None
            )
            if ticket is not None:
                if ticket.phase == "ready" and (
                    native is None or native.ready(ticket)
                ):
                    item.states[endpoint] = 0
                elif ticket.phase in ("reserved", "captured"):
                    item.pending_states.add(endpoint)
            elif cache_refs and (group, endpoint) in states:
                item.states[endpoint] = 0
            elif not cache_refs and not readers:
                item.pending_states.add(endpoint)
        if pool is None:
            # Static probes can own tensor States without a replica pool.
            for (group, endpoint), payload in states.items():
                item = family(group)
                item.states[endpoint] = 0
                item.state_ids[endpoint] = ("unpooled", id(payload))
                item.state_prefix_identities[endpoint] = identities.get(
                    (group, endpoint)
                )

        def record_factor(group, factor_pool, ref, identity, pending=False, phase="ready"):
            if not factor_pool.is_live(ref):
                return
            item = family(group)
            page_ids = tuple((id(factor_pool), page) for page in ref.pages)
            item.allocated_factor_pages.update(page_ids)
            if phase == "retiring":
                return
            factor = FactorRuntime(
                source=int(ref.source.token_length),
                stop=int(ref.stop.token_length),
                pages=len(ref.pages),
                logical_stops={int(ref.stop.token_length)},
                ready_position=0,
                page_ids=page_ids,
                prefix_identity=identity,
                continuous=True,
            )
            key = factor.source, factor.stop
            if pending or phase in ("reserved", "captured", "binding") or ref.lifecycle == ReplaySSMConvReplayLifecycle.CAPTURED:
                item.pending_factors[key] = factor
            elif factor.source in item.states and ref.lifecycle in (
                ReplaySSMConvReplayLifecycle.READY,
                ReplaySSMConvReplayLifecycle.RESTORING,
                ReplaySSMConvReplayLifecycle.MATERIALIZING,
                ReplaySSMConvReplayLifecycle.STATE_READY,
            ):
                item.factors[key] = factor

        if not states_only:
            for (group, _), record in getattr(self, "_factors", {}).items():
                record_factor(group, record.pool, record.ref, record.prefix_identity, phase=record.phase)
            factor_pool = getattr(self, "shared_factor_pool", None)
            if factor_pool is not None:
                for pending in getattr(self, "_pending_graph_installs", ()):
                    record_factor(
                        pending.group,
                        factor_pool,
                        pending.ref,
                        pending.prefix_identity,
                        pending=True,
                    )
        return inventory

    def ready_state_inventory(self) -> dict[str, UnifiedRuntimeFamily]:
        """Return the current State-only view used by Factor READY capture."""
        return self.planner_inventory(states_only=True)

    def _observe_online_request(
        self, input_ids, *, evidence=None, native_depth=None, namespace=None
    ) -> None:
        if self._online_planner is None or not input_ids:
            return
        if getattr(getattr(self.model_runner, "server_args", None), "convreplay_online_cache_budget", None) is not None:
            # Full-KV overlap supplies demand evidence, not an extra recurrent
            # checkpoint. All available recurrent objects are in the inventory.
            native_depth = 0
        planner_started = time.perf_counter()
        native = getattr(self, "_native_state", None)
        native_mode = self._online_planner.native_prefix_mode
        integer_input = (getattr(self._online_planner, "use_native_sequence_identity", False)
                         and type(input_ids) is array and input_ids.typecode == "q")
        envelope = self._online_planner.observe(
            input_ids if (native_mode or integer_input) else list(input_ids),
            evidence=evidence,
            native_depth=native_depth,
            runtimes=self.planner_inventory(),
            **({"namespace": namespace} if native_mode else {}),
        )
        if native is not None:
            native.observe_namespace(input_ids, namespace)
        if self._tree_state_planning():
            # Tree State planning owns desired synchronously. Keep family
            # observation, but do not submit a linear-hull result that would
            # replace the natural layout on a later scheduler poll.
            self._online_planner._async_pending = None
            self._async_work = False
            planner_cpu_ms = (time.perf_counter() - planner_started) * 1000
            event = self._online_planner.last_event
            if event is not None:
                logger.info(
                    "ConvReplay %s observation group=%s endpoint=%d "
                    "planner_cpu_ms=%.4f",
                    self._tree_state_label(),
                    event["family_id"],
                    event["observed_endpoint"],
                    planner_cpu_ms,
                )
            return
        if self._online_planner._async_pending is not None:
            if self._async_worker is not None:
                job = self._online_planner._async_pending
                if getattr(self, "_deferix_config", None) is not None:
                    from sglang.srt.mem_cache.full_factor.planner_runtime import prepare_snapshot

                    job = prepare_snapshot(self, job)
                self._async_worker.submit(job)
            self._online_planner._async_pending = None
            self._async_work = True
        planner_cpu_ms = (time.perf_counter()-planner_started)*1000
        if envelope is None:
            event = self._online_planner.last_event
            if event is not None:
                logger.info(
                    "ConvReplay deferred observation group=%s observation=%s "
                    "matched=%d planner_cpu_ms=%.4f",
                    event["family_id"], evidence.stop_reason if evidence else "legacy",
                    evidence.matched_tokens if evidence else event["observed_endpoint"],
                    planner_cpu_ms,
                )
            return
        self._apply_online_envelope(envelope, evidence=evidence, planner_cpu_ms=planner_cpu_ms)

    def _tree_state_planning(self) -> bool:
        config = getattr(self, "_deferix_config", None)
        return config is not None and config.tree_state_planning

    def _tree_events_enabled(self) -> bool:
        return getattr(getattr(self, "_deferix_config", None), "tree_state_management", "legacy") == "events"

    def _get_tree_state_events(self):
        if not self._tree_events_enabled():
            return None
        events = getattr(self, "_tree_state_events", None)
        if events is None:
            from sglang.srt.mem_cache.full_factor.tree_state_events import TreeStateEvents

            events = self._tree_state_events = TreeStateEvents(self)
        return events

    def _tree_state_label(self) -> str:
        return "tree-node" if self._deferix_config.state_planner == "tree_node" else "natural-tree"

    def _get_natural_tree_state_planner(self):
        if self._tree_events_enabled():
            return self._get_tree_state_events()
        if getattr(self, "_natural_tree_state_planner", None) is None:
            if not self._tree_state_planning():
                return None
            config = self._deferix_config
            if config.state_planner == "tree_node":
                from sglang.srt.mem_cache.full_factor.tree_node_state_lru import (
                    TreeNodeStateLRU,
                )

                self._natural_tree_state_planner = TreeNodeStateLRU(
                    capacity=config.natural_state_capacity)
            else:
                from sglang.srt.mem_cache.full_factor.natural_tree_state_planner import (
                    NaturalTreeStatePlanner,
                )

                self._natural_tree_state_planner = NaturalTreeStatePlanner(
                    capacity=config.natural_state_capacity)
        return self._natural_tree_state_planner

    def _observe_tree_node_request(self, request, event) -> None:
        """Propose at most one lattice State for this forward: fork, else track."""
        if self._tree_events_enabled():
            return self._get_tree_state_events().plan_forward(request)
        from sglang.srt.mem_cache.full_factor.tree_node_state_lru import (
            select_tree_node_candidate,
        )

        planner = self._get_natural_tree_state_planner()
        transition = self._get_state_transition()
        request._convreplay_tree_node_candidate = None
        if planner is None or transition is None or event is None:
            return
        tokens = request.origin_input_ids
        prefix = len(request.prefix_indices)
        end = prefix + request.extend_range.length
        if not tokens or end <= 0 or end > len(tokens):
            return
        if getattr(request, "_convreplay_tree_node_prefix", None) is None:
            request._convreplay_tree_node_prefix = prefix
        identities = {}

        def identity(position):
            if position not in identities:
                identities[position] = _token_prefix_identity(tokens[:position])
            return identities[position]

        planner.prune(transition.entries)
        first_forward = prefix == request._convreplay_tree_node_prefix
        resident_at = lambda position: planner.resident_at(position, identity(position))
        endpoint, kind = select_tree_node_candidate(
            prefix=prefix,
            end=end,
            first_forward=first_forward,
            full_kv_hit=int(getattr(request, "_convreplay_full_kv_hit", 0) or 0),
            chunk=int(self.model_runner.server_args.mamba_cache_chunk_size),
            resident_at=resident_at,
        )
        if kind is not None and self._deferix_config.tree_node_state_spacing:
            endpoint, kind = self._space_tree_node_candidate(
                request, tokens=tokens, prefix=prefix, endpoint=endpoint, kind=kind,
                first_forward=first_forward, resident_at=resident_at,
            )
        desired = planner.observe_candidate(
            group=str(event["family_id"]),
            endpoint=endpoint,
            identity=identity(endpoint) if kind is not None else None,
            kind=kind or "none",
        )
        transition.update(planner.generation, desired)
        if kind is not None and planner.last_route is not None:
            request._convreplay_tree_node_candidate = planner.last_route
            event["family_id"] = planner.last_route[0]
            custom = getattr(request.sampling_params, "custom_params", None)
            if isinstance(custom, dict):
                custom["convreplay_online_group"] = planner.last_route[0]
        logger.info(
            "ConvReplay tree-node plan generation=%d residents=%d/%d group=%s "
            "prefix=%d end=%d candidate=%d kind=%s stats=%s capture=%s",
            planner.generation, len(desired), planner.capacity, event["family_id"],
            prefix, end, endpoint, kind, planner.stats, dict(self._tree_node_capture_stats),
        )

    def _space_tree_node_candidate(self, request, *, tokens, prefix, endpoint, kind,
                                   first_forward, resident_at):
        """Apply strict downstream spacing; returns the (endpoint, kind) to propose.

        A moved candidate below this forward's prefix is materialized by the
        Factor restore replay (promotion), so it must lie above the replay
        source: the deepest ready State on the path at or below the prefix of a
        Factor-routed first forward. Otherwise this forward's prefix bounds it.
        """
        from sglang.srt.mem_cache.full_factor.tree_node_state_lru import shift_for_spacing
        from sglang.srt.mem_cache.radix_cache import RadixKey

        tree = getattr(request, "_convreplay_tree_cache", None)
        if tree is None:
            return endpoint, kind
        spacing = self._deferix_config.tree_node_state_spacing
        stats = self._tree_node_capture_stats
        stats["spacing_searches"] += 1
        weakest, path_states = tree.convreplay_state_spacing_view(
            RadixKey(tokens[:endpoint], request.extra_key),
            endpoint=endpoint, limit=spacing, ready=self.has_source_state,
        )
        custom = getattr(request.sampling_params, "custom_params", None) or {}
        factor_route = str(custom.get("convreplay_restore_group") or "").startswith("fullfactor-")
        capture_low = prefix
        if first_forward and factor_route:
            capture_low = max((depth for depth in path_states if depth <= prefix), default=0)
        target, reason = shift_for_spacing(
            endpoint=endpoint, weakest=weakest, spacing=spacing,
            chunk=int(self.model_runner.server_args.mamba_cache_chunk_size),
            capture_low=capture_low, path_states=path_states,
        )
        if reason == "kept":
            return endpoint, kind
        if reason == "shifted" and resident_at(target):
            reason, target = "occupied", 0
        stats[f"spacing_{reason}"] += 1
        if reason != "shifted":
            return 0, None
        stats["spacing_into_replay"] += int(target < prefix)
        return target, f"{kind}_shifted"

    def _observe_natural_tree_request(self, request, event, branch) -> None:
        planner = self._get_natural_tree_state_planner()
        transition = self._get_state_transition()
        if planner is None or transition is None or event is None:
            return
        tokens = request.origin_input_ids
        if not tokens:
            return
        chunk = int(getattr(
            getattr(self.model_runner, "server_args", None),
            "mamba_cache_chunk_size", 64,
        ))
        if chunk <= 0:
            raise ValueError("Mamba cache chunk size must be positive")
        prefix = len(request.prefix_indices)
        extend = request.extend_range.length
        sequence_end = prefix + extend
        if sequence_end <= 0 or sequence_end > len(tokens):
            return

        branch = int(branch or 0)
        if getattr(request, "_convreplay_tree_observed", False) and 0 < branch < sequence_end:
            branch_identity = _token_prefix_identity(tokens[:branch])
        else:
            branch = 0
            branch_identity = None

        # SGLang extra-buffer tracks at most the final legal boundary; a forced
        # branching boundary replaces that tail boundary.
        track = 0 if extend < chunk else prefix + (extend // chunk) * chunk
        track_identity = (
            _token_prefix_identity(tokens[:track])
            if 0 < track <= sequence_end
            else None
        )
        desired = planner.observe(
            group=str(event["family_id"]),
            branch_endpoint=branch,
            track_endpoint=track,
            branch_identity=branch_identity,
            track_identity=track_identity,
        )
        transition.update(planner.generation, desired)
        if planner.last_route is not None:
            # Reuse a canonical route for an exact prefix seen under another
            # family ID so the current request can reserve/capture that ticket.
            event["family_id"] = planner.last_route[0]
            custom = getattr(request.sampling_params, "custom_params", None)
            if isinstance(custom, dict):
                custom["convreplay_online_group"] = planner.last_route[0]
            request._convreplay_natural_boundary_updated = True
        logger.info(
            "ConvReplay natural-tree plan generation=%d residents=%d/%d "
            "group=%s branch=%d track=%d stats=%s",
            planner.generation,
            len(desired),
            planner.capacity,
            event["family_id"],
            branch,
            track,
            planner.stats,
        )

    def _touch_natural_tree_state(self, route, *, exact=False) -> None:
        planner = getattr(self, "_natural_tree_state_planner", None)
        if planner is not None:
            if getattr(self, "_tree_state_events", None) is None:
                self._shared_lru_tick += 1
                self._state_shared_lru_ticks[tuple(route)] = self._shared_lru_tick
            planner.touch(route)
            self._use_value_state(route=tuple(route), exact=exact)

    def _value_eviction_config(self):
        config = self._deferix_config
        return config if config is not None and config.value_eviction else None

    def _register_value_state(self, *, route, tree, key) -> None:
        """Price a new State at its prior: expected uses times the replay it saves."""
        config = self._value_eviction_config()
        if config is None:
            return
        events = getattr(self, "_tree_state_events", None)
        states, _ = (events.value_view(route, include_factor=False) if events is not None else
                     tree.convreplay_value_view(key, endpoint=route[1], ready=self.has_source_state))
        prior = config.value_state_prior * config.value_replay_us * (
            route[1] - max(states, default=0))
        self._state_values[route] = [self.value_level, prior]
        if events is None:
            self._state_value_keys[route] = key

    def _use_value_state(self, *, route, exact) -> None:
        """Credit one use with its saving against the next best restore.

        As a restore source it saves the replay from the next READY State above
        it. An exact hit saves against the Factor restore the request would
        get instead: prefill from the aligned Factor coverage, plus the replay
        up to that coverage from the deepest State above it.
        """
        config = self._value_eviction_config()
        entry = self._state_values.get(route)
        tree = self._state_tree_caches.get(route)
        if config is None or entry is None or tree is None:
            return
        endpoint = route[1]
        events = getattr(self, "_tree_state_events", None)
        states, factor_end = (events.value_view(route, include_factor=exact) if events is not None else
            tree.convreplay_value_view(self._state_value_keys[route], endpoint=endpoint, ready=self.has_source_state))
        if exact:
            covered = self.align_restore_endpoint(factor_end)
            above = max((depth for depth in states if depth <= covered), default=0)
            saving = ((endpoint - covered) * config.value_prefill_us
                      + (covered - above) * config.value_replay_us)
        else:
            saving = (endpoint - max(states, default=0)) * config.value_replay_us
        entry[0] = self.value_level
        entry[1] += saving

    def _value_state_candidate(self):
        """(per-frame priority, route) of the cheapest releasable READY State."""
        transition = self._state_transition
        pool = self.materialized_state_pool
        frames = self.hot_arena.state_frames
        candidates = [
            (entry[0] + entry[1] / frames, route)
            for route, entry in self._state_values.items()
            if (ticket := transition.entries.get(route)) is not None
            and ticket.phase == "ready"
            and pool.ref_counts(ticket.ref)[1] == 0
            and transition.can_release(ticket)
        ]
        return min(candidates, default=None)

    def evict_value_state(self, *, below: float) -> bool:
        """Retire the cheapest State when its priority is below ``below``."""
        candidate = self._value_state_candidate()
        if candidate is None or candidate[0] >= below:
            return False
        priority, route = candidate
        events = getattr(self, "_tree_state_events", None)
        if events is not None:
            if not events.evict(route):
                return False
            self.raise_value_level(priority)
            self._tree_node_capture_stats["value_state_evictions"] += 1
            return True
        transition = self._state_transition
        ticket = transition.entries[route]
        desired = self._natural_tree_state_planner.evict_resident(route)
        if desired is None:
            return False
        transition.update(self._natural_tree_state_planner.generation, desired)
        if transition.entries.get(route) is ticket:
            transition.retire(ticket)
        self._forget_value_state(route)
        self.raise_value_level(priority)
        self._tree_node_capture_stats["value_state_evictions"] += 1
        return True

    def raise_value_level(self, priority: float) -> None:
        self.value_level = max(self.value_level, priority)

    def _forget_value_state(self, route) -> None:
        self._state_values.pop(route, None)
        self._state_value_keys.pop(route, None)

    def _publish_shared_lru_state(self, route) -> None:
        if (
            getattr(self, "_deferix_config", None) is None
            or self._deferix_config.state_planner != "natural_tree"
        ):
            return
        self._shared_lru_tick += 1
        self._state_shared_lru_ticks[tuple(route)] = self._shared_lru_tick

    def _publish_shared_lru_factor(self, group) -> None:
        if (
            getattr(self, "_deferix_config", None) is None
            or self._deferix_config.state_planner != "natural_tree"
        ):
            return
        self._shared_lru_tick += 1
        self._factor_shared_lru_ticks[str(group)] = self._shared_lru_tick

    def _copy_shared_lru_factor(self, source_group, target_group) -> None:
        tick = self._factor_shared_lru_ticks.get(str(source_group))
        if tick is not None:
            self._factor_shared_lru_ticks[str(target_group)] = tick

    def _touch_shared_lru_factors(self, groups) -> None:
        if (
            getattr(self, "_deferix_config", None) is None
            or self._deferix_config.state_planner != "natural_tree"
        ):
            return
        self._shared_lru_tick += 1
        tick = self._shared_lru_tick
        for group in groups:
            self._factor_shared_lru_ticks[str(group)] = tick

    def _shared_lru_state_candidate(self):
        transition = self._state_transition
        pool = getattr(self, "materialized_state_pool", None)
        if transition is None or pool is None:
            return None
        candidates = []
        for route, ticket in transition.entries.items():
            tick = self._state_shared_lru_ticks.get(tuple(route))
            if (
                tick is not None
                and ticket.phase == "ready"
                and pool.ref_counts(ticket.ref)[1] == 0
                and transition.can_release(ticket)
            ):
                candidates.append((tick, route[0], route[1]))
        return min(candidates, default=None)

    def _shared_lru_factor_candidate(self, cache):
        candidates = []
        for record in cache._node_records.values():
            tick = self._factor_shared_lru_ticks.get(record.group)
            if (
                tick is not None
                and record.valid
                and cache._factor_leaf(record)
                and cache.pool.can_retire_shared(record.ref)
            ):
                candidates.append((
                    tick, record.group, record.span_start, record.span_stop,
                ))
        return min(candidates, key=lambda item: (item[0], item[1]), default=None)

    def _log_shared_lru_reclaim_shadow(self, cache, required_pages):
        if getattr(self, "_tree_state_events", None) is not None:
            return
        state = self._shared_lru_state_candidate()
        factor = self._shared_lru_factor_candidate(cache)
        if state is None and factor is None:
            return
        unified = min(
            (item for item in (
                ("state", state[0], state) if state is not None else None,
                ("factor", factor[0], factor) if factor is not None else None,
            ) if item is not None),
            key=lambda item: (item[1], item[0]),
        )
        logger.info(
            "ConvReplay shared-LRU shadow required_pages=%d state=%s factor=%s "
            "unified=%s tick=%d",
            required_pages,
            ("group=%s endpoint=%d tick=%d" % (state[1], state[2], state[0]))
            if state is not None else "none",
            ("group=%s span=%d..%d tick=%d" % (
                factor[1], factor[2], factor[3], factor[0]))
            if factor is not None else "none",
            unified[0], unified[1],
        )

    def poll_async_plan(self):
        if not self._async_work:
            return
        started = time.perf_counter()
        packet = None
        if self._async_worker is not None:
            result = self._async_worker.advance()
            if getattr(self, "_deferix_config", None) is not None:
                from sglang.srt.mem_cache.full_factor.planner_runtime import validate_result

                result = validate_result(self, result)
            packet = dict(result=result, active=self._async_worker.busy or self._async_worker.pending is not None,
                          submitted=self._async_worker.submitted, replaced=self._async_worker.replaced)
        # All ranks enter this boundary together. No CUDA collective or GPU metadata read is needed.
        packet = self.model_runner.tp_group.broadcast_object(packet)
        self._async_work = packet["active"]
        planner = self._online_planner
        planner.async_stats.update(submitted=packet["submitted"], replaced=packet["replaced"])
        result = packet["result"]
        if result is not None:
            if "error" in result:
                raise RuntimeError(result["error"])
            envelope = planner.accept_async(result)
            if envelope is not None:
                self._apply_online_envelope(envelope, planner_cpu_ms=0.0)
            logger.info("ConvReplay async result revision=%d accepted=%s age_requests=%d solve_ms=%.4f cpu_ms=%.4f",
                        result["revision"], envelope is not None,
                        planner._async_observed-result["observed"], result["solve_ms"], result["cpu_ms"])
        planner.async_stats["main_ms"] += (time.perf_counter()-started)*1000

    def wait_for_async_plan(self, revision, *, timeout_ms):
        """Wait for the latest submitted async result before State capture."""
        if not self._async_work:
            return
        started = time.perf_counter()
        deadline = started + max(0.0, float(timeout_ms)) / 1000.0
        packet = None
        if self.model_runner.tp_group.rank_in_group == 0:
            worker = self._async_worker
            while worker is not None and time.perf_counter() < deadline:
                remaining = max(0.0, deadline - time.perf_counter())
                try:
                    result = worker.results.get(timeout=remaining)
                except Exception:
                    break
                worker.busy = False
                worker._dispatch()
                if "error" in result:
                    packet = dict(result=result, active=False,
                                  submitted=worker.submitted, replaced=worker.replaced)
                    break
                if int(result["revision"]) >= int(revision):
                    packet = dict(
                        result=result,
                        active=worker.busy or worker.pending is not None,
                        submitted=worker.submitted,
                        replaced=worker.replaced,
                    )
                    break
                logger.info(
                    "ConvReplay sync install skipped stale revision=%d target=%d",
                    result["revision"], revision,
                )
            if packet is None and worker is not None:
                packet = dict(
                    result=None,
                    active=worker.busy or worker.pending is not None,
                    submitted=worker.submitted,
                    replaced=worker.replaced,
                )
        # Rank 0 owns the worker; broadcast keeps every TP rank on the same
        # generation before State transition reservations are created.
        packet = self.model_runner.tp_group.broadcast_object(packet)
        self._async_work = bool(packet["active"])
        planner = self._online_planner
        planner.async_stats.update(
            submitted=packet["submitted"], replaced=packet["replaced"])
        result = packet["result"]
        if result is None:
            logger.info(
                "ConvReplay sync install timeout target_revision=%d timeout_ms=%.3f",
                revision, float(timeout_ms),
            )
            return
        if "error" in result:
            raise RuntimeError(result["error"])
        if getattr(self, "_deferix_config", None) is not None:
            from sglang.srt.mem_cache.full_factor.planner_runtime import validate_result

            result = validate_result(self, result)
        envelope = planner.accept_async(result)
        if envelope is not None:
            self._apply_online_envelope(envelope, planner_cpu_ms=0.0)
        logger.info(
            "ConvReplay sync accepted result revision=%d accepted=%s "
            "target=%d waited_ms=%.3f solve_ms=%.3f",
            result["revision"], envelope is not None, revision,
            (time.perf_counter()-started)*1000, result["solve_ms"],
        )

    def _plan_boundary_identities(self, group, tokens, boundaries):
        # Family prefixes are mutable. Prove the shared prefix once per plan,
        # rather than trusting family IDs or object identity across observations.
        prefix = tuple(tokens)
        cache = getattr(self, "_plan_identity_cache", None)
        if cache is None:
            cache = self._plan_identity_cache = {}
        previous, known = cache.get(group, ((), {}))
        common = min(len(previous), len(prefix))
        if previous[:common] != prefix[:common]:
            known = {}
        result = {}
        for boundary in boundaries:
            if boundary in result:
                continue
            identity = known.get(boundary) if boundary <= common else None
            result[boundary] = (
                identity if identity is not None
                else _token_prefix_identity(prefix[:boundary])
            )
        # Retain only the latest selected endpoints, not every historical plan.
        cache[group] = (prefix, result)
        return result

    def _apply_online_envelope(self, envelope, *, evidence=None, planner_cpu_ms=0.0):
        observer = getattr(self, "_deferix_observer", None)
        if observer is not None:
            return observer.measure("apply", self._apply_online_envelope_runtime, envelope,
                                    evidence=evidence, planner_cpu_ms=planner_cpu_ms)
        return self._apply_online_envelope_runtime(envelope, evidence=evidence,
                                                   planner_cpu_ms=planner_cpu_ms)

    def _apply_online_envelope_runtime(self, envelope, *, evidence=None, planner_cpu_ms=0.0):
        native = getattr(self, "_native_state", None)
        normalized_plans = []
        for plan in envelope.plans:
            bindings = []
            for binding in plan.state_bindings:
                if binding.actual is not None and binding.actual % 64:
                    if (plan.group_id, binding.actual) not in self._state_replica_refs:
                        # The async result observed b, but b disappeared before
                        # application. Revert this cell to a capture candidate.
                        bindings.append(replace(binding, actual=None))
                        continue
                bindings.append(binding)
            normalized_plans.append(
                plan if tuple(bindings) == plan.state_bindings
                else replace(plan, state_bindings=tuple(bindings))
            )
        if tuple(normalized_plans) != envelope.plans:
            envelope = replace(envelope, plans=tuple(normalized_plans))
        if native is not None:
            # A vanished actual State can become a logical grid candidate
            # beyond this prefix; validate the normalized target before apply.
            envelope = native.filter_envelope(envelope)
        self._runtime_plan_catalog.apply(envelope)
        transition = self._get_state_transition()
        if transition is not None:
            desired = {}
            desired_factors = {}
            for plan in envelope.plans:
                family = self._online_planner.families.get(plan.group_id)
                if family is None:
                    family = self._online_planner._discovered_frontier
                if family is None or family.family_id != plan.group_id:
                    raise ValueError("State plan has no matching content family")
                tokens = family.planning_prefix or family.common_prefix
                bindings = {
                    binding.candidate: binding.actual
                    for binding in plan.state_bindings
                    if binding.actual is not None
                }
                identities = None
                if native is not None:
                    identities = native.plan_targets(plan, family)
                elif self.use_plan_identity_reuse:
                    boundaries = [
                        bindings.get(candidate, candidate)
                        for candidate in plan.selected_lattice_states
                        if 0 < bindings.get(candidate, candidate) <= len(tokens)
                    ]
                    boundaries.extend(factor.stop for factor in plan.factors)
                    identities = self._plan_boundary_identities(
                        plan.group_id, tokens, boundaries
                    )
                for candidate in plan.selected_lattice_states:
                    boundary = bindings.get(candidate, candidate)
                    if 0 < boundary <= len(tokens):
                        desired[(plan.group_id, boundary)] = (
                            identities[boundary] if identities is not None
                            else _token_prefix_identity(tokens[:boundary])
                        )
                for factor in plan.factors:
                    desired_factors[(plan.group_id, factor.stop)] = (
                        factor.source,
                        identities[factor.stop] if identities is not None
                        else _token_prefix_identity(tokens[:factor.stop]),
                    )
            if native is None and self.use_plan_identity_reuse:
                active_groups = {plan.group_id for plan in envelope.plans}
                self._plan_identity_cache = {
                    group: value
                    for group, value in getattr(self, "_plan_identity_cache", {}).items()
                    if group in active_groups
                }
            if self._factor_transition is not None:
                self._factor_transition.update(desired_factors)
            transition.update(envelope.generation, desired)
            if self._factor_transition is not None:
                self._reuse_factor_prefixes()
                self._factor_transition.settle()
                transition.settle()
        event = self._online_planner.last_event
        family = self._online_planner.families[event["family_id"]]
        logger.info(
            "ConvReplay online plan generation=%d groups=%d factor_groups=%d "
            "families=%d observation=%s matched=%d planning_limit=%d group=%s planner_cpu_ms=%.4f",
            envelope.generation,
            len(envelope.plans),
            sum(bool(plan.factors) for plan in envelope.plans),
            len(self._online_planner.families),
            evidence.stop_reason if evidence is not None else "legacy",
            evidence.matched_tokens
            if evidence is not None
            else family.observed_endpoint,
            len(family.planning_prefix or family.common_prefix),
            family.family_id,
            planner_cpu_ms,
        )
        if (
            getattr(
                getattr(self.model_runner, "server_args", None),
                "convreplay_online_cache_budget",
                None,
            )
            is not None
        ):
            logger.info(
                "ConvReplay budget snapshot budget=%d states=%d factor_pages=%d hot_frames=%d plans=%s",
                self._online_planner.budget_state_equivalents,
                len(self._state_replica_refs),
                self.shared_factor_pool.page_capacity
                - self.shared_factor_pool.available_pages,
                self.hot_arena.report().reserved_hot_frames,
                tuple(
                    (
                        p.group_id,
                        tuple(p.selected_lattice_states),
                        tuple((f.source, f.stop) for f in p.factors),
                    )
                    for p in envelope.plans
                ),
            )
            if family.request_count in (2, 8, 16, 32, 64, 128):
                logger.info(
                    "ConvReplay value audit group=%s arrivals=%d options=%s",
                    family.family_id,
                    family.request_count,
                    tuple(
                        (
                            o.resource_state_equivalents,
                            o.score_ms,
                            o.layout_active_tokens,
                            o.restore_ms,
                            o.action_cost_ms,
                            o.states,
                            tuple((f.source, f.stop) for f in o.factors),
                        )
                        for o in self._online_planner.last_family_options
                    ),
                )

    def _get_state_transition(self):
        if (
            (self._online_planner is None and not self._tree_events_enabled())
            or getattr(self, "materialized_state_pool", None) is None
        ):
            return None
        if self._state_transition is None:
            self._state_transition = StatePlanTransition(
                self.materialized_state_pool,
                getattr(self, "_full_factor_shared_budget", 0)
                or (self._deferix_config.natural_state_capacity if self._tree_events_enabled()
                    else self._online_planner.budget_state_equivalents),
                detach=self._detach_state_install,
                release=self._release_state_install,
                # Fixed Full quotas exclude Factors from the State-only budget.
                # Shared mode charges both representations against the total.
                extra_units=(lambda: 0) if (
                    getattr(self, "_full_factor_token_capacity", 0)
                    and not getattr(self, "_full_factor_shared_budget", 0)
                )
                else self._factor_resource_units,
                waiting_groups=lambda: (
                    self._factor_transition.pending_groups()
                    if self._factor_transition
                    else set()
                ),
                can_release=lambda ticket: (
                    not self._factor_transition
                    or not self._factor_transition.uses_source(ticket.route)
                ),
                reclaim=self._reclaim_state_capacity,
            )
            self._state_transition._deferix_observer = getattr(self, "_deferix_observer", None)
            if self._online_planner is not None and self._online_planner.enable_factors:
                self._factor_transition = FactorPlanTransition(
                    self._factors,
                    detach=self._detach_factor_install,
                    release=self._release_factor_install,
                    state_waiting=lambda: {
                        route[0]
                        for route in self._state_transition.desired
                        if route not in self._state_transition.entries
                        or self._state_transition.entries[route].phase != "ready"
                    },
                )
        return self._state_transition

    def _detach_state_install(self, ticket):
        self._forget_value_state(ticket.route)
        group, endpoint = ticket.route
        binding = ConvReplaySourceStateBinding(group, endpoint, ticket.ref.generation)
        tree = self._state_tree_caches.pop(ticket.route, None)
        if tree is not None:
            tree.unregister_convreplay_source_state(binding)
        self._tree_registered_state_routes.discard(
            (group, endpoint, ticket.ref.generation)
        )
        native = getattr(self, "_native_state", None)
        if native is not None:
            native.detach(ticket)

    def _reclaim_state_capacity(self):
        if (
            getattr(self, "_deferix_config", None) is not None
            and self._deferix_config.state_planner == "natural_tree"
            and self._deferix_config.shared_lru_reclaim
            and self._reclaim_shared_lru_state()
        ):
            return
        if getattr(self, "_full_factor_shared_budget", 0):
            reclaim = getattr(self, "_full_factor_space_reclaimer", None)
            if reclaim is not None:
                reclaim()
        elif self._factor_transition:
            self._factor_transition.settle(pressure=True)

    def _reclaim_shared_lru_state(self) -> bool:
        planner = getattr(self, "_natural_tree_state_planner", None)
        state = self._shared_lru_state_candidate()
        factor = self._shared_lru_factor_candidate(self._full_factor_store)
        if planner is None or state is None:
            return False
        if factor is not None and factor[0] <= state[0]:
            return False
        route = state[1], state[2]
        transition = self._state_transition
        ticket = transition.entries.get(route)
        if ticket is None:
            return False
        desired = planner.evict_resident(route)
        if desired is None:
            return False
        transition.update(planner.generation, desired)
        if transition.entries.get(route) is ticket:
            transition.retire(ticket)
        self._state_shared_lru_ticks.pop(route, None)
        shared_storage = getattr(self, "shared_storage", None)
        return shared_storage is None or shared_storage.state_available_slots() > 0

    def _factor_resource_units(self):
        pool = getattr(self, "shared_factor_pool", None)
        if pool is None:
            return 0
        frames = self.hot_arena.state_frames if getattr(
            self, "_full_factor_shared_budget", 0
        ) else 8
        return (pool.page_capacity - pool.available_pages) / frames

    def _detach_factor_install(self, route, record):
        self._factor_binding_waiters.discard(route)
        binding = ConvReplayLogicalSpanBinding(
            route[0],
            record.ref.source.token_length,
            route[1],
            record.ref.pages[0].generation,
            record.source_generation,
        )
        tree = self._factor_tree_caches.pop(route, None)
        if tree is not None:
            tree.unregister_convreplay_logical_span(binding)
        self._tree_registered_factor_routes.discard(
            (route[0], route[1], binding.generation)
        )

    def _release_factor_install(self, route, record):
        if record.ready_event is not None:
            torch.cuda.current_stream(device=record.pool.device).wait_event(
                record.ready_event
            )

    def _reuse_factor_prefixes(self):
        transition = self._factor_transition
        for route, (source, identity) in transition.desired.items():
            existing = self._factors.get(route)
            if existing is not None and transition.wanted(route, existing):
                continue
            parents = [
                record
                for key, record in self._factors.items()
                if key[0] == route[0]
                and record.phase == "ready"
                and record.ref.source.token_length == source
                and key[1] > route[1]
                and record.prefix_tokens is not None
                and _token_prefix_identity(record.prefix_tokens[: route[1]]) == identity
            ]
            if not parents:
                continue
            if existing is not None:
                transition.retire(route, existing)
                if route in self._factors:
                    continue
            parent = min(
                parents,
                key=lambda item: (
                    (route[0], item.ref.stop.token_length)
                    not in self._factor_tree_caches,
                    item.ref.stop.token_length,
                ),
            )
            ref = parent.pool.publish_view(
                parent.ref,
                ReplaySSMLogicalNodeId(
                    parent.ref.source.namespace,
                    f"group-{route[0]}:state-{route[1]}",
                    route[1],
                ),
            )
            record = FactorInstall(
                parent.pool,
                ref,
                parent.ready_event,
                identity,
                parent.prefix_tokens,
                parent.source_generation,
                parent.owner,
                "captured",
            )
            self._factors[route] = record
            transition.record("reused", route, record)
            parent_tree = next(
                (
                    self._factor_tree_caches[key]
                    for key, item in self._factors.items()
                    if item is parent and key in self._factor_tree_caches
                ),
                None,
            )
            if parent_tree is not None:
                self._bind_online_factor(
                    parent_tree, route, record, parent.prefix_tokens, parent.extra_key
                )

    def _bind_online_factor(self, tree, route, record, tokens, extra_key):
        from sglang.srt.mem_cache.radix_cache import RadixKey

        source = record.ref.source.token_length
        ref = self._state_replica_refs.get((route[0], source))
        if (
            record.phase not in ("captured", "binding")
            or not self._factor_transition.wanted(route, record)
            or ref is None
            or ref.generation != record.source_generation
            or not self.has_source_state(
                ConvReplaySourceStateBinding(route[0], source, ref.generation)
            )
            or len(tokens) < route[1]
            or record.prefix_identity != _token_prefix_identity(tokens[: route[1]])
        ):
            return False
        if tree.register_convreplay_logical_span(
            RadixKey(array("q", tokens[: route[1]]), extra_key),
            group=route[0],
            source=source,
            stop=route[1],
            generation=record.ref.pages[0].generation,
            source_generation=ref.generation,
        ):
            record.extra_key = extra_key
            self._factor_tree_caches[route] = tree
            self._tree_registered_factor_routes.add(
                (route[0], route[1], record.ref.pages[0].generation)
            )
            for old_route, old in tuple(self._factors.items()):
                if (
                    old is not record
                    and old_route[0] == route[0]
                    and source < old_route[1] <= route[1]
                    and not set(old.ref.pages).issubset(record.ref.pages)
                    and not self._factor_transition.wanted(old_route, old)
                ):
                    self._factor_transition.retire(old_route, old)
                    if old_route in self._factors:
                        record.phase = "binding"
                        self._factor_binding_waiters.add(route)
                        return False
            self._factor_binding_waiters.discard(route)
            self._factor_transition.publish(route, record)
            self._state_transition.settle()
            return True
        return False

    def _register_online_factor_spans(self, tree, request, tokens):
        for route, record in tuple(self._factors.items()):
            if record.phase == "captured" and self._factor_transition.wanted(
                route, record
            ):
                self._bind_online_factor(tree, route, record, tokens, request.extra_key)

    def _release_state_install(self, ticket):
        event = self._state_ready_events.pop(ticket.route, None)
        if event is not None:
            torch.cuda.current_stream(
                device=self.materialized_state_pool.temporal.device
            ).wait_event(event)
        self._states.pop(ticket.route, None)
        self._state_replica_refs.pop(ticket.route, None)
        self._state_prefix_identities.pop(ticket.route, None)
        self._state_prefix_targets.pop(ticket.route, None)

    def finish_state_installs(self, request_id):
        result = self._finish_runtime_state_installs(request_id)
        store = getattr(self, "_full_factor_store", None)
        finish = getattr(store, "finish", None)
        if finish is not None:
            finish(request_id)
        return result

    def _finish_runtime_state_installs(self, request_id):
        """Cancel unpublished work after the request's last tree insertion."""
        if self._factor_transition is not None:
            self._factor_transition.cancel_owner(request_id)
            self._factor_transition.settle_released()
        if self._state_transition is not None:
            self._state_transition.cancel_owner(request_id)
            self._state_transition.settle()

    def prepare_state_only_batch(self, requests):
        """Prepare State capture, then the attached Full Factor store, in order."""
        self._prepare_state_capture_batch(requests)
        store = getattr(self, "_full_factor_store", None)
        if store is not None:
            store.prepare(requests)

    def _prepare_state_capture_batch(self, requests):
        probe = getattr(self, "_state_capture_probe", None)
        if probe is not None:
            probe.begin_batch(requests)
        transition = self._get_state_transition()
        if probe is not None:
            probe.set_transition(transition)
        if transition is None:
            return
        args = self.model_runner.server_args
        kmax = int(getattr(args, "convreplay_multi_state_capture_kmax", 0))
        chunk = int(getattr(args, "mamba_cache_chunk_size", 64))
        capture_policy = getattr(args, "convreplay_state_capture", "exact")
        native = getattr(self, "_native_state", None)
        if probe is not None:
            probe.configure(chunk, kmax, capture_policy, transition)
        used = 0
        for request in requests:
            if probe is not None:
                probe.enter_request(request)
            custom = request.sampling_params.custom_params
            if not isinstance(custom, dict):
                custom = {}
                request.sampling_params.custom_params = custom
            for name in (
                "convreplay_capture_endpoint",
                "convreplay_capture_group",
                "convreplay_multi_state_captures",
                "convreplay_kv_keep_end",
            ):
                custom.pop(name, None)
            if custom.get("convreplay_disable_online_observation"):
                if probe is not None:
                    probe.disabled(request)
                continue
            if (
                getattr(self, "_deferix_config", None) is not None
                and self._deferix_config.state_planner == "tree_node"
            ):
                self._observe_tree_node_request(
                    request, getattr(request, "_convreplay_online_event", None))
            elif (
                getattr(self, "_deferix_config", None) is not None
                and self._deferix_config.state_planner == "natural_tree"
            ):
                if not getattr(request, "_convreplay_natural_boundary_updated", False):
                    self._observe_natural_tree_request(
                        request,
                        getattr(request, "_convreplay_online_event", None),
                        getattr(request, "_convreplay_natural_branch_endpoint", 0),
                    )
            prefix = len(request.prefix_indices)
            end = prefix + request.extend_range.length
            tokens = request.origin_input_ids
            groups = {custom.get("convreplay_online_group")}
            event = getattr(request, "_convreplay_online_event", None)
            if event:
                groups.add(event.get("producer_group"))
            groups.update(
                g
                for g in self._runtime_plan_catalog.plans
                if g.startswith("online-frontier-")
            )
            if probe is not None:
                probe.request(request, prefix, end, len(tokens), groups, custom, event,
                              self._runtime_plan_catalog.plans, transition)
            legacy_used = False
            targets = (native.prepare_targets(request) if self._tree_events_enabled()
                       else tuple(sorted(transition.desired.items())))
            for route, identity in targets:
                group, boundary = route
                observation = probe.route(route, used, legacy_used) if probe is not None else None
                if group not in groups:
                    if observation is not None:
                        probe.finish(observation, "GROUP")
                    continue
                if observation is not None:
                    probe.stage("interval")
                if not prefix <= boundary <= min(
                    end, len(tokens)
                ):
                    if observation is not None:
                        probe.finish(observation, "INTERVAL")
                    continue
                if (
                    boundary < prefix
                    and getattr(self, "_deferix_config", None) is not None
                    and self._deferix_config.state_planner == "natural_tree"
                ):
                    # Keep an interior natural boundary unreserved so Factor
                    # restore can promote it through transition.reserve().
                    if observation is not None:
                        probe.finish(observation, "FACTOR_PROMOTION")
                    continue
                middle = prefix < boundary < end
                capture_boundary = boundary
                if middle and capture_policy == "exact":
                    if observation is not None:
                        probe.stage("align_rel")
                    if (boundary - prefix) % chunk:
                        if observation is not None:
                            probe.finish(observation, "ALIGN_REL")
                        continue
                    if observation is not None:
                        probe.stage("align_64")
                    if boundary % 64:
                        if observation is not None:
                            probe.finish(observation, "ALIGN_64")
                        continue
                elif middle and capture_policy == "leftsnap":
                    capture_boundary = prefix + ((boundary - prefix) // chunk) * chunk
                    if capture_boundary <= prefix or boundary - capture_boundary > chunk:
                        continue
                    if capture_boundary != boundary:
                        # Match the original candidate before truncating it: a
                        # request on another branch must not retarget the plan.
                        if native is not None:
                            if not native.matches_request(identity, request, boundary):
                                continue
                            capture_identity = identity.prefix(capture_boundary)
                        else:
                            capture_identity = _token_prefix_identity(
                                tokens[:capture_boundary]
                            )
                        capture_route = (group, capture_boundary)
                        if not transition.retarget_desired(
                            route, capture_route, capture_identity
                        ):
                            continue
                        natural_planner = getattr(
                            self, "_natural_tree_state_planner", None)
                        if natural_planner is not None:
                            retargeted = natural_planner.retarget(
                                route, capture_route, capture_identity)
                            canonical_route = (
                                natural_planner.last_route if retargeted else None)
                            if (
                                canonical_route is not None
                                and canonical_route != capture_route
                            ):
                                if not transition.retarget_desired(
                                    capture_route, canonical_route, capture_identity
                                ):
                                    continue
                                capture_route = canonical_route
                                custom["convreplay_online_group"] = capture_route[0]
                                if event is not None:
                                    event["family_id"] = capture_route[0]
                        route, identity, boundary = (
                            capture_route,
                            capture_identity,
                            capture_boundary,
                        )
                if observation is not None:
                    probe.stage("kmax")
                own_candidate = route == getattr(
                    request, "_convreplay_tree_node_candidate", None)
                if middle and (used >= kmax if kmax else legacy_used):
                    if observation is not None:
                        probe.finish(observation, "KMAX", dict(legacy_used=legacy_used))
                    if own_candidate:
                        self._tree_node_capture_stats["skipped_kmax"] += 1
                    continue
                if observation is not None:
                    probe.stage("identity")
                if not (
                    native.matches_request(identity, request, boundary)
                    if native is not None else
                    _token_prefix_identity(tokens[:boundary]) == identity
                ):
                    if observation is not None:
                        probe.finish(observation, "IDENTITY")
                    continue
                if observation is not None:
                    diagnostic = {}
                    probe.stage("reserve", diagnostic)
                    ticket = transition.reserve(route, identity, request.rid,
                                                diagnostic=diagnostic)
                    diagnostic.pop("stage", None)
                    probe.finish(observation, diagnostic.pop("code"), diagnostic or None)
                else:
                    ticket = transition.reserve(route, identity, request.rid)
                if own_candidate:
                    self._tree_node_capture_stats[
                        "reserved" if ticket is not None else "skipped_capacity"] += 1
                if ticket is None:
                    continue
                self._state_replica_refs[route] = ticket.ref
                if native is not None:
                    if not native.reserved(ticket, request):
                        continue
                else:
                    self._state_prefix_identities[route] = identity
                custom["convreplay_kv_keep_end"] = max(
                    boundary, custom.get("convreplay_kv_keep_end", 0)
                )
                if middle:
                    if kmax:
                        custom.setdefault("convreplay_multi_state_captures", []).append(
                            {"group": group, "boundary": boundary}
                        )
                        used += 1
                    else:
                        custom["convreplay_capture_endpoint"] = boundary
                        custom["convreplay_capture_group"] = group
                        legacy_used = True
            if self._factor_transition is not None:
                for (group, stop), (source, identity) in self._factor_transition.desired.items():
                    if group in groups and prefix <= source < stop <= min(end, len(tokens)):
                        if _token_prefix_identity(tokens[:stop]) == identity:
                            custom["convreplay_kv_keep_end"] = max(stop, custom.get("convreplay_kv_keep_end", 0))

    def _begin_state_only_capture(self, forward_batch):
        transition = self._state_transition
        rids = getattr(forward_batch, "rids", ()) or ()
        rows = {rid: row for row, rid in enumerate(rids)}
        queue = {
            (rids[row], group, boundary): slot
            for (group, boundary, slot), row in zip(
                getattr(forward_batch, "convreplay_state_capture_queue_host", ()) or (),
                getattr(forward_batch, "convreplay_state_capture_queue_host_rows", ())
                or (),
            )
        }
        jobs = []
        active_slots = None
        track_slots = None
        for ticket in tuple(transition.entries.values()):
            if ticket.owner not in rows or ticket.phase != "reserved":
                continue
            native = getattr(self, "_native_state", None)
            if native is not None and not native.capture_valid(ticket):
                transition.retire(ticket)
                continue
            row = rows[ticket.owner]
            prefix = int(forward_batch.extend_prefix_lens_cpu[row])
            extend = int(forward_batch.extend_seq_lens_cpu[row])
            group, boundary = ticket.route
            if boundary in (prefix, prefix + extend):
                if active_slots is None:
                    active_slots = self._restore_slots(forward_batch).tolist()
                jobs.append((ticket, active_slots[row], boundary == prefix))
            elif (ticket.owner, group, boundary) in queue:
                jobs.append((ticket, queue[(ticket.owner, group, boundary)], False))
            elif boundary < prefix:
                # A desired State inside the restored Factor span is promoted
                # by TreeFullFactorCache.restore after begin_capture.
                continue
            elif (
                int(
                    getattr(
                        self.model_runner.server_args,
                        "convreplay_multi_state_capture_kmax",
                        0,
                    )
                )
                == 0
            ):
                if track_slots is None:
                    track_slots = self._capture_slots(forward_batch).tolist()
                jobs.append((ticket, track_slots[row], False))
            else:
                transition.retire(ticket)
        forward_batch.convreplay_state_install_jobs = jobs

    def capture_restored_prefix_states(self, forward_batch):
        if self._state_transition is not None:
            self._capture_state_only_batch(forward_batch, prefix_only=True)
            if self._factor_transition is not None:
                self._maybe_begin_planned_capture(forward_batch)
                self._begin_selected_captures(forward_batch)

    def _capture_state_only_batch(self, forward_batch, *, prefix_only):
        transition = self._state_transition
        cache = self.active_cache
        pool = self.materialized_state_pool
        for ticket, slot, at_prefix in getattr(
            forward_batch, "convreplay_state_install_jobs", ()
        ):
            if (
                at_prefix != prefix_only
                or not transition.current(ticket)
                or ticket.phase != "reserved"
            ):
                continue
            native = getattr(self, "_native_state", None)
            if native is not None and not native.capture_valid(ticket):
                transition.retire(ticket)
                continue
            try:
                pool.copy_into_reserved(
                    ticket.ref,
                    temporal=cache.temporal,
                    conv=cache.conv,
                    source_slot=slot,
                )
                pool.publish_reserved(ticket.ref)
                storage = pool.storage_index(ticket.ref)
                self._states[ticket.route] = (
                    pool.temporal[:, storage].detach(),
                    pool.conv[0][:, storage].detach(),
                )
                if self._factor_transition is not None and self.conv_window_pool is not None:
                    self.conv_window_pool.publish_state_window_at_state_slot(
                        namespace=self._capture_namespace(self._convreplay_namespace(), ticket.route[0]),
                        token_length=ticket.route[1], state_slot_id=ticket.ref.slot_id,
                        window=self._states[ticket.route][1],
                    )
                if cache.temporal.is_cuda:
                    event = torch.cuda.Event()
                    event.record()
                    self._state_ready_events[ticket.route] = event
                transition.captured(ticket)
                self.capture_count += 1
            except Exception:
                # Order any partial asynchronous copies before recycling slots.
                if cache.temporal.is_cuda:
                    event = torch.cuda.Event()
                    event.record()
                    self._state_ready_events[ticket.route] = event
                transition.retire(ticket)
                raise

    def _online_state_capture_intents(self, input_ids, event) -> list[dict]:
        planner = self._online_planner
        if planner is None or not input_ids or event is None:
            return []
        kmax = int(getattr(
            getattr(self.model_runner, "server_args", None),
            "convreplay_multi_state_capture_kmax", 0,
        ))
        if kmax <= 0:
            return []
        groups = {str(event["family_id"]), str(event["producer_group"])}
        groups.update(
            group for group in self._runtime_plan_catalog.plans
            if group.startswith("online-frontier-")
        )
        candidates = []
        for group in groups:
            plan = self._runtime_plan_catalog.plans.get(group)
            if plan is None or plan.anchor > len(input_ids):
                continue
            if plan.prefix_identity != _token_prefix_identity(
                input_ids[: plan.anchor]
            ):
                continue
            for boundary in plan.selected_lattice_states:
                boundary = int(boundary)
                if (
                    boundary <= 0
                    or boundary >= len(input_ids)
                    or boundary % 64
                    or self._route_key(group, boundary) in self._states
                    or not planner.capture_prefix_matches(group, input_ids, boundary)
                ):
                    continue
                candidates.append(
                    (float(plan.expected_benefit.planned_value_ms), group, boundary)
                )
        candidates.sort(key=lambda item: (-item[0], item[1], item[2]))
        if len(candidates) > kmax:
            logger.info(
                "ConvReplay online State intents trimmed requested=%d kmax=%d",
                len(candidates), kmax,
            )
        return [
            {"group": group, "boundary": boundary}
            for _, group, boundary in candidates[:kmax]
        ]

    def _filter_online_state_capture_intents(self, custom, prefix_len, request_length):
        if self._online_planner is None:
            return
        intents = custom.get("convreplay_multi_state_captures")
        if not intents:
            return
        capture_policy = getattr(
            getattr(self.model_runner, "server_args", None),
            "convreplay_state_capture",
            "exact",
        )
        legacy_boundary = custom.get("convreplay_capture_endpoint")
        legacy_group = custom.get("convreplay_capture_group")
        legal = [
            item for item in intents
            if prefix_len < int(item["boundary"]) < request_length
            and (
                int(item["boundary"]) % 64 == 0
                if capture_policy == "exact"
                else (int(item["boundary"]) - prefix_len) % 64 == 0
            )
            and self._route_key(item["group"], int(item["boundary"]))
            not in self._states
            and not (
                int(item["boundary"]) == legacy_boundary
                and item["group"] == legacy_group
            )
        ]
        custom["convreplay_multi_state_captures"] = legal

    def _online_factor_kv_keep_end(self, input_ids, event) -> int | None:
        if (
            not input_ids
            or event is None
            or (
                getattr(self, "_online_planner", None) is None
                and event.get("producer_group", event["family_id"])
                != event["family_id"]
            )
        ):
            return None
        plan = self._runtime_plan_catalog.plans.get(str(event["family_id"]))
        if (
            plan is None
            or plan.anchor > len(input_ids)
            or plan.prefix_identity
            != _token_prefix_identity(input_ids[: plan.anchor])
        ):
            return None
        return max(
            (
                int(factor.stop)
                for factor in plan.factors
                if 0 < factor.source < factor.stop <= len(input_ids)
                and (
                    self._online_planner is None
                    or self._online_planner.capture_prefix_matches(
                        plan.group_id, input_ids, factor.stop
                    )
                )
            ),
            default=None,
        )

    def prepare_natural_route(self, request, *, match_result=None) -> bool:
        """Prepare online capture metadata; UnifiedTree selects online routes.

        Static plans retain explicit endpoint preselection for offline probes.
        """
        input_ids = getattr(request, "origin_input_ids", None)
        warmup_custom = getattr(request.sampling_params, "custom_params", None)
        if isinstance(warmup_custom, dict) and warmup_custom.get(
            "convreplay_disable_online_observation"
        ):
            return False
        if self._tree_events_enabled():
            if not isinstance(warmup_custom, dict):
                request.sampling_params.custom_params = {}
            self._get_tree_state_events().prepare_request(request, match_result)
            return False
        if not getattr(request, "_convreplay_online_observed", False):
            evidence = None
            native_depth = None
            if match_result is not None:
                evidence = match_result.prefix_match_evidence or PrefixMatchEvidence(
                    0, "unavailable"
                )
                native_depth = max(
                    len(match_result.device_indices), match_result.full_kv_hit_length
                )
            self._observe_online_request(
                input_ids, evidence=evidence, native_depth=native_depth,
                namespace=getattr(request, "extra_key", None),
            )
            event = self._online_planner.last_event if self._online_planner else None
            request._convreplay_online_event = event
            request._convreplay_online_observed = True
            request._convreplay_tree_observed = match_result is not None
            if self._tree_state_planning():
                request._convreplay_natural_branch_endpoint = int(
                    getattr(match_result, "mamba_branching_seqlen", None) or 0
                )
                request._convreplay_full_kv_hit = int(
                    getattr(match_result, "full_kv_hit_length", 0) or 0
                )
        else:
            event = getattr(request, "_convreplay_online_event", None)

        custom = getattr(request.sampling_params, "custom_params", None)
        if not isinstance(custom, dict):
            if self._online_planner is None:
                return False
            custom = {}
            request.sampling_params.custom_params = custom
        if self._get_state_transition() is not None:
            if event is not None:
                custom["convreplay_online_group"] = str(event["family_id"])
            # Assign installs after admission from the actual forward interval.
            return False
        if event is not None:
            # Keep row-aligned family identity even before an object is READY;
            # mixed-batch capture consumes this binding rather than guessing by
            # prefix length.
            custom["convreplay_online_group"] = str(event["family_id"])
            custom["convreplay_online_source"] = int(event["source"])
            custom["convreplay_online_endpoint"] = int(event["observed_endpoint"])
            kv_keep_end = self._online_factor_kv_keep_end(input_ids, event)
            if kv_keep_end is not None:
                custom["convreplay_kv_keep_end"] = kv_keep_end
            producer_source = int(event.get("producer_source", event["source"]))
            producer_group = str(event.get("producer_group", event["family_id"]))
            route = self._route_key(producer_group, producer_source)
            if (
                producer_source > 0
                and input_ids is not None
                and producer_source < len(input_ids)
                and route not in self._states
                and (
                    self._online_planner is None
                    or self._online_planner.capture_prefix_matches(
                        producer_group, input_ids, producer_source
                    )
                )
            ):
                custom["convreplay_capture_endpoint"] = producer_source
                custom["convreplay_capture_group"] = producer_group
                logger.info(
                    "ConvReplay producer-pass State intent group=%s "
                    "source=%d request_length=%d",
                    producer_group,
                    producer_source,
                    len(input_ids),
                )
            if "convreplay_multi_state_captures" not in custom:
                intents = self._online_state_capture_intents(input_ids, event)
                if intents:
                    custom["convreplay_multi_state_captures"] = intents
                    logger.info(
                        "ConvReplay online multi-State intents request_length=%d "
                        "intents=%s",
                        len(input_ids), intents,
                    )
            # Keep KV through every planned capture, even when tracking uses
            # a shallower boundary. Publication still checks the live State.
            boundaries = [
                int(item["boundary"])
                for item in custom.get("convreplay_multi_state_captures", ()) or ()
            ]
            boundaries.extend([
                int(custom.get("convreplay_capture_endpoint") or 0),
                int(custom.get("convreplay_kv_keep_end") or 0),
            ])
            custom["convreplay_kv_keep_end"] = max(boundaries)
        if self._online_planner is not None:
            return False
        if custom.get("convreplay_disable_natural_route"):
            return False
        if custom.get("convreplay_restore_endpoint") is not None:
            return False
        request_length = len(input_ids) if input_ids is not None else 0
        if request_length <= 0:
            return False
        for plan in self._runtime_plan_catalog.plans.values():
            for view in plan.endpoint_views:
                if (
                    view.route_method.value
                    not in ("CONVREPLAY_THEN_RECOMPUTE", "MATERIALIZED_STATE")
                    or view.endpoint + view.suffix_tokens
                    != request_length
                ):
                    continue
                if self._tree_manages_endpoint(plan.group_id, view.endpoint):
                    continue
                if (
                    view.route_method.value == "CONVREPLAY_THEN_RECOMPUTE"
                    and self._route_key(plan.group_id, view.endpoint)
                    not in self._factors
                ):
                    continue
                if (
                    view.route_method.value == "MATERIALIZED_STATE"
                    and self._route_key(plan.group_id, view.endpoint)
                    not in self._states
                ):
                    continue
                identity_length = (
                    plan.anchor
                    if getattr(plan, "objective_mode", None) == "strict-online-unified"
                    else view.endpoint
                )
                if plan.prefix_identity != _token_prefix_identity(
                    input_ids[:identity_length]
                ):
                    continue
                custom["convreplay_restore_endpoint"] = view.endpoint
                custom["convreplay_restore_group"] = plan.group_id
                logger.info(
                    "ConvReplay natural route candidate plan=%s group=%s endpoint=%d "
                    "factor_stop=%s request_length=%d",
                    plan.plan_id,
                    plan.group_id,
                    view.endpoint,
                    view.factor_stop,
                    request_length,
                )
                return True
        return False

    def _compatibility(self) -> ReplaySSMCompatibilityKey:
        model_config = getattr(self.model_runner, "model_config", None)
        return ReplaySSMCompatibilityKey(
            model_id=str(
                getattr(model_config, "model_path", None)
                or getattr(model_config, "model", None)
                or "convreplay-runtime"
            ),
            model_revision="runtime",
            tp_rank=int(getattr(self.model_runner, "tp_rank", 0)),
            tp_size=int(getattr(self.model_runner.server_args, "tp_size", 1)),
            dtype=str(getattr(self.model_runner, "dtype", "bf16")),
            layer_group="all-gdn",
        )

    def _convreplay_namespace(self) -> str:
        return (
            f"convreplay-runtime-tp{self.model_runner.server_args.tp_size}"
        )

    def _log_pool_usage(self, event: str) -> None:
        if self.hot_arena is None or self.conv_window_pool is None:
            return
        hot = self.hot_arena.report()
        window = self.conv_window_pool.report()
        logger.info(
            "ConvReplay pool usage event=%s hot_frames=%d/%d hot_free=%d "
            "state_slots=%d/%d largest_state_group=%d windows=%d/%d "
            "borrowers=%d",
            event,
            hot.reserved_hot_frames,
            hot.frame_capacity,
            hot.free_hot_frames,
            hot.reserved_state_slots,
            hot.state_capacity,
            hot.largest_state_aligned_free_group,
            window.live_windows,
            window.capacity,
            window.borrowers,
        )

    def begin_native_payload_audit(
        self, endpoint: int | None, prefix_len: int = 0
    ) -> None:
        """Reset one-request payload telemetry; this path is audit-only."""
        if endpoint is None:
            return
        self._native_payload_audit_endpoint = (
            int(endpoint)
        )
        self._native_payload_prefix_len = int(prefix_len)
        self._native_payload_rows = {}

    def record_native_payload_layer(
        self,
        *,
        layer_id: int,
        raw_mixed_qkv: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        a_log: torch.Tensor,
        dt_bias: torch.Tensor,
    ) -> None:
        if self._native_payload_audit_endpoint is None:
            return
        g, beta = _gdn_gating(a_log, a, b, dt_bias)
        self._native_payload_rows[int(layer_id)] = {
            "raw_mixed_qkv": raw_mixed_qkv.detach(),
            "factor_g": g.detach(),
            "factor_beta": beta.detach(),
        }

    @staticmethod
    def _tensor_error(actual: torch.Tensor, reference: torch.Tensor) -> dict:
        delta = actual.float() - reference.float()
        return {
            "max_abs": float(delta.abs().max()),
            "mean_abs": float(delta.abs().mean()),
            "exact": bool(torch.equal(actual, reference)),
            "finite": bool(torch.isfinite(actual).all()),
        }

    def _audit_factor_payload(self, group: str | None, endpoint: int) -> None:
        route = self._route_key(group, endpoint)
        record = self._factors.get(route)
        if record is None:
            logger.error(
                "ConvReplay payload audit endpoint=%d missing_factor=true", endpoint
            )
            return
        source = record.ref.source.token_length
        payload = record.pool.gather(record.ref)
        native_rows = self._native_payload_rows
        first_mismatch = None
        span = endpoint - source
        if span <= 0:
            logger.error(
                "ConvReplay payload audit endpoint=%d invalid_span source=%d",
                endpoint,
                source,
            )
            return
        source_state = self._states.get(self._route_key(group, source))
        if source_state is None:
            logger.error(
                "ConvReplay payload audit endpoint=%d missing_source_state=%d",
                endpoint,
                source,
            )
            return
        for layer in sorted(native_rows):
            native = native_rows[layer]
            raw = native["raw_mixed_qkv"]
            expected_conv = (
                raw[-span:]
                .t()
                .contiguous()
                .to(payload.conv_inputs.dtype)
            )
            expected_base = (
                source_state[1][layer].to(payload.base_conv.dtype)
            )
            expected_g = (
                native["factor_g"]
                [:, -span:, :]
                .squeeze(0)
                .t()
                .contiguous()
                .to(payload.factor_g.dtype)
            )
            expected_beta = (
                native["factor_beta"]
                [:, -span:, :]
                .squeeze(0)
                .t()
                .contiguous()
                .to(payload.factor_beta.dtype)
            )
            components = {
                "conv_inputs": self._tensor_error(
                    payload.conv_inputs[layer], expected_conv
                ),
                "base_conv": self._tensor_error(
                    payload.base_conv[layer], expected_base
                ),
                "factor_g": self._tensor_error(
                    payload.factor_g[layer], expected_g
                ),
                "factor_beta": self._tensor_error(
                    payload.factor_beta[layer], expected_beta
                ),
            }
            for name in ("conv_inputs", "base_conv", "factor_g", "factor_beta"):
                if not components[name]["exact"] and first_mismatch is None:
                    first_mismatch = f"{layer}:{name}"
            logger.info(
                "ConvReplay payload audit endpoint=%d layer=%d "
                "conv_max=%.6g conv_mean=%.6g base_max=%.6g "
                "g_max=%.6g beta_max=%.6g first_mismatch=%s",
                endpoint,
                layer,
                components["conv_inputs"]["max_abs"],
                components["conv_inputs"]["mean_abs"],
                components["base_conv"]["max_abs"],
                components["factor_g"]["max_abs"],
                components["factor_beta"]["max_abs"],
                first_mismatch or "none",
            )
        if not native_rows:
            logger.error(
                "ConvReplay payload audit endpoint=%d native_layers=0", endpoint
            )

    def _wait_state_ready(self, group: str | None, endpoint: int) -> None:
        route = self._route_key(group, endpoint)
        event = self._state_ready_events.get(route)
        if event is None:
            return
        state = self._states.get(route)
        if state is None:
            raise KeyError(f"ConvReplay State {route} disappeared before READY")
        torch.cuda.current_stream(device=state[0].device).wait_event(event)
        if event.query():
            del self._state_ready_events[route]
            record = self._factors.get(route)
            if (
                record is not None
                and record.ref.lifecycle
                == ReplaySSMConvReplayLifecycle.MATERIALIZING
            ):
                binding = record.ref.materialized_state
                if binding is None:
                    raise RuntimeError(
                        "ConvReplay materialization lost its State binding"
                    )
                updated = record.pool.finish_materialization(
                    record.ref,
                    state_binding=binding,
                    state_ref=record.ref.materialized_state_ref,
                )
                if self.endpoint_catalog is not None:
                    state_ref = record.ref.materialized_state_ref
                    if state_ref is None:
                        raise RuntimeError(
                            "materialized ConvReplay State lost its pool ref"
                        )
                    entry = self.endpoint_catalog.publish(
                        updated,
                        state_ref=state_ref,
                    )
                    self._materialized_entries_by_route[route] = entry
                    logger.info(
                        "ConvReplay State catalog published endpoint=%d "
                        "group=%s state_slot=%d generation=%d",
                        endpoint,
                        route[0],
                        entry.state_ref.slot_id,
                        entry.state_ref.generation,
                    )
                record.ref = updated
                record.ready_event = None
                logger.info(
                    "ConvReplay State READY endpoint=%d group=%s",
                    endpoint,
                    route[0],
                )

    def _ensure_factor_ready(
        self,
        route: tuple[str, int],
        record: _ReadyConvReplayFactor,
    ) -> _ReadyConvReplayFactor:
        event = record.ready_event
        if event is not None:
            torch.cuda.current_stream(device=record.pool.device).wait_event(event)
        ref = record.ref
        if ref.lifecycle == ReplaySSMConvReplayLifecycle.CAPTURED:
            ref = record.pool.mark_ready(ref)
            logger.info(
                "ConvReplay Factor READY endpoint=%d group=%s generation=%d",
                route[1],
                route[0],
                ref.pages[0].generation,
            )
        if ref.lifecycle not in (
            ReplaySSMConvReplayLifecycle.READY,
            ReplaySSMConvReplayLifecycle.STATE_READY,
        ):
            raise RuntimeError(
                f"ConvReplay endpoint {route} is not consumable from "
                f"{ref.lifecycle.value}"
            )
        record.ref = ref
        return record

    def _retire_factor_family(
        self,
        *,
        pool: ReplaySSMConvReplayPhysicalFactorPool,
        group: str | None,
        source: int,
        stop: int,
    ) -> bool:
        parent_route = self._route_key(group, stop)
        parent = self._factors.get(parent_route)
        if (
            parent is None
            or parent.pool is not pool
            or parent.ref.source.token_length != source
            or parent.ref.stop.token_length != stop
        ):
            return False
        family_pages = set(parent.ref.pages)
        routes = [
            route
            for route, record in self._factors.items()
            if record.pool is pool
            and record.ref.source == parent.ref.source
            and set(record.ref.pages).issubset(family_pages)
        ]
        if any(
            pool.is_live(self._factors[route].ref)
            and self._factor_has_readers(self._factors[route])
            for route in routes
        ):
            return False
        for route in sorted(
            routes,
            key=lambda item: len(self._factors[item].ref.pages),
        ):
            record = self._factors.pop(route)
            if record.ready_event is not None:
                torch.cuda.current_stream(device=pool.device).wait_event(
                    record.ready_event
                )
            if pool.is_live(record.ref):
                pool.retire(record.ref)
        logger.info(
            "Retired replaceable ConvReplay Factor family source=%d stop=%d "
            "group=%s endpoints=%s",
            source,
            stop,
            parent_route[0],
            tuple(endpoint for _group, endpoint in sorted(routes)),
        )
        return True

    @staticmethod
    def _factor_has_readers(record: _ReadyConvReplayFactor) -> bool:
        has_readers = getattr(record.pool, "has_readers", None)
        return (
            has_readers(record.ref)
            if has_readers is not None
            else bool(record.pool.memory_report().reader_refs)
        )

    def _evict_coldest_group(self, *, exclude: str | None = None) -> bool:
        """Retire one complete group family and all of its hot ownership."""
        groups = {route[0] for route in self._factors}
        groups.update(route[0] for route in self._states)
        groups.update(route[0] for route in self._materialized_entries_by_route)
        groups.discard(exclude)
        if not groups:
            return False
        group = min(
            groups,
            key=lambda item: (self._group_access.get(item, 0), item),
        )

        factor_routes = sorted(
            route for route in self._factors if route[0] == group
        )
        state_routes = sorted(route for route in self._states if route[0] == group)
        for route in factor_routes:
            record = self._factors[route]
            if self._factor_has_readers(record):
                logger.info(
                    "ConvReplay hot eviction skipped group=%s reason=active_factor_readers",
                    group,
                )
                return False
        for route in state_routes:
            state_ref = self._state_replica_refs.get(route)
            if (
                state_ref is not None
                and self.materialized_state_pool is not None
                and self.materialized_state_pool.ref_counts(state_ref)[1]
            ):
                logger.info(
                    "ConvReplay hot eviction skipped group=%s reason=active_state_readers",
                    group,
                )
                return False

        for route in list(self._materialized_entries_by_route):
            if route[0] != group:
                continue
            entry = self._materialized_entries_by_route.pop(route)
            if self.endpoint_catalog is not None:
                self.endpoint_catalog.invalidate(entry.binding)

        retired_factors = 0
        for route in factor_routes:
            record = self._factors.pop(route)
            if record.ready_event is not None:
                torch.cuda.current_stream(
                    device=record.pool.device
                ).wait_event(record.ready_event)
            if record.pool.is_live(record.ref):
                record.pool.retire(record.ref)
                retired_factors += 1

        released_states = 0
        for route in state_routes:
            self._states.pop(route, None)
            self._state_prefix_identities.pop(route, None)
            self._state_prefix_targets.pop(route, None)
            self._state_ready_events.pop(route, None)
            state_ref = self._state_replica_refs.pop(route, None)
            if state_ref is None or self.materialized_state_pool is None:
                continue
            if self.materialized_state_pool.is_live(state_ref):
                self.materialized_state_pool.release_cache(state_ref)
            released_states += 1
        self._group_access.pop(group, None)
        logger.info(
            "ConvReplay hot eviction group=%s retired_factors=%d released_states=%d",
            group,
            retired_factors,
            released_states,
        )
        return True

    def reset_runtime_state(self) -> None:
        self._reset_runtime_state()
        store = getattr(self, "_full_factor_store", None)
        if store is not None:
            store.clear()

    def _reset_runtime_state(self) -> None:
        """Drop idle ConvReplay objects when the backing prefix cache is flushed.

        A cache flush removes radix-owned Full-KV dependencies.  Leaving READY
        Factor or materialized-State views alive would let natural routing bind a
        producer request to an endpoint whose Full-KV coverage no longer exists.
        """
        if self._pending_graph_installs:
            raise RuntimeError("cannot flush during a pending ConvReplay install")
        if self._active_route_leases:
            raise RuntimeError("cannot flush while ConvReplay routes have readers")
        if self._online_planner is not None and self._online_planner.async_planning:
            self._online_planner.invalidate_async()
            if self._async_worker is not None:
                self._async_worker.clear_pending()
        if self._factor_transition is not None:
            for route, record in tuple(self._factors.items()):
                self._factor_transition.retire(route, record)
        if self._state_transition is not None:
            for ticket in tuple(self._state_transition.entries.values()):
                self._state_transition.retire(ticket)

        retired = 0
        for endpoint in sorted(
             self._factors,
             key=lambda item: len(self._factors[item].ref.pages),
        ):
            record = self._factors.pop(endpoint)
            if record.ready_event is not None:
                torch.cuda.current_stream(device=record.pool.device).wait_event(
                    record.ready_event
                )
            if record.pool.is_live(record.ref):
                record.pool.retire(record.ref)
                retired += 1

        self._states.clear()
        self._plan_identity_cache = {}
        self._state_prefix_identities.clear()
        self._state_prefix_targets.clear()
        native = getattr(self, "_native_state", None)
        if native is not None:
            native.reset()
        self._state_ready_events.clear()
        self._state_replica_refs.clear()
        self._materialized_entries_by_route.clear()
        self._tree_registered_factor_routes.clear()
        self._tree_registered_state_routes.clear()
        self._group_access.clear()
        if self.materialized_state_pool is not None:
            self.materialized_state_pool.clear()
        if self.endpoint_catalog is not None:
            self.endpoint_catalog.clear()
        self._staging_warmed = False
        logger.info(
            "Cleared idle ConvReplay runtime objects retired_factors=%d",
            retired,
        )

    def _register_factor_endpoints(
        self,
        *,
        pool: ReplaySSMConvReplayPhysicalFactorPool,
        parent: ReplaySSMConvReplayFactorRef,
        group: str | None,
        endpoints: tuple[int, ...],
        ready_event: torch.cuda.Event | None,
        prefix_identity: str | None = None,
    ) -> None:
        for endpoint in endpoints:
            if not parent.source.token_length < endpoint <= parent.stop.token_length:
                raise ValueError("ConvReplay endpoint is outside the Factor span")
            ref = (
                parent
                if endpoint == parent.stop.token_length
                else pool.publish_view(
                    parent,
                    ReplaySSMLogicalNodeId(
                        parent.source.namespace,
                        (
                            f"state-{endpoint}"
                            if group is None
                            else f"group-{group}:state-{endpoint}"
                        ),
                        endpoint,
                    ),
                )
            )
            route = self._route_key(group, endpoint)
            self._touch_group(group)
            old = self._factors.get(route)
            if old is not None and old.pool.is_live(old.ref):
                old.pool.retire(old.ref)
            self._factors[route] = _ReadyConvReplayFactor(
                pool=pool,
                ref=ref,
                ready_event=ready_event,
                prefix_identity=prefix_identity,
            )

    def _restore_library(
        self, pool: ReplaySSMConvReplayPhysicalFactorPool
    ) -> ReplaySSMConvReplayRestoreGraphLibrary | None:
        enabled = getattr(
            self.model_runner.server_args,
            "enable_convreplay_restore_graph",
            False,
        )
        if not enabled or not pool.conv_inputs.is_cuda:
            return None
        if self._restore_graph_library is None:
            weights, bias = self._grouped_install_weights()
            started = time.perf_counter()
            self._restore_graph_library = ReplaySSMConvReplayRestoreGraphLibrary(
                spec=pool.spec,
                conv_weights=weights,
                conv_bias=bias,
            )
            self._restore_graph_library_init_ms = (
                time.perf_counter() - started
            ) * 1000
        return self._restore_graph_library

    def _restore_prewarm_max_tokens(self) -> int:
        server_args = self.model_runner.server_args
        configured = int(
            getattr(server_args, "convreplay_restore_prewarm_max_tokens", 0)
        )
        if configured < 0:
            raise ValueError("ConvReplay restore prewarm length must be non-negative")
        if configured > 0:
            return configured
        return int(server_args.convreplay_install_max_tokens)

    def _paged_restore_library(self, pool):
        tensor = getattr(pool, "conv_inputs", None)
        if (
            tensor is None
            or not tensor.is_cuda
            or torch.version.hip is not None
            or not getattr(
                self.model_runner.server_args, "enable_convreplay_restore_graph", False
            )
        ):
            return None
        spec = pool.spec
        if (
            spec.conv_dim != 2 * spec.heads_v * spec.head_dim
            or spec.heads_v % 2
            or spec.conv_window not in (1, 2, 3)
        ):
            return None
        library = self._paged_restore_graph_library
        if library is None or library.pool is not pool:
            weights, bias = self._grouped_install_weights()
            if weights.dtype != torch.bfloat16:
                return None
            from sglang.srt.model_executor.gdn_convreplay_paged_restore import (
                PagedConvReplayRestoreLibrary,
            )
            library = PagedConvReplayRestoreLibrary(pool, weights, bias)
            self._paged_restore_graph_library = library
        return library

    def maybe_prewarm_canonical_restore_graphs(self) -> bool:
        result = self._prewarm_state_restore_graphs()
        if getattr(self, "_deferix_config", None) is not None:
            self._full_factor_store.warm_direct()
        return result

    def _prewarm_state_restore_graphs(self) -> bool:
        """Prewarm the bounded restore contract during server startup."""
        if getattr(self, "is_kda", False):
            return False
        if self._restore_graph_canonical_warmed or self.shared_factor_pool is None:
            return False
        enabled = getattr(
            self.model_runner.server_args,
            "enable_convreplay_restore_graph",
            False,
        )
        if not enabled or not self.install_weights_complete:
            return False
        max_tokens = self._restore_prewarm_max_tokens()
        library = self._restore_library(self.shared_factor_pool)
        if library is None:
            return False
        started = time.perf_counter()
        capture_before = library.total_capture_ms
        library.warm_canonical(max_tokens)
        paged = self._paged_restore_library(self.shared_factor_pool)
        if paged is not None:
            paged.warm(max_tokens)
        self._restore_graph_canonical_warmed = True
        logger.info(
            "ConvReplay Restore Graph server warmup canonical=True lengths=%s "
            "graph_lengths=%s new_capture_ms=%.3f total_capture_ms=%.3f "
            "wall_ms=%.3f",
            canonical_convreplay_restore_lengths(max_tokens),
            library.captured_lengths,
            library.total_capture_ms - capture_before,
            library.total_capture_ms,
            (time.perf_counter() - started) * 1000,
        )
        return True

    def _prewarm_restore_graphs(
        self,
        *,
        pool: ReplaySSMConvReplayPhysicalFactorPool,
        source: int,
        endpoints: tuple[int, ...],
    ) -> None:
        library = self._restore_library(pool)
        if library is None:
            return
        requested_lengths = tuple(
            dict.fromkeys(endpoint - source for endpoint in endpoints)
        )
        max_tokens = self._restore_prewarm_max_tokens()
        canonical = not self._restore_graph_canonical_warmed and max_tokens > 0
        lengths = (
            canonical_convreplay_restore_lengths(max_tokens)
            if canonical
            else requested_lengths
        )
        capture_before = library.total_capture_ms
        if canonical:
            library.warm_canonical(max_tokens)
            self._restore_graph_canonical_warmed = True
        else:
            library.warm(requested_lengths)
        paged = self._paged_restore_library(pool)
        if paged is not None:
            if canonical:
                paged.warm(max_tokens)
            else:
                for length in requested_lengths:
                    for segment in split_convreplay_restore_segments(length):
                        paged._graph(segment)
        logger.info(
            "ConvReplay Restore Graph prewarmed canonical=%s lengths=%s "
            "graph_lengths=%s new_capture_ms=%.3f total_capture_ms=%.3f",
            canonical,
            lengths,
            library.captured_lengths,
            library.total_capture_ms - capture_before,
            library.total_capture_ms,
        )

    def _restore_factor_state(
        self,
        group: str | None,
        endpoint: int,
        *,
        materialize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        route = self._route_key(group, endpoint)
        record = self._factors.get(route)
        if record is None:
            raise KeyError(f"ConvReplay endpoint {route} is not READY")
        record = self._ensure_factor_ready(route, record)
        source = record.ref.source.token_length
        source_route = self._route_key(group, source)
        self._wait_state_ready(group, source)
        source_state = self._states.get(source_route)
        if source_state is None:
            raise KeyError(
                f"ConvReplay source State {source_route} is not captured"
            )

        pool = record.pool
        pool.acquire(record.ref)
        restoring = pool.begin_restore(record.ref)
        try:
            temporal = source_state[0]
            paged = self._paged_restore_library(pool)
            if paged is not None:
                d = pool.spec.head_dim
                if (
                    temporal.dtype != torch.float32
                    or temporal.stride()[1:] != (d * d, d, 1)
                    or record.ref.token_length > 512
                ):
                    paged = None
            if paged is not None:
                destination, endpoint_conv = paged.restore(temporal, record.ref)
            else:
                payload = pool.gather(record.ref)
                library = self._restore_library(pool)
            if paged is None and library is None:
                weights, bias = self._grouped_install_weights()
                destination = torch.empty_like(source_state[0])
                run_grouped_convreplay_restore(
                    source_state=source_state[0],
                    destination_state=destination,
                    conv_inputs=payload.conv_inputs,
                    base_conv=payload.base_conv,
                    factor_g=payload.factor_g,
                    factor_beta=payload.factor_beta,
                    conv_weights=weights,
                    conv_bias=bias,
                )
                history = torch.cat((payload.base_conv, payload.conv_inputs), dim=-1)
                endpoint_conv = history[:, :, -pool.spec.conv_window :]
            elif paged is None:
                destination, endpoint_conv = library.restore(
                    source_state=source_state[0],
                    payload=payload,
                )

            if materialize:
                persistent_state = destination.clone()
                persistent_conv = endpoint_conv.clone()
                binding = ReplaySSMPrefixStateBinding(
                    node=restoring.stop,
                    compatibility=self._compatibility(),
                )
                state_ref = None
                if self.materialized_state_pool is not None:
                    reserved = self.materialized_state_pool.reserve()
                    if reserved is None and self._evict_coldest_group(exclude=group):
                        reserved = self.materialized_state_pool.reserve()
                    if reserved is None:
                        raise RuntimeError(
                            "ConvReplay materialized State pool is exhausted"
                        )
                    storage_slot = self.materialized_state_pool.storage_index(
                        reserved
                    )
                    try:
                        self.materialized_state_pool.temporal[:, storage_slot].copy_(
                            persistent_state
                        )
                        self.materialized_state_pool.conv[0][:, storage_slot].copy_(
                            persistent_conv
                        )
                        state_ref = self.materialized_state_pool.publish_reserved(
                            reserved
                        )
                        if self.conv_window_pool is not None:
                            self.conv_window_pool.publish_state_window_at_state_slot(
                                namespace=restoring.stop.namespace,
                                token_length=endpoint,
                                state_slot_id=reserved.slot_id,
                                window=persistent_conv,
                            )
                        self._states[route] = (
                            self.materialized_state_pool.temporal[
                                :, storage_slot
                            ].detach(),
                            self.materialized_state_pool.conv[0][
                                :, storage_slot
                            ].detach(),
                        )
                        self._state_replica_refs[route] = state_ref
                    except Exception:
                        self.materialized_state_pool.discard_reserved(reserved)
                        raise
                else:
                    self._states[route] = (persistent_state, persistent_conv)
                if persistent_state.is_cuda:
                    ready_event = torch.cuda.Event()
                    ready_event.record()
                    self._state_ready_events[route] = ready_event
                    updated = pool.begin_materialization(
                        restoring,
                        state_binding=binding,
                        state_ref=state_ref,
                        state_pool=self.materialized_state_pool,
                    )
                else:
                    updated = pool.finish_materialization(
                        restoring,
                        state_binding=binding,
                        state_ref=state_ref,
                        state_pool=self.materialized_state_pool,
                    )
                    if self.endpoint_catalog is not None and state_ref is not None:
                        entry = self.endpoint_catalog.publish(
                            updated,
                            state_ref=state_ref,
                        )
                        self._materialized_entries_by_route[route] = entry
            else:
                updated = pool.finish_restore(restoring)
            record.ref = updated
            if materialize:
                record.ready_event = None
            return destination, endpoint_conv
        except Exception:
            record.ref = pool.fail_restore(restoring, retain=True)
            if self._factor_transition is not None:
                self._factor_transition.retire(route, record)
            raise
        finally:
            pool.release_reader(restoring)
            if self._factor_transition is not None and record.phase == "retiring":
                self._factor_transition.retire(route, record)

    def _restore_slots(self, forward_batch):
        pool = self.model_runner.req_to_token_pool
        indices = pool.get_mamba_indices(forward_batch.req_pool_indices)
        return pool.translate_mamba_indices(indices.view(-1)).to(torch.long)

    def _capture_slots(self, forward_batch):
        pool = self.model_runner.req_to_token_pool
        # A finished producer's main slot has advanced through its generated
        # token. The radix track buffer retains the requested endpoint State.
        indices = forward_batch.mamba_track_indices
        if indices is None:
            raise RuntimeError("ConvReplay capture requires a radix track slot")
        return pool.translate_mamba_indices(indices.view(-1)).to(torch.long)

    def _forward_slots(self, forward_batch):
        backend = getattr(self.model_runner.attn_backend, "linear_attn_backend", None)
        metadata = None if backend is None else backend.forward_metadata
        if metadata is None or metadata.mamba_cache_indices is None:
            raise RuntimeError("ConvReplay forward slot metadata is unavailable")
        return metadata.mamba_cache_indices[: forward_batch.batch_size].to(torch.long)

    def _warm_staging(self, slot: torch.Tensor, state) -> None:
        if self._staging_warmed:
            return
        cache = self.active_cache
        temporal, conv = state
        target = torch.tensor(
            [0, int(slot.item())], dtype=torch.long, device=slot.device
        )
        broadcast_state_to_slots(cache.temporal, temporal, target)
        broadcast_state_to_slots(cache.conv[0], conv, target)
        torch.cuda.synchronize(device=cache.temporal.device)
        self._staging_warmed = True

    def restore(self, forward_batch) -> None:
        store = getattr(self, "_full_factor_store", None)
        if store is None:
            return self._restore_runtime_batch(forward_batch)
        try:
            with contextlib.ExitStack() as readers:
                store.restore(forward_batch, readers)
            if forward_batch.convreplay_restore_groups:
                view = copy.copy(forward_batch)
                view.convreplay_restore_endpoints = [
                    None if store.owns(group) else endpoint
                    for group, endpoint in zip(
                        forward_batch.convreplay_restore_groups,
                        forward_batch.convreplay_restore_endpoints,
                    )
                ]
                return self._restore_runtime_batch(view)
            return self._restore_runtime_batch(forward_batch)
        except BaseException:
            for rid in getattr(forward_batch, "rids", ()):
                self.release_route_lease(rid)
            raise
        finally:
            forward_batch.convreplay_restore_endpoints = None
            forward_batch.convreplay_restore_groups = None

    def _restore_runtime_batch(self, forward_batch) -> None:
        if not getattr(forward_batch, "convreplay_restore_endpoints", None):
            return
        try:
            with profile_range("deferix.restore"):
                self._restore_impl(forward_batch)
        finally:
            for rid in getattr(forward_batch, "rids", ()):
                self.release_route_lease(rid)
            forward_batch.convreplay_restore_endpoints = None
            forward_batch.convreplay_restore_groups = None

    def _restore_impl(self, forward_batch) -> None:
        endpoints = forward_batch.convreplay_restore_endpoints
        if not endpoints:
            return
        if len(endpoints) != forward_batch.batch_size:
            raise RuntimeError("ConvReplay restore endpoints are not row-aligned")
        groups = forward_batch.convreplay_restore_groups
        if groups is not None and len(groups) != forward_batch.batch_size:
            raise RuntimeError("ConvReplay restore groups are not row-aligned")
        slots = self._restore_slots(forward_batch)
        cache = self.active_cache
        transfer = getattr(self.materialized_state_pool, "transfer_graph", None)
        if forward_batch.batch_size > 8 or getattr(forward_batch, "convreplay_profile_restore", False):
            transfer = None
        if transfer is None or os.environ.get("CONVREPLAY_DIAG") == "1":
            logger.info(
                "ConvReplay restore begin endpoints=%s slots=%s "
                "mamba_track_indices=%s recovery_state=%s cow_src=%s cow_dst=%s",
                endpoints,
                slots.tolist(),
                None
                if forward_batch.mamba_track_indices is None
                else forward_batch.mamba_track_indices.tolist(),
                None
                if forward_batch.mamba_recovery_state_indices is None
                else forward_batch.mamba_recovery_state_indices.tolist(),
                None
                if forward_batch.mamba_cow_src_indices is None
                else forward_batch.mamba_cow_src_indices.tolist(),
                None
                if forward_batch.mamba_cow_dst_indices is None
                else forward_batch.mamba_cow_dst_indices.tolist(),
            )
        rows_by_route = defaultdict(list)
        for row, endpoint_value in enumerate(endpoints):
            if endpoint_value is None:
                continue
            endpoint = int(endpoint_value)
            group = groups[row] if groups is not None else None
            route_key = (group or f"endpoint:{endpoint}", endpoint)
            rows_by_route[route_key].append(row)
        if not rows_by_route:
            return
        slot_values = slots.tolist() if transfer is None else None
        targets_by_route = {
            route_key: torch.tensor(
                [slot_values[row] for row in rows],
                dtype=torch.long,
                device=slots.device,
            )
            for route_key, rows in rows_by_route.items()
        } if transfer is None else {}

        profile = getattr(forward_batch, "convreplay_profile_restore", False)
        cpu_started = time.perf_counter() if profile else None
        gpu_started = torch.cuda.Event(enable_timing=True) if profile else None
        gpu_finished = torch.cuda.Event(enable_timing=True) if profile else None
        if gpu_started is not None:
            gpu_started.record()

        for route, rows in rows_by_route.items():
            group, endpoint = route
            self._touch_group(group)
            self._touch_natural_tree_state(route, exact=True)
            catalog_entry = self._materialized_entries_by_route.get(route)
            if (
                catalog_entry is not None
                and self.endpoint_catalog is not None
                and self.endpoint_catalog.lookup(catalog_entry.binding)
                is catalog_entry
            ):
                state_ref = catalog_entry.state_ref
                self.materialized_state_pool.acquire(state_ref)
                try:
                    if transfer is not None:
                        index = self.materialized_state_pool.storage_index(state_ref)
                        transfer.copy(self.materialized_state_pool.temporal[:, index],
                                      self.materialized_state_pool.conv[0][:, index],
                                      cache.temporal, cache.conv[0], rows, slots)
                    else:
                        for row in rows:
                            self.materialized_state_pool.restore(state_ref, active_slot=slot_values[row])
                finally:
                    self.materialized_state_pool.release_reader(state_ref)
                self.restore_count += len(rows)
                self.restored_requests += len(rows)
                logger.info(
                    "ConvReplay State catalog hit endpoint=%d state_slot=%d "
                    "group=%s requests=%d",
                    endpoint,
                    state_ref.slot_id,
                    group,
                    len(rows),
                )
                continue
            state = self._states.get(route)
            if state is None and not forward_batch.convreplay_restore_native:
                with profile_range("deferix.factor_restore"):
                    state = self._restore_factor_state(
                        group, int(endpoint), materialize=False
                    )
            elif state is not None:
                self._wait_state_ready(group, int(endpoint))
            if state is None:
                raise KeyError(
                    f"ConvReplay native State {route} is not captured"
                )
            temporal, conv = state
            count = len(rows)
            with profile_range("deferix.state_broadcast"):
                if transfer is not None:
                    transfer.copy(temporal, conv, cache.temporal, cache.conv[0], rows, slots)
                else:
                    target_slots = targets_by_route[route]
                    broadcast_state_to_slots(cache.temporal, temporal, target_slots)
                    broadcast_state_to_slots(cache.conv[0], conv, target_slots)
            self.restore_count += count
            self.restored_requests += count
        if gpu_finished is not None:
            gpu_finished.record()
            gpu_finished.synchronize()
            for route, rows in rows_by_route.items():
                group, endpoint = route
                for row in rows:
                    slot = slot_values[row]
                    expected = self._states.get(route)
                    if expected is not None:
                        temporal_delta = (
                            cache.temporal[:, slot].float()
                            - expected[0].float()
                        ).abs()
                        conv_delta = (
                            cache.conv[0][:, slot].float()
                            - expected[1].float()
                        ).abs()
                    else:
                        temporal_delta = conv_delta = torch.zeros(
                            1, device=cache.temporal.device
                        )
                    logger.info(
                        "ConvReplay restore slot audit endpoint=%d slot=%d "
                        "state_max=%.6g state_mean=%.6g conv_max=%.6g",
                        endpoint,
                        slot,
                        float(temporal_delta.max()),
                        float(temporal_delta.mean()),
                        float(conv_delta.max()),
                    )
            logger.info(
                "ConvReplay restore profile batch=%d endpoints=%d gpu_ms=%.6f "
                "cpu_wall_ms=%.6f temporal_stride=%s conv_stride=%s",
                forward_batch.batch_size,
                len(rows_by_route),
                gpu_started.elapsed_time(gpu_finished),
                (time.perf_counter() - cpu_started) * 1000,
                tuple(cache.temporal.stride()),
                tuple(cache.conv[0].stride()),
            )
        if self._restore_graph_library is not None and (transfer is None or os.environ.get("CONVREPLAY_DIAG") == "1"):
            logger.info(
                "ConvReplay restore handoff graph_lengths=%s "
                "library_init_ms=%.3f capture_ms=%s total_capture_ms=%.3f "
                "stream=%s",
                self._restore_graph_library.captured_lengths,
                self._restore_graph_library_init_ms,
                self._restore_graph_library.capture_ms_by_length,
                self._restore_graph_library.total_capture_ms,
                torch.cuda.current_stream(device=cache.temporal.device).cuda_stream,
            )

    def _begin_selected_captures(self, forward_batch) -> None:
        source = forward_batch.convreplay_capture_source
        stop = forward_batch.convreplay_capture_stop
        if source is None or stop is None:
            return

        groups = getattr(forward_batch, "convreplay_capture_groups", None) or [
            getattr(forward_batch, "convreplay_capture_group", None)
        ]
        rows = getattr(forward_batch, "convreplay_capture_rows", None) or [0]
        sources = getattr(forward_batch, "convreplay_capture_sources", None) or [
            source
        ]
        stops = getattr(forward_batch, "convreplay_capture_stops", None) or [stop]
        endpoint_rows = getattr(
            forward_batch, "convreplay_capture_endpoint_rows", None
        ) or [()]
        if not (
            len(groups) == len(rows)
            == len(sources)
            == len(stops)
            == len(endpoint_rows)
        ):
            raise RuntimeError("ConvReplay mixed capture rows are not aligned")

        profile = getattr(forward_batch, "convreplay_profile_capture", False)
        profile_cpu_started = time.perf_counter() if profile else None
        profile_gpu_started = (
            torch.cuda.Event(enable_timing=True) if profile else None
        )
        if profile_gpu_started is not None:
            profile_gpu_started.record()

        cache = self.active_cache
        layers, _slots, heads, head_dim, _columns = cache.temporal.shape
        conv_dim, window = cache.conv[0].shape[-2:]
        spec = ReplaySSMConvReplayTensorSpec(
            layers=int(layers),
            conv_dim=int(conv_dim),
            heads_v=int(heads),
            head_dim=int(head_dim),
            conv_window=int(window),
            beta_dtype=torch.float32,
        )
        base_namespace = (
            f"convreplay-runtime-tp{self.model_runner.server_args.tp_size}"
        )
        for group in groups:
            self._touch_group(group)

        graph_states = iter(self.install_graph_states)
        scatter_graphs = iter(self._install_scatter_graphs)
        for row, group, source, stop, endpoints in zip(
            rows, groups, sources, stops, endpoint_rows
        ):
            row, source, stop = int(row), int(source), int(stop)
            prefix, extend = self._request_lengths(forward_batch, row)
            span = stop - source
            if source < prefix or stop > prefix + extend or not 0 < span <= extend:
                raise ValueError("ConvReplay Factor span is outside the active suffix")

            state = next(graph_states, None)
            scatter_graph = next(scatter_graphs, None)
            route = self._route_key(group, source)
            if (
                state is None
                or span > state.max_tokens
                or route not in self._states
                or route not in self._state_replica_refs
            ):
                continue
            state_ref = self._state_replica_refs[route]
            namespace = self._capture_namespace(base_namespace, group)
            source_node = (
                f"state-{source}" if group is None else f"group-{group}:state-{source}"
            )
            stop_node = (
                f"state-{stop}" if group is None else f"group-{group}:state-{stop}"
            )
            descriptor = ReplaySSMConvReplayFactorDescriptor(
                source=ReplaySSMLogicalNodeId(namespace, source_node, source),
                stop=ReplaySSMLogicalNodeId(namespace, stop_node, stop),
            )
            if self._factor_transition is None:
                self._retire_factor_family(pool=self.shared_factor_pool, group=group, source=source, stop=stop)
            elif self._route_key(group, stop) in self._factors:
                continue

            ref = None
            if self._factor_transition is not None:
                units = self.materialized_state_pool.capacity-self.materialized_state_pool.available_size()
                extra = (span+15)//16/8
                if units+self._factor_resource_units()+extra > self._online_planner.budget_state_equivalents:
                    self._factor_transition.settle(pressure=True)
                    self._state_transition.settle(pressure=True)
                    units = self.materialized_state_pool.capacity-self.materialized_state_pool.available_size()
                    if units+self._factor_resource_units()+extra > self._online_planner.budget_state_equivalents:
                        continue
            while True:
                try:
                    ref = self.shared_factor_pool.reserve(descriptor)
                    break
                except ValueError:
                    break
                except RuntimeError:
                    if self._factor_transition is not None:
                        self._factor_transition.settle(pressure=True)
                        break
                    if not self._evict_coldest_group(exclude=group):
                        break
            if ref is None:
                continue

            slots = [self.shared_factor_pool.page_slot(page) for page in ref.pages]
            gate_slots = [
                self.shared_factor_pool.gate_slot(page) for page in ref.pages
            ]
            capture_offset = self._capture_row_start(forward_batch, row)
            capture_offset += source - prefix
            state.prepare(
                valid_tokens=span,
                destination_slots=slots,
                gate_destination_slots=gate_slots,
                generation=ref.pages[0].generation,
                source_state_slot=self.materialized_state_pool.storage_index(
                    state_ref
                ),
                capture_offset=capture_offset,
            )
            requested_endpoints = tuple(
                int(endpoint) for endpoint in (endpoints or ())
            )
            materialize_endpoints = (
                ()
                if self._factor_transition is not None or os.environ.get("CONVREPLAY_SKIP_EAGER_FACTOR_MATERIALIZATION") == "1"
                else requested_endpoints
            )
            published_endpoints = tuple(
                dict.fromkeys((*requested_endpoints, stop))
            )
            pending = _PendingConvReplayGraphInstall(
                group=group,
                source=source,
                stop=stop,
                endpoints=published_endpoints,
                materialize_endpoints=materialize_endpoints,
                ref=ref,
                profile_cpu_started=profile_cpu_started,
                profile_gpu_started=profile_gpu_started,
                state=state,
                scatter_graph=scatter_graph,
                prefix_identity=(
                    _token_prefix_identity(forward_batch.convreplay_prefix_tokens[row][:stop])
                    if getattr(forward_batch, "convreplay_prefix_tokens", None)
                    is not None
                    and len(forward_batch.convreplay_prefix_tokens[row]) >= stop
                    else None
                ),
            )
            self._pending_graph_installs.append(pending)
            if self._factor_transition is not None:
                pending.ticket = FactorInstall(
                    self.shared_factor_pool, ref, prefix_identity=pending.prefix_identity,
                    prefix_tokens=tuple(forward_batch.convreplay_prefix_tokens[row][:stop]),
                    source_generation=state_ref.generation, owner=forward_batch.rids[row], phase="reserved",
                )
                self._factors[(group, stop)] = pending.ticket
                self._factor_transition.record("reserved", (group, stop), pending.ticket)
            logger.info(
                "ConvReplay span capture begin source=%d stop=%d "
                "session=False install_path=bcg_eager_seam row=%d/%d "
                "flattened_offset=%d",
                source,
                stop,
                row,
                forward_batch.batch_size,
                capture_offset,
            )

        if self._pending_graph_installs:
            self._pending_graph_install = self._pending_graph_installs[0]
            return
        if self._factor_transition is not None:
            return
        if forward_batch.batch_size != 1:
            return
        fallback_row = int(rows[0])
        fallback_prefix, _fallback_extend = self._request_lengths(
            forward_batch, fallback_row
        )
        if int(sources[0]) != fallback_prefix:
            logger.warning(
                "ConvReplay live fallback requires source at active prefix; "
                "skip row=%d source=%d prefix=%d",
                fallback_row,
                int(sources[0]),
                fallback_prefix,
            )
            return

        first_span = int(stops[0]) - int(sources[0])
        pool = ReplaySSMConvReplayPhysicalFactorPool(
            page_capacity=(first_span + spec.page_tokens - 1) // spec.page_tokens,
            spec=spec,
            device=cache.temporal.device,
        )
        namespace = self._capture_namespace(base_namespace, groups[0])
        source_node = (
            f"state-{sources[0]}"
            if groups[0] is None
            else f"group-{groups[0]}:state-{sources[0]}"
        )
        stop_node = (
            f"state-{stops[0]}"
            if groups[0] is None
            else f"group-{groups[0]}:state-{stops[0]}"
        )
        descriptor = ReplaySSMConvReplayFactorDescriptor(
            source=ReplaySSMLogicalNodeId(namespace, source_node, int(sources[0])),
            stop=ReplaySSMLogicalNodeId(namespace, stop_node, int(stops[0])),
        )
        forward_batch.convreplay_capture_session = (
            ReplaySSMConvReplayLiveCaptureSession(
                pool=pool,
                descriptor=descriptor,
                active_token_start=fallback_prefix,
            )
        )
        forward_batch.convreplay_capture_session.profile_cpu_started = (
            profile_cpu_started
        )
        forward_batch.convreplay_capture_session.profile_gpu_started = (
            profile_gpu_started
        )

    def begin_capture(self, forward_batch) -> None:
        if self._get_state_transition() is not None:
            self._begin_state_only_capture(forward_batch)
            return
        diag = os.environ.get("CONVREPLAY_DIAG") == "1"
        groups = getattr(forward_batch, "convreplay_state_capture_queue_groups", None)
        if diag and groups and any(groups):
            logger.info(
                "[E107H-DIAG] stage=begin_before rids=%s groups=%s states=%d",
                forward_batch.rids, [group for group in groups if group], len(self._states),
            )
        self._capture_matched_prefix_state(forward_batch)
        if diag and groups and any(groups):
            logger.info(
                "[E107H-DIAG] stage=begin_after_matched rids=%s groups=%s states=%d",
                forward_batch.rids, [group for group in groups if group], len(self._states),
            )
        self._maybe_capture_planned_state(forward_batch)
        self._maybe_begin_planned_capture(forward_batch)
        audit_endpoint = None
        audit_prefix_len = 0
        if forward_batch.convreplay_payload_audit:
            audit_endpoint = forward_batch.convreplay_compare_endpoint
            if forward_batch.extend_prefix_lens_cpu is not None:
                audit_prefix_len = int(
                    forward_batch.extend_prefix_lens_cpu[0]
                )
            elif forward_batch.extend_prefix_lens is not None:
                audit_prefix_len = int(forward_batch.extend_prefix_lens[0])
            if audit_endpoint is None and forward_batch.batch_size == 1:
                audit_endpoint = int(forward_batch.extend_seq_lens[0])
        self.begin_native_payload_audit(audit_endpoint, audit_prefix_len)
        self._begin_selected_captures(forward_batch)

    def capture(self, forward_batch) -> None:
        if self._get_state_transition() is not None:
            self._capture_state_only_batch(forward_batch, prefix_only=False)
            pendings = list(self._pending_graph_installs)
            self._pending_graph_installs.clear()
            self._pending_graph_install = None
            for pending in pendings:
                self._finish_graph_install(forward_batch, pending)
            return
        self._publish_flattened_state_captures(forward_batch)
        self._audit_flattened_state_capture(forward_batch)
        pendings = list(self._pending_graph_installs)
        self._pending_graph_installs.clear()
        self._pending_graph_install = None
        for pending in pendings:
            self._finish_graph_install(forward_batch, pending)

        session = forward_batch.convreplay_capture_session
        if session is not None:
            profile_gpu_forward_finished = (
                torch.cuda.Event(enable_timing=True)
                if session.profile_gpu_started is not None
                else None
            )
            if profile_gpu_forward_finished is not None:
                profile_gpu_forward_finished.record()
            cache = self.active_cache
            source = int(forward_batch.convreplay_capture_source)
            stop = int(forward_batch.convreplay_capture_stop)
            group = getattr(forward_batch, "convreplay_capture_group", None)
            ref = session.finish()
            source_route = self._route_key(group, source)
            if source_route not in self._states:
                raise KeyError(
                    f"ConvReplay source State {source_route} is not captured"
                )
            self._grouped_conv_weights = session.conv_weights
            self._grouped_conv_bias = session.conv_bias
            requested_endpoints = tuple(
                int(endpoint)
                for endpoint in (forward_batch.convreplay_capture_endpoints or ())
            )
            endpoints = tuple(dict.fromkeys((*requested_endpoints, stop)))
            if os.environ.get("CONVREPLAY_SKIP_EAGER_FACTOR_MATERIALIZATION") == "1":
                requested_endpoints = ()
            self._prewarm_restore_graphs(
                pool=session.pool,
                source=source,
                endpoints=endpoints,
            )
            ready_event = torch.cuda.Event()
            ready_event.record()
            if self.endpoint_catalog is not None:
                self.endpoint_catalog.attach_pool(session.pool)
            self._register_factor_endpoints(
                pool=session.pool,
                parent=ref,
                group=group,
                endpoints=endpoints,
                ready_event=ready_event,
            )
            profile_gpu_materialize_started = (
                torch.cuda.Event(enable_timing=True)
                if session.profile_gpu_started is not None
                else None
            )
            profile_gpu_materialize_finished = (
                torch.cuda.Event(enable_timing=True)
                if session.profile_gpu_started is not None
                else None
            )
            if profile_gpu_materialize_started is not None:
                profile_gpu_materialize_started.record()
            for endpoint in requested_endpoints:
                self._restore_factor_state(group, endpoint, materialize=True)
                logger.info(
                    "ConvReplay materialized planned endpoint=%d from source=%d",
                    endpoint,
                    source,
                )
            if profile_gpu_materialize_finished is not None:
                profile_gpu_materialize_finished.record()
                profile_gpu_materialize_finished.synchronize()
                logger.info(
                    "ConvReplay capture profile span=%d endpoints=%d "
                    "setup_forward_capture_gpu_ms=%.6f "
                    "materialize_gpu_ms=%.6f cpu_wall_ms=%.6f",
                    stop - source,
                    len(requested_endpoints),
                    session.profile_gpu_started.elapsed_time(
                        profile_gpu_forward_finished
                    ),
                    profile_gpu_materialize_started.elapsed_time(
                        profile_gpu_materialize_finished
                    ),
                    (time.perf_counter() - session.profile_cpu_started) * 1000,
                )
            logger.info(
                "ConvReplay Factor published source=%d stop=%d endpoints=%s "
                "materialized=%s readiness=pending_event",
                source,
                stop,
                endpoints,
                requested_endpoints,
            )
            self._log_pool_usage("factor_published")
        if (
            self._planned_install_inflight
            and forward_batch.convreplay_capture_source is not None
            and self._route_key(
                getattr(forward_batch, "convreplay_capture_group", None),
                int(forward_batch.convreplay_capture_stop),
            )
            in self._factors
        ):
            self._planned_install_inflight = False
            self._planned_install_successes += 1
            logger.info(
                "ConvReplay planned natural install READY successes=%d attempts=%d",
                self._planned_install_successes,
                self._planned_install_attempts,
            )

        compare_endpoint = forward_batch.convreplay_compare_endpoint
        if compare_endpoint is not None:
            if forward_batch.batch_size != 1:
                raise RuntimeError("ConvReplay comparison requires one request")
            compare_endpoint = int(compare_endpoint)
            compare_group = getattr(
                forward_batch, "convreplay_capture_group", None
            )
            compare_route = self._route_key(compare_group, compare_endpoint)
            materialized = self._states.get(compare_route)
            if materialized is None:
                raise KeyError(
                    f"ConvReplay endpoint {compare_route} is not materialized"
                )
            self._wait_state_ready(compare_group, compare_endpoint)
            self._audit_factor_payload(compare_group, compare_endpoint)
            cache = self.active_cache
            slot = int(self._forward_slots(forward_batch)[0])
            state_delta = (
                materialized[0].float() - cache.temporal[:, slot].float()
            ).abs()
            native_conv = torch.stack(
                [
                    cache.conv[0][layer, slot]
                    for layer in range(cache.temporal.shape[0])
                ]
            )
            materialized_conv = materialized[1]
            conv_delta = (materialized_conv.float() - native_conv.float()).abs()
            logger.info(
                "ConvReplay endpoint audit endpoint=%d state_max=%.6g "
                "state_mean=%.6g conv_max=%.6g",
                compare_endpoint,
                float(state_delta.max()),
                float(state_delta.mean()),
                float(conv_delta.max()),
            )

        endpoint = forward_batch.convreplay_capture_endpoint
        if endpoint is None:
            return
        if forward_batch.batch_size != 1:
            # Chunk continuations can be admitted with another request. Capture
            # is optional, so defer it instead of failing the serving batch.
            self._mixed_capture_skips += 1
            if self._mixed_capture_skips == 1 or self._mixed_capture_skips % 32 == 0:
                logger.warning(
                    "ConvReplay capture skipped in mixed batch endpoint=%d "
                    "batch_size=%d total_skips=%d",
                    endpoint,
                    forward_batch.batch_size,
                    self._mixed_capture_skips,
                )
            return
        slots = self._capture_slots(forward_batch)
        cache = self.active_cache
        endpoint = int(endpoint)
        group = getattr(forward_batch, "convreplay_capture_group", None)
        route = self._route_key(group, endpoint)
        self._touch_group(group)
        if route not in self._states or route not in self._state_replica_refs:
            state_ref = self.materialized_state_pool.capture(
                active_slot=int(slots[0])
            )
            if state_ref is None and self._evict_coldest_group(exclude=group):
                state_ref = self.materialized_state_pool.capture(
                    active_slot=int(slots[0])
                )
            if state_ref is None:
                raise RuntimeError("ConvReplay hot State pool is exhausted")
            storage_slot = self.materialized_state_pool.storage_index(state_ref)
            self._states[route] = (
                self.materialized_state_pool.temporal[:, storage_slot].detach(),
                self.materialized_state_pool.conv[0][:, storage_slot].detach(),
            )
            self._state_replica_refs[route] = state_ref
            if self.conv_window_pool is not None:
                self.conv_window_pool.publish_state_window_at_state_slot(
                    namespace=self._capture_namespace(
                        self._convreplay_namespace(), group
                    ),
                    token_length=endpoint,
                    state_slot_id=state_ref.slot_id,
                    window=self._states[route][1],
                )
        if cache.temporal.is_cuda:
            ready_event = torch.cuda.Event()
            ready_event.record()
            self._state_ready_events[route] = ready_event
        self._warm_staging(slots[0], self._states[route])
        self.capture_count += 1
        logger.info(
            "ConvReplay captured endpoint=%d group=%s slot=%d states=%d",
            endpoint,
            route[0],
            int(slots[0]),
            len(self._states),
        )
        self._log_pool_usage("state_captured")

    def _audit_flattened_state_capture(self, forward_batch) -> None:
        """Compare flattened capture payloads with single-boundary references."""
        label = getattr(forward_batch, "convreplay_state_capture_audit_label", None)
        if label is None:
            return
        cache = self.active_cache
        queue_valid = getattr(
            forward_batch, "convreplay_state_capture_queue_valid", None
        )

        if queue_valid is not None and bool(queue_valid.any()):
            boundaries = forward_batch.convreplay_state_capture_queue_boundary.tolist()
            destinations = (
                forward_batch.convreplay_state_capture_queue_dst_slot.tolist()
            )
            valid = queue_valid.tolist()
            items = [
                (int(boundary), int(destination))
                for boundary, destination, is_valid in zip(
                    boundaries, destinations, valid
                )
                if is_valid
            ]
        elif (
            forward_batch.batch_size == 1
            and forward_batch.mamba_track_mask is not None
            and bool(forward_batch.mamba_track_mask[0])
        ):
            relative = int(forward_batch.mamba_track_seqlens[0]) - int(
                forward_batch.extend_prefix_lens[0]
            )
            boundary = (
                relative - 1 if relative % 64 == 1 else relative // 64 * 64
            )
            items = [(boundary, int(forward_batch.mamba_track_indices[0]))]
        else:
            return

        for boundary, slot in items:
            temporal = cache.temporal[:, slot].detach().clone()
            conv = cache.conv[0][:, slot].detach().clone()
            reference = self._state_capture_audit_references.get(boundary)
            if label == "reference":
                self._state_capture_audit_references[boundary] = (temporal, conv)
                logger.info(
                    "ConvReplay State audit reference boundary=%d slot=%d",
                    boundary,
                    slot,
                )
                continue
            if reference is None:
                logger.info(
                    "ConvReplay State audit missing_reference boundary=%d label=%s",
                    boundary,
                    label,
                )
                continue
            state_delta = (temporal.float() - reference[0].float()).abs()
            conv_delta = (conv.float() - reference[1].float()).abs()
            logger.info(
                "ConvReplay State audit label=%s boundary=%d slot=%d "
                "state_max=%.9g conv_max=%.9g state_exact=%s conv_exact=%s",
                label,
                boundary,
                slot,
                float(state_delta.max()),
                float(conv_delta.max()),
                torch.equal(temporal, reference[0]),
                torch.equal(conv, reference[1]),
            )

    def _publish_flattened_state_captures(self, forward_batch) -> None:
        """Materialize valid flattened scratch States after the forward."""
        valid = getattr(
            forward_batch, "convreplay_state_capture_queue_valid", None
        )
        groups = getattr(
            forward_batch, "convreplay_state_capture_queue_groups", None
        )
        host = getattr(forward_batch, "convreplay_state_capture_queue_host", None)
        host_rows = getattr(
            forward_batch, "convreplay_state_capture_queue_host_rows", None
        )
        if valid is None and groups is None and host is None:
            return
        used = getattr(forward_batch, "convreplay_state_capture_queue_used", None)
        if used == 0:
            return
        if host is None:
            raise RuntimeError("ConvReplay active State capture requires a host queue")
        if valid is None or groups is None or len(valid) != len(groups) or used != len(host):
            raise RuntimeError("ConvReplay flattened State host queue is not aligned")
        if host_rows is not None and len(host_rows) != len(host):
            raise RuntimeError("ConvReplay flattened State host rows are not aligned")
        diag = os.environ.get("CONVREPLAY_DIAG") == "1"
        started = time.perf_counter() if diag else 0
        if diag:
            logger.info(
                "[E107H-DIAG] stage=publish_host_queue rids=%s used=%d cpu_ms=%.4f",
                forward_batch.rids, used, (time.perf_counter() - started) * 1000,
            )
        cache = self.active_cache
        captured = 0
        for item_index, (group, boundary, slot) in enumerate(host):
            route = self._route_key(group, boundary)
            if diag:
                logger.info(
                    "[E107H-DIAG] stage=publish_check rids=%s route=%s resident=%s",
                    forward_batch.rids, route, route in self._state_replica_refs,
                )
            if route in self._states and route in self._state_replica_refs:
                self._matched_state_duplicate_count += 1
                continue
            copy_start = time.perf_counter() if diag else 0
            with (
                torch.cuda.nvtx.range("e107h.flattened_resident_copy")
                if diag else contextlib.nullcontext()
            ):
                state_ref = self.materialized_state_pool.capture_from(
                    temporal=cache.temporal,
                    conv=cache.conv,
                    source_slot=int(slot),
                )
            if diag:
                logger.info(
                    "[E107H-DIAG] stage=publish_copy rids=%s route=%s cpu_ms=%.4f",
                    forward_batch.rids, route, (time.perf_counter() - copy_start) * 1000,
                )
            if state_ref is None and self._evict_coldest_group(exclude=group):
                state_ref = self.materialized_state_pool.capture_from(
                    temporal=cache.temporal,
                    conv=cache.conv,
                    source_slot=int(slot),
                )
            if state_ref is None:
                self._matched_state_pool_full_count += 1
                logger.warning(
                    "ConvReplay flattened State pool full boundary=%d group=%s",
                    boundary,
                    group,
                )
                continue
            storage_slot = self.materialized_state_pool.storage_index(state_ref)
            self._states[route] = (
                self.materialized_state_pool.temporal[:, storage_slot].detach(),
                self.materialized_state_pool.conv[0][:, storage_slot].detach(),
            )
            self._state_replica_refs[route] = state_ref
            tokens = getattr(forward_batch, "convreplay_prefix_tokens", None)
            if tokens is not None and host_rows is not None:
                row = host_rows[item_index]
                if len(tokens[row]) >= boundary:
                    self._state_prefix_identities[route] = _token_prefix_identity(
                        tokens[row][:boundary]
                    )
            if self.conv_window_pool is not None:
                self.conv_window_pool.publish_state_window_at_state_slot(
                    namespace=self._capture_namespace(
                        self._convreplay_namespace(), group
                    ),
                    token_length=boundary,
                    state_slot_id=state_ref.slot_id,
                    window=self._states[route][1],
                )
            if cache.temporal.is_cuda:
                ready_event = torch.cuda.Event()
                ready_event.record()
                self._state_ready_events[route] = ready_event
            self._touch_group(group)
            self.capture_count += 1
            self._matched_state_capture_count += 1
            captured += 1
            logger.info(
                "ConvReplay flattened State captured boundary=%d group=%s "
                "scratch_slot=%d state_slot=%d states=%d",
                boundary,
                group,
                int(slot),
                state_ref.slot_id,
                len(self._states),
            )
        if captured:
            self._log_pool_usage("flattened_state_captured")

    def _finish_graph_install(
        self,
        forward_batch,
        pending: _PendingConvReplayGraphInstall,
    ) -> None:
        state = pending.state or self.install_graph_state
        pool = self.shared_factor_pool
        if state is None or pool is None:
            raise RuntimeError("ConvReplay Graph install storage is unavailable")

        forward_finished = (
            torch.cuda.Event(enable_timing=True)
            if pending.profile_gpu_started is not None
            else None
        )
        install_finished = (
            torch.cuda.Event(enable_timing=True)
            if pending.profile_gpu_started is not None
            else None
        )
        scatter_finished = (
            torch.cuda.Event(enable_timing=True)
            if pending.profile_gpu_started is not None
            else None
        )
        if forward_finished is not None:
            forward_finished.record()
        installed = False
        try:
            if pending.ticket is not None and not self._factor_transition.current(
                (pending.group, pending.stop), pending.ticket
            ):
                return
            if pending.scatter_graph is None:
                install_staging_to_pool(state=state, pool=pool, ref=pending.ref)
            else:
                pending.scatter_graph.replay()
            if scatter_finished is not None:
                scatter_finished.record()
            self._prewarm_restore_graphs(
                pool=pool,
                source=pending.source,
                endpoints=pending.endpoints,
            )
            ready_event = torch.cuda.Event()
            ready_event.record()
            if pending.ticket is not None:
                pending.ticket.ref = pool.mark_ready(pending.ref)
                pending.ticket.ready_event = ready_event
                pending.ticket.phase = "captured"
                self._factor_transition.record("captured", (pending.group, pending.stop), pending.ticket)
                installed = True
                return
            self._register_factor_endpoints(
                pool=pool,
                parent=pending.ref,
                group=pending.group,
                endpoints=pending.endpoints,
                ready_event=ready_event,
                prefix_identity=pending.prefix_identity,
            )
            for endpoint in pending.materialize_endpoints:
                self._restore_factor_state(
                    pending.group, endpoint, materialize=True
                )
                logger.info(
                    "ConvReplay materialized planned endpoint=%d from source=%d "
                    "install_path=bcg_eager_seam",
                    endpoint,
                    pending.source,
                )
            installed = True
            if install_finished is not None:
                install_finished.record()
                install_finished.synchronize()
                logger.info(
                    "ConvReplay Graph capture profile span=%d endpoints=%d "
                    "producer_bcg_gpu_ms=%.6f scatter_graph_gpu_ms=%.6f "
                    "materialize_gpu_ms=%.6f "
                    "cpu_wall_ms=%.6f",
                    pending.stop - pending.source,
                    len(pending.materialize_endpoints),
                    pending.profile_gpu_started.elapsed_time(forward_finished),
                    forward_finished.elapsed_time(scatter_finished),
                    scatter_finished.elapsed_time(install_finished),
                    (time.perf_counter() - pending.profile_cpu_started) * 1000,
                )
            logger.info(
                "ConvReplay Factor published source=%d stop=%d endpoints=%s "
                "materialized=%s readiness=pending_event "
                "install_path=bcg_eager_seam",
                pending.source,
                pending.stop,
                pending.endpoints,
                pending.materialize_endpoints,
            )
            self._log_pool_usage("factor_published")
        finally:
            if not installed and pool.is_live(pending.ref):
                if pending.ticket is not None:
                    self._factor_transition.retire((pending.group, pending.stop), pending.ticket)
                else:
                    pool.release_cache(pending.ref)
            state.reset()
