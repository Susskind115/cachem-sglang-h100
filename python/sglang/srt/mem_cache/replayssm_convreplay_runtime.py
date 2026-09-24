"""Runtime glue for ConvReplay smoke and endpoint State staging."""

from __future__ import annotations

import logging
import json
import time
import hashlib
from collections import defaultdict
from dataclasses import dataclass

import torch
from sglang.srt.mem_cache.replayssm_convreplay_capture import (
    ReplaySSMConvReplayLiveCaptureSession,
    _gdn_gating,
)
from sglang.srt.mem_cache.convreplay_runtime_plan import (
    ConvReplayPlanCatalog,
    envelope_from_dict,
)
from sglang.srt.mem_cache.convreplay_online_planner import (
    ConvReplayOnlinePlanner,
)
from sglang.srt.mem_cache.replayssm_convreplay_conv_window import (
    ReplaySSMConvReplayConvWindowPool,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    ReplaySSMConvReplayHotArena,
    state_hot_frame_count,
)
from sglang.srt.mem_cache.replayssm_convreplay_hot_state_store import (
    ReplaySSMConvReplayHotStateStore,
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
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMPrefixStateBinding,
)
from sglang.srt.mem_cache.replayssm_prefix_replica import (
    ReplaySSMStateReplicaPool,
)
from sglang.srt.model_executor.gdn_convreplay_restore_graph import (
    ReplaySSMConvReplayRestoreGraphLibrary,
    canonical_convreplay_restore_lengths,
    run_grouped_convreplay_restore,
)
from sglang.srt.utils.nvtx_utils import profile_range

logger = logging.getLogger(__name__)


def _token_prefix_identity(token_ids) -> str:
    digest = hashlib.sha256()
    for token in token_ids:
        digest.update(int(token).to_bytes(8, "little", signed=False))
    return "sha256:" + digest.hexdigest()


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


@dataclass
class _ReadyConvReplayFactor:
    pool: ReplaySSMConvReplayPhysicalFactorPool
    ref: ReplaySSMConvReplayFactorRef
    ready_event: torch.cuda.Event | None


class ReplaySSMConvReplayRuntimeManager:
    """Stage materialized endpoint States into active per-request slots."""

    RouteKey = tuple[str, int]

    @staticmethod
    def _route_key(group: str | None, endpoint: int) -> tuple[str, int]:
        return (group or f"endpoint:{int(endpoint)}", int(endpoint))

    @staticmethod
    def _capture_namespace(base: str, group: str | None) -> str:
        return base if group is None else f"{base}:group={group}"

    def _touch_group(self, group: str | None) -> None:
        key = group or "endpoint:legacy"
        self._group_access_tick += 1
        self._group_access[key] = self._group_access_tick

    def __init__(self, model_runner) -> None:
        self.model_runner = model_runner
        self._states: dict[
            ReplaySSMConvReplayRuntimeManager.RouteKey,
            tuple[torch.Tensor, torch.Tensor],
        ] = {}
        self._state_ready_events: dict[
            ReplaySSMConvReplayRuntimeManager.RouteKey, torch.cuda.Event
        ] = {}
        self._factors: dict[
            ReplaySSMConvReplayRuntimeManager.RouteKey, _ReadyConvReplayFactor
        ] = {}
        self.capture_count = 0
        self.restore_count = 0
        self.restored_requests = 0
        self._staging_warmed = False
        self.shared_factor_pool = None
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
        self._online_planner = (
            ConvReplayOnlinePlanner(
                max_families=96,
                enable_factors=not getattr(
                    model_runner.server_args,
                    "convreplay_online_state_only",
                    False,
                ),
                policy=str(
                    getattr(
                        model_runner.server_args,
                        "convreplay_online_planner_policy",
                        "conservative",
                    )
                ),
            )
            if getattr(
                model_runner.server_args,
                "enable_convreplay_online_planner",
                False,
            )
            else None
        )
        self._group_access = {}
        self._group_access_tick = 0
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
        self._restore_graph_library_init_ms = 0.0
        self._restore_graph_canonical_warmed = False
        server_args = getattr(model_runner, "server_args", None)
        self._mixed_row_capture_enabled = bool(
            getattr(server_args, "convreplay_mixed_row_capture", False)
        )
        if server_args is not None and getattr(
            server_args, "enable_convreplay_install_graph", False
        ):
            cache = model_runner.req_to_token_pool.mamba_pool.mamba_cache
            layers, _slots, heads, head_dim, _columns = cache.temporal.shape
            conv_dim, conv_window = cache.conv[0].shape[-2:]
            spec = ReplaySSMConvReplayTensorSpec(
                layers=int(layers),
                conv_dim=int(conv_dim),
                heads_v=int(heads),
                head_dim=int(head_dim),
                conv_window=int(conv_window),
                beta_dtype=torch.float32,
            )
            self.conv_window_pool = ReplaySSMConvReplayConvWindowPool(
                capacity=int(
                    server_args.convreplay_materialized_state_capacity
                ),
                layers=int(layers),
                conv_dim=int(conv_dim),
                conv_window=int(conv_window),
                dtype=cache.conv[0].dtype,
                device=cache.temporal.device,
            )
            hot_frame_capacity = (
                int(server_args.convreplay_factor_pool_pages)
                + state_hot_frame_count(spec)
                * int(server_args.convreplay_materialized_state_capacity)
            )
            self.hot_arena = ReplaySSMConvReplayHotArena(
                frame_capacity=hot_frame_capacity,
                spec=spec,
                device=cache.temporal.device,
                protected_state_slots=int(
                    server_args.convreplay_materialized_state_capacity
                ),
            )
            self.shared_factor_pool = ReplaySSMConvReplayPhysicalFactorPool(
                page_capacity=int(server_args.convreplay_factor_pool_pages),
                spec=spec,
                device=cache.temporal.device,
                conv_window_pool=self.conv_window_pool,
                hot_arena=self.hot_arena,
            )
            self.hot_state_store = ReplaySSMConvReplayHotStateStore(
                arena=self.hot_arena,
                windows=self.conv_window_pool,
            )
            self.materialized_state_pool = ReplaySSMStateReplicaPool(
                capacity=self.hot_state_store.state_capacity,
                active_temporal=cache.temporal,
                active_conv=cache.conv,
                shared_store=self.hot_state_store,
            )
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
        if self._frontier_plan_active():
            # Factor endpoints need a separate Full-KV coverage contract when
            # a shallow frontier State routes their producer. Defer new Factor
            # installs while measuring the frontier State in isolation.
            return
        online_groups = getattr(forward_batch, "convreplay_online_groups", None)
        if online_groups is None and forward_batch.batch_size != 1:
            return
        use_row_groups = online_groups is not None and (
            self._mixed_row_capture_enabled or forward_batch.batch_size > 1
        )
        candidates = []
        restore_groups = getattr(forward_batch, "convreplay_restore_groups", None)
        for row in range(forward_batch.batch_size):
            prefix, extend = self._request_lengths(forward_batch, row)
            token_length = prefix + extend
            restore_group = (
                restore_groups[row]
                if restore_groups is not None
                and len(restore_groups) == forward_batch.batch_size
                else None
            )
            if not use_row_groups:
                group_ids = tuple(self._runtime_plan_catalog.plans)
            else:
                if len(online_groups) != forward_batch.batch_size:
                    raise RuntimeError("ConvReplay online groups are not row-aligned")
                group_id = online_groups[row]
                group_ids = () if group_id is None else (group_id,)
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
                    if token_length < factor.stop or prefix > factor.source:
                        continue
                    if (
                        restore_group is not None
                        and restore_group != plan.group_id
                        and prefix < factor.source
                    ):
                        # A frontier-routed producer cannot guarantee Full-KV
                        # coverage for another family's deeper Factor endpoint.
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

    def maybe_route_request(self, request, prefix_len: int) -> bool:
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
            if online_group is not None:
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
        if custom.get("convreplay_restore_endpoint") is not None:
            return False
        input_ids = getattr(request, "origin_input_ids", None)
        if self._online_planner is not None and input_ids:
            event = self._online_planner.last_event
            if event is not None:
                source = int(event["source"])
                route = self._route_key(event["family_id"], source)
                if (
                    source > 0
                    and prefix_len >= source
                    and route not in self._states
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
        frontier_active = self._frontier_plan_active()
        for plan in self._runtime_plan_catalog.plans.values():
            for view in plan.endpoint_views:
                if (
                    view.route_method.value
                    not in ("CONVREPLAY_THEN_RECOMPUTE", "MATERIALIZED_STATE")
                    or view.endpoint != prefix_len
                ):
                    continue
                if (
                    frontier_active
                    and view.route_method.value == "CONVREPLAY_THEN_RECOMPUTE"
                ):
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
                    if plan.objective_mode == "strict-online-unified"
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

    def _observe_online_request(self, input_ids) -> None:
        if self._online_planner is None or not input_ids:
            return
        envelope = self._online_planner.observe(list(input_ids))
        if envelope is None:
            return
        self._runtime_plan_catalog.apply(envelope)
        logger.info(
            "ConvReplay online plan generation=%d groups=%d factor_groups=%d "
            "families=%d",
            envelope.generation,
            len(envelope.plans),
            sum(bool(plan.factors) for plan in envelope.plans),
            len(self._online_planner.families),
        )

    def prepare_natural_route(self, request) -> bool:
        """Bind a planned endpoint before prefix matching.

        The request length selects the planner's endpoint/suffix view.  Binding
        before UnifiedTree matching prevents a shallow Mamba boundary from
        hiding a deeper Full-KV endpoint.  The prefix identity check keeps
        equal-length requests from different prefix groups from crossing.
        """
        input_ids = getattr(request, "origin_input_ids", None)
        warmup_custom = getattr(request.sampling_params, "custom_params", None)
        if isinstance(warmup_custom, dict) and warmup_custom.get(
            "convreplay_disable_online_observation"
        ):
            return False
        self._observe_online_request(input_ids)
        event = self._online_planner.last_event if self._online_planner else None

        custom = getattr(request.sampling_params, "custom_params", None)
        if not isinstance(custom, dict):
            if self._online_planner is None:
                return False
            custom = {}
            request.sampling_params.custom_params = custom
        if event is not None:
            # Keep row-aligned family identity even before an object is READY;
            # mixed-batch capture consumes this binding rather than guessing by
            # prefix length.
            custom["convreplay_online_group"] = str(event["family_id"])
            custom["convreplay_online_source"] = int(event["source"])
            custom["convreplay_online_endpoint"] = int(event["observed_endpoint"])
            producer_source = int(event.get("producer_source", event["source"]))
            producer_group = str(event.get("producer_group", event["family_id"]))
            route = self._route_key(producer_group, producer_source)
            if (
                producer_source > 0
                and input_ids is not None
                and producer_source < len(input_ids)
                and route not in self._states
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
        if custom.get("convreplay_disable_natural_route"):
            return False
        if custom.get("convreplay_restore_endpoint") is not None:
            return False
        request_length = len(input_ids) if input_ids is not None else 0
        if request_length <= 0:
            return False
        frontier_active = self._frontier_plan_active()

        for plan in self._runtime_plan_catalog.plans.values():
            for view in plan.endpoint_views:
                if (
                    view.route_method.value
                    not in ("CONVREPLAY_THEN_RECOMPUTE", "MATERIALIZED_STATE")
                    or view.endpoint + view.suffix_tokens
                    != request_length
                ):
                    continue
                if (
                    frontier_active
                    and view.route_method.value == "CONVREPLAY_THEN_RECOMPUTE"
                ):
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
                    if plan.objective_mode == "strict-online-unified"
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
                    "factor_stop=%s total_routes=%d request_length=%d",
                    plan.plan_id,
                    plan.group_id,
                    view.endpoint,
                    view.factor_stop,
                    self.natural_route_count,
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
                self._factors[route] = _ReadyConvReplayFactor(
                    pool=record.pool,
                    ref=updated,
                    ready_event=None,
                )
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
        retained_event = None if event is None or event.query() else event
        ready = _ReadyConvReplayFactor(
            pool=record.pool,
            ref=ref,
            ready_event=retained_event,
        )
        self._factors[route] = ready
        return ready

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
            if record.pool.memory_report().reader_refs:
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
        """Drop idle ConvReplay objects when the backing prefix cache is flushed.

        A cache flush removes radix-owned Full-KV dependencies.  Leaving READY
        Factor or materialized-State views alive would let natural routing bind a
        producer request to an endpoint whose Full-KV coverage no longer exists.
        """
        if self._pending_graph_installs:
            raise RuntimeError("cannot flush during a pending ConvReplay install")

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
        self._state_ready_events.clear()
        self._state_replica_refs.clear()
        self._materialized_entries_by_route.clear()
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

    def maybe_prewarm_canonical_restore_graphs(self) -> bool:
        """Prewarm the bounded restore contract during server startup."""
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
            payload = pool.gather(record.ref)
            library = self._restore_library(pool)
            if library is None:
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
            else:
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
            self._factors[route] = _ReadyConvReplayFactor(
                pool=pool,
                ref=updated,
                ready_event=record.ready_event if not materialize else None,
            )
            return destination, endpoint_conv
        except Exception:
            pool.fail_restore(restoring, retain=True)
            raise
        finally:
            pool.release_reader(restoring)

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
        cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
        temporal, conv = state
        target = torch.tensor(
            [0, int(slot.item())], dtype=torch.long, device=slot.device
        )
        broadcast_state_to_slots(cache.temporal, temporal, target)
        broadcast_state_to_slots(cache.conv[0], conv, target)
        torch.cuda.synchronize(device=cache.temporal.device)
        self._staging_warmed = True

    def restore(self, forward_batch) -> None:
        if not getattr(forward_batch, "convreplay_restore_endpoints", None):
            return
        with profile_range("deferix.restore"):
            self._restore_impl(forward_batch)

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
        cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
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
        slot_values = slots.tolist()
        targets_by_route = {
            route_key: torch.tensor(
                [slot_values[row] for row in rows],
                dtype=torch.long,
                device=slots.device,
            )
            for route_key, rows in rows_by_route.items()
        }

        profile = getattr(forward_batch, "convreplay_profile_restore", False)
        cpu_started = time.perf_counter() if profile else None
        gpu_started = torch.cuda.Event(enable_timing=True) if profile else None
        gpu_finished = torch.cuda.Event(enable_timing=True) if profile else None
        if gpu_started is not None:
            gpu_started.record()

        for route, rows in rows_by_route.items():
            group, endpoint = route
            self._touch_group(group)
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
                    for row in rows:
                        self.materialized_state_pool.restore(
                            state_ref,
                            active_slot=slot_values[row],
                        )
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
            target_slots = targets_by_route[route]
            count = len(rows)
            with profile_range("deferix.state_broadcast"):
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
        if self._restore_graph_library is not None:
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

        groups = getattr(forward_batch, "convreplay_capture_groups", None) or [group]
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

        cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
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
            self._retire_factor_family(
                pool=self.shared_factor_pool,
                group=group,
                source=source,
                stop=stop,
            )

            ref = None
            while True:
                try:
                    ref = self.shared_factor_pool.reserve(descriptor)
                    break
                except ValueError:
                    break
                except RuntimeError:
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
            published_endpoints = tuple(
                dict.fromkeys((*requested_endpoints, stop))
            )
            pending = _PendingConvReplayGraphInstall(
                group=group,
                source=source,
                stop=stop,
                endpoints=published_endpoints,
                materialize_endpoints=requested_endpoints,
                ref=ref,
                profile_cpu_started=profile_cpu_started,
                profile_gpu_started=profile_gpu_started,
                state=state,
                scatter_graph=scatter_graph,
            )
            self._pending_graph_installs.append(pending)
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
        self._capture_matched_prefix_state(forward_batch)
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
            cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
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
            cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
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
        cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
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
        cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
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
        if valid is None or groups is None:
            return
        used = getattr(forward_batch, "convreplay_state_capture_queue_used", None)
        if used == 0 or (used is None and not bool(valid.any())):
            return
        boundaries = forward_batch.convreplay_state_capture_queue_boundary.tolist()
        destinations = (
            forward_batch.convreplay_state_capture_queue_dst_slot.tolist()
        )
        if not (len(groups) == len(valid) == len(boundaries) == len(destinations)):
            raise RuntimeError("ConvReplay flattened State queue is not aligned")
        cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
        captured = 0
        for group, boundary, slot, is_valid in zip(
            groups, boundaries, destinations, valid.tolist()
        ):
            if not is_valid:
                continue
            group = str(group)
            boundary = int(boundary)
            route = self._route_key(group, boundary)
            if route in self._states and route in self._state_replica_refs:
                self._matched_state_duplicate_count += 1
                continue
            state_ref = self.materialized_state_pool.capture_from(
                temporal=cache.temporal,
                conv=cache.conv,
                source_slot=int(slot),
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
            self._register_factor_endpoints(
                pool=pool,
                parent=pending.ref,
                group=pending.group,
                endpoints=pending.endpoints,
                ready_event=ready_event,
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
                pool.release_cache(pending.ref)
            state.reset()
