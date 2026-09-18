"""Runtime glue for ConvReplay smoke and endpoint State staging."""

from __future__ import annotations

import logging
import time
from collections import defaultdict
from dataclasses import dataclass

import torch
from sglang.srt.mem_cache.replayssm_convreplay_capture import (
    ReplaySSMConvReplayLiveCaptureSession,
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
from sglang.srt.mem_cache.replayssm_convreplay_staging import (
    broadcast_state_to_slots,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.mem_cache.replayssm_prefix_runtime import (
    ReplaySSMCompatibilityKey,
    ReplaySSMPrefixStateBinding,
)
from sglang.srt.model_executor.gdn_convreplay_restore_graph import (
    ReplaySSMConvReplayRestoreGraphLibrary,
    run_grouped_convreplay_restore,
)

logger = logging.getLogger(__name__)


@dataclass
class _PendingConvReplayGraphInstall:
    source: int
    stop: int
    endpoints: tuple[int, ...]
    materialize_endpoints: tuple[int, ...]
    ref: ReplaySSMConvReplayFactorRef
    profile_cpu_started: float | None
    profile_gpu_started: torch.cuda.Event | None


@dataclass
class _ReadyConvReplayFactor:
    pool: ReplaySSMConvReplayPhysicalFactorPool
    ref: ReplaySSMConvReplayFactorRef
    ready_event: torch.cuda.Event | None


class ReplaySSMConvReplayRuntimeManager:
    """Stage materialized endpoint States into active per-request slots."""

    def __init__(self, model_runner) -> None:
        self.model_runner = model_runner
        self._states: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}
        self._state_ready_events: dict[int, torch.cuda.Event] = {}
        self._factors: dict[int, _ReadyConvReplayFactor] = {}
        self.capture_count = 0
        self.restore_count = 0
        self.restored_requests = 0
        self._staging_warmed = False
        self.shared_factor_pool = None
        self.install_graph_state = None
        self._pending_graph_install = None
        self._install_conv_weights = None
        self._install_conv_bias = None
        self._grouped_conv_weights = None
        self._grouped_conv_bias = None
        self._install_scatter_graph = None
        self._restore_graph_library = None
        self._restore_graph_library_init_ms = 0.0
        server_args = getattr(model_runner, "server_args", None)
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
            self.shared_factor_pool = ReplaySSMConvReplayPhysicalFactorPool(
                page_capacity=int(server_args.convreplay_factor_pool_pages),
                spec=spec,
                device=cache.temporal.device,
            )
            self.install_graph_state = (
                ReplaySSMConvReplayInstallGraphState.allocate(
                    spec=spec,
                    max_tokens=int(server_args.convreplay_install_max_tokens),
                    device=cache.temporal.device,
                )
            )
            scatter_started = time.perf_counter()
            if cache.temporal.is_cuda:
                self._install_scatter_graph = capture_staging_scatter_graph(
                    state=self.install_graph_state,
                    pool=self.shared_factor_pool,
                )
            logger.info(
                "Initialized ConvReplay install Graph storage pages=%d "
                "pool_bytes=%d staging_bytes=%d metadata_bytes=%d "
                "scatter_graph_build_ms=%.3f",
                self.shared_factor_pool.page_capacity,
                self.shared_factor_pool.capacity_bytes,
                self.install_graph_state.staging_bytes,
                self.install_graph_state.metadata_bytes,
                (
                    (time.perf_counter() - scatter_started) * 1000
                    if self._install_scatter_graph is not None
                    else 0.0
                ),
            )

    def record_install_layer_weights(
        self,
        *,
        layer_index: int,
        conv_weights: torch.Tensor,
        conv_bias: torch.Tensor | None,
    ) -> None:
        state = self.install_graph_state
        if state is None or not state.prepared:
            return
        if self._install_conv_weights is None:
            self._install_conv_weights = [None] * state.spec.layers
            self._install_conv_bias = [None] * state.spec.layers
        existing = self._install_conv_weights[layer_index]
        if existing is not None and existing.data_ptr() != conv_weights.data_ptr():
            raise RuntimeError("ConvReplay install convolution weights changed")
        self._install_conv_weights[layer_index] = conv_weights
        self._install_conv_bias[layer_index] = conv_bias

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

    def _wait_state_ready(self, endpoint: int) -> None:
        event = self._state_ready_events.get(endpoint)
        if event is None:
            return
        state = self._states.get(endpoint)
        if state is None:
            raise KeyError(f"ConvReplay State {endpoint} disappeared before READY")
        torch.cuda.current_stream(device=state[0].device).wait_event(event)
        if event.query():
            del self._state_ready_events[endpoint]
            record = self._factors.get(endpoint)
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
                self._factors[endpoint] = _ReadyConvReplayFactor(
                    pool=record.pool,
                    ref=updated,
                    ready_event=None,
                )
                logger.info("ConvReplay State READY endpoint=%d", endpoint)

    def _ensure_factor_ready(
        self,
        endpoint: int,
        record: _ReadyConvReplayFactor,
    ) -> _ReadyConvReplayFactor:
        event = record.ready_event
        if event is not None:
            torch.cuda.current_stream(device=record.pool.device).wait_event(event)
        ref = record.ref
        if ref.lifecycle == ReplaySSMConvReplayLifecycle.CAPTURED:
            ref = record.pool.mark_ready(ref)
            logger.info(
                "ConvReplay Factor READY endpoint=%d generation=%d",
                endpoint,
                ref.pages[0].generation,
            )
        if ref.lifecycle not in (
            ReplaySSMConvReplayLifecycle.READY,
            ReplaySSMConvReplayLifecycle.STATE_READY,
        ):
            raise RuntimeError(
                f"ConvReplay endpoint {endpoint} is not consumable from "
                f"{ref.lifecycle.value}"
            )
        retained_event = None if event is None or event.query() else event
        ready = _ReadyConvReplayFactor(
            pool=record.pool,
            ref=ref,
            ready_event=retained_event,
        )
        self._factors[endpoint] = ready
        return ready

    def _retire_factor_family(
        self,
        *,
        pool: ReplaySSMConvReplayPhysicalFactorPool,
        source: int,
        stop: int,
    ) -> bool:
        parent = self._factors.get(stop)
        if (
            parent is None
            or parent.pool is not pool
            or parent.ref.source.token_length != source
            or parent.ref.stop.token_length != stop
        ):
            return False
        family_pages = set(parent.ref.pages)
        endpoints = [
            endpoint
            for endpoint, record in self._factors.items()
            if record.pool is pool
            and record.ref.source == parent.ref.source
            and set(record.ref.pages).issubset(family_pages)
        ]
        for endpoint in sorted(
            endpoints,
            key=lambda item: len(self._factors[item].ref.pages),
        ):
            record = self._factors.pop(endpoint)
            if record.ready_event is not None:
                torch.cuda.current_stream(device=pool.device).wait_event(
                    record.ready_event
                )
            if pool.is_live(record.ref):
                pool.retire(record.ref)
        logger.info(
            "Retired replaceable ConvReplay Factor family source=%d stop=%d "
            "endpoints=%s",
            source,
            stop,
            tuple(sorted(endpoints)),
        )
        return True

    def _register_factor_endpoints(
        self,
        *,
        pool: ReplaySSMConvReplayPhysicalFactorPool,
        parent: ReplaySSMConvReplayFactorRef,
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
                        f"state-{endpoint}",
                        endpoint,
                    ),
                )
            )
            old = self._factors.get(endpoint)
            if old is not None and old.pool.is_live(old.ref):
                old.pool.retire(old.ref)
            self._factors[endpoint] = _ReadyConvReplayFactor(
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
        lengths = tuple(dict.fromkeys(endpoint - source for endpoint in endpoints))
        capture_before = library.total_capture_ms
        library.warm(lengths)
        logger.info(
            "ConvReplay Restore Graph prewarmed lengths=%s graph_lengths=%s "
            "new_capture_ms=%.3f total_capture_ms=%.3f",
            lengths,
            library.captured_lengths,
            library.total_capture_ms - capture_before,
            library.total_capture_ms,
        )

    def _restore_factor_state(
        self,
        endpoint: int,
        *,
        materialize: bool,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        record = self._factors.get(endpoint)
        if record is None:
            raise KeyError(f"ConvReplay endpoint {endpoint} is not READY")
        record = self._ensure_factor_ready(endpoint, record)
        source = record.ref.source.token_length
        self._wait_state_ready(source)
        source_state = self._states.get(source)
        if source_state is None:
            raise KeyError(f"ConvReplay source State {source} is not captured")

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
                self._states[endpoint] = (persistent_state, persistent_conv)
                binding = ReplaySSMPrefixStateBinding(
                    node=restoring.stop,
                    compatibility=self._compatibility(),
                )
                if persistent_state.is_cuda:
                    ready_event = torch.cuda.Event()
                    ready_event.record()
                    self._state_ready_events[endpoint] = ready_event
                    updated = pool.begin_materialization(
                        restoring,
                        state_binding=binding,
                        state_ref=endpoint,
                    )
                else:
                    updated = pool.finish_materialization(
                        restoring,
                        state_binding=binding,
                        state_ref=endpoint,
                    )
            else:
                updated = pool.finish_restore(restoring)
            self._factors[endpoint] = _ReadyConvReplayFactor(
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
        endpoints = forward_batch.convreplay_restore_endpoints
        if not endpoints:
            return
        if len(endpoints) != forward_batch.batch_size:
            raise RuntimeError(
                "ConvReplay restore endpoints must match the forward batch"
            )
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
        rows_by_endpoint = defaultdict(list)
        for row, endpoint in enumerate(endpoints):
            rows_by_endpoint[int(endpoint)].append(row)
        slot_values = slots.tolist()
        targets_by_endpoint = {
            endpoint: torch.tensor(
                [slot_values[row] for row in rows],
                dtype=torch.long,
                device=slots.device,
            )
            for endpoint, rows in rows_by_endpoint.items()
        }

        profile = getattr(forward_batch, "convreplay_profile_restore", False)
        cpu_started = time.perf_counter() if profile else None
        gpu_started = torch.cuda.Event(enable_timing=True) if profile else None
        gpu_finished = torch.cuda.Event(enable_timing=True) if profile else None
        if gpu_started is not None:
            gpu_started.record()

        for endpoint, rows in rows_by_endpoint.items():
            state = self._states.get(int(endpoint))
            if state is None:
                state = self._restore_factor_state(int(endpoint), materialize=False)
            else:
                self._wait_state_ready(int(endpoint))
            temporal, conv = state
            target_slots = targets_by_endpoint[endpoint]
            count = len(rows)
            broadcast_state_to_slots(cache.temporal, temporal, target_slots)
            broadcast_state_to_slots(cache.conv[0], conv, target_slots)
            self.restore_count += count
            self.restored_requests += count
        if gpu_finished is not None:
            gpu_finished.record()
            gpu_finished.synchronize()
            logger.info(
                "ConvReplay restore profile batch=%d endpoints=%d gpu_ms=%.6f "
                "cpu_wall_ms=%.6f temporal_stride=%s conv_stride=%s",
                forward_batch.batch_size,
                len(rows_by_endpoint),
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

    def begin_capture(self, forward_batch) -> None:
        source = forward_batch.convreplay_capture_source
        stop = forward_batch.convreplay_capture_stop
        if source is None or stop is None:
            return
        if forward_batch.batch_size != 1:
            raise RuntimeError("ConvReplay span capture requires one request")
        profile = getattr(forward_batch, "convreplay_profile_capture", False)
        profile_cpu_started = time.perf_counter() if profile else None
        profile_gpu_started = (
            torch.cuda.Event(enable_timing=True) if profile else None
        )
        if profile_gpu_started is not None:
            profile_gpu_started.record()
        cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
        layers, _slots, heads, head_dim, _k = cache.temporal.shape
        conv_dim, window = cache.conv[0].shape[-2:]
        span = int(stop) - int(source)
        if span <= 0:
            raise ValueError("ConvReplay capture stop must follow its source")
        spec = ReplaySSMConvReplayTensorSpec(
            layers=int(layers),
            conv_dim=int(conv_dim),
            heads_v=int(heads),
            head_dim=int(head_dim),
            conv_window=int(window),
            beta_dtype=torch.float32,
        )
        pool = ReplaySSMConvReplayPhysicalFactorPool(
            page_capacity=(span + spec.page_tokens - 1) // spec.page_tokens,
            spec=spec,
            device=cache.temporal.device,
        )
        namespace = f"convreplay-runtime-tp{self.model_runner.server_args.tp_size}"
        descriptor = ReplaySSMConvReplayFactorDescriptor(
            source=ReplaySSMLogicalNodeId(namespace, f"state-{source}", int(source)),
            stop=ReplaySSMLogicalNodeId(namespace, f"state-{stop}", int(stop)),
        )
        if (
            self.install_graph_state is not None
            and span <= self.install_graph_state.max_tokens
            and source in self._states
            and self._pending_graph_install is None
        ):
            self._retire_factor_family(
                pool=self.shared_factor_pool,
                source=int(source),
                stop=int(stop),
            )
            try:
                ref = self.shared_factor_pool.reserve(descriptor)
            except (RuntimeError, ValueError):
                ref = None
            if ref is not None:
                slots = [
                    self.shared_factor_pool.page_slot(page) for page in ref.pages
                ]
                self.install_graph_state.prepare(
                    valid_tokens=span,
                    destination_slots=slots,
                    generation=ref.pages[0].generation,
                    source_state_slot=0,
                )
                requested_endpoints = tuple(
                    int(endpoint)
                    for endpoint in (
                        forward_batch.convreplay_capture_endpoints or ()
                    )
                )
                endpoints = tuple(dict.fromkeys((*requested_endpoints, int(stop))))
                self._pending_graph_install = _PendingConvReplayGraphInstall(
                    source=int(source),
                    stop=int(stop),
                    endpoints=endpoints,
                    materialize_endpoints=requested_endpoints,
                    ref=ref,
                    profile_cpu_started=profile_cpu_started,
                    profile_gpu_started=profile_gpu_started,
                )
                logger.info(
                    "ConvReplay span capture begin source=%d stop=%d "
                    "session=False install_path=bcg_eager_seam",
                    source,
                    stop,
                )
                return
        forward_batch.convreplay_capture_session = (
            ReplaySSMConvReplayLiveCaptureSession(
                pool=pool,
                descriptor=descriptor,
            )
        )
        forward_batch.convreplay_capture_session.profile_cpu_started = (
            profile_cpu_started
        )
        forward_batch.convreplay_capture_session.profile_gpu_started = (
            profile_gpu_started
        )
        logger.info(
            "ConvReplay span capture begin source=%d stop=%d session=%s",
            source,
            stop,
            forward_batch.convreplay_capture_session is not None,
        )

    def capture(self, forward_batch) -> None:
        pending = self._pending_graph_install
        if pending is not None:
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
            ref = session.finish()
            if source not in self._states:
                raise KeyError(f"ConvReplay source State {source} is not captured")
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
            self._register_factor_endpoints(
                pool=session.pool,
                parent=ref,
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
                self._restore_factor_state(endpoint, materialize=True)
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

        compare_endpoint = forward_batch.convreplay_compare_endpoint
        if compare_endpoint is not None:
            if forward_batch.batch_size != 1:
                raise RuntimeError("ConvReplay comparison requires one request")
            compare_endpoint = int(compare_endpoint)
            materialized = self._states.get(compare_endpoint)
            if materialized is None:
                raise KeyError(
                    f"ConvReplay endpoint {compare_endpoint} is not materialized"
                )
            self._wait_state_ready(compare_endpoint)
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
            raise RuntimeError("ConvReplay capture currently requires one request")
        slots = self._capture_slots(forward_batch)
        cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
        endpoint = int(endpoint)
        self._states[endpoint] = (
            cache.temporal[:, slots[0]].detach().clone(),
            cache.conv[0][:, slots[0]].detach().clone(),
        )
        if cache.temporal.is_cuda:
            ready_event = torch.cuda.Event()
            ready_event.record()
            self._state_ready_events[endpoint] = ready_event
        self._warm_staging(slots[0], self._states[endpoint])
        self.capture_count += 1
        logger.info(
            "ConvReplay captured endpoint=%d slot=%d states=%d",
            endpoint,
            int(slots[0]),
            len(self._states),
        )

    def _finish_graph_install(
        self,
        forward_batch,
        pending: _PendingConvReplayGraphInstall,
    ) -> None:
        state = self.install_graph_state
        pool = self.shared_factor_pool
        if state is None or pool is None:
            raise RuntimeError("ConvReplay Graph install storage is unavailable")
        if (
            int(forward_batch.convreplay_capture_source) != pending.source
            or int(forward_batch.convreplay_capture_stop) != pending.stop
        ):
            raise RuntimeError("ConvReplay pending Graph install does not match batch")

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
            if self._install_scatter_graph is None:
                install_staging_to_pool(state=state, pool=pool, ref=pending.ref)
            else:
                self._install_scatter_graph.replay()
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
                endpoints=pending.endpoints,
                ready_event=ready_event,
            )
            for endpoint in pending.materialize_endpoints:
                self._restore_factor_state(endpoint, materialize=True)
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
        finally:
            if not installed and pool.is_live(pending.ref):
                pool.release_cache(pending.ref)
            state.reset()
            self._pending_graph_install = None
