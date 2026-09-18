"""Runtime glue for ConvReplay smoke and endpoint State staging."""

from __future__ import annotations

import logging

import torch

from sglang.srt.mem_cache.replayssm_convreplay_capture import (
    ReplaySSMConvReplayLiveCaptureSession,
)
from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayFactorDescriptor,
    ReplaySSMConvReplayPhysicalFactorPool,
    ReplaySSMConvReplayTensorSpec,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId


logger = logging.getLogger(__name__)


class ReplaySSMConvReplayRuntimeManager:
    """Stage materialized endpoint States into active per-request slots."""

    def __init__(self, model_runner) -> None:
        self.model_runner = model_runner
        self._states: dict[int, tuple[torch.Tensor, tuple[torch.Tensor, ...]]] = {}
        self.capture_count = 0
        self.restore_count = 0
        self.restored_requests = 0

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
        for row, endpoint in enumerate(endpoints):
            state = self._states.get(int(endpoint))
            if state is None:
                raise KeyError(f"ConvReplay endpoint {endpoint} is not captured")
            temporal, conv = state
            cache.temporal[:, slots[row]].copy_(temporal)
            for layer, captured_conv in enumerate(conv):
                cache.conv[0][layer, slots[row]].copy_(captured_conv)
            self.restore_count += 1
            self.restored_requests += 1

    def begin_capture(self, forward_batch) -> None:
        source = forward_batch.convreplay_capture_source
        stop = forward_batch.convreplay_capture_stop
        if source is None or stop is None:
            return
        if forward_batch.batch_size != 1:
            raise RuntimeError("ConvReplay span capture requires one request")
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
        forward_batch.convreplay_capture_session = (
            ReplaySSMConvReplayLiveCaptureSession(
                pool=pool,
                descriptor=descriptor,
            )
        )
        logger.info(
            "ConvReplay span capture begin source=%d stop=%d session=%s",
            source,
            stop,
            forward_batch.convreplay_capture_session is not None,
        )

    def capture(self, forward_batch) -> None:
        session = forward_batch.convreplay_capture_session
        if session is not None:
            cache = self.model_runner.req_to_token_pool.mamba_pool.mamba_cache
            source = int(forward_batch.convreplay_capture_source)
            stop = int(forward_batch.convreplay_capture_stop)
            ref = session.finish()
            source_state = self._states.get(source)
            if source_state is None:
                raise KeyError(
                    f"ConvReplay source State {source} is not captured"
                )

            # Smoke-only dependency bridge to the production-kernel grouped
            # restore benchmark. A production integration should move this
            # executor into sglang.srt before the paper-facing claim.
            from benchmark_tp4_armc_grouped_restore import run_grouped

            endpoints = forward_batch.convreplay_capture_endpoints or [stop]
            for endpoint in endpoints:
                endpoint = int(endpoint)
                token_length = endpoint - source
                if token_length <= 0 or token_length > ref.token_length:
                    raise ValueError(
                        "ConvReplay requested endpoint is outside the captured span"
                    )
                payload = session.pool.gather(ref, token_length=token_length)
                destination = torch.empty_like(source_state[0])
                run_grouped(
                    source_state[0],
                    destination,
                    payload.conv_inputs,
                    payload.base_conv,
                    payload.factor_g,
                    payload.factor_beta,
                    session.conv_weights,
                    session.conv_bias,
                    16,
                    "production",
                )
                endpoint_conv = payload.conv_inputs[
                    :, :, -session.pool.spec.conv_window :
                ]
                self._states[endpoint] = (
                    destination,
                    tuple(
                        endpoint_conv[layer].clone()
                        for layer in range(endpoint_conv.shape[0])
                    ),
                )
                logger.info(
                    "ConvReplay restored arbitrary endpoint=%d from source=%d",
                    endpoint,
                    source,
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
            materialized_conv = torch.stack(materialized[1])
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
            tuple(
                cache.conv[0][layer, slots[0]].detach().clone()
                for layer in range(cache.temporal.shape[0])
            ),
        )
        self.capture_count += 1
        logger.info(
            "ConvReplay captured endpoint=%d slot=%d states=%d",
            endpoint,
            int(slots[0]),
            len(self._states),
        )
