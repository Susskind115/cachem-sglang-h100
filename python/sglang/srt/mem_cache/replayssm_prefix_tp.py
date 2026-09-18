"""TP control-plane agreement without sharing rank-local physical addresses."""

from __future__ import annotations

import hashlib
import json
import os
import time
from collections import OrderedDict
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from functools import lru_cache
from sglang.srt.utils.nvtx_utils import scheduler_nvtx_method

_PRIMITIVE_TYPES = (int, float, bool, str)


class _LayoutCanonicalCache:
    def __init__(self, capacity=32):
        from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMDesiredLayout

        self.layout_type = ReplaySSMDesiredLayout
        self.capacity = capacity
        self.entries = OrderedDict()
        self.hits = 0
        self.misses = 0

    def convert(self, layout):
        key = id(layout)
        entry = self.entries.get(key)
        if entry is not None and entry[0] is layout:
            self.entries.move_to_end(key)
            self.hits += 1
            return entry[1]
        result = _canonical(layout)
        # Retain the immutable object so a recycled id cannot hit an old entry.
        self.entries[key] = (layout, result)
        self.misses += 1
        while len(self.entries) > self.capacity:
            self.entries.popitem(last=False)
        return result


@lru_cache(maxsize=4096)
def _float_json_matches(value):
    import orjson

    return json.dumps(value).encode() == orjson.dumps(value)


class _FastJSONGuard:
    def __init__(self):
        self.safe = True

    def observe(self, value):
        if not self.safe:
            return
        if type(value) is str:
            self.safe = value.isascii() and "\x7f" not in value
        elif type(value) is float:
            self.safe = _float_json_matches(value)
        elif value is not None and type(value) not in _PRIMITIVE_TYPES:
            self.safe = False

    def field_name(self, name):
        self.observe(name)
        return name


def _canonical(value, layout_cache=None, _json_guard=None):
    if value is None or type(value) in _PRIMITIVE_TYPES:
        if _json_guard is not None:
            _json_guard.observe(value)
        return value
    if is_dataclass(value):
        if layout_cache is not None and isinstance(value, layout_cache.layout_type):
            if _json_guard is not None:
                _json_guard.safe = False
            return layout_cache.convert(value)
        return {
            (_json_guard.field_name(item.name) if _json_guard is not None else item.name):
                _canonical(getattr(value, item.name), layout_cache, _json_guard)
            for item in fields(value)
            if item.name != "tp_rank"
        }
    if isinstance(value, Enum):
        if _json_guard is not None:
            _json_guard.observe(value.value)
        return value.value
    if isinstance(value, Mapping):
        return sorted(
            [(_canonical(key, layout_cache, _json_guard), _canonical(item, layout_cache, _json_guard)) for key, item in value.items()],
            key=lambda item: json.dumps(item[0], sort_keys=True),
        )
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item, layout_cache, _json_guard) for item in value), key=repr)
    if isinstance(value, (tuple, list)):
        # Token prefixes dominate snapshots; their leaves need no structural dispatch.
        if value and type(value[0]) is int and all(type(item) is int for item in value):
            return list(value)
        return [_canonical(item, layout_cache, _json_guard) for item in value]
    if _json_guard is not None:
        _json_guard.safe = False
    return value


def _canonical_json_bytes(value, *, fast=False):
    guard = _FastJSONGuard() if fast else None
    converted = _canonical(value, _json_guard=guard)
    if guard is not None and guard.safe:
        import orjson

        try:
            return orjson.dumps(converted, option=orjson.OPT_SORT_KEYS)
        except (TypeError, OverflowError):
            pass
    return json.dumps(converted, sort_keys=True, separators=(",", ":")).encode()


class ReplaySSMTPControl:
    """Use only at SPMD scheduler boundaries, never in rank-local inspection."""

    def __init__(self, cpu_group, leader_rank: int):
        import torch
        import torch.distributed as dist

        self.group = cpu_group
        self.leader_rank = leader_rank
        self.is_leader = dist.get_rank() == leader_rank
        self.size = dist.get_world_size(cpu_group)
        self.sequence = 0
        self.agreements = 0
        self.collective_ms = 0.0
        self.hash_ms = 0.0
        self._layout_canonical_cache = (
            _LayoutCanonicalCache()
            if os.environ.get("SGLANG_REPLAYSSM_TP_LAYOUT_CACHE") == "1"
            else None
        )
        self._digest = torch.empty(32, dtype=torch.uint8)
        self._peer_digests = [torch.empty_like(self._digest) for _ in range(self.size)]
        self._result_ready = torch.zeros(1, dtype=torch.int32)

    @scheduler_nvtx_method("deferix.tp_broadcast_object")
    def broadcast(self, tag, value=None):
        import torch.distributed as dist

        message = [(self.sequence, tag, value) if self.is_leader else None]
        started = time.perf_counter()
        dist.broadcast_object_list(message, src=self.leader_rank, group=self.group)
        self.collective_ms += (time.perf_counter() - started) * 1000
        sequence, received_tag, result = message[0]
        if (sequence, received_tag) != (self.sequence, tag):
            raise RuntimeError(
                f"ReplaySSM TP control order mismatch: {tag}/{received_tag}"
            )
        self.sequence += 1
        return result

    @scheduler_nvtx_method("deferix.tp_agree")
    def agree(self, tag, value):
        import torch
        import torch.distributed as dist

        started = time.perf_counter()
        payload = _canonical_json_bytes(value, fast=(tag == "milp_snapshot" and os.environ.get("SGLANG_REPLAYSSM_TP_FAST_JSON") == "1"))
        digest = hashlib.sha256(f"{self.sequence}:{tag}:".encode() + payload).digest()
        self.hash_ms += (time.perf_counter() - started) * 1000
        self._digest.copy_(torch.tensor(list(digest), dtype=torch.uint8))
        started = time.perf_counter()
        dist.all_gather(self._peer_digests, self._digest, group=self.group)
        self.collective_ms += (time.perf_counter() - started) * 1000
        self.sequence += 1
        if any(not torch.equal(item, self._digest) for item in self._peer_digests):
            raise RuntimeError(f"ReplaySSM TP logical disagreement at {tag}")
        self.agreements += 1

    @scheduler_nvtx_method("deferix.tp_fingerprint")
    def fingerprint(self, value):
        started = time.perf_counter()
        payload = json.dumps(
            _canonical(value, getattr(self, "_layout_canonical_cache", None)),
            sort_keys=True, separators=(",", ":"),
        )
        digest = hashlib.sha256(payload.encode()).hexdigest()
        self.hash_ms += (time.perf_counter() - started) * 1000
        return digest

    @scheduler_nvtx_method("deferix.tp_has_result")
    def has_result(self, ready):
        import torch.distributed as dist

        self._result_ready.fill_(int(ready))
        started = time.perf_counter()
        dist.broadcast(self._result_ready, src=self.leader_rank, group=self.group)
        self.collective_ms += (time.perf_counter() - started) * 1000
        return bool(self._result_ready.item())

    def on_leader(self, tag, operation):
        message = None
        if self.is_leader:
            try:
                message = True, operation()
            except Exception as error:  # noqa: BLE001 - Peers must receive every leader failure.
                message = False, f"{type(error).__name__}: {error}"
        success, result = self.broadcast(tag, message)
        if not success:
            raise RuntimeError(f"ReplaySSM TP coordinator failed at {tag}: {result}")
        return result

    def worker(self, config):
        return _CoordinatedMILPWorker(self, config)


class _CoordinatedMILPWorker:
    def __init__(self, control, config):
        from sglang.srt.mem_cache.replayssm_prefix_milp_worker import (
            ReplaySSMMILPWorkerClient,
        )

        self.control = control
        self.local = ReplaySSMMILPWorkerClient(config) if control.is_leader else None
        self.last_state = {}
        self._preparation_requests = {}
        self._preparation_sequence = 0

    def start(self):
        self.control.on_leader("milp_start", lambda: self.local.start())

    def submit(self, snapshot):
        self.control.agree("milp_snapshot", snapshot)
        self.control.on_leader("milp_submit", lambda: self.local.submit(snapshot))

    def submit_preparation(self, request):
        if not request.request_id:
            request = replace(request, request_id=self._preparation_sequence + 1)
        self._preparation_sequence = max(self._preparation_sequence, request.request_id)
        self._preparation_requests[request.request_id] = request
        while len(self._preparation_requests) > 64:
            self._preparation_requests.pop(next(iter(self._preparation_requests)))
        self.control.agree("milp_preparation", request)
        self.control.on_leader("milp_prepare_submit", lambda: self.local.submit_preparation(request))

    def poll(self):
        pending = None
        if self.local is not None:
            try:
                pending = self.local.poll(compact_preparations=True)
            except Exception as error:  # noqa: BLE001 - Broadcast the failure before another collective.
                pending = error
        if not self.control.has_result(bool(pending)):
            return ()

        def completed():
            if isinstance(pending, Exception):
                raise pending
            return pending, self.local.internal_state()

        results, self.last_state = self.control.on_leader("milp_result", completed)
        from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
            ReplaySSMMILPPreparedMessage, unpack_prepared_result,
        )
        expanded = []
        for result in results:
            if isinstance(result, ReplaySSMMILPPreparedMessage):
                request = self._preparation_requests.pop(result.request_id, None)
                if request is not None:
                    expanded.append(unpack_prepared_result(result, request))
            else:
                expanded.append(result)
        return tuple(expanded)

    def invalidate_pending(self):
        self._preparation_requests.clear()
        if self.local is not None:
            self.local.invalidate_pending()

    def suspend(self):
        if self.local is not None:
            self.local.suspend()

    def resume(self):
        if self.local is not None:
            self.local.resume()

    def shutdown(self):
        self._preparation_requests.clear()
        if self.local is not None:
            self.local.shutdown()

    def internal_state(self):
        return {**self.last_state, "tp_worker_owner": self.control.is_leader}


@scheduler_nvtx_method("deferix.validate_forward_plan")
def validate_forward_plan(control, forward_batch):
    """Fail on divergent recovery before either rank enters model collectives."""
    restores = []
    for request in forward_batch.replayssm_prefix_restore_requests or ():
        program = request.execution.program
        restores.append(
            (
                program.target,
                tuple(
                    (step.mode, step.start, step.end, step.tier)
                    for step in program.steps
                ),
                request.attention_prefix_length,
                request.mixed_extend_start_length,
                request.selected_recovery,
                request.forward_state_capture,
            )
        )
    track_mask = getattr(forward_batch, "mamba_track_mask", None)
    tracking = ()
    if track_mask is not None:
        mask = tuple(track_mask.tolist())
        if any(mask):
            tracking = mask, tuple(forward_batch.mamba_track_seqlens.tolist())
    control.agree(
        "forward_plan",
        (
            forward_batch.forward_mode,
            forward_batch.extend_seq_lens_cpu,
            forward_batch.extend_prefix_lens_cpu,
            restores,
            tracking,
            getattr(forward_batch, "mamba_factor_capture_tokens", None),
            getattr(forward_batch, "mamba_factor_capture_update_state", False),
        ),
    )
