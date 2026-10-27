"""Hash-compatible prepare using request-scoped native match information.

Only ordinary text Req inputs are borrowed for provenance. Their origin range
must not be rewritten in place between native matching and prefill publication.
Unknown request types retain the old content comparisons. Hashing always reads
a private array slice also used to produce the retained immutable tuple.
"""

from array import array
import time

import torch
from sglang.srt.mem_cache.full_factor.full_factor_cache import Record
from sglang.srt.mem_cache.full_factor.full_factor_paged_cache import PagedTokenSpan
from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode
from sglang.srt.mem_cache.replayssm_convreplay_factor import ReplaySSMConvReplayFactorDescriptor
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import ConvReplayCapacityError
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId

from sglang.srt.mem_cache.full_factor.native_information_identity import canonical_buffer_identity


class NativeInformationPrepareMixin:
    @staticmethod
    def _information_standard_input(req, *, allow_output=False):
        from sglang.srt.managers.schedule_batch import Req

        tokens = req.origin_input_ids
        return (type(req) is Req and type(tokens) is array and tokens.typecode == "q"
                and (allow_output or not req.output_ids) and req.session is None
                and getattr(req, "multimodal_inputs", None) is None
                and req.input_embeds is None and not req.is_dllm())

    def observe_match(self, tree, req, result):
        if "lease" not in self.information_features:
            return False
        lease = self.leases.get(req.rid)
        if lease is None:
            return False
        lease._information_match = None
        if not self._information_standard_input(req):
            self.information_stats["match_unknown_input"] += 1
            return False
        custom = req.sampling_params.custom_params or {}
        prefix = len(req.prefix_indices)
        record = self.records.get(lease.group)
        if (not result.convreplay_restore_accepted or prefix <= 0
                or req.prefix_indices is not result.device_indices
                or req.last_node != result.last_device_node
                or custom.get("convreplay_restore_group") != lease.group
                or custom.get("convreplay_restore_endpoint") != prefix
                or prefix != len(lease.slots) or prefix > len(req.origin_input_ids)
                or lease.tree is not tree or lease._extra_key != req.extra_key
                or record is None or record.node_id != result.last_device_node
                or tree.tree_core.node_by_id(result.last_device_node) is not record.node
                or not self._information_parent_live(lease, prefix)):
            self.information_stats["match_unbound"] += 1
            return False
        lease._information_match = (req, req.rid, req.origin_input_ids,
                                    req.extra_key, prefix, lease.ref)
        self.information_stats["matched_leases"] += 1
        return True

    def _information_parent_live(self, parent, prefix):
        return (parent.readers > 0 and prefix <= len(parent.slots)
                and parent.ref.source.token_length == 0
                and prefix <= parent.ref.stop.token_length
                and self.pool.is_live(parent.ref))

    def _information_capture_matches(self, req, capture):
        receipt = getattr(capture, "_information_capture_source", None)
        return (receipt is not None and receipt[0] is req and receipt[1] == req.rid
                and receipt[2] is req.origin_input_ids and receipt[3] == req.extra_key
                and receipt[4] == len(capture.tokens) <= len(req.origin_input_ids)
                and self._information_standard_input(req, allow_output=True))

    def _information_parent_matches(self, req, parent, prefix, continuation):
        if "lease" not in self.information_features or not self._information_standard_input(req):
            return False
        if continuation:
            matched = self._information_capture_matches(req, parent) and len(parent.slots) == prefix
        else:
            receipt = getattr(parent, "_information_match", None)
            matched = (receipt is not None and receipt[0] is req and receipt[1] == req.rid
                       and receipt[2] is req.origin_input_ids and receipt[3] == req.extra_key
                       and receipt[4] == prefix and receipt[5] is parent.ref)
        return matched and self._information_parent_live(parent, prefix)

    def prepare(self, requests):
        if not self.information_features.intersection(("buffer", "lease", "publish")):
            return super().prepare(requests)
        # Keep the paged policy, allocation order and legacy descriptor identity.
        # The base prepare has no token/provenance hooks; only input preparation
        # and parent comparison differ here.
        needed = sum(req.extend_range.length for req in requests)
        if needed > self.slots.numel():
            raise RuntimeError(f"Full Factor graph metadata capacity exceeded: {needed} > 8192")
        started = time.perf_counter()
        mapping, gates = [], []
        self._drain()
        for req in requests:
            custom = req.sampling_params.custom_params or {}
            prefix, extend = len(req.prefix_indices), req.extend_range.length
            if custom.get("convreplay_disable_online_observation") or extend == 0:
                mapping.extend([-1] * extend)
                gates.extend([-1] * extend)
                continue
            parent = self.leases.get(req.rid)
            continuation = self.continuations.get(req.rid)
            trusted = False
            if continuation is not None and prefix:
                parent = continuation
                trusted = self._information_parent_matches(req, parent, prefix, True)
                if not trusted:
                    self.information_stats["continuation_content_checks"] += 1
                    if (len(parent.slots) != prefix
                            or parent.tokens != tuple(req.origin_input_ids[:prefix])):
                        raise RuntimeError("Full Factor chunk continuation prefix mismatch")
                else:
                    self.information_stats["continuation_content_checks_avoided"] += 1
            elif parent is not None and prefix:
                trusted = self._information_parent_matches(req, parent, prefix, False)
            if prefix and parent is None:
                self.stats["skipped_unbacked_prefix"] += 1
                mapping.extend([-1] * extend)
                gates.extend([-1] * extend)
                continue
            input_ids, namespace = req.origin_input_ids, req.extra_key
            raw = input_ids[:prefix + extend]
            tokens = tuple(raw)
            native_input = type(input_ids) is array and input_ids.typecode == "q"
            if parent is not None:
                if trusted:
                    self.information_stats["parent_content_checks_avoided"] += 1
                    self.information_stats["parent_content_tokens_avoided"] += prefix
                else:
                    self.information_stats["parent_content_checks"] += 1
                    if prefix > len(parent.slots) or parent.tokens[:prefix] != tokens[:prefix]:
                        raise RuntimeError("Full Factor prefix content mismatch")
            new_pages = (prefix + extend + 15) // 16 - prefix // 16
            self._reclaim_for_pages(new_pages)
            # A reclaim callback may rebind a request. The frozen input remains
            # the hash source, but its fast publication receipt must then fail.
            if trusted and not self._information_parent_live(parent, prefix):
                raise RuntimeError("Full Factor parent lease changed during reclaim")
            if self._available_capture_pages() < new_pages:
                self.stats["skipped_capacity"] += 1
                mapping.extend([-1] * extend)
                gates.extend([-1] * extend)
                continue
            self.serial += 1
            group = f"fullfactor-{req.rid}-{self.serial}"
            if "buffer" in self.information_features and native_input:
                identity = canonical_buffer_identity(raw)
                self.information_stats["buffer_hash_calls"] += 1
                self.information_stats["python_hash_tokens_avoided"] += len(tokens)
            else:
                identity = _token_prefix_identity(tokens)
                self.information_stats["legacy_hash_calls"] += 1
            descriptor = ReplaySSMConvReplayFactorDescriptor(
                ReplaySSMLogicalNodeId(group, _token_prefix_identity(()), 0),
                ReplaySSMLogicalNodeId(group, identity, len(tokens)))
            try:
                ref = self.pool.reserve_prefix(descriptor,
                    parent=parent.ref if parent and prefix else None, prefix_tokens=prefix)
            except ConvReplayCapacityError:
                if self.shared_storage is None:
                    raise
                self.stats["skipped_capacity"] += 1
                mapping.extend([-1] * extend)
                gates.extend([-1] * extend)
                continue
            span = PagedTokenSpan(self.pool, ref)
            record = Record(group, tokens, span, self.serial)
            if self.use_native_prefix_invariants and native_input and prefix_identity_mode() == "sglang_uint32":
                record._validated_tokens = tokens
            record.ref, record.last_used = ref, self.serial
            if self._information_standard_input(req) and req.origin_input_ids is input_ids:
                record._information_capture_source = (req, req.rid, input_ids, namespace, len(tokens))
            self.records[group], self.pending[req.rid] = record, record
            self.record_reserved(record)
            fresh = span[prefix:]
            mapping.extend(fresh)
            gates.extend(fresh.gate_slot(i) for i in range(len(fresh)))
            custom["convreplay_kv_keep_end"] = len(tokens)
            req.sampling_params.custom_params = custom
            self.stats["captured_tokens"] += extend
        self.slots.fill_(-1)
        self.gate_slots.fill_(-1)
        if mapping:
            self.slots[:len(mapping)].copy_(torch.tensor(mapping, dtype=torch.int64))
            self.gate_slots[:len(gates)].copy_(torch.tensor(gates, dtype=torch.int64))
        self.stats["peak_tokens"] = max(self.stats["peak_tokens"], self.capacity - len(self.free))
        self.stats["prepare_ms"] += (time.perf_counter() - started) * 1000
