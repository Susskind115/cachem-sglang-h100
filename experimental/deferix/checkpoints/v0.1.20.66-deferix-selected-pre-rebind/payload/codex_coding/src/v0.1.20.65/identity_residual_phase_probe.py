"""Diagnostic-only call regions for hash preparation and prepare/restore work.

Uses the existing inverse-AST-checked compiler; retains function identities.
GPU APIs are timed as host calls, never as device completion measurements.
"""

import source_mapped_management_probe as base


CALLS = {
    "canonical_buffer_identity": "prepare.buffer_identity",
    "self._reclaim_for_pages": "prepare.reclaim",
    "self.pool.reserve_prefix": "prepare.reserve_prefix",
    "self._information_parent_matches": "prepare.parent_receipt",
    "self.record_reserved": "prepare.record_reserved",
    "tuple": "input.tuple",
    "array": "hash.array",
    "get_hash_str": "hash.native_interface",
    "_native_hash_input": "hash.native_input",
    "_load_native_hash_module().get_hash": "hash.native_digest",
    "self.slots.fill_": "prepare.slots_fill",
    "self.gate_slots.fill_": "prepare.gates_fill",
    "self.slots[:len(mapping)].copy_": "prepare.slots_upload",
    "self.gate_slots[:len(gates)].copy_": "prepare.gates_upload",
    "torch.tensor": "tensor.host_construct",
    "self._restore_identity": "restore.identity",
    "identity": "restore.identity_dispatch",
    "self._state_is_ready": "restore.state_ready_check",
    "runtime._wait_state_ready": "restore.wait_state_ready",
    "runtime.materialized_state_pool.acquire": "restore.acquire_state",
    "self.recover": "restore.recover",
    "self._promote": "restore.promote",
    "transfer.copy": "restore.transfer_copy",
    "runtime._restore_slots": "restore.destination_slots",
    "self.direct_library.restore_span": "restore.span",
    "pool._validate": "pool.validate",
    "self._validate": "pool.validate",
    "self._allocate_page_slots": "pool.allocate_pages",
    "graph.replay": "restore.graph_replay",
    "base.clone": "restore.base_clone",
    "base.contiguous": "restore.base_contiguous",
    "self.metadata.copy_": "restore.metadata_upload",
    "self.graph.replay": "restore.cuda_graph_submit",
    "transition.reserve": "restore.promote_reserve",
    "pool.copy_into_reserved": "restore.promote_copy",
    "pool.publish_reserved": "restore.promote_publish",
}


class PhaseProbe(base.SourceMappedProbe):
    def compile(self, original, stage, *, calls=True, loops=False):
        if stage in ("restore", "prepare"):
            calls, loops = True, True
        previous = base.CALL_STAGES.get("identity")
        if stage == "factor.descriptor_body":
            base.CALL_STAGES["identity"] = "factor.boundary_identity_dispatch"
        try:
            return super().compile(original, stage, calls=calls, loops=loops)
        finally:
            if previous is None:
                base.CALL_STAGES.pop("identity", None)
            else:
                base.CALL_STAGES["identity"] = previous

    def install(self):
        from full_factor_cache import FullFactorCache
        from full_factor_paged_cache import PagedFullFactorCache
        from native_information_identity import canonical_buffer_identity
        from sglang.srt.mem_cache import convreplay_identity, utils
        from sglang.srt.mem_cache.cpp_utils.native_hash import get_native_hash
        from sglang.srt.mem_cache.replayssm_convreplay_factor import ReplaySSMConvReplayPhysicalFactorPool
        from sglang.srt.model_executor.gdn_convreplay_paged_restore import PagedConvReplayRestoreLibrary, _PagedGraph

        self.old_calls = dict(base.CALL_STAGES)
        base.CALL_STAGES.update(CALLS)
        try:
            super().install()
            targets = (
                (convreplay_identity._uint32_native_identity, "hash.uint32", True, True),
                (utils.get_hash_str, "hash.get_hash_str", True, False),
                (get_native_hash, "hash.get_native_hash", True, False),
                (canonical_buffer_identity, "hash.buffer", True, False),
                (PagedFullFactorCache.recover, "restore.paged_recover", True, False),
                (FullFactorCache._restore_identity, "restore.identity_body", True, False),
                (FullFactorCache._promote, "restore.promote_body", True, False),
                (ReplaySSMConvReplayPhysicalFactorPool.reserve_prefix, "pool.reserve_prefix", True, True),
                (PagedConvReplayRestoreLibrary.restore_span, "restore.span_body", True, True),
                (_PagedGraph.replay, "restore.graph_body", True, False),
            )
            for function, stage, calls, loops in targets:
                old = function.__code__
                code = self.compile(function, stage, calls=calls, loops=loops)
                namespace = function.__globals__
                if base._HELPER not in namespace:
                    namespace[base._HELPER] = self
                    self.globals.append(namespace)
                elif namespace[base._HELPER] is not self:
                    raise RuntimeError("Phase probe helper collision")
                function.__code__ = code
                self.codes.append((function, old, code))
            return self
        except BaseException:
            self.uninstall()
            raise
        finally:
            base.CALL_STAGES.clear()
            base.CALL_STAGES.update(self.old_calls)


def install(entry):
    hooks = entry.base.budget.hooks
    previous = getattr(hooks, "_source_mapped_probe", None)
    if previous is not None:
        if not isinstance(previous, PhaseProbe):
            raise ValueError("Select phase probe before installing the base probe")
        return previous
    return PhaseProbe(entry).install()
