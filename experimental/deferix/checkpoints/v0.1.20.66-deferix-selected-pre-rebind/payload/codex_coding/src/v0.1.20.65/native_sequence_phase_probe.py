"""Diagnostic regions for the current integer-sequence fast path."""

import source_mapped_management_probe as base
from identity_residual_phase_probe import PhaseProbe


class NativeSequencePhaseProbe(PhaseProbe):
    def compile(self, original, stage, *, calls=True, loops=False):
        saved = dict(base.CALL_STAGES)
        base.CALL_STAGES.update({
            "self._hash_prefix": "hash.producer_input",
            "self.store._hash_prefix": "ready.hash_input",
            "canonical_integer_sequence_identity": "hash.integer_interface",
            "hash_prefix": "factor.boundary_hash_dispatch",
            "array": "hash.array",
            "get_hash_str": "hash.native_interface",
        })
        try:
            return super().compile(original, stage, calls=calls, loops=loops)
        finally:
            base.CALL_STAGES.clear()
            base.CALL_STAGES.update(saved)

    def install(self):
        from full_factor_cache import FullFactorCache
        from native_information_identity import canonical_integer_sequence_identity
        from sglang.srt.mem_cache.cpp_utils.native_hash import _native_hash_input

        super().install()
        try:
            for function, stage in (
                (FullFactorCache._hash_prefix, "hash.prefix_input"),
                (canonical_integer_sequence_identity, "hash.integer_sequence"),
                (_native_hash_input, "hash.native_adapter"),
            ):
                old = function.__code__
                code = self.compile(function, stage, calls=True, loops=False)
                namespace = function.__globals__
                if base._HELPER not in namespace:
                    namespace[base._HELPER] = self
                    self.globals.append(namespace)
                elif namespace[base._HELPER] is not self:
                    raise RuntimeError("Probe namespace collision")
                function.__code__ = code
                self.codes.append((function, old, code))
            return self
        except BaseException:
            self.uninstall()
            raise


def install(entry):
    if getattr(entry.base.budget.hooks, "_source_mapped_probe", None) is not None:
        raise ValueError("Install only one phase probe")
    return NativeSequencePhaseProbe(entry).install()
