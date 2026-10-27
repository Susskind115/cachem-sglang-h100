"""Opt-in reuse of native results, retaining the legacy Factor/State identities."""

from collections import Counter

from sglang.srt.mem_cache.full_factor.tree_factor_cache import TreeFullFactorCache
from sglang.srt.mem_cache.full_factor.native_information_prepare import NativeInformationPrepareMixin
from sglang.srt.mem_cache.full_factor.native_information_tree import NativeInformationTreeMixin


FEATURES = frozenset(("tokens", "buffer", "lease", "chain", "split", "publish", "facts", "cold"))


def parse_features(value):
    if value == "all":
        return FEATURES
    if value in ("none", ""):
        return frozenset()
    parts = value.split(",")
    if len(set(parts)) != len(parts) or any(part not in FEATURES for part in parts):
        raise ValueError("Unknown or duplicate native information feature")
    return frozenset(parts)


class NativeInformationFullFactorCache(NativeInformationPrepareMixin,
                                     NativeInformationTreeMixin, TreeFullFactorCache):
    default_information_features = FEATURES

    def __init__(self, *args, information_features=None, **kwargs):
        selected = (self.default_information_features if information_features is None
                    else frozenset(information_features))
        if not selected <= FEATURES:
            raise ValueError("Unknown native information feature")
        self.information_features = selected
        self.information_stats = Counter()
        self.use_native_prefix_invariants = "tokens" in selected
        self.use_native_information_facts = "facts" in selected
        self.use_native_information_cold = "cold" in selected
        self.requires_native_insert_result = "publish" in selected
        super().__init__(*args, **kwargs)

