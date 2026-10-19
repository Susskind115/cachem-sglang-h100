"""Pressure-only LRU reclaim retaining at least one 16-token Factor page.

Victim selection, capture admission, quotas and planning belong to the base
cache. Walk a victim's suffix backwards until unique pages cover the shortage;
if insufficient, keep the longest prefix freeing all attainable unique suffix
pages. Shared pages count as zero yield. Views never copy Factor payloads.
All mutations run on the serving thread, with no readers on any victim page.
The necessary tree match can refresh KV ages and auxiliary component LRUs;
Factor OrderedDict recency is preserved. Reports expose this limitation.
"""

from array import array

from full_factor_paged_cache import PagedFullFactorCache, PagedTokenSpan
from sglang.srt.mem_cache.base_prefix_cache import (
    ConvReplayLogicalSpanBinding,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.mem_cache.unified_cache.unified_tree_core import ComponentType

KEY = "convreplay_logical_span"


class PrefixRetainingFactorCache(PagedFullFactorCache):
    TRACE_LIMIT = 256

    def __init__(
        self,
        runtime,
        capacity=None,
        max_batch_tokens=8192,
        restore_mode="direct",
        reuse_batch_restore=False,
        eviction_policy="lru",
        max_restore_tokens=8192,
    ):
        super().__init__(
            runtime,
            capacity=capacity,
            max_batch_tokens=max_batch_tokens,
            restore_mode=restore_mode,
            reuse_batch_restore=reuse_batch_restore,
            eviction_policy=eviction_policy,
            max_restore_tokens=max_restore_tokens,
        )
        self.stats.update(dict.fromkeys((
            "prefix_trim_calls", "prefix_trim_success", "prefix_trim_old_stop",
            "prefix_trim_new_stop", "prefix_trim_freed_tokens",
            "prefix_trim_fallbacks",
            "prefix_trim_tree_match_calls",
        ), 0))
        self.prefix_trim_events = []

    def invalidate(self, binding):
        super().invalidate(binding)
        index = getattr(self, "coverage_index", None)
        record = self.records.get(binding.group)
        if index is not None and (record is None or not record.valid):
            index.invalidate(binding.group)

    def _event(self, record, old_stop, old_generation, required_pages,
               new_stop, freed_tokens, reason, tree_match=False):
        if len(self.prefix_trim_events) < self.TRACE_LIMIT:
            self.prefix_trim_events.append(dict(
                call=self.stats["prefix_trim_calls"], group=record.group,
                required_pages=required_pages, old_stop=old_stop,
                new_stop=new_stop, old_generation=old_generation,
                new_generation=record.generation, freed_tokens=freed_tokens,
                outcome=reason,
                tree_match=tree_match,
                tree_recency_refresh_possible=tree_match,
            ))

    def reclaim_record(self, record, required_pages):
        return self.trim_record(record, None, required_pages, allow_fallback=True)

    def trim_record(self, record, keep_tokens, required_pages, allow_fallback=False):
        """Execute an exact scored cut without silently expanding its scope."""
        self.stats["prefix_trim_calls"] += 1
        old_stop, old_generation = len(record.tokens), record.generation
        before = self.pool.available_pages
        tree_matched = False

        def fallback(reason):
            self.stats["prefix_trim_fallbacks"] += 1
            if allow_fallback:
                super(PrefixRetainingFactorCache, self).reclaim_record(
                    record, required_pages
                )
            self._event(record, old_stop, old_generation, required_pages,
                        0 if allow_fallback else old_stop,
                        (self.pool.available_pages - before) * 16, reason,
                        tree_match=tree_matched)
            return False

        # These records are excluded by prepare's existing victim selector.
        if not record.valid or record.binding is None or required_pages <= 0:
            self._event(record, old_stop, old_generation, required_pages,
                        old_stop, 0, "ineligible")
            return False
        if record.readers or self.pool.has_readers(record.ref):
            return fallback("readers")

        pages = record.ref.pages
        if keep_tokens is None:
            target = min(required_pages, sum(
                self.pool._cache_refs[page] == 1 for page in pages[1:]
            ))
            freed_pages, keep_pages = 0, len(pages)
            for position in range(len(pages) - 1, 0, -1):
                freed_pages += int(self.pool._cache_refs[pages[position]] == 1)
                keep_pages = position
                if freed_pages >= target:
                    break
        else:
            if keep_tokens <= 0 or keep_tokens % 16 or keep_tokens >= old_stop:
                return fallback("invalid_cut")
            keep_pages = keep_tokens // 16
            freed_pages = sum(self.pool._cache_refs[page] == 1
                              for page in pages[keep_pages:])
        stop = keep_pages * 16
        if not freed_pages or not 0 < stop < old_stop:
            return fallback("no_unique_suffix")
        if record.tree is None or not hasattr(record, "_extra_key"):
            return fallback("missing_publication")

        tree, tokens = record.tree, record.tokens[:stop]
        tree_matched = True
        self.stats["prefix_trim_tree_match_calls"] += 1
        match = tree.match_prefix(MatchPrefixParams(
            key=RadixKey(array("q", tokens), record._extra_key),
            convreplay_restore_endpoint=stop,
        ))
        if not match.convreplay_restore_accepted:
            return fallback("no_full_kv")
        old_ref, old_binding = record.ref, record.binding
        endpoint = ReplaySSMLogicalNodeId(
            old_ref.source.namespace, _token_prefix_identity(tokens), stop
        )
        try:
            view = self.pool.publish_view(old_ref, endpoint)
        except (ValueError, RuntimeError):
            # A live duplicate is owned elsewhere; never retire that handle.
            return fallback("view_unavailable")

        self.serial += 1
        binding = ConvReplayLogicalSpanBinding(
            record.group, 0, stop, self.serial, old_binding.source_generation
        )
        snapshots = []
        try:
            node = tree.tree_core.node_by_id(match.last_device_node)
            while node is not tree.tree_core.root_node:
                metadata = node.component_data[ComponentType.MAMBA].metadata
                snapshots.append((metadata, KEY in metadata, metadata.get(KEY)))
                metadata[KEY] = binding
                tree.track_convreplay_logical_binding(metadata, binding)
                node = node.parent
        except Exception:
            # Old dependencies stay registered until the new bind succeeds.
            tree.unregister_convreplay_logical_span(binding)
            for metadata, existed, previous in snapshots:
                if existed:
                    metadata[KEY] = previous
                else:
                    metadata.pop(KEY, None)
            self.pool.retire(view)
            return fallback("bind_failed")

        tree.unregister_convreplay_logical_span(old_binding)
        record.tokens, record.ref = tokens, view
        record.slots = PagedTokenSpan(self.pool, view)
        record.generation, record.binding = self.serial, binding
        # Mutate the existing record in place: trimming must not make it MRU.
        self.pool.retire(old_ref)
        actual = (self.pool.available_pages - before) * 16
        if actual != freed_pages * 16 or actual <= 0:
            raise RuntimeError("Prefix trim unique-page accounting mismatch")
        index = getattr(self, "coverage_index", None)
        if index is not None:
            index.published(record)
        self.stats["prefix_trim_success"] += 1
        self.stats["prefix_trim_old_stop"] = old_stop
        self.stats["prefix_trim_new_stop"] = stop
        self.stats["prefix_trim_freed_tokens"] += actual
        self._event(record, old_stop, old_generation, required_pages,
                    stop, actual, "prefix", tree_match=True)
        return True

    def report(self):
        result = super().report()
        count = self.stats["prefix_trim_calls"]
        result.update(
            reclaim_strategy="prefix_retaining_lru",
            factor_recency_preserved=True,
            tree_recency_limitation=(
                "Necessary match_prefix rebind may refresh KV ancestor ages "
                "and auxiliary component LRUs; no tree recency rollback."
            ),
            prefix_trim_min_tokens=16,
            prefix_trim_trace_limit=self.TRACE_LIMIT,
            prefix_trim_event_count=count,
            prefix_trim_events_dropped=max(0, count - len(self.prefix_trim_events)),
            prefix_trim_events=[dict(event) for event in self.prefix_trim_events],
        )
        return result
