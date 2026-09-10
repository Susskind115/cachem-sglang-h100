"""Bounded natural-prefill Factor runs using the existing page allocator and catalog."""

import hashlib
import logging
from array import array
from dataclasses import dataclass, field

import torch

logger = logging.getLogger(__name__)


@dataclass
class PrefixFactorCaptureRun:
    edges: tuple
    pages: list = field(default_factory=list)
    owner: object = None

    @property
    def token_length(self):
        return sum(edge.token_length for edge in self.edges)

    def release(self, allocator):
        if self.pages:
            allocator.free(self.pages)
            self.pages.clear()


def plan_capture_run(
    layout, first_edge, token_ids, ready_edges, max_pages, *, allow_single_page=False
):
    edges = [first_edge]
    cursor = first_edge.child
    while len(edges) < max_pages:
        choices = []
        for edge, tiers in layout.factor_replicas.items():
            if (
                tiers
                and edge.parent == cursor
                and edge not in ready_edges
                and edge.child.token_length <= len(token_ids)
            ):
                prefix_hash = hashlib.sha256(
                    array("q", token_ids[: edge.child.token_length]).tobytes()
                ).hexdigest()
                if prefix_hash == edge.child.prefix_hash:
                    choices.append(edge)
        if not choices:
            break
        edge = max(choices, key=lambda e: e.child.token_length)
        edges.append(edge)
        cursor = edge.child
    logger.debug(
        "Natural Factor capture plan: start=%s end=%s pages=%s limit=%s",
        first_edge.parent.token_length,
        cursor.token_length,
        len(edges),
        max_pages,
    )
    return (
        PrefixFactorCaptureRun(tuple(edges))
        if len(edges) > 1 or allow_single_page
        else None
    )


def allocate_capture_run(req, pool):
    run = getattr(req, "replayssm_factor_capture_run", None)
    if run is None:
        return None
    if run.pages:
        raise RuntimeError("Natural capture pages were allocated twice")
    logger.debug(
        "Natural Factor allocate: pages=%s length=%s req=%s",
        len(run.edges),
        run.token_length,
        id(req),
    )
    run.owner = ("natural-prefix-capture", int(req.req_pool_idx), id(req))
    allocator = pool.replayssm_factor_page_allocator
    pages = allocator.alloc(len(run.edges), owner=run.owner)
    shared = getattr(allocator, "shared_store", None) is not None
    if pages is None and shared and len(run.edges) > 1:
        pages = allocator.alloc(1, owner=run.owner)
        if pages is not None:
            run.edges = run.edges[:1]
            req.replayssm_factor_capture_length = run.token_length
    if pages is None:
        logger.debug(
            "Natural Factor capture allocation fallback: requested=%s free=%s",
            len(run.edges),
            pool.replayssm_factor_page_allocator.available_size(),
        )
        req.replayssm_factor_capture_run = None
        if shared:
            # A prefix cannot keep an active-reserve page outside the arena.
            req.replayssm_factor_capture_edge = None
            req.replayssm_factor_capture_length = None
            req.replayssm_factor_capture_start = 0
            req.replayssm_factor_capture_origin = None
        else:
            req.replayssm_factor_capture_length = run.edges[0].token_length
        return None
    run.pages.extend(pages)
    logger.debug("Natural Factor allocated: pages=%s req=%s", pages, id(req))
    registry = getattr(pool, "_replayssm_capture_runs", None)
    if registry is None:
        registry = pool._replayssm_capture_runs = {}
    registry[int(req.req_pool_idx)] = run
    return torch.tensor([pages], dtype=torch.int32, device=pool.device)


def release_capture_run(req, pool):
    registry = getattr(pool, "_replayssm_capture_runs", {})
    index = getattr(req, "req_pool_idx", None)
    run = registry.pop(int(index), None) if index is not None else None
    if run is None:
        run = getattr(req, "replayssm_factor_capture_run", None)
    if run is not None:
        run.release(pool.replayssm_factor_page_allocator)
    req.replayssm_factor_capture_run = None


def finish_capture_run(req, pool, runtime, binding):
    run = getattr(req, "replayssm_factor_capture_run", None)
    if run is None:
        return binding
    logger.debug(
        "Natural Factor finish: edges=%s pages=%s req=%s",
        len(run.edges),
        run.pages,
        id(req),
    )
    allocator = pool.replayssm_factor_page_allocator
    try:
        layout = runtime.desired_store.get(
            binding.node.namespace, binding.compatibility
        )
        if (
            layout is None
            or run.edges[0].parent != binding.node
            or any(edge not in layout.factor_replicas for edge in run.edges)
        ):
            return binding
        for edge, page in zip(run.edges, tuple(run.pages), strict=True):
            span = allocator.freeze(page, owner=run.owner, length=edge.token_length)
            run.pages.remove(page)
            try:
                runtime.offer_factor_block(
                    edge=edge,
                    compatibility=binding.compatibility,
                    spans=(span,),
                    adopt_cache_refs=True,
                    endpoint=edge in layout.endpoint_factors,
                )
            except Exception:
                allocator.release_cache(span)
                raise
        runtime.reconcile(layout)
        candidate = type(binding)(run.edges[-1].child, binding.compatibility)
        return candidate if runtime.has_state_binding(candidate) else binding
    finally:
        release_capture_run(req, pool)
        req.replayssm_factor_capture_edge = None
        req.replayssm_factor_capture_length = None
        req.replayssm_factor_capture_start = 0
        req.replayssm_factor_capture_origin = None
