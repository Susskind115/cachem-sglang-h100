"""Tree-node State placement on the absolute 64-token lattice."""

from __future__ import annotations

import math

from .natural_tree_state_planner import NaturalStateCandidate, NaturalTreeStatePlanner


class TreeNodeStateLRU(NaturalTreeStatePlanner):
    """Keep at most ``capacity`` lattice States in exact-prefix LRU order.

    The runtime proposes at most one candidate per forward, following the
    SGLang extra-buffer shape: the branching point floor64(Full-KV hit) first,
    otherwise the last lattice boundary of the extend. It differs from the
    natural-tree planner in three ways:

    - re-proposing an existing State does not refresh its recency; only use
      as a restore source or exact hit does (``touch``), as in the SGLang
      mamba LRU;
    - a candidate whose ticket was never reserved is dropped at the next
      observation, so restore never promotes an unmaterialized resident;
    - there is no history beyond the residents: an evicted boundary returns
      only through a later proposal.

    This is a temporary adapter, not a planner: it only translates the
    SGLang-style rule and LRU into the ``desired`` set that
    ``StatePlanTransition`` already understands, so capture, readiness and
    locking keep their existing paths. Eviction is by count (``capacity``),
    not by allocation failure as in SGLang. Moving State ownership onto the
    tree node and deleting this adapter is the follow-up if tree_node wins.
    """

    def __init__(self, *, capacity: int = 64):
        super().__init__(capacity=capacity, history_capacity=capacity)
        self.stats.update(
            fork_prefix_candidates=0,
            fork_mid_candidates=0,
            pruned_unmaterialized=0,
        )

    def prune(self, live_routes) -> None:
        """Drop residents whose ticket was never reserved or was released."""
        for route in tuple(self.history):
            if route not in live_routes:
                del self.history[route]
                self.stats["pruned_unmaterialized"] += 1

    def resident_at(self, endpoint: int, identity) -> bool:
        return self._find_exact(endpoint, identity) is not None

    def observe_candidate(self, *, group: str, endpoint: int, identity, kind: str) -> dict:
        self.stats["observations"] += 1
        self.serial += 1
        self.generation += 1
        if endpoint <= 0 or identity is None:
            self.last_route = None
            return self.desired()
        exact = self._find_exact(endpoint, identity)
        if exact is not None:
            self.stats["duplicate_candidates"] += 1
            self.last_route = exact.route
            return self.desired()
        route = (str(group), int(endpoint))
        self.history.pop(route, None)
        self.history[route] = NaturalStateCandidate(
            route=route, identity=identity, kind=kind,
            serial=self.serial, last_used=self.serial,
        )
        self.last_route = route
        self.stats[f"{kind}_candidates"] = self.stats.get(f"{kind}_candidates", 0) + 1
        self._make_capacity()
        self._make_history_capacity()
        return self.desired()


def tree_node_chunk_end_align(*, state_planner: str, page_size: int, state_chunk: int):
    """Absolute alignment for the end of a truncated chunked-prefill forward.

    Option A puts every restored prefix on the State lattice; aligning chunk
    ends too makes each continuation forward start on it, so ``prefix + k *
    state_chunk`` stays on the absolute lattice. None outside tree_node.
    """
    if state_planner != "tree_node":
        return None
    return math.lcm(page_size, state_chunk)


def select_tree_node_candidate(*, prefix: int, end: int, first_forward: bool,
                               full_kv_hit: int, chunk: int, resident_at):
    """Return (endpoint, kind) for one forward, or (0, None).

    The branching point is floor(Full-KV hit) on the chunk lattice. It is taken
    at the restored prefix (``fork_prefix``) or inside the extend
    (``fork_mid``); otherwise the last lattice boundary of an extend of at
    least one chunk is the track point. Existing residents are skipped, and
    so is a track point off the absolute lattice (a forward that does not
    start on it, e.g. a chunk split by an unaligned budget).
    """
    fork = full_kv_hit // chunk * chunk if first_forward else 0
    if 0 < fork and prefix <= fork < end and not resident_at(fork):
        if fork == prefix:
            return fork, "fork_prefix"
        if end - prefix >= chunk and (fork - prefix) % chunk == 0:
            return fork, "fork_mid"
    if end - prefix < chunk:
        return 0, None
    track = prefix + (end - prefix) // chunk * chunk
    if track % chunk or resident_at(track):
        return 0, None
    return track, "track"


def shift_for_spacing(*, endpoint: int, weakest, spacing: int, chunk: int,
                      capture_low: int, path_states=()):
    """Move a candidate toward the root to keep ``spacing`` above downstream States.

    ``weakest`` is the strict weakest-branch distance to the first downstream
    State (None when some path below has none within ``spacing``). Returns
    ``(position, reason)``: the candidate unchanged ("kept"), moved to
    floor(endpoint + weakest - spacing) on the chunk lattice ("shifted"), or
    ``(0, reason)`` when the moved position cannot be captured ("infeasible":
    above the restore replay of this request) or a State already sits on the
    path between the moved and the original position ("occupied"). There is no
    upstream check: a new State next to an older shallow one lets LRU retire
    whichever goes unused.
    """
    if not spacing or weakest is None or weakest >= spacing:
        return endpoint, "kept"
    target = (endpoint + weakest - spacing) // chunk * chunk
    if target <= 0 or target < capture_low:
        return 0, "infeasible"
    if any(target <= depth < endpoint for depth in path_states):
        return 0, "occupied"
    return target, "shifted"
