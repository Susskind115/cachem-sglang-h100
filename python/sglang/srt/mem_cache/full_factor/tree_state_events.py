"""Tree-owned State bindings with request-local capture and policy events."""

from collections import defaultdict

import torch

from sglang.srt.mem_cache.convreplay_native_prefix import NativePrefix
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType

from .natural_tree_state_planner import NaturalStateCandidate
from .tree_node_state_lru import select_tree_node_candidate


class TreeStateEvents:
    def __init__(self, runtime):
        self.runtime = runtime
        self.capacity = runtime._deferix_config.natural_state_capacity
        self.history = {}
        self.by_endpoint = defaultdict(dict)
        self.pending_inputs = {}
        self.unreserved = set()
        self.serial = self.generation = 0
        self.last_route = None
        self.stats = defaultdict(int)
        runtime._native_state = self
        runtime._natural_tree_state_planner = self

    @property
    def transition(self):
        return self.runtime._get_state_transition()

    def desired(self):
        return self.transition.desired

    def resident_at(self, endpoint, identity):
        return any(entry.identity.matches(identity)
                   for entry in self.by_endpoint.get(endpoint, {}).values())

    def touch(self, route):
        entry = self.history.get(route)
        if entry is not None:
            self.serial += 1
            entry.last_used = self.serial
            self.stats["touches"] += 1

    def _forget(self, route):
        self.history.pop(route, None)
        bucket = self.by_endpoint.get(route[1])
        if bucket is not None:
            bucket.pop(route, None)
            if not bucket:
                del self.by_endpoint[route[1]]
        self.transition.desired.pop(route, None)
        self.unreserved.discard(route)

    def evict(self, route):
        if route not in self.history:
            return False
        self._forget(route)
        ticket = self.transition.entries.get(route)
        if ticket is not None:
            self.transition.retire(ticket)
        self.generation += 1
        self.stats["physical_evictions"] += 1
        return True

    def prepare_request(self, request, match_result):
        if match_result is None or getattr(request, "_convreplay_online_observed", False):
            return
        request._convreplay_full_kv_hit = int(match_result.full_kv_hit_length or 0)
        request._convreplay_natural_branch_endpoint = int(match_result.mamba_branching_seqlen or 0)
        request._convreplay_online_observed = True
        request._convreplay_tree_observed = True

    def plan_forward(self, request):
        for route in tuple(self.unreserved):
            if route not in self.transition.entries:
                self._forget(route)
        request._convreplay_tree_node_candidate = None
        self.stats["observations"] += 1
        self.serial += 1
        self.generation += 1
        self.transition.generation = self.generation
        prefix = len(request.prefix_indices)
        end = prefix + request.extend_range.length
        if not 0 < end <= len(request.origin_input_ids):
            return
        if getattr(request, "_convreplay_tree_node_prefix", None) is None:
            request._convreplay_tree_node_prefix = prefix
        target = NativePrefix.from_tokens(request.origin_input_ids, namespace=request.extra_key)
        resident_at = lambda position: self.resident_at(position, target.prefix(position))
        first = prefix == request._convreplay_tree_node_prefix
        endpoint, kind = select_tree_node_candidate(
            prefix=prefix, end=end, first_forward=first,
            full_kv_hit=int(getattr(request, "_convreplay_full_kv_hit", 0)),
            chunk=int(self.runtime.model_runner.server_args.mamba_cache_chunk_size),
            resident_at=resident_at,
        )
        store = getattr(self.runtime, "_full_factor_store", None)
        choose_anchor = getattr(store, "capture_anchor", None)
        if choose_anchor is not None:
            if getattr(store, "tail_estimator", None) is not None:
                anchor = store.adaptive_anchor(request, endpoint, kind)
            else:
                anchor = choose_anchor(request)
            chunk = int(self.runtime.model_runner.server_args.mamba_cache_chunk_size)
            if (prefix < anchor <= end and (anchor - prefix) % chunk == 0
                    and not resident_at(anchor)):
                endpoint, kind = anchor, "factor_suffix"
        if kind is not None and self.runtime._deferix_config.tree_node_state_spacing:
            endpoint, kind = self.runtime._space_tree_node_candidate(
                request, tokens=request.origin_input_ids, prefix=prefix, endpoint=endpoint,
                kind=kind, first_forward=first, resident_at=resident_at)
        if kind is None:
            return
        route = (f"tree-state-{self.serial:020d}", endpoint)
        identity = target.prefix(endpoint)
        entry = NaturalStateCandidate(route, identity, kind, self.serial, self.serial)
        self.history[route] = entry
        self.by_endpoint[endpoint][route] = entry
        self.transition.desired[route] = identity
        self.unreserved.add(route)
        while len(self.history) > self.capacity:
            victim = min(self.history.values(), key=lambda value: (value.last_used, value.serial))
            self.evict(victim.route)
        self.last_route = route
        request._convreplay_tree_node_candidate = route
        request.sampling_params.custom_params["convreplay_online_group"] = route[0]
        self.stats[kind + "_candidates"] += 1

    def prepare_targets(self, request):
        route = getattr(request, "_convreplay_tree_node_candidate", None)
        target = self.transition.desired.get(route)
        return () if target is None else ((route, target),)

    @staticmethod
    def matches_request(target, request, boundary):
        return (isinstance(target, NativePrefix) and len(target) == boundary
                and target.matches(NativePrefix.from_tokens(
                    request.origin_input_ids, boundary, request.extra_key)))

    def reserved(self, ticket, request):
        target = NativePrefix.from_tokens(request.origin_input_ids, ticket.route[1], request.extra_key)
        previous = self.pending_inputs.get(ticket.route)
        if previous is not None and previous[0] is ticket and previous[1] is not request:
            self.transition.retire(ticket)
            return False
        self.runtime._state_prefix_targets[ticket.route] = target
        self.runtime._state_prefix_identities[ticket.route] = None
        self.pending_inputs[ticket.route] = (ticket, request, request.origin_input_ids, request.extra_key)
        self.unreserved.discard(ticket.route)
        return True

    def capture_valid(self, ticket):
        previous = self.pending_inputs.get(ticket.route)
        if previous is None or previous[0] is not ticket:
            return False
        _, request, tokens, namespace = previous
        return (request.rid == ticket.owner and request.origin_input_ids is tokens
                and request.extra_key == namespace and ticket.route[1] <= len(tokens)
                and self.transition.current(ticket))

    def register(self, tree, request, tokens, insert_result):
        route = getattr(request, "_convreplay_tree_node_candidate", None)
        ticket = self.transition.entries.get(route)
        if ticket is None or ticket.owner != request.rid or ticket.phase != "captured":
            return
        if not self.capture_valid(ticket):
            self.transition.retire(ticket)
            return
        if insert_result is None or ticket.route[1] > len(tokens):
            return
        target = self.runtime._state_prefix_targets[route]
        endpoints = tree._native_convreplay_insert_endpoints(insert_result, request.extra_key)
        stop = len(tokens) // tree.page_size * tree.page_size
        if max(endpoints) != stop or insert_result.total_len not in (0, stop):
            raise ValueError("State insertion result does not cover its producer range")
        if not tree.register_convreplay_source_state_native(insert_result, target,
                group=route[0], endpoint=route[1], generation=ticket.ref.generation):
            return
        runtime = self.runtime
        runtime._state_tree_caches[route] = tree
        runtime._state_tree_nodes[route] = endpoints[route[1]]
        runtime._tree_registered_state_routes.add((*route, ticket.ref.generation))
        runtime._register_value_state(route=route, tree=tree, key=target.key)
        if self.transition.publish(ticket):
            self.pending_inputs.pop(route, None)
        else:
            runtime._detach_state_install(ticket)

    def ready(self, ticket):
        runtime = self.runtime
        tree = runtime._state_tree_caches.get(ticket.route)
        node = runtime._state_tree_nodes.get(ticket.route)
        if tree is None or node is None or ticket.phase != "ready":
            return False
        target = runtime._state_prefix_targets.get(ticket.route)
        if (target is None or node.key.extra_key != target.namespace
                or runtime._state_replica_refs.get(ticket.route) != ticket.ref
                or ticket.route not in runtime._states
                or not runtime.materialized_state_pool.is_live(ticket.ref)):
            return False
        try:
            if (tree.tree_core.node_by_id(node.id) is not node or node.parent is None
                    or node.component_data[ComponentType.FULL].value is None):
                return False
        except KeyError:
            return False
        bindings = getattr(tree, "_convreplay_source_binding_owners", {}).get(
            (*ticket.route, ticket.ref.generation))
        binding = bindings.get(ticket.route[0]) if bindings is not None else None
        return binding is not None and binding.generation == ticket.ref.generation

    def value_view(self, route, *, include_factor=True):
        """Return READY ancestors and, when requested, alternative Factor coverage."""
        node = self.runtime._state_tree_nodes[route]
        tree = self.runtime._state_tree_caches[route]
        depth, states, factor_end = route[1], [], 0
        while node.parent is not None:
            if node.component_data[ComponentType.FULL].value is None:
                states.clear()
                factor_end = 0
            else:
                if depth < route[1] and tree._has_ready_convreplay_state(node, self.runtime.has_source_state):
                    states.append(depth)
                if include_factor and "convreplay_logical_span" in node.component_data[ComponentType.MAMBA].metadata:
                    factor_end = max(factor_end, depth)
            depth -= len(node.key)
            node = node.parent
        store = getattr(self.runtime, "_full_factor_store", None)
        if include_factor and getattr(store, "sparse_factor_routes", False):
            factor_end = store.coverage_to(tree, self.runtime._state_tree_nodes[route],
                                          route[1], exclude=route)
        return tuple(reversed(states)), factor_end

    def restore_entries(self, store, record, endpoint):
        original = store.records.get(record.group)
        if original is None or getattr(original, "node", None) is None:
            target = NativePrefix.from_tokens(record.tokens, namespace=record._extra_key)
            return [(route, ticket) for route, ticket in self.transition.entries.items()
                    if route[1] <= endpoint and self.ready(ticket)
                    and ticket.identity.matches(target.prefix(route[1]))]
        node = original.node
        entries = []
        while node.parent is not None:
            bindings = node.component_data[ComponentType.MAMBA].metadata.get("convreplay_source_states", {})
            for binding in bindings.values():
                route = (binding.group, binding.endpoint)
                ticket = self.transition.entries.get(route)
                if (ticket is not None and route[1] <= endpoint
                        and ticket.ref.generation == binding.generation and self.ready(ticket)):
                    entries.append((route, ticket))
            node = node.parent
        return entries

    def promote(self, store, route, target, rid, temporal, conv):
        record = store.leases[rid]
        receipt = getattr(record, "_information_match", None)
        if (receipt is None or receipt[1] != rid or receipt[0].origin_input_ids is not receipt[2]
                or receipt[0].extra_key != receipt[3]):
            return
        request = receipt[0]
        if not self.matches_request(target, request, route[1]):
            return
        ticket = self.transition.reserve(route, target, rid)
        if ticket is None or not self.reserved(ticket, request):
            return
        runtime, pool = self.runtime, self.runtime.materialized_state_pool
        runtime._state_replica_refs[route] = ticket.ref
        try:
            pool.copy_into_reserved(ticket.ref, temporal=temporal.unsqueeze(1),
                                   conv=[conv.unsqueeze(1)], source_slot=0)
            pool.publish_reserved(ticket.ref)
            slot = pool.storage_index(ticket.ref)
            runtime._states[route] = pool.temporal[:, slot].detach(), pool.conv[0][:, slot].detach()
            if temporal.is_cuda:
                event = torch.cuda.Event()
                event.record()
                runtime._state_ready_events[route] = event
            self.transition.captured(ticket)
            runtime.capture_count += 1
            store.stats["promotions"] += 1
        except Exception:
            if temporal.is_cuda:
                event = torch.cuda.Event()
                event.record()
                runtime._state_ready_events[route] = event
            self.transition.retire(ticket)
            raise

    def detach(self, ticket):
        self.runtime._state_tree_nodes.pop(ticket.route, None)
        self.runtime._group_access.pop(ticket.route[0], None)
        self.runtime._state_shared_lru_ticks.pop(ticket.route, None)
        self.pending_inputs.pop(ticket.route, None)
        self._forget(ticket.route)

    def reset(self):
        self.history.clear()
        self.by_endpoint.clear()
        self.pending_inputs.clear()
        self.unreserved.clear()
        self.runtime._state_tree_nodes.clear()
        self.serial = self.generation = 0
