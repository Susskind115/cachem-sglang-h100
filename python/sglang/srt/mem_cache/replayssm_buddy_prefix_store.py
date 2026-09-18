"""Shared per-layer State/Factor components backed by buddy blocks and slabs."""

import copy
import math
from collections import Counter
from dataclasses import dataclass

import torch
from sglang.srt.mem_cache.replayssm_buddy_pool import (
    ReplaySSMBuddyPool,
    ReplaySSMSlabPool,
    SlabSlot,
)
from sglang.srt.mem_cache.replayssm_paged_tensor import ReplaySSMPagedTensor


@dataclass(frozen=True)
class ComponentSpec:
    shape: tuple
    dtype: torch.dtype
    dtype_bytes: int

    def element_size(self):
        return self.dtype_bytes


class ReplaySSMBuddyPrefixStore:
    layout = "buddy_slab"

    def __init__(
        self,
        *,
        persistent_bytes,
        active_factor_reserve_pages,
        active_temporal,
        active_conv,
        factor_d,
        factor_k,
        factor_g,
        conv_inputs,
        base_conv,
    ):
        self.layers = active_temporal.shape[0]
        self.specs = {"state_temporal": active_temporal}
        self.specs.update(
            {f"state_conv_{i}": value for i, value in enumerate(active_conv)}
        )
        self.specs.update(
            factor_d=factor_d,
            factor_k=factor_k,
            factor_g=factor_g,
            conv_inputs=conv_inputs,
            base_conv=base_conv,
        )
        self.specs = {
            name: ComponentSpec(tuple(value.shape), value.dtype, value.element_size())
            for name, value in self.specs.items()
        }
        self.state_names = tuple(
            name for name in self.specs if name.startswith("state_")
        )
        self.factor_names = tuple(
            name for name in self.specs if name not in self.state_names
        )
        self.component_bytes = {
            name: math.prod(tensor.shape[2:]) * tensor.element_size()
            for name, tensor in self.specs.items()
        }
        self.slab_keys = {}
        for name, tensor in self.specs.items():
            size = self.component_bytes[name]
            if name == "factor_g" and size <= 2048:
                self.slab_keys[name] = (tensor.dtype, size, 65536)
            elif (
                name.startswith("state_conv_") or name == "base_conv"
            ) and size <= 49152:
                self.slab_keys[name] = (tensor.dtype, size, 262144)
        self.buddy = ReplaySSMBuddyPool(persistent_bytes)
        self.slabs = {
            key: ReplaySSMSlabPool(self.buddy, key[1], key[2])
            for key in set(self.slab_keys.values())
        }
        self.allocations = {}
        self.state_frame_bytes = self.payload_bytes(self.state_names)
        self.factor_frame_bytes = (
            (self.payload_bytes(self.factor_names) + 65535) // 65536
        ) * 65536
        self.state_capacity = self._capacity(state=True)
        self.persistent_factor_capacity = self._capacity(state=False)
        if min(self.state_capacity, self.persistent_factor_capacity) < 1:
            raise ValueError(
                "buddy arena must fit a complete State and a complete Factor separately"
            )
        self.active_factor_reserve_pages = active_factor_reserve_pages
        self.first_persistent_factor_page = active_factor_reserve_pages + 1
        self.shared_base_bytes = (
            self.first_persistent_factor_page * self.factor_frame_bytes
        )
        self.backing = torch.empty(
            self.shared_base_bytes + self.buddy.capacity_bytes,
            device=active_temporal.device,
            dtype=torch.uint8,
        )
        self.host_offsets, self.gpu_offsets, self.tensors = {}, {}, {}
        pages = self.first_persistent_factor_page + self.persistent_factor_capacity
        for name, reference in self.specs.items():
            capacity = self.state_capacity if name in self.state_names else pages
            host = torch.full((self.layers, capacity), -1, dtype=torch.int64)
            gpu = torch.zeros_like(host, device=self.backing.device)
            self.host_offsets[name], self.gpu_offsets[name] = host, gpu
            self.tensors[name] = ReplaySSMPagedTensor(
                self.backing,
                reference.dtype,
                reference.shape[2:],
                gpu,
                host,
            )
        cursor = 0
        for name in self.factor_names:
            size = self.component_bytes[name]
            dtype_size = self.specs[name].element_size()
            active_view = (
                self.backing.view(self.specs[name].dtype)
                .narrow(
                    0,
                    cursor // dtype_size,
                    self.layers
                    * self.first_persistent_factor_page
                    * size
                    // dtype_size,
                )
                .view(
                    self.layers,
                    self.first_persistent_factor_page,
                    *self.specs[name].shape[2:],
                )
            )
            self.tensors[name].active_view = active_view
            for page in range(self.first_persistent_factor_page):
                for layer in range(self.layers):
                    self.host_offsets[name][layer, page] = (
                        cursor
                        + (layer * self.first_persistent_factor_page + page) * size
                    ) // dtype_size
            cursor += self.layers * self.first_persistent_factor_page * size
        self.state_temporal = self.tensors["state_temporal"]
        self.state_conv = [
            self.tensors[f"state_conv_{i}"] for i in range(len(active_conv))
        ]
        for name in self.factor_names:
            setattr(self, name, self.tensors[name])
        self._sync_offsets(self.factor_names)

    def payload_bytes(self, names):
        return self.layers * sum(self.component_bytes[name] for name in names)

    @staticmethod
    def rounded_block_bytes(size):
        return 65536 << (((size + 65535) // 65536 - 1).bit_length())

    def required_bytes(self, states, factors):
        large = 0
        slots = Counter()
        for name, size in self.component_bytes.items():
            count = self.layers * (states if name in self.state_names else factors)
            if name in self.slab_keys:
                slots[self.slab_keys[name]] += count
            else:
                large += count * self.rounded_block_bytes(size)
        for (_, slot_size, slab_size), count in slots.items():
            capacity = slab_size // slot_size
            large += (count + capacity - 1) // capacity * slab_size
        return large

    def _capacity(self, *, state):
        payload = self.payload_bytes(self.state_names if state else self.factor_names)
        low, high = 0, self.buddy.capacity_bytes // payload + 1
        while low + 1 < high:
            middle = (low + high) // 2
            if (
                self.required_bytes(middle if state else 0, 0 if state else middle)
                <= self.buddy.capacity_bytes
            ):
                low = middle
            else:
                high = middle
        return low

    def _sync_offsets(self, names):
        # Small synchronous metadata copies cannot race reuse of the host table.
        # Allocations run outside capture; Graphs retain the GPU table addresses.
        for name in names:
            self.gpu_offsets[name].copy_(self.host_offsets[name])

    def _reserve(self, label, names, *, publish=True):
        if label in self.allocations:
            raise ValueError("object is already allocated")
        created = []
        ordered = sorted(
            names, key=lambda n: (n in self.slab_keys, -self.component_bytes[n])
        )
        for name in ordered:
            for layer in range(self.layers):
                key = self.slab_keys.get(name)
                allocation = (
                    self.buddy.allocate(self.component_bytes[name])
                    if key is None
                    else self.slabs[key].allocate()
                )
                if allocation is None:
                    for old_name, _, old in reversed(created):
                        self._release_component(old_name, old)
                    return False
                created.append((name, layer, allocation))
        self.allocations[label] = tuple(created)
        if publish:
            index = label[1] - 1 if label[0] == "state" else label[1]
            for name, layer, allocation in created:
                self.host_offsets[name][layer, index] = (
                    self.shared_base_bytes + allocation.offset
                ) // self.specs[name].element_size()
            self._sync_offsets(names)
        return True

    def _release_component(self, name, allocation):
        if isinstance(allocation, SlabSlot):
            self.slabs[self.slab_keys[name]].release(allocation)
        else:
            self.buddy.release(allocation)

    def _release(self, label, *, publish=True):
        if label not in self.allocations:
            raise ValueError("object is not allocated")
        for name, _, allocation in reversed(self.allocations.pop(label)):
            self._release_component(name, allocation)
        if publish:
            names = self.state_names if label[0] == "state" else self.factor_names
            index = label[1] - 1 if label[0] == "state" else label[1]
            for name in names:
                self.host_offsets[name][:, index] = -1
            # No live Graph may retain a released object's lease. Stale address
            # entries are overwritten on the next reservation before publication.

    def reserve_state(self, slot_id):
        if not 1 <= slot_id <= self.state_capacity:
            raise ValueError("State slot out of range")
        return self._reserve(("state", slot_id), self.state_names)

    def release_state(self, slot_id):
        self._release(("state", slot_id))

    def is_persistent_factor_page(self, page_id):
        return page_id >= self.first_persistent_factor_page

    def reserve_factor(self, page_id):
        if (
            not 0
            <= page_id
            < self.first_persistent_factor_page + self.persistent_factor_capacity
        ):
            raise ValueError("Factor page out of range")
        if not self.is_persistent_factor_page(page_id):
            return True
        return self._reserve(("factor", page_id), self.factor_names)

    def release_factor(self, page_id):
        if self.is_persistent_factor_page(page_id):
            self._release(("factor", page_id))

    def clear_state(self):
        for label in tuple(self.allocations):
            if label[0] == "state":
                self._release(label)

    def clear_factor(self):
        for label in tuple(self.allocations):
            if label[0] == "factor":
                self._release(label)

    def can_fit(self, *, states, factors, released=()):
        if states == 0 and factors == 0:
            return True
        # Fork mutable tables; allocation tuples and address descriptors are immutable.
        # publish=False keeps the shared arena and address tables untouched.
        trial = copy.copy(self)
        trial.buddy = copy.copy(self.buddy)
        trial.buddy.free = [free.copy() for free in self.buddy.free]
        trial.buddy.live = self.buddy.live.copy()
        trial.slabs = {}
        for key, slab in self.slabs.items():
            fork = copy.copy(slab)
            fork.buddy = trial.buddy
            fork.blocks = slab.blocks.copy()
            fork.free = {offset: slots.copy() for offset, slots in slab.free.items()}
            fork.live = slab.live.copy()
            trial.slabs[key] = fork
        trial.allocations = self.allocations.copy()
        for label in released:
            if label in trial.allocations:
                trial._release(label, publish=False)
        for slot in range(self.state_capacity, 0, -1):
            if states and ("state", slot) not in trial.allocations:
                if not trial._reserve(("state", slot), self.state_names, publish=False):
                    return False
                states -= 1
        for page in range(
            self.first_persistent_factor_page,
            self.first_persistent_factor_page + self.persistent_factor_capacity,
        ):
            if factors and ("factor", page) not in trial.allocations:
                if not trial._reserve(
                    ("factor", page), self.factor_names, publish=False
                ):
                    return False
                factors -= 1
        return states == factors == 0

    @property
    def memory_model(self):
        from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
            ReplaySSMMILPMemoryModel,
        )

        large = [0, 0]
        groups = {}
        for name, size in self.component_bytes.items():
            category = 0 if name in self.state_names else 1
            if name in self.slab_keys:
                key = self.slab_keys[name]
                groups.setdefault(key, [0, 0])[category] += self.layers
            else:
                large[category] += self.layers * self.rounded_block_bytes(size)
        return ReplaySSMMILPMemoryModel(
            *large,
            tuple(
                (counts[0], counts[1], key[2] // key[1], key[2])
                for key, counts in sorted(groups.items(), key=lambda item: str(item[0]))
            ),
        )

    @property
    def metadata_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.gpu_offsets.values())

    def usage_counts(self):
        reserved = self.buddy.reserved_bytes
        return {
            "layout": self.layout,
            "state_capacity": self.state_capacity,
            "persistent_factor_capacity": self.persistent_factor_capacity,
            "state_frame_bytes": self.state_frame_bytes,
            "factor_frame_bytes": self.factor_frame_bytes,
            "persistent_budget_bytes": self.buddy.capacity_bytes,
            "capacity_bytes": self.buddy.capacity_bytes,
            "backing_bytes": self.backing.numel(),
            "metadata_bytes": self.metadata_bytes,
            "active_factor_reserve_pages": self.active_factor_reserve_pages,
            "first_persistent_factor_page": self.first_persistent_factor_page,
            "reserved_bytes": reserved,
            "free_bytes": self.buddy.capacity_bytes - reserved,
            "largest_free_block_bytes": self.buddy.largest_free_block_bytes,
            "allocation_count": len(self.allocations),
            "buddy_blocks": len(self.buddy.live),
            "slabs": {
                str(key): {"count": len(pool.blocks), "live_slots": len(pool.live)}
                for key, pool in self.slabs.items()
            },
        }
