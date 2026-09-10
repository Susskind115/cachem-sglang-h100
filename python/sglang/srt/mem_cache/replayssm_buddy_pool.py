"""Deterministic buddy blocks and reclaimable typed slabs for prefix HBM."""

from dataclasses import dataclass


@dataclass(frozen=True)
class BuddyBlock:
    offset: int
    size: int
    generation: int


class ReplaySSMBuddyPool:
    def __init__(self, capacity_bytes: int, block_bytes: int = 65536):
        if block_bytes < 1 or block_bytes & (block_bytes - 1):
            raise ValueError("buddy block size must be a power of two")
        self.block_bytes = block_bytes
        self.capacity_bytes = capacity_bytes // block_bytes * block_bytes
        if self.capacity_bytes < block_bytes:
            raise ValueError("buddy pool must fit one base block")
        self.max_order = (self.capacity_bytes // block_bytes).bit_length() - 1
        self.generation = 0
        self.clear()

    def clear(self):
        self.free = [set() for _ in range(self.max_order + 1)]
        self.live = {}
        cursor, remaining = 0, self.capacity_bytes // self.block_bytes
        while remaining:
            order = remaining.bit_length() - 1
            while cursor and cursor % (1 << order):
                order -= 1
            self.free[order].add(cursor)
            cursor += 1 << order
            remaining -= 1 << order

    def allocate(self, size: int) -> BuddyBlock | None:
        if size < 1:
            raise ValueError("allocation size must be positive")
        units = (size + self.block_bytes - 1) // self.block_bytes
        wanted = (units - 1).bit_length()
        found = next(
            (o for o in range(wanted, self.max_order + 1) if self.free[o]), None
        )
        if found is None:
            return None
        cursor = min(self.free[found])
        self.free[found].remove(cursor)
        while found > wanted:
            found -= 1
            self.free[found].add(cursor + (1 << found))
        self.generation += 1
        block = BuddyBlock(
            cursor * self.block_bytes, (1 << wanted) * self.block_bytes, self.generation
        )
        self.live[block.offset] = block
        return block

    def release(self, block: BuddyBlock):
        if self.live.get(block.offset) != block:
            raise ValueError("stale or already released buddy block")
        del self.live[block.offset]
        cursor = block.offset // self.block_bytes
        order = (block.size // self.block_bytes).bit_length() - 1
        while order < self.max_order:
            buddy = cursor ^ (1 << order)
            if buddy not in self.free[order]:
                break
            self.free[order].remove(buddy)
            cursor = min(cursor, buddy)
            order += 1
        self.free[order].add(cursor)

    @property
    def reserved_bytes(self):
        return sum(block.size for block in self.live.values())

    @property
    def largest_free_block_bytes(self):
        return max(
            (
                (1 << order) * self.block_bytes
                for order, free in enumerate(self.free)
                if free
            ),
            default=0,
        )


@dataclass(frozen=True)
class SlabSlot:
    block: BuddyBlock
    index: int
    offset: int
    generation: int


class ReplaySSMSlabPool:
    def __init__(self, buddy: ReplaySSMBuddyPool, slot_bytes: int, slab_bytes: int):
        if (
            not 0 < slot_bytes <= slab_bytes
            or slab_bytes & (slab_bytes - 1)
            or slab_bytes < buddy.block_bytes
        ):
            raise ValueError("slab size must be a power of two and fit a slot")
        self.buddy = buddy
        self.slot_bytes = slot_bytes
        self.slab_bytes = slab_bytes
        self.slots_per_slab = slab_bytes // slot_bytes
        self.blocks = {}
        self.free = {}
        self.live = {}
        self.generation = 0

    def allocate(self) -> SlabSlot | None:
        offset = next(
            (offset for offset in sorted(self.free) if self.free[offset]), None
        )
        if offset is None:
            block = self.buddy.allocate(self.slab_bytes)
            if block is None:
                return None
            offset = block.offset
            self.blocks[offset] = block
            self.free[offset] = set(range(self.slots_per_slab))
        index = min(self.free[offset])
        self.free[offset].remove(index)
        self.generation += 1
        slot = SlabSlot(
            self.blocks[offset],
            index,
            offset + index * self.slot_bytes,
            self.generation,
        )
        self.live[slot.offset] = slot
        return slot

    def release(self, slot: SlabSlot):
        if self.live.get(slot.offset) != slot:
            raise ValueError("stale or already released slab slot")
        del self.live[slot.offset]
        offset = slot.block.offset
        self.free[offset].add(slot.index)
        if len(self.free[offset]) == self.slots_per_slab:
            del self.free[offset]
            del self.blocks[offset]
            self.buddy.release(slot.block)
