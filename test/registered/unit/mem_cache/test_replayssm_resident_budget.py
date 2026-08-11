from types import SimpleNamespace

import torch
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.srt.mem_cache.replayssm_resident_budget import ReplaySSMResidentBudget


class _AvailablePool:
    def __init__(self, *, capacity: int, available: int):
        self.capacity = capacity
        self._available = available

    def available_size(self) -> int:
        return self._available


def test_resident_budget_accounts_live_bytes_and_guards_materialization():
    mamba_allocator = SimpleNamespace(size=4, available_size=lambda: 3)
    factor_allocator = ReplaySSMFactorPageAllocator(size=6)
    mutable_pages = factor_allocator.alloc(2, owner="request")
    factor_allocator.freeze(mutable_pages[0], owner="request", length=4)

    bundle_pool = SimpleNamespace(
        checkpoint_capacity=2,
        endpoint_capacity=4,
        temporal=torch.empty(2, 3, 3, dtype=torch.float32),
        conv=[torch.empty(2, 5, 4, dtype=torch.bfloat16)],
        available_checkpoint_size=lambda: 1,
        available_endpoint_size=lambda: 3,
    )
    logical_pool = _AvailablePool(capacity=5, available=4)
    logical_pool.conv = [torch.empty(2, 6, 4, dtype=torch.bfloat16)]
    virtual_table = _AvailablePool(capacity=6, available=5)
    virtual_store = SimpleNamespace(table=virtual_table)

    budget = ReplaySSMResidentBudget(
        mamba_allocator=mamba_allocator,
        factor_allocator=factor_allocator,
        bundle_pool=bundle_pool,
        logical_pool=logical_pool,
        virtual_state_store=virtual_store,
        active_temporal=torch.empty(2, 5, 3, dtype=torch.float32),
        active_conv=[torch.empty(2, 5, 4, dtype=torch.bfloat16)],
        factor_d=torch.empty(2, 7, 3, dtype=torch.float32),
        factor_k=torch.empty(2, 7, 2, dtype=torch.bfloat16),
        factor_g=torch.empty(2, 7, dtype=torch.float32),
        conv_inputs=torch.empty(2, 7, 5, dtype=torch.float16),
        base_conv=torch.empty(2, 7, 4, dtype=torch.float32),
    )

    assert budget.can_materialize_without_eviction(3)
    assert not budget.can_materialize_without_eviction(4)
    assert budget.can_materialize_without_eviction(1, reserve_state_slots=2)
    assert not budget.can_materialize_without_eviction(2, reserve_state_slots=2)
    assert budget.record_auto_decision(rows=2, materialize=True)
    assert budget.record_auto_decision_with_reserve(
        rows=1, reserve_state_slots=2, materialize=False
    )
    snapshot = budget.snapshot()

    assert snapshot.active_states.live_items == 1
    assert snapshot.active_states.bytes_per_item == 40
    assert snapshot.factor_pages.live_items == 2
    assert snapshot.factor_pages.bytes_per_item == 92
    assert snapshot.mutable_factor_pages == 1
    assert snapshot.frozen_factor_pages == 1
    assert snapshot.checkpoints.live_items == 1
    assert snapshot.endpoint_conv.live_items == 1
    assert snapshot.logical_cursors.live_items == 1
    assert snapshot.virtual_states == 1
    assert snapshot.auto_materialize_batches == 1
    assert snapshot.auto_materialize_rows == 2
    assert snapshot.auto_lazy_batches == 1
    assert snapshot.auto_lazy_rows == 1
    assert snapshot.last_auto_requested_rows == 1
    assert snapshot.last_auto_free_state_slots == 3
    assert snapshot.last_auto_reserved_state_slots == 2
    assert snapshot.last_auto_materialized is False
    assert snapshot.free_state_bytes == 3 * 40
    assert snapshot.live_bytes == sum(
        usage.live_bytes
        for usage in (
            snapshot.active_states,
            snapshot.factor_pages,
            snapshot.checkpoints,
            snapshot.endpoint_conv,
            snapshot.logical_cursors,
        )
    )
