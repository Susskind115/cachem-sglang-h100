from types import MethodType, SimpleNamespace
from unittest.mock import patch

import torch
from sglang.srt.layers.attention.linear.gdn_backend import GDNAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    _scatter_replayssm_next_positions,
)
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.mem_cache.replayssm_recovery_bundle import (
    ReplaySSMLogicalStateCursor,
)
from sglang.srt.model_executor.model_runner import ModelRunner


def test_single_replayssm_cursor_scatter_skips_unique():
    write_pos = torch.zeros(8, dtype=torch.int32)
    with patch(
        "sglang.srt.layers.attention.hybrid_linear_attn_backend.torch.unique",
        side_effect=AssertionError("single-slot path must not deduplicate"),
    ):
        _scatter_replayssm_next_positions(
            write_pos,
            torch.tensor([3], dtype=torch.long),
            torch.tensor([7], dtype=torch.int32),
        )
    assert int(write_pos[3]) == 7


def test_duplicate_replayssm_cursor_scatter_preserves_shared_value():
    write_pos = torch.zeros(8, dtype=torch.int32)
    _scatter_replayssm_next_positions(
        write_pos,
        torch.tensor([3, 3], dtype=torch.long),
        torch.tensor([7, 7], dtype=torch.int32),
    )
    assert int(write_pos[3]) == 7


class _LogicalPool:
    def __init__(self, pending_by_cursor, logical_seq_by_cursor=None):
        self.pending_by_cursor = pending_by_cursor
        self.logical_seq_by_cursor = logical_seq_by_cursor or {
            cursor: pending for cursor, pending in pending_by_cursor.items()
        }

    def pending_len(self, cursor):
        return self.pending_by_cursor[cursor]

    def logical_seq_len(self, cursor):
        return self.logical_seq_by_cursor[cursor]

    def advance_many(self, cursors, token_count, *, sync_device=True):
        del sync_device
        for cursor in cursors:
            self.pending_by_cursor[cursor] += token_count
            self.logical_seq_by_cursor[cursor] += token_count


class _StateAllocator:
    def __init__(self, slots):
        self.slots = list(slots)
        self.allocations = 0

    def alloc(self, count):
        assert count == 1
        self.allocations += 1
        if not self.slots:
            return None
        return torch.tensor([self.slots.pop(0)], dtype=torch.int32)


class _ResidentBudget:
    def __init__(self, allow_materialization):
        self.allow_materialization = allow_materialization
        self.decisions = []

    def can_materialize_without_eviction(self, rows, *, reserve_state_slots=0):
        self.requested_rows = rows
        self.reserve_state_slots = reserve_state_slots
        return self.allow_materialization

    def record_auto_decision_with_reserve(
        self, *, rows, reserve_state_slots, materialize
    ):
        self.decisions.append((rows, reserve_state_slots, materialize))
        return False


class _MaterializationPool:
    def __init__(self):
        self.calls = []

    def prepare_for_materialization_many(self, cursors, factor_pages):
        self.calls.append(("prepare_for_materialization", cursors, factor_pages))

    def materialize_many(self, cursors, **kwargs):
        assert self.calls and self.calls[-1][0] == "prepare_for_materialization"
        self.calls.append(("materialize", cursors, kwargs))


def _request(req_pool_idx, *, cursor=None, mamba_pool_idx=None):
    return SimpleNamespace(
        req_pool_idx=torch.tensor(req_pool_idx, dtype=torch.int32),
        mamba_pool_idx=(
            None
            if mamba_pool_idx is None
            else torch.tensor(mamba_pool_idx, dtype=torch.int32)
        ),
        mamba_logical_cursor=cursor,
        mamba_logical_materialize_cursor=None,
        mamba_cow_src_index=None,
        mamba_needs_clear=False,
        mamba_recovery_bundle=None,
        mamba_recovery_factor_span=None,
        mamba_recovery_source_key=None,
        mamba_recovery_source_prefix_len=None,
        mamba_ping_pong_track_buffer=None,
    )


def test_mixed_batch_materializes_only_the_boundary_logical_row():
    lazy_a = object()
    boundary = ReplaySSMLogicalStateCursor(slot_id=5, generation=7)
    lazy_b = object()
    logical_pool = _LogicalPool({lazy_a: 4, boundary: 15, lazy_b: 9})
    allocator = _StateAllocator([17])
    pool = SimpleNamespace(
        replayssm_logical_state_pool=logical_pool,
        mamba_allocator=allocator,
        mamba_pool=SimpleNamespace(
            linear_replayssm_cache_len=16,
            replayssm_is_kda=False,
        ),
        req_index_to_mamba_index_mapping=torch.zeros(8, dtype=torch.int32),
        _replayssm_factor_page_by_req=[31, 32, 33, 34, -1, -1, -1, -1],
    )
    batch = object.__new__(ScheduleBatch)
    batch.req_to_token_pool = pool
    batch.tree_cache = SimpleNamespace(evict=lambda _params: None)
    batch.device = torch.device("cpu")
    reqs = [
        _request(0, cursor=lazy_a),
        _request(1, mamba_pool_idx=7),
        _request(2, cursor=boundary),
        _request(3, cursor=lazy_b),
    ]

    server_args = SimpleNamespace(enable_mamba_extra_buffer=lambda: False)
    with patch(
        "sglang.srt.managers.schedule_batch.get_server_args",
        return_value=server_args,
    ):
        batch._stage_replayssm_logical_states(reqs, [2, 64, 1, 2])

    assert reqs[0].mamba_logical_cursor is lazy_a
    assert reqs[1].mamba_logical_cursor is None
    assert reqs[2].mamba_logical_cursor is None
    assert reqs[2].mamba_logical_materialize_cursor is boundary
    assert int(reqs[2].mamba_pool_idx) == 17
    assert reqs[2].mamba_recovery_source_key == (
        "logical-materialized",
        5,
        7,
        15,
    )
    assert reqs[2].mamba_recovery_source_prefix_len == 15
    assert reqs[3].mamba_logical_cursor is lazy_b
    assert allocator.allocations == 1

    batch._collect_deferred_mamba_cow_and_clear(reqs)

    assert batch.mamba_logical_cursors == [lazy_a, lazy_b]
    assert batch.mamba_logical_row_indices_cpu == [0, 3]
    assert batch.mamba_logical_factor_pages_cpu == [31, 34]
    assert batch.mamba_logical_materialize_cursors == [boundary]
    assert batch.mamba_logical_materialize_factor_pages_cpu == [33]
    torch.testing.assert_close(
        batch.mamba_logical_materialize_state_indices,
        torch.tensor([17], dtype=torch.int32),
    )


def test_mixed_batch_keeps_heterogeneous_pending_lengths_logical():
    cursors = [object(), object(), object()]
    logical_pool = _LogicalPool(dict(zip(cursors, [2, 7, 13])))
    allocator = _StateAllocator([])
    pool = SimpleNamespace(
        replayssm_logical_state_pool=logical_pool,
        mamba_allocator=allocator,
        mamba_pool=SimpleNamespace(
            linear_replayssm_cache_len=16,
            replayssm_is_kda=False,
        ),
        req_index_to_mamba_index_mapping=torch.zeros(8, dtype=torch.int32),
        _replayssm_factor_page_by_req=[41, 42, 43, 44, -1, -1, -1, -1],
    )
    batch = object.__new__(ScheduleBatch)
    batch.req_to_token_pool = pool
    batch.tree_cache = SimpleNamespace(evict=lambda _params: None)
    batch.device = torch.device("cpu")
    reqs = [
        _request(0, cursor=cursors[0]),
        _request(1, mamba_pool_idx=9),
        _request(2, cursor=cursors[1]),
        _request(3, cursor=cursors[2]),
    ]

    server_args = SimpleNamespace(enable_mamba_extra_buffer=lambda: False)
    with patch(
        "sglang.srt.managers.schedule_batch.get_server_args",
        return_value=server_args,
    ):
        batch._stage_replayssm_logical_states(reqs, [1, 1, 1, 1])

    assert [req.mamba_logical_cursor for req in reqs] == [
        cursors[0],
        None,
        cursors[1],
        cursors[2],
    ]
    assert allocator.allocations == 0


def test_mixed_extend_materialize_policy_recovers_only_logical_rows():
    cursors = [
        ReplaySSMLogicalStateCursor(slot_id=5 + index, generation=11)
        for index in range(3)
    ]
    logical_pool = _LogicalPool(dict(zip(cursors, [2, 7, 13])))
    allocator = _StateAllocator([17, 18, 19])
    pool = SimpleNamespace(
        replayssm_logical_state_pool=logical_pool,
        mamba_allocator=allocator,
        mamba_pool=SimpleNamespace(
            linear_replayssm_cache_len=16,
            replayssm_is_kda=False,
        ),
        req_index_to_mamba_index_mapping=torch.zeros(8, dtype=torch.int32),
        req_index_to_replayssm_logical_cursor_mapping=torch.tensor(
            [5, 0, 6, 7, 0, 0, 0, 0], dtype=torch.int32
        ),
        _replayssm_factor_page_by_req=[41, 42, 43, 44, -1, -1, -1, -1],
    )
    batch = object.__new__(ScheduleBatch)
    batch.req_to_token_pool = pool
    batch.tree_cache = SimpleNamespace(evict=lambda _params: None)
    batch.device = torch.device("cpu")
    reqs = [
        _request(0, cursor=cursors[0]),
        _request(1, mamba_pool_idx=9),
        _request(2, cursor=cursors[1]),
        _request(3, cursor=cursors[2]),
    ]

    server_args = SimpleNamespace(
        enable_mamba_extra_buffer=lambda: False,
        linear_replayssm_mixed_extend_policy="materialize",
    )
    with patch(
        "sglang.srt.managers.schedule_batch.get_server_args",
        return_value=server_args,
    ):
        batch._stage_replayssm_logical_states(reqs, [1, 1, 1, 1])

    assert [req.mamba_logical_cursor for req in reqs] == [None, None, None, None]
    assert [req.mamba_logical_materialize_cursor for req in reqs] == [
        cursors[0],
        None,
        cursors[1],
        cursors[2],
    ]
    assert [None if req.mamba_pool_idx is None else int(req.mamba_pool_idx) for req in reqs] == [
        17,
        9,
        18,
        19,
    ]
    assert allocator.allocations == 3
    torch.testing.assert_close(
        pool.req_index_to_replayssm_logical_cursor_mapping[:4],
        torch.zeros(4, dtype=torch.int32),
    )


def test_mixed_extend_auto_policy_respects_state_headroom_without_eviction():
    for allow_materialization in (False, True):
        cursors = [
            ReplaySSMLogicalStateCursor(slot_id=5 + index, generation=11)
            for index in range(2)
        ]
        budget = _ResidentBudget(allow_materialization)
        logical_pool = _LogicalPool(dict(zip(cursors, [2, 7])))
        allocator = _StateAllocator([17, 18])
        pool = SimpleNamespace(
            replayssm_logical_state_pool=logical_pool,
            replayssm_resident_budget=budget,
            mamba_allocator=allocator,
            mamba_pool=SimpleNamespace(
                linear_replayssm_cache_len=16,
                replayssm_is_kda=False,
            ),
            req_index_to_mamba_index_mapping=torch.zeros(4, dtype=torch.int32),
            req_index_to_replayssm_logical_cursor_mapping=torch.tensor(
                [5, 0, 6, 0], dtype=torch.int32
            ),
            _replayssm_factor_page_by_req=[41, 42, 43, -1],
        )
        batch = object.__new__(ScheduleBatch)
        batch.req_to_token_pool = pool
        batch.tree_cache = SimpleNamespace(evict=lambda _params: None)
        batch.device = torch.device("cpu")
        reqs = [
            _request(0, cursor=cursors[0]),
            _request(1, mamba_pool_idx=9),
            _request(2, cursor=cursors[1]),
        ]
        server_args = SimpleNamespace(
            enable_mamba_extra_buffer=lambda: False,
            linear_replayssm_mixed_extend_policy="auto",
        )

        with patch(
            "sglang.srt.managers.schedule_batch.get_server_args",
            return_value=server_args,
        ):
            batch._stage_replayssm_logical_states(reqs, [1, 1, 1])

        assert budget.requested_rows == 2
        assert budget.reserve_state_slots == 0
        assert budget.decisions == [(2, 0, allow_materialization)]
        assert allocator.allocations == (2 if allow_materialization else 0)
        assert [req.mamba_logical_cursor is None for req in reqs] == (
            [True, True, True]
            if allow_materialization
            else [False, True, False]
        )


def test_mixed_extend_auto_policy_reserves_new_extra_buffer_slots():
    cursors = [
        ReplaySSMLogicalStateCursor(slot_id=5 + index, generation=11)
        for index in range(2)
    ]
    budget = _ResidentBudget(False)
    logical_pool = _LogicalPool(dict(zip(cursors, [2, 7])))
    pool = SimpleNamespace(
        replayssm_logical_state_pool=logical_pool,
        replayssm_resident_budget=budget,
        mamba_allocator=_StateAllocator([]),
        mamba_pool=SimpleNamespace(
            linear_replayssm_cache_len=16,
            replayssm_is_kda=False,
        ),
        enable_mamba_extra_buffer_lazy=False,
        mamba_ping_pong_track_buffer_size=2,
        req_index_to_mamba_index_mapping=torch.zeros(4, dtype=torch.int32),
        req_index_to_replayssm_logical_cursor_mapping=torch.tensor(
            [5, 0, 6, 0], dtype=torch.int32
        ),
        _replayssm_factor_page_by_req=[41, 42, 43, -1],
    )
    batch = object.__new__(ScheduleBatch)
    batch.req_to_token_pool = pool
    batch.tree_cache = SimpleNamespace(evict=lambda _params: None)
    batch.device = torch.device("cpu")
    reqs = [
        _request(0, cursor=cursors[0]),
        _request(1, mamba_pool_idx=9),
        _request(2, cursor=cursors[1]),
    ]
    reqs[1].mamba_ping_pong_track_buffer = torch.tensor([21, 22])
    server_args = SimpleNamespace(
        enable_mamba_extra_buffer=lambda: True,
        linear_replayssm_mixed_extend_policy="auto",
    )

    with patch(
        "sglang.srt.managers.schedule_batch.get_server_args",
        return_value=server_args,
    ), patch(
        "sglang.srt.managers.schedule_batch.get_exec",
        return_value=SimpleNamespace(
            mamba=SimpleNamespace(mamba_track_interval=256)
        ),
    ):
        batch._stage_replayssm_logical_states(reqs, [1, 1, 1])

    assert budget.requested_rows == 2
    assert budget.reserve_state_slots == 4
    assert budget.decisions == [(2, 4, False)]
    assert [req.mamba_logical_cursor is None for req in reqs] == [False, True, False]


def test_mixed_decode_advances_cursors_until_only_local_boundary_materializes():
    lazy = ReplaySSMLogicalStateCursor(slot_id=4, generation=3)
    boundary = ReplaySSMLogicalStateCursor(slot_id=5, generation=7)
    logical_pool = _LogicalPool(
        {lazy: 4, boundary: 14},
        {lazy: 196, boundary: 206},
    )
    allocator = _StateAllocator([17])
    pool = SimpleNamespace(
        replayssm_logical_state_pool=logical_pool,
        mamba_allocator=allocator,
        mamba_pool=SimpleNamespace(
            linear_replayssm_cache_len=16,
            replayssm_is_kda=False,
        ),
        req_index_to_mamba_index_mapping=torch.zeros(4, dtype=torch.int32),
        _replayssm_factor_page_by_req=[31, 32, 33, -1],
    )
    batch = object.__new__(ScheduleBatch)
    batch.req_to_token_pool = pool
    batch.tree_cache = SimpleNamespace(evict=lambda _params: None)
    batch.device = torch.device("cpu")
    reqs = [
        _request(0, cursor=lazy),
        _request(1, mamba_pool_idx=9),
        _request(2, cursor=boundary),
    ]
    server_args = SimpleNamespace(enable_mamba_extra_buffer=lambda: False)

    with patch(
        "sglang.srt.managers.schedule_batch.get_server_args",
        return_value=server_args,
    ):
        batch._stage_replayssm_logical_states(reqs, [1, 1, 1])
        batch._collect_deferred_mamba_cow_and_clear(reqs)

        first_forward = SimpleNamespace(
            mamba_logical_cursors=batch.mamba_logical_cursors,
            mamba_logical_row_indices_cpu=batch.mamba_logical_row_indices_cpu,
            mamba_logical_row_indices=None,
            mamba_logical_factor_pages_cpu=batch.mamba_logical_factor_pages_cpu,
            mamba_logical_conv_indices=None,
            mamba_logical_checkpoint_indices=None,
            mamba_logical_factor_pages=None,
            mamba_logical_factor_lengths=None,
            mamba_factor_continuation_tokens=None,
            forward_mode=SimpleNamespace(is_extend=lambda: False),
        )
        runner = object.__new__(ModelRunner)
        runner.req_to_token_pool = pool
        runner._finalize_mamba_factor_continuation(first_forward)

        assert logical_pool.pending_len(lazy) == 5
        assert logical_pool.pending_len(boundary) == 15
        assert logical_pool.logical_seq_len(lazy) == 197
        assert logical_pool.logical_seq_len(boundary) == 207
        assert reqs[0].mamba_logical_cursor is lazy
        assert reqs[2].mamba_logical_cursor is boundary

        batch._stage_replayssm_logical_states(reqs, [1, 1, 1])
        batch._collect_deferred_mamba_cow_and_clear(reqs)

    assert batch.mamba_logical_cursors == [lazy]
    assert batch.mamba_logical_row_indices_cpu == [0]
    assert reqs[0].mamba_logical_cursor is lazy
    assert reqs[2].mamba_logical_cursor is None
    assert reqs[2].mamba_logical_materialize_cursor is None
    assert batch.mamba_logical_materialize_cursors == [boundary]
    assert int(reqs[2].mamba_pool_idx) == 17
    assert allocator.allocations == 1


def test_extra_buffer_keeps_short_rows_lazy_except_decode_track_boundary():
    lazy = object()
    tracking_boundary = ReplaySSMLogicalStateCursor(slot_id=6, generation=11)
    logical_pool = _LogicalPool(
        {lazy: 4, tracking_boundary: 4},
        {lazy: 196, tracking_boundary: 255},
    )
    allocator = _StateAllocator([17])
    pool = SimpleNamespace(
        replayssm_logical_state_pool=logical_pool,
        mamba_allocator=allocator,
        mamba_pool=SimpleNamespace(
            linear_replayssm_cache_len=16,
            replayssm_is_kda=False,
        ),
        req_index_to_mamba_index_mapping=torch.zeros(4, dtype=torch.int32),
        _replayssm_factor_page_by_req=[31, 32, -1, -1],
    )
    batch = object.__new__(ScheduleBatch)
    batch.req_to_token_pool = pool
    batch.tree_cache = SimpleNamespace(evict=lambda _params: None)
    batch.device = torch.device("cpu")
    reqs = [_request(0, cursor=lazy), _request(1, cursor=tracking_boundary)]
    server_args = SimpleNamespace(enable_mamba_extra_buffer=lambda: True)
    exec_config = SimpleNamespace(
        mamba=SimpleNamespace(mamba_track_interval=256)
    )

    with (
        patch(
            "sglang.srt.managers.schedule_batch.get_server_args",
            return_value=server_args,
        ),
        patch(
            "sglang.srt.managers.schedule_batch.get_exec",
            return_value=exec_config,
        ),
    ):
        batch._stage_replayssm_logical_states(reqs, [1, 1])

    assert reqs[0].mamba_logical_cursor is lazy
    assert reqs[1].mamba_logical_cursor is None
    assert reqs[1].mamba_logical_materialize_cursor is tracking_boundary
    assert int(reqs[1].mamba_pool_idx) == 17
    assert reqs[1].mamba_recovery_source_key == (
        "logical-materialized",
        6,
        11,
        255,
    )
    assert reqs[1].mamba_recovery_source_prefix_len == 255
    assert allocator.allocations == 1


def test_boundary_materialization_prepares_only_required_factor_pages_first():
    cursor = object()
    logical_pool = _MaterializationPool()
    mamba_pool = SimpleNamespace(
        mamba_cache=SimpleNamespace(
            temporal=torch.empty(1),
            conv=torch.empty(1),
        ),
        replayssm_write_pos=torch.full((32,), -1, dtype=torch.int32),
    )
    pool = SimpleNamespace(
        device=torch.device("cpu"),
        replayssm_logical_state_pool=logical_pool,
        mamba_pool=mamba_pool,
        translate_mamba_indices=lambda indices: indices,
    )
    runner = object.__new__(ModelRunner)
    runner.req_to_token_pool = pool
    runner.is_draft_worker = False
    runner.dtype = torch.float32
    forward_mode = SimpleNamespace(
        is_target_verify=lambda: False,
        is_draft_extend_v2=lambda: False,
        is_extend=lambda: False,
    )
    forward_batch = SimpleNamespace(
        forward_mode=forward_mode,
        mamba_logical_materialize_cursors=[cursor],
        mamba_logical_materialize_factor_pages_cpu=[33],
        mamba_logical_materialize_state_indices=torch.tensor(
            [17], dtype=torch.int32
        ),
        mamba_logical_cursors=None,
    )

    with patch(
        "sglang.srt.model_executor.model_runner.HybridReqToTokenPool",
        type(pool),
    ):
        runner._maybe_execute_deferred_mamba_cow_and_clear(forward_batch)

    assert logical_pool.calls[0] == (
        "prepare_for_materialization",
        [cursor],
        [33],
    )
    assert logical_pool.calls[1][0:2] == ("materialize", [cursor])
    torch.testing.assert_close(
        logical_pool.calls[1][2]["active_slots"],
        torch.tensor([17], dtype=torch.long),
    )
    assert int(mamba_pool.replayssm_write_pos[17]) == 0
    assert forward_batch.mamba_logical_materialize_cursors is None
    assert forward_batch.mamba_logical_materialize_factor_pages_cpu is None
    assert forward_batch.mamba_logical_materialize_state_indices is None


def test_mixed_decode_dispatches_compact_rows_and_restores_batch_order():
    logical_rows = torch.tensor([0, 2], dtype=torch.long)
    metadata = SimpleNamespace(
        has_mamba_track_mask=False,
        mamba_cache_indices=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        replayssm_write_pos=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        replayssm_force_flush=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
        replayssm_factor_page_indices=torch.tensor(
            [20, 21, 22, 23], dtype=torch.int32
        ),
        replayssm_logical_conv_indices=torch.tensor([5, 6], dtype=torch.int32),
        replayssm_logical_checkpoint_indices=torch.tensor(
            [7, 8], dtype=torch.int32
        ),
    )
    layer_cache = SimpleNamespace(
        conv=[torch.empty(1)],
        temporal=torch.empty(1),
    )
    logical_pool = SimpleNamespace(
        conv=[[torch.empty(1)]],
        bundle_pool=SimpleNamespace(temporal=[torch.empty(1)]),
    )
    backend = object.__new__(GDNAttnBackend)
    backend.forward_metadata = metadata
    backend.req_to_token_pool = SimpleNamespace(
        mamba2_layer_cache=lambda _layer_id: layer_cache,
        mamba2_layer_index=lambda _layer_id: 0,
        replayssm_logical_state_pool=logical_pool,
    )
    calls = []

    def fake_forward(self, _layer, mixed_qkv, a, b, **kwargs):
        calls.append((mixed_qkv.clone(), a.clone(), b.clone(), kwargs))
        return mixed_qkv[:, :1].view(1, mixed_qkv.shape[0], 1, 1)

    backend._forward_decode_with_state = MethodType(fake_forward, backend)
    forward_batch = SimpleNamespace(
        mamba_logical_cursors=[object(), object()],
        mamba_logical_row_indices=logical_rows,
        mamba_logical_factor_lengths=torch.tensor([4, 9], dtype=torch.int32),
        mamba_logical_factor_pages=torch.tensor([30, 31], dtype=torch.int32),
        batch_size=4,
    )
    mixed_qkv = torch.tensor([[10.0], [11.0], [12.0], [13.0]])
    gates = torch.arange(4, dtype=torch.float32).view(4, 1)
    layer = SimpleNamespace(layer_id=0)

    output = backend.forward_decode(layer, forward_batch, mixed_qkv, gates, gates)

    torch.testing.assert_close(output.flatten(), mixed_qkv.flatten())
    assert len(calls) == 2
    torch.testing.assert_close(calls[0][0].flatten(), torch.tensor([10.0, 12.0]))
    torch.testing.assert_close(calls[1][0].flatten(), torch.tensor([11.0, 13.0]))
    torch.testing.assert_close(
        calls[0][3]["state_cache_indices"], torch.tensor([7, 8], dtype=torch.int32)
    )
    torch.testing.assert_close(
        calls[1][3]["state_cache_indices"],
        torch.tensor([11, 13], dtype=torch.int32),
    )


def test_mixed_decode_tracks_only_through_the_physical_state_pool():
    logical_rows = torch.tensor([0, 2], dtype=torch.long)
    metadata = SimpleNamespace(
        has_mamba_track_mask=True,
        mamba_cache_indices=torch.tensor([0, 11, 0, 13], dtype=torch.int32),
        mamba_track_indices=torch.tensor([20, 21, 22, 23], dtype=torch.int32),
        replayssm_write_pos=torch.tensor([0, 2, 0, 4], dtype=torch.int32),
        replayssm_force_flush=torch.tensor([0, 1, 0, 0], dtype=torch.int32),
        replayssm_factor_page_indices=torch.tensor(
            [0, 31, 0, 33], dtype=torch.int32
        ),
        replayssm_logical_conv_indices=torch.tensor([5, 6], dtype=torch.int32),
        replayssm_logical_checkpoint_indices=torch.tensor(
            [7, 8], dtype=torch.int32
        ),
    )
    physical_conv = torch.empty(1)
    physical_temporal = torch.empty(1)
    layer_cache = SimpleNamespace(
        conv=[physical_conv],
        temporal=physical_temporal,
    )
    logical_pool = SimpleNamespace(
        conv=[[torch.empty(1)]],
        bundle_pool=SimpleNamespace(temporal=[torch.empty(1)]),
    )
    backend = object.__new__(GDNAttnBackend)
    backend.forward_metadata = metadata
    backend.req_to_token_pool = SimpleNamespace(
        mamba2_layer_cache=lambda _layer_id: layer_cache,
        mamba2_layer_index=lambda _layer_id: 0,
        replayssm_logical_state_pool=logical_pool,
    )
    track_calls = []

    def fake_forward(self, _layer, mixed_qkv, _a, _b, **_kwargs):
        return mixed_qkv[:, :1].view(1, mixed_qkv.shape[0], 1, 1)

    def fake_track(
        self, forward_batch, conv_states, ssm_states, cache_indices, layer_id
    ):
        track_calls.append(
            (forward_batch, conv_states, ssm_states, cache_indices.clone(), layer_id)
        )

    backend._forward_decode_with_state = MethodType(fake_forward, backend)
    backend._track_mamba_state_decode = MethodType(fake_track, backend)
    forward_batch = SimpleNamespace(
        mamba_logical_cursors=[object(), object()],
        mamba_logical_row_indices=logical_rows,
        mamba_logical_factor_lengths=torch.tensor([4, 9], dtype=torch.int32),
        mamba_logical_factor_pages=torch.tensor([30, 31], dtype=torch.int32),
        mamba_track_mask=torch.tensor([False, True, False, False]),
        batch_size=4,
    )
    values = torch.arange(4, dtype=torch.float32).view(4, 1)

    backend.forward_decode(
        SimpleNamespace(layer_id=9), forward_batch, values, values, values
    )

    assert len(track_calls) == 1
    assert track_calls[0][1] is physical_conv
    assert track_calls[0][2] is physical_temporal
    torch.testing.assert_close(track_calls[0][3], metadata.mamba_cache_indices)
    assert track_calls[0][4] == 9


def test_mixed_extend_reuses_partition_plan_and_restores_token_order():
    metadata = SimpleNamespace(
        has_mamba_track_mask=True,
        mamba_cache_indices=torch.tensor([10, 11, 12, 13], dtype=torch.int32),
        replayssm_write_pos=torch.tensor([1, 2, 3, 4], dtype=torch.int32),
        replayssm_force_flush=torch.tensor([0, 1, 0, 1], dtype=torch.int32),
        replayssm_factor_page_indices=torch.tensor(
            [20, 21, 22, 23], dtype=torch.int32
        ),
        mamba_track_mask_indices=None,
        conv_states_mask_indices=None,
    )
    backend = object.__new__(GDNAttnBackend)
    backend.forward_metadata = metadata
    backend.kernel_dispatcher = SimpleNamespace(extend_uses_state_checkpoints=False)
    backend._init_track_conv_indices = MethodType(
        lambda self, _query_start, _batch: torch.tensor([0], dtype=torch.long),
        backend,
    )
    backend._init_track_ssm_indices = MethodType(
        lambda self, _indices, _batch: (
            torch.empty(0, dtype=torch.long),
            torch.empty(0, dtype=torch.long),
            torch.tensor([0], dtype=torch.long),
            torch.tensor([21], dtype=torch.long),
        ),
        backend,
    )
    calls = []

    def fake_forward(self, _layer, subset_batch, mixed_qkv, a, b, **_kwargs):
        calls.append(
            (
                subset_batch.mamba_logical_cursors is not None,
                mixed_qkv.clone(),
                list(subset_batch.extend_seq_lens_cpu),
                self.forward_metadata.query_start_loc.clone(),
                self.forward_metadata.has_mamba_track_mask,
                (
                    None
                    if subset_batch.mamba_track_mask is None
                    else subset_batch.mamba_track_mask.clone()
                ),
                id(subset_batch),
            )
        )
        return mixed_qkv[:, :1].view(1, mixed_qkv.shape[0], 1, 1)

    backend._forward_extend_impl = MethodType(fake_forward, backend)
    forward_batch = SimpleNamespace(
        mamba_logical_cursors=[object(), object()],
        mamba_logical_row_indices_cpu=[0, 2],
        mamba_logical_row_indices=torch.tensor([0, 2], dtype=torch.long),
        mamba_logical_factor_pages_cpu=[30, 31],
        mamba_logical_factor_pages=torch.tensor([30, 31], dtype=torch.int32),
        mamba_logical_factor_lengths=torch.tensor([4, 9], dtype=torch.int32),
        mamba_factor_continuation_tokens=3,
        mamba_factor_capture_tokens=None,
        mamba_track_mask=torch.tensor([False, True, False, False]),
        mamba_track_indices=torch.tensor([20, 21, 22, 23], dtype=torch.int32),
        mamba_track_seqlens=torch.tensor([0, 64, 0, -1], dtype=torch.int64),
        batch_size=4,
        extend_seq_lens_cpu=[2, 1, 3, 2],
        extend_seq_lens=torch.tensor([2, 1, 3, 2], dtype=torch.int32),
        extend_prefix_lens=torch.tensor([8, 0, 12, 4], dtype=torch.int32),
        req_pool_indices=torch.tensor([0, 1, 2, 3], dtype=torch.int32),
        seq_lens=torch.tensor([10, 1, 15, 6], dtype=torch.int32),
    )
    mixed_qkv = torch.arange(8, dtype=torch.float32).view(8, 1)
    gates = torch.arange(8, dtype=torch.float32).view(8, 1)

    output = backend.forward_extend(
        SimpleNamespace(layer_id=0), forward_batch, mixed_qkv, gates, gates
    )

    torch.testing.assert_close(output.flatten(), mixed_qkv.flatten())
    assert len(calls) == 2
    assert calls[0][0] is True
    torch.testing.assert_close(
        calls[0][1].flatten(), torch.tensor([0.0, 1.0, 3.0, 4.0, 5.0])
    )
    assert calls[0][2] == [2, 3]
    torch.testing.assert_close(
        calls[0][3], torch.tensor([0, 2, 5], dtype=torch.int32)
    )
    assert calls[1][0] is False
    torch.testing.assert_close(
        calls[1][1].flatten(), torch.tensor([2.0, 6.0, 7.0])
    )
    assert calls[1][2] == [1, 2]
    torch.testing.assert_close(
        calls[1][3], torch.tensor([0, 1, 3], dtype=torch.int32)
    )
    assert calls[0][4] is False
    assert calls[0][5] is None
    assert calls[1][4] is True
    torch.testing.assert_close(calls[1][5], torch.tensor([True, False]))

    plan = backend._mixed_extend_plan
    subset_ids = [call[6] for call in calls]
    calls.clear()
    second_output = backend.forward_extend(
        SimpleNamespace(layer_id=1), forward_batch, mixed_qkv, gates, gates
    )

    torch.testing.assert_close(second_output, output)
    assert backend._mixed_extend_plan is plan
    assert [call[6] for call in calls] == subset_ids

    backend.forward_metadata = SimpleNamespace(**vars(metadata))
    calls.clear()
    third_output = backend.forward_extend(
        SimpleNamespace(layer_id=2), forward_batch, mixed_qkv, gates, gates
    )

    torch.testing.assert_close(third_output, output)
    assert backend._mixed_extend_plan is not plan
