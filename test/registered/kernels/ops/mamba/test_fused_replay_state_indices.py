"""fused_replay_state_indices must be bit-identical to the unfused prep.

The unfused reference is the exact op sequence ``_replay_metadata`` used to
launch for the static hybrid pool:

    req_pool_indices[valid_bs:total_bs] = 0        # zero padded rows (side effect)
    mamba_indices = mapping[req_pool_indices]      # get_mamba_indices gather
    # identity v2p translate (static pool)
    mamba_indices[valid_bs:] = -1                  # padding sentinel
    state_indices[:total_bs].copy_(mamba_indices)

The two paths must agree bit-for-bit, INCLUDING the side effect of zeroing the
padded rows of the static ``req_pool_indices`` replay buffer — captured kernels
gather with that buffer, so a non-zeroed padded row is a delayed illegal memory
access, not a visible diff. Both paths run on guard-padded buffers across a
bs x num_padding matrix (non-power-of-two sizes exercise the BS_UPPER masking):

1. the produced state indices are identical over the whole ``[0, total_bs)``
   range (padding sentinel rows included);
2. the ``req_pool_indices`` buffer ends up identical (padded rows zeroed);
3. neither buffer is written beyond ``total_bs`` (guard tails stay intact).
"""

import unittest

import torch

from sglang.kernels.ops.mamba.mamba_state_indices_triton import (
    fused_replay_state_indices,
    fused_replayssm_decode_graph_input_staging,
    fused_replayssm_replay_metadata,
)
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=5, stage="base-b-kernel-unit", runner_config="1-gpu-large")

# Guard tail appended to every buffer; must stay untouched by both paths.
_GUARD = 8
_GUARD_SENTINEL = -7777
# Poison for the out buffer so unwritten cells inside [0, total_bs) are caught.
_OUT_POISON = -12345

_REQ_POOL_SIZE = 160
_MAMBA_POOL_SIZE = 4096


def _reference_chain(
    req_pool_indices: torch.Tensor,
    mapping: torch.Tensor,
    out_buf: torch.Tensor,
    valid_bs: int,
    total_bs: int,
) -> None:
    """Replicates the _replay_metadata reference ops, in order, in place."""
    req_pool_indices[valid_bs:total_bs] = 0
    mamba_indices = mapping[req_pool_indices[:total_bs]]
    # static pool: _translate_mamba_indices is the identity
    mamba_indices[valid_bs:] = -1
    out_buf[: len(mamba_indices)].copy_(mamba_indices)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA (triton kernel)")
class TestFusedReplayStateIndices(CustomTestCase):
    def _run_case(self, total_bs: int, num_padding: int, seed: int) -> None:
        device = torch.device("cuda")
        gen = torch.Generator(device="cpu").manual_seed(seed)
        valid_bs = total_bs - num_padding

        # Production dtypes: req_pool_indices int64 (static replay buffer),
        # req_index_to_mamba_index_mapping int32, state_indices_list int32.
        req_pool = torch.randint(
            0, _REQ_POOL_SIZE, (total_bs + _GUARD,), generator=gen, dtype=torch.int64
        )
        req_pool[total_bs:] = _GUARD_SENTINEL
        mapping = torch.randint(
            0, _MAMBA_POOL_SIZE, (_REQ_POOL_SIZE,), generator=gen, dtype=torch.int32
        )
        out = torch.full((total_bs + _GUARD,), _OUT_POISON, dtype=torch.int32)

        req_pool_ref = req_pool.to(device)
        req_pool_fused = req_pool.to(device)
        mapping_dev = mapping.to(device)
        out_ref = out.to(device)
        out_fused = out.to(device)

        _reference_chain(
            req_pool_indices=req_pool_ref,
            mapping=mapping_dev,
            out_buf=out_ref,
            valid_bs=valid_bs,
            total_bs=total_bs,
        )
        returned = fused_replay_state_indices(
            req_pool_indices=req_pool_fused,
            mamba_index_mapping=mapping_dev,
            out_state_indices=out_fused,
            valid_bs=valid_bs,
            total_bs=total_bs,
        )
        torch.cuda.synchronize()

        case = f"{total_bs=} {num_padding=} {seed=}"
        # 1. state indices bit-identical over [0, total_bs), sentinels included
        self.assertTrue(
            torch.equal(out_ref[:total_bs], out_fused[:total_bs]),
            f"state indices mismatch ({case}):\n"
            f"  ref   {out_ref[:total_bs].tolist()}\n"
            f"  fused {out_fused[:total_bs].tolist()}",
        )
        # The returned view is what _replay_metadata forwards downstream.
        self.assertTrue(
            torch.equal(returned, out_fused[:total_bs]),
            f"returned view is not the filled buffer ({case})",
        )
        # 2. req_pool_indices side effect bit-identical (padded rows zeroed)
        self.assertTrue(
            torch.equal(req_pool_ref[:total_bs], req_pool_fused[:total_bs]),
            f"req_pool_indices mismatch ({case}):\n"
            f"  ref   {req_pool_ref[:total_bs].tolist()}\n"
            f"  fused {req_pool_fused[:total_bs].tolist()}",
        )
        # Explicit re-statement of the contract, independent of the reference:
        self.assertTrue(
            (req_pool_fused[valid_bs:total_bs] == 0).all(),
            f"padded req_pool_indices rows not zeroed ({case})",
        )
        self.assertTrue(
            (out_fused[valid_bs:total_bs] == -1).all(),
            f"padding sentinel rows not -1 ({case})",
        )
        self.assertFalse(
            (out_fused[:total_bs] == _OUT_POISON).any(),
            f"unwritten cells inside [0, total_bs) ({case})",
        )
        # 3. no out-of-range writes past total_bs (BS_UPPER > total_bs masking)
        for name, buf in (("req_pool", req_pool_fused), ("out", out_fused)):
            expected = _GUARD_SENTINEL if name == "req_pool" else _OUT_POISON
            self.assertTrue(
                (buf[total_bs:] == expected).all(),
                f"{name} guard tail clobbered ({case}): {buf[total_bs:].tolist()}",
            )

    def test_matrix(self):
        # Non-power-of-two sizes (7, 33) exercise the BS_UPPER in_range mask;
        # num_padding sweeps none / one / half / all-but-one padded rows.
        for total_bs in (1, 2, 7, 32, 33):
            paddings = sorted(
                {0, 1, total_bs // 2, total_bs - 1} & set(range(total_bs))
            )
            for num_padding in paddings:
                for seed in (0, 1, 2):
                    with self.subTest(
                        total_bs=total_bs, num_padding=num_padding, seed=seed
                    ):
                        self._run_case(
                            total_bs=total_bs, num_padding=num_padding, seed=seed
                        )

    def test_shared_mamba_slots(self):
        # Multiple requests mapping to the same mamba slot (mapping is not
        # injective in general) must gather identically on both paths.
        mapping_const = torch.full((_REQ_POOL_SIZE,), 3, dtype=torch.int32)
        device = torch.device("cuda")
        total_bs, num_padding = 7, 2
        valid_bs = total_bs - num_padding
        req_pool = torch.arange(total_bs + _GUARD, dtype=torch.int64)
        out = torch.full((total_bs + _GUARD,), _OUT_POISON, dtype=torch.int32)

        req_ref, req_fused = req_pool.to(device), req_pool.to(device)
        out_ref, out_fused = out.to(device), out.to(device)
        mapping_dev = mapping_const.to(device)

        _reference_chain(
            req_pool_indices=req_ref,
            mapping=mapping_dev,
            out_buf=out_ref,
            valid_bs=valid_bs,
            total_bs=total_bs,
        )
        fused_replay_state_indices(
            req_pool_indices=req_fused,
            mamba_index_mapping=mapping_dev,
            out_state_indices=out_fused,
            valid_bs=valid_bs,
            total_bs=total_bs,
        )
        torch.cuda.synchronize()
        self.assertTrue(torch.equal(out_ref, out_fused))
        self.assertTrue(torch.equal(req_ref, req_fused))


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA (triton kernel)")
class TestFusedReplaySSMMetadata(CustomTestCase):
    def test_decode_graph_input_staging_with_padding(self):
        device = torch.device("cuda")
        raw_bs, padded_bs = 5, 8
        raw_tokens, padded_tokens = 10, 16
        seq_len_fill_value = 1

        src_input_ids = torch.arange(raw_tokens, device=device) + 100
        src_positions = torch.arange(raw_tokens, device=device) + 200
        src_out_cache = torch.arange(
            raw_tokens, dtype=torch.int32, device=device
        ) + 300
        src_req_pool = torch.arange(raw_bs, device=device) + 10
        src_seq_lens = torch.arange(raw_bs, device=device) + 20
        src_track_indices = torch.arange(raw_bs, device=device) + 30
        src_track_mask = torch.tensor(
            [True, False, True, True, False], device=device
        )

        dst_input_ids = torch.full((padded_tokens,), -7, device=device)
        dst_positions = torch.full((padded_tokens,), -7, device=device)
        dst_out_cache = torch.full(
            (padded_tokens,), -7, dtype=torch.int32, device=device
        )
        dst_req_pool = torch.full((padded_bs,), -7, device=device)
        dst_seq_lens = torch.full((padded_bs,), -7, device=device)
        dst_mrope_positions = torch.full(
            (3, padded_tokens), -7, device=device
        )
        dst_track_indices = torch.full((padded_bs,), -7, device=device)
        dst_track_mask = torch.full(
            (padded_bs,), True, dtype=torch.bool, device=device
        )

        fused_replayssm_decode_graph_input_staging(
            src_input_ids=src_input_ids,
            src_positions=src_positions,
            src_out_cache_loc=src_out_cache,
            src_req_pool_indices=src_req_pool,
            src_seq_lens=src_seq_lens,
            src_mamba_track_indices=src_track_indices,
            src_mamba_track_mask=src_track_mask,
            dst_input_ids=dst_input_ids,
            dst_positions=dst_positions,
            dst_out_cache_loc=dst_out_cache,
            dst_req_pool_indices=dst_req_pool,
            dst_seq_lens=dst_seq_lens,
            dst_mrope_positions=dst_mrope_positions,
            dst_mamba_track_indices=dst_track_indices,
            dst_mamba_track_mask=dst_track_mask,
            raw_bs=raw_bs,
            padded_bs=padded_bs,
            raw_num_tokens=raw_tokens,
            padded_num_tokens=padded_tokens,
            seq_len_fill_value=seq_len_fill_value,
        )
        torch.cuda.synchronize()

        self.assertTrue(torch.equal(dst_input_ids[:raw_tokens], src_input_ids))
        # input_ids is KEEP_PAD; the unused tail must not be touched.
        self.assertTrue((dst_input_ids[raw_tokens:] == -7).all())
        self.assertTrue(torch.equal(dst_positions[:raw_tokens], src_positions))
        self.assertTrue((dst_positions[raw_tokens:] == 0).all())
        self.assertTrue(torch.equal(dst_out_cache[:raw_tokens], src_out_cache))
        self.assertTrue((dst_out_cache[raw_tokens:] == 0).all())
        self.assertTrue(torch.equal(dst_req_pool[:raw_bs], src_req_pool))
        self.assertTrue((dst_req_pool[raw_bs:] == 0).all())
        self.assertTrue(torch.equal(dst_seq_lens[:raw_bs], src_seq_lens))
        self.assertTrue((dst_seq_lens[raw_bs:] == seq_len_fill_value).all())
        for axis in range(3):
            self.assertTrue(
                torch.equal(dst_mrope_positions[axis, :raw_tokens], src_positions)
            )
            self.assertTrue((dst_mrope_positions[axis, raw_tokens:] == 0).all())
        self.assertTrue(
            torch.equal(dst_track_indices[:raw_bs], src_track_indices)
        )
        self.assertTrue((dst_track_indices[raw_bs:] == 0).all())
        self.assertTrue(torch.equal(dst_track_mask[:raw_bs], src_track_mask))
        self.assertFalse(dst_track_mask[raw_bs:].any())

    def test_device_seq_lens_force_flush_matches_reference(self):
        device = torch.device("cuda")
        total_bs, valid_bs = 7, 5
        cache_len, track_interval = 16, 8
        req_pool = torch.tensor([1, 2, 3, 4, 5, 99, 98], device=device)
        mapping = torch.arange(160, dtype=torch.int32, device=device) + 10
        write_pos = torch.zeros(256, dtype=torch.int32, device=device)
        state_slots = mapping[req_pool[:valid_bs]].to(torch.long)
        write_pos[state_slots] = torch.tensor(
            [0, 7, 15, 3, 14], dtype=torch.int32, device=device
        )
        seq_lens = torch.tensor(
            [7, 8, 9, 16, 17, 1, 1], dtype=torch.int32, device=device
        )
        out_state = torch.full((total_bs,), -99, dtype=torch.int32, device=device)
        out_pos = torch.full_like(out_state, -99)
        out_flush = torch.full_like(out_state, -99)

        returned = fused_replayssm_replay_metadata(
            req_pool_indices=req_pool,
            mamba_index_mapping=mapping,
            write_pos=write_pos,
            force_flush=None,
            seq_lens=seq_lens,
            factor_page_mapping=None,
            out_state_indices=out_state,
            out_write_pos=out_pos,
            out_force_flush=out_flush,
            out_factor_page_indices=None,
            valid_bs=valid_bs,
            total_bs=total_bs,
            cache_len=cache_len,
            track_interval=track_interval,
            advance_cursor=True,
            factor_pool_mode="fixed",
        )
        torch.cuda.synchronize()

        self.assertTrue(
            torch.equal(
                out_state,
                torch.tensor([11, 12, 13, 14, 15, -1, -1], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                returned,
                torch.tensor([11, 12, 13, 14, 15, -1, -1], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_pos,
                torch.tensor([0, 7, 15, 3, 14, 0, 0], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_flush,
                torch.tensor([0, 1, 0, 1, 0, 0, 0], device=device),
            )
        )
        # Forced flushes (slots 12/14) and natural wrap (slot 13) reset to zero.
        self.assertTrue(
            torch.equal(
                write_pos[state_slots],
                torch.tensor([1, 0, 0, 0, 15], device=device),
            )
        )

    def test_in_graph_padded_dynamic_pages_and_query_start(self):
        device = torch.device("cuda")
        total_bs, valid_bs = 7, 4
        cache_len, track_interval = 8, 4
        # Graph replay zero-fills padded request rows. The in-graph path must
        # derive the live width from this device buffer, not a captured scalar.
        req_pool = torch.tensor([4, 2, 7, 5, 0, 0, 0], device=device)
        mapping = torch.arange(160, dtype=torch.int32, device=device) + 20
        factor_page_mapping = (
            torch.arange(160, dtype=torch.int32, device=device) * 3 + 100
        )
        write_pos = torch.zeros(256, dtype=torch.int32, device=device)
        state_slots = mapping[req_pool[:valid_bs]].to(torch.long)
        write_pos[state_slots] = torch.tensor(
            [0, 3, 7, 5], dtype=torch.int32, device=device
        )
        seq_lens = torch.tensor(
            [3, 4, 9, 12, 1, 1, 1], dtype=torch.int32, device=device
        )
        out_state = torch.full((total_bs,), -99, dtype=torch.int32, device=device)
        out_pos = torch.full_like(out_state, -99)
        out_flush = torch.full_like(out_state, -99)
        out_factor_page = torch.full_like(out_state, -99)
        out_query_start = torch.full(
            (total_bs + 1,), -99, dtype=torch.int32, device=device
        )

        fused_replayssm_replay_metadata(
            req_pool_indices=req_pool,
            mamba_index_mapping=mapping,
            write_pos=write_pos,
            force_flush=None,
            seq_lens=seq_lens,
            factor_page_mapping=factor_page_mapping,
            out_state_indices=out_state,
            out_write_pos=out_pos,
            out_force_flush=out_flush,
            out_factor_page_indices=out_factor_page,
            out_query_start_loc=out_query_start,
            valid_bs=total_bs,
            total_bs=total_bs,
            cache_len=cache_len,
            track_interval=track_interval,
            advance_cursor=True,
            factor_pool_mode="dynamic",
            valid_from_req_pool_indices=True,
        )
        torch.cuda.synchronize()

        self.assertTrue(
            torch.equal(
                out_state,
                torch.tensor([24, 22, 27, 25, -1, -1, -1], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_pos,
                torch.tensor([0, 3, 7, 5, 0, 0, 0], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_flush,
                torch.tensor([0, 1, 0, 1, 0, 0, 0], device=device),
            )
        )
        # Dynamic pages intentionally gather row 0 for padded requests, matching
        # the eager path after its req_pool_indices padding zero-fill.
        self.assertTrue(
            torch.equal(
                out_factor_page,
                torch.tensor([112, 106, 121, 115, 100, 100, 100], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_query_start,
                torch.tensor([0, 1, 2, 3, 4, 4, 4, 4], device=device),
            )
        )
        # Requests 2 and 5 force-flush; request 7 wraps naturally at cache_len.
        self.assertTrue(
            torch.equal(
                write_pos[state_slots],
                torch.tensor([1, 0, 0, 0], device=device),
            )
        )

    def test_in_graph_mixed_logical_physical_metadata(self):
        device = torch.device("cuda")
        total_bs = 8
        cache_len, track_interval = 16, 8
        req_pool = torch.tensor([4, 2, 7, 5, 0, 0, 0, 0], device=device)
        mapping = torch.arange(160, dtype=torch.int32, device=device) + 20
        factor_page_mapping = (
            torch.arange(160, dtype=torch.int32, device=device) * 3 + 100
        )
        write_pos = torch.zeros(256, dtype=torch.int32, device=device)
        write_pos[24] = 3
        write_pos[27] = 15
        seq_lens = torch.tensor(
            [7, 8, 9, 16, 1, 1, 1, 1], dtype=torch.int32, device=device
        )

        logical_cursor_slots = torch.tensor(
            [0, 3, 0, 5, 9, 9, 9, 9], dtype=torch.int32, device=device
        )
        logical_checkpoint_table = torch.zeros(
            16, dtype=torch.int32, device=device
        )
        logical_conv_table = torch.zeros(16, dtype=torch.int32, device=device)
        logical_factor_page_table = torch.zeros(
            16, dtype=torch.int32, device=device
        )
        logical_pending_table = torch.zeros(16, dtype=torch.int32, device=device)
        logical_checkpoint_table[3], logical_checkpoint_table[5] = 103, 105
        logical_conv_table[3], logical_conv_table[5] = 203, 205
        logical_factor_page_table[3], logical_factor_page_table[5] = 303, 305
        logical_pending_table[3], logical_pending_table[5] = 2, 6
        logical_pending_table[9] = 11

        out_state = torch.full((total_bs,), -99, dtype=torch.int32, device=device)
        out_pos = torch.full_like(out_state, -99)
        out_flush = torch.full_like(out_state, -99)
        out_factor_page = torch.full_like(out_state, -99)
        out_logical_mask = torch.full(
            (total_bs,), True, dtype=torch.bool, device=device
        )
        out_logical_checkpoint = torch.full_like(out_state, -99)
        out_logical_conv = torch.full_like(out_state, -99)
        out_query_start = torch.full(
            (total_bs + 1,), -99, dtype=torch.int32, device=device
        )

        fused_replayssm_replay_metadata(
            req_pool_indices=req_pool,
            mamba_index_mapping=mapping,
            write_pos=write_pos,
            force_flush=None,
            seq_lens=seq_lens,
            factor_page_mapping=factor_page_mapping,
            logical_cursor_slots=logical_cursor_slots,
            logical_checkpoint_table=logical_checkpoint_table,
            logical_conv_table=logical_conv_table,
            logical_factor_page_table=logical_factor_page_table,
            logical_pending_table=logical_pending_table,
            out_state_indices=out_state,
            out_write_pos=out_pos,
            out_force_flush=out_flush,
            out_factor_page_indices=out_factor_page,
            out_logical_mask=out_logical_mask,
            out_logical_checkpoint_indices=out_logical_checkpoint,
            out_logical_conv_indices=out_logical_conv,
            out_query_start_loc=out_query_start,
            valid_bs=total_bs,
            total_bs=total_bs,
            cache_len=cache_len,
            track_interval=track_interval,
            advance_cursor=True,
            factor_pool_mode="dynamic",
            valid_from_req_pool_indices=True,
        )
        torch.cuda.synchronize()

        self.assertTrue(
            torch.equal(
                out_state,
                torch.tensor([24, -1, 27, -1, -1, -1, -1, -1], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_logical_mask,
                torch.tensor(
                    [False, True, False, True, False, False, False, False],
                    device=device,
                ),
            )
        )
        self.assertTrue(
            torch.equal(
                out_logical_checkpoint,
                torch.tensor([0, 103, 0, 105, 0, 0, 0, 0], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_logical_conv,
                torch.tensor([0, 203, 0, 205, 0, 0, 0, 0], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_pos,
                torch.tensor([3, 2, 15, 6, 0, 0, 0, 0], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_flush,
                torch.tensor([0, 0, 0, 0, 0, 0, 0, 0], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_factor_page,
                torch.tensor([112, 303, 121, 305, 100, 100, 100, 100], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_query_start,
                torch.tensor([0, 1, 2, 3, 4, 4, 4, 4, 4], device=device),
            )
        )
        self.assertEqual(int(write_pos[24]), 4)
        self.assertEqual(int(write_pos[27]), 0)
        self.assertEqual(int(logical_pending_table[3]), 3)
        self.assertEqual(int(logical_pending_table[5]), 7)
        self.assertEqual(int(logical_pending_table[9]), 11)

    def test_in_graph_logical_cursor_mapping_uses_request_indices(self):
        device = torch.device("cuda")
        total_bs = 4
        req_pool = torch.tensor([4, 2, 7, 5], device=device)
        state_mapping = torch.arange(32, dtype=torch.int32, device=device) + 20
        factor_mapping = torch.arange(32, dtype=torch.int32, device=device) + 100
        cursor_mapping = torch.zeros(32, dtype=torch.int32, device=device)
        cursor_mapping[2], cursor_mapping[5] = 3, 5
        write_pos = torch.zeros(64, dtype=torch.int32, device=device)
        logical_checkpoint_table = torch.zeros(8, dtype=torch.int32, device=device)
        logical_conv_table = torch.zeros(8, dtype=torch.int32, device=device)
        logical_factor_page_table = torch.zeros(8, dtype=torch.int32, device=device)
        logical_pending_table = torch.zeros(8, dtype=torch.int32, device=device)
        logical_checkpoint_table[3], logical_checkpoint_table[5] = 103, 105
        logical_conv_table[3], logical_conv_table[5] = 203, 205
        logical_factor_page_table[3], logical_factor_page_table[5] = 303, 305
        logical_pending_table[3], logical_pending_table[5] = 2, 6

        out_state = torch.full((total_bs,), -99, dtype=torch.int32, device=device)
        out_pos = torch.full_like(out_state, -99)
        out_flush = torch.full_like(out_state, -99)
        out_factor_page = torch.full_like(out_state, -99)
        out_logical_mask = torch.zeros(total_bs, dtype=torch.bool, device=device)
        out_logical_checkpoint = torch.full_like(out_state, -99)
        out_logical_conv = torch.full_like(out_state, -99)

        fused_replayssm_replay_metadata(
            req_pool_indices=req_pool,
            mamba_index_mapping=state_mapping,
            write_pos=write_pos,
            force_flush=None,
            seq_lens=None,
            factor_page_mapping=factor_mapping,
            logical_cursor_mapping=cursor_mapping,
            logical_checkpoint_table=logical_checkpoint_table,
            logical_conv_table=logical_conv_table,
            logical_factor_page_table=logical_factor_page_table,
            logical_pending_table=logical_pending_table,
            out_state_indices=out_state,
            out_write_pos=out_pos,
            out_force_flush=out_flush,
            out_factor_page_indices=out_factor_page,
            out_logical_mask=out_logical_mask,
            out_logical_checkpoint_indices=out_logical_checkpoint,
            out_logical_conv_indices=out_logical_conv,
            valid_bs=total_bs,
            total_bs=total_bs,
            cache_len=16,
            track_interval=8,
            advance_cursor=True,
            factor_pool_mode="dynamic",
        )
        torch.cuda.synchronize()

        self.assertTrue(
            torch.equal(out_state, torch.tensor([24, -1, 27, -1], device=device))
        )
        self.assertTrue(
            torch.equal(
                out_logical_mask,
                torch.tensor([False, True, False, True], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_logical_checkpoint,
                torch.tensor([0, 103, 0, 105], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_logical_conv,
                torch.tensor([0, 203, 0, 205], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_pos,
                torch.tensor([0, 2, 0, 6], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_flush,
                torch.tensor([0, 0, 0, 0], device=device),
            )
        )
        self.assertTrue(
            torch.equal(
                out_factor_page,
                torch.tensor([104, 303, 107, 305], device=device),
            )
        )
        self.assertEqual(int(logical_pending_table[3]), 3)
        self.assertEqual(int(logical_pending_table[5]), 7)


if __name__ == "__main__":
    unittest.main()
