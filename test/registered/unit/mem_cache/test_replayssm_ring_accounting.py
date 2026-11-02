"""ReplaySSM ring per-slot byte accounting (BaseLinearStateParams.replayssm_ring_bytes_per_req).

The memory solver charges this on top of mamba_cache_per_req so num_slots is not
over-provisioned (the ring is allocated per slot but is NOT part of the state
cache cost). Pins the arithmetic against hand-computed byte counts for the
fold window (raw v / pre-norm k / g / beta) across both gate layouts: GDN
per-head scalar g vs KDA per-K vector g (KDA also keeps the chunked d/k rings
under spec, see MambaPool). If the MambaPool allocation changes shape, update
both the allocation and this expectation together.
"""

import pytest
import torch

from sglang.srt.configs.mamba_utils import (
    KimiLinearCacheParams,
    KimiLinearStateShape,
    Mamba2CacheParams,
    Mamba2StateDType,
    Mamba2StateShape,
)
from sglang.srt.mem_cache.allocator.mamba import ReplaySSMFactorPageAllocator
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

# temporal = (hv=4, v_dim=8, k_dim=8), num_k_heads_per_tp = 4, record_len = 8,
# 2 layers. conv bf16 (2B), fp32 gate/beta (4B). Ring tensors (per slot, per
# layer):
#   rawv hv*RL*v_dim, rawk h_k*RL*k_dim  -> conv dtype
#   g    hv*RL (GDN) / hv*RL*k_dim (KDA) -> fp32
#   beta hv*RL                           -> fp32
#   d/k  like rawv/rawk                  -> conv dtype (KDA only)
DTYPE = Mamba2StateDType(conv=torch.bfloat16, temporal=torch.float32)
RL = 8
LAYERS = [0, 1]


def _kda_params():
    shape = KimiLinearStateShape.create(
        tp_world_size=1, num_heads=4, head_dim=8, num_k_heads=4, head_k_dim=8
    )
    return KimiLinearCacheParams(shape=shape, dtype=DTYPE, layers=LAYERS)


def _gdn_params():
    # Only shape.temporal and shape.num_k_heads_per_tp are read here; the rest
    # are dummy (the accounting does not depend on them).
    shape = Mamba2StateShape(
        conv=[(4, 3)],
        temporal=(4, 8, 8),
        intermediate_size=0,
        conv_dim=0,
        ssm_state_size=0,
        num_heads=0,
        head_dim=0,
        state_size=0,
        conv_kernel=0,
        num_k_heads_per_tp=4,
    )
    return Mamba2CacheParams(shape=shape, dtype=DTYPE, layers=LAYERS)


class TestReplaySSMRingAccounting(CustomTestCase):
    def test_gdn_fold(self):
        # fold window: rawv 512 + rawk 512 + g(scalar, 4*8*4) 128 + beta 128 = 1280
        self.assertEqual(
            _gdn_params().replayssm_ring_bytes_per_req(record_len=RL),
            1280 * len(LAYERS),
        )

    def test_kda_fold(self):
        # rawv 512 + rawk 512 + g(per-K, 4*8*8*4) 1024 + beta 128
        # + d 512 + k 512 (KDA keeps the chunked rings under spec) = 3200
        self.assertEqual(
            _kda_params().replayssm_ring_bytes_per_req(record_len=RL),
            3200 * len(LAYERS),
        )

    def test_zero_len_ring(self):
        self.assertEqual(_gdn_params().replayssm_ring_bytes_per_req(record_len=0), 0)
        self.assertEqual(_kda_params().replayssm_ring_bytes_per_req(record_len=0), 0)


class TestReplaySSMFactorPageAllocator(CustomTestCase):
    def test_capacity_lifo_reuse_and_clear(self):
        allocator = ReplaySSMFactorPageAllocator(size=4)

        self.assertEqual(allocator.available_size(), 4)
        self.assertEqual(allocator.alloc(2), [4, 3])
        self.assertEqual(allocator.available_size(), 2)
        self.assertIsNone(allocator.alloc(3))

        allocator.free([4])
        self.assertEqual(allocator.alloc(1), [4])
        self.assertEqual(allocator.available_size(), 2)

        allocator.clear()
        self.assertEqual(allocator.available_size(), 4)
        self.assertEqual(allocator.alloc(4), [4, 3, 2, 1])
        self.assertEqual(allocator.available_size(), 0)

    def test_rejects_double_free_and_invalid_page(self):
        allocator = ReplaySSMFactorPageAllocator(size=2)
        page = allocator.alloc(1)[0]
        allocator.free([page])

        with self.assertRaisesRegex(ValueError, "freed twice"):
            allocator.free([page])
        with self.assertRaisesRegex(ValueError, "must be in"):
            allocator.free([0])

    def test_freeze_reader_and_deferred_eviction(self):
        allocator = ReplaySSMFactorPageAllocator(size=1)
        page = allocator.alloc_for_owners([("req", 7)])[0]
        span = allocator.freeze(page, owner=("req", 7), length=11)

        allocator.acquire(span)
        self.assertEqual(allocator.ref_counts(span), (1, 1))
        allocator.release_cache(span)
        self.assertEqual(allocator.available_size(), 0)
        self.assertEqual(allocator.ref_counts(span), (0, 1))

        allocator.release_reader(span)
        self.assertEqual(allocator.available_size(), 1)
        self.assertFalse(allocator.is_live(span))

    def test_generation_rejects_stale_span_after_reuse(self):
        allocator = ReplaySSMFactorPageAllocator(size=1)
        page = allocator.alloc_for_owners(["first"])[0]
        stale = allocator.freeze(page, owner="first", length=3)
        allocator.release_cache(stale)

        reused = allocator.alloc_for_owners(["second"])[0]
        current = allocator.freeze(reused, owner="second", length=2)
        self.assertEqual(stale.page_id, current.page_id)
        self.assertNotEqual(stale.generation, current.generation)
        with self.assertRaisesRegex(ValueError, "stale factor span"):
            allocator.acquire(stale)

    def test_owner_and_release_protocol(self):
        allocator = ReplaySSMFactorPageAllocator(size=2)
        page = allocator.alloc(1)[0]
        allocator.bind_owner(page, (4, 9))
        with self.assertRaisesRegex(ValueError, "owner mismatch"):
            allocator.freeze(page, owner=(4, 8), length=1)

        span = allocator.freeze(page, owner=(4, 9), length=1)
        with self.assertRaisesRegex(ValueError, "frozen"):
            allocator.free([page])
        allocator.release_cache(span)
        with self.assertRaisesRegex(ValueError, "non-frozen"):
            allocator.release_cache(span)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
