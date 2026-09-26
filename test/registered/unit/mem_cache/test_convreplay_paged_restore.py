"""CUDA differential tests for direct page reads and state-only recovery."""

import random

import pytest
import torch

from sglang.srt.mem_cache.replayssm_convreplay_factor import (
    ReplaySSMConvReplayPhysicalFactorPool,
    ReplaySSMConvReplayTensorSpec,
    ReplaySSMConvReplayFactorDescriptor,
)
from sglang.srt.mem_cache.replayssm_prefix_runtime import ReplaySSMLogicalNodeId
from sglang.srt.mem_cache.replayssm_convreplay_hot_arena import (
    ReplaySSMConvReplayHotArena,
)
from sglang.srt.mem_cache.replayssm_convreplay_conv_window import (
    ReplaySSMConvReplayConvWindowPool,
)
from sglang.srt.model_executor.gdn_convreplay_restore_graph import (
    ReplaySSMConvReplayRestoreGraphLibrary,
)
from sglang.srt.model_executor.gdn_convreplay_paged_restore import (
    PagedConvReplayRestoreLibrary,
)

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")


def fixture(shared, beta_dtype, layers=2, heads=4):
    torch.manual_seed(602600)
    spec = ReplaySSMConvReplayTensorSpec(
        layers=layers,
        conv_dim=2 * heads * 128,
        heads_v=heads,
        head_dim=128,
        beta_dtype=beta_dtype,
    )
    base = (
        torch.randn(layers, spec.conv_dim, 3, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    arena = windows = None
    if shared:
        arena = ReplaySSMConvReplayHotArena(
            frame_capacity=128, spec=spec, device="cuda", protected_state_slots=3
        )
        arena.reserve_state(0)
        arena.reserve_state(2)
        arena.reserve_state(4)
        windows = ReplaySSMConvReplayConvWindowPool(
            capacity=8,
            layers=layers,
            conv_dim=spec.conv_dim,
            conv_window=3,
            dtype=torch.bfloat16,
            device="cuda",
        )
        windows.publish_state_window(namespace="probe", token_length=896, window=base)
    pool = ReplaySSMConvReplayPhysicalFactorPool(
        page_capacity=64,
        spec=spec,
        device="cuda:0",
        conv_window_pool=windows,
        hot_arena=arena,
    )
    random.Random(23).shuffle(pool._free_slots)
    source = (
        torch.randn(layers, heads, 128, 128, device="cuda", dtype=torch.float32) * 0.1
    )
    weights = (
        torch.randn(layers, spec.conv_dim, 4, device="cuda", dtype=torch.bfloat16) * 0.1
    )
    bias = (
        torch.randn(layers, spec.conv_dim, device="cuda", dtype=torch.bfloat16) * 0.01
    )
    descriptor = ReplaySSMConvReplayFactorDescriptor(
        ReplaySSMLogicalNodeId("probe", "source", 896),
        ReplaySSMLogicalNodeId("probe", "target", 1168),
    )
    parent = pool.publish_captured(
        descriptor,
        conv_inputs=torch.randn(
            layers, spec.conv_dim, 272, device="cuda", dtype=torch.bfloat16
        )
        * 0.1,
        base_conv=base,
        factor_g=torch.full(
            (layers, heads, 272), -0.01, device="cuda", dtype=torch.float32
        ),
        factor_beta=torch.full(
            (layers, heads, 272), 0.1, device="cuda", dtype=beta_dtype
        ),
    )
    old = ReplaySSMConvReplayRestoreGraphLibrary(
        spec=spec, conv_weights=weights, conv_bias=bias
    )
    new = PagedConvReplayRestoreLibrary(pool, weights, bias)
    return pool, parent, source, old, new


@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("beta_dtype", [torch.bfloat16, torch.float32])
def test_paged_restore_matches_existing_graph(shared, beta_dtype):
    pool, parent, source, old, new = fixture(shared, beta_dtype)
    before = source.clone()
    for length in (1, 3, 15, 16, 17, 48, 49, 64, 100, 112, 128, 255, 256, 272):
        ref = (
            parent
            if length == 272
            else pool.publish_view(
                parent, ReplaySSMLogicalNodeId("probe", f"view-{length}", 896 + length)
            )
        )
        expected_state, expected_conv = old.restore(
            source_state=source, payload=pool.gather(ref)
        )
        expected_state, expected_conv = expected_state.clone(), expected_conv.clone()
        state, conv = new.restore(source, ref)
        torch.cuda.synchronize()
        torch.testing.assert_close(conv, expected_conv, rtol=0, atol=0)
        torch.testing.assert_close(state, expected_state, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(source, before, rtol=0, atol=0)
        assert state.data_ptr() != source.data_ptr()


def test_paged_metadata_switches_source_and_avoids_gather(monkeypatch):
    pool, parent, source, old, new = fixture(True, torch.bfloat16, layers=17, heads=8)
    ref = pool.publish_view(parent, ReplaySSMLogicalNodeId("probe", "partial", 996))
    backing = torch.empty((17, 2, 8, 128, 128), device="cuda", dtype=torch.float32)
    strided = backing[:, 1]
    strided.copy_(source)
    sources = [source, strided, source.clone().add_(0.03), source]
    expected = []
    for tensor in sources:
        s, c = old.restore(source_state=tensor, payload=pool.gather(ref))
        expected.append((s.clone(), c.clone()))
    monkeypatch.setattr(
        pool,
        "gather",
        lambda *_args, **_kwargs: pytest.fail("Paged path gathered payload"),
    )
    for tensor, (es, ec) in zip(sources, expected):
        s, c = new.restore(tensor, ref)
        torch.testing.assert_close(s, es, rtol=1e-5, atol=1e-6)
        torch.testing.assert_close(c, ec, rtol=0, atol=0)
