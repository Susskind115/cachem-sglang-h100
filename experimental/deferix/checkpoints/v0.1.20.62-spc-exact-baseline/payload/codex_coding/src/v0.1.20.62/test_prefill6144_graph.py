"""Minimal 6144-token metadata checks and two optional GPU replay cases.

CPU: CUDA_VISIBLE_DEVICES='' python -B -m pytest -q -p no:cacheprovider \
    codex_coding/src/v0.1.20.62/test_prefill6144_graph.py -k metadata
GPU (after main allocates a device, serial): CUDA_VISIBLE_DEVICES=<allocated> \
    python -B -m pytest -q -p no:cacheprovider \
    codex_coding/src/v0.1.20.62/test_prefill6144_graph.py -k gpu
The GPU cases reuse .61's TP4 per-rank BF16 eager/replay comparisons with
tracking=False then True. Real-batch three-mode State/KV replay is main's task.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]
_support_spec = importlib.util.spec_from_file_location(
    "_prefill6144_support", Path(__file__).with_name("test_prefill8192_graph.py")
)
_support = importlib.util.module_from_spec(_support_spec)
sys.modules[_support_spec.name] = _support
_support_spec.loader.exec_module(_support)
GDNPrefillGraphMetadata = _support.GDNPrefillGraphMetadata


@pytest.fixture
def metadata():
    return GDNPrefillGraphMetadata.allocate(6144, 8, "cpu", state_capture=True)


def test_metadata_worst_case(metadata):
    lengths = [1] * 7 + [6137]
    metadata.fill(
        lengths, torch.arange(8, dtype=torch.int32), [896] * 8,
        track_mask=torch.tensor([False] * 7 + [True]),
        track_indices=torch.arange(8, 16),
        track_seqlens=torch.tensor([896 + n for n in lengths]),
    )
    assert all(t.device.type == "cpu" for t in metadata.tensors())
    assert metadata.chunk_indices.shape == (103, 2)
    assert metadata.output_chunk_indices.shape == (103, 2)
    assert metadata.query_start_loc.tolist() == list(range(8)) + [6144]
    assert metadata.chunk_offsets.tolist() == list(range(8)) + [103]
    assert metadata.state_indices.tolist() == list(range(8))
    assert metadata.has_initial_state.tolist() == [True] * 8
    expected = [[i, 0] for i in range(7)] + [[7, i] for i in range(96)]
    assert metadata.chunk_indices.tolist() == expected
    assert metadata.output_chunk_indices.tolist() == expected
    assert metadata.track_params.tolist() == [[-1, -1, -1]] * 7 + [[15, 102, 6080]]


@pytest.mark.parametrize(
    "lengths,ends,offsets,tracks",
    [
        ([4095, 943], [0, 4095, 5038], [0, 64, 79],
         [[8, 63, 4032], [9, 78, 896]]),
        ([4095, 1886], [0, 4095, 5981], [0, 64, 94],
         [[8, 63, 4032], [9, 93, 1856]]),
        ([3071, 3073], [0, 3071, 6144], [0, 48, 97],
         [[8, 47, 3008], [9, 96, 3072]]),
    ],
    ids=["mixed_5038", "mixed_5981", "capacity_6144"],
)
def test_metadata_mixed_shapes(metadata, lengths, ends, offsets, tracks):
    metadata.fill(
        lengths, torch.tensor([3, 1], dtype=torch.int32), [896, 0],
        track_mask=torch.tensor([True, True]),
        track_indices=torch.tensor([8, 9]),
        track_seqlens=torch.tensor([896 + lengths[0], lengths[1]]),
    )
    assert metadata.query_start_loc.tolist() == ends + [ends[-1]] * 6
    assert metadata.chunk_offsets.tolist() == offsets + [offsets[-1]] * 6
    assert metadata.state_indices.tolist() == [3, 1] + [-1] * 6
    assert metadata.has_initial_state.tolist() == [True, False] + [False] * 6
    assert metadata.track_params.tolist() == tracks + [[-1] * 3] * 6
    for buffer in (metadata.chunk_indices, metadata.output_chunk_indices):
        for row in range(2):
            assert buffer[offsets[row]:offsets[row + 1]].tolist() == [
                [row, chunk] for chunk in range(offsets[row + 1] - offsets[row])
            ]
        assert (buffer[offsets[-1]:] == -1).all().item()


def test_metadata_short_batch_clears_sentinels(metadata):
    test_metadata_worst_case(metadata)
    pointers = [t.data_ptr() for t in metadata.tensors()]
    metadata.fill(
        [65], torch.tensor([2], dtype=torch.int32), [896],
        track_mask=torch.tensor([True]), track_indices=torch.tensor([8]),
        track_seqlens=torch.tensor([961]),
    )
    assert metadata.query_start_loc.tolist() == [0] + [65] * 8
    assert metadata.chunk_offsets.tolist() == [0] + [2] * 8
    assert metadata.state_indices.tolist() == [2] + [-1] * 7
    assert metadata.has_initial_state.tolist() == [True] + [False] * 7
    assert metadata.track_params.tolist() == [[8, 1, 64]] + [[-1] * 3] * 7
    for buffer in (metadata.chunk_indices, metadata.output_chunk_indices):
        assert buffer[:2].tolist() == [[0, 0], [0, 1]]
        assert (buffer[2:] == -1).all().item()
    metadata.fill([1], torch.tensor([3], dtype=torch.int32), [0])
    assert metadata.query_start_loc.tolist() == [0] + [1] * 8
    assert metadata.chunk_offsets.tolist() == [0] + [1] * 8
    assert metadata.state_indices.tolist() == [3] + [-1] * 7
    assert metadata.has_initial_state.tolist() == [False] * 8
    assert (metadata.track_params == -1).all().item()
    for buffer in (metadata.chunk_indices, metadata.output_chunk_indices):
        assert buffer[0].tolist() == [0, 0]
        assert (buffer[1:] == -1).all().item()
    assert [t.data_ptr() for t in metadata.tensors()] == pointers


def test_metadata_rejects_over_capacity(metadata):
    metadata.fill([6144], torch.tensor([0], dtype=torch.int32), [896])
    assert metadata.chunk_offsets.tolist() == [0] + [96] * 8
    before = [t.clone() for t in metadata.tensors()]
    for lengths in ([6145], [1] * 7 + [6138], [1] * 9):
        with pytest.raises(ValueError, match="exceeds its captured capacity"):
            metadata.fill(
                lengths, torch.arange(len(lengths), dtype=torch.int32),
                [896] * len(lengths),
            )
        for actual, expected in zip(metadata.tensors(), before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tracking", [False, True], ids=["no_tracking", "state_tracking"])
def test_gpu_graph_matches_eager_6144(tracking):
    if not torch.cuda.is_available():
        pytest.skip("Main must allocate a CUDA device for the 6144 replay checks")
    helper = _support._load_source(
        "_prefill6144_tp4_helper",
        ROOT / "codex_coding/src/v0.1.20.61/test_gdn_tp4_graph.py",
    )
    helper.test_graph_matches_eager(6144, tracking)
