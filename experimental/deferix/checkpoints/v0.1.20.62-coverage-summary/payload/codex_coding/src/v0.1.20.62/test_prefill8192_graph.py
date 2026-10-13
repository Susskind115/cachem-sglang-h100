"""Minimal 8192-token metadata checks and exactly two optional GPU cases.

CPU: CUDA_VISIBLE_DEVICES='' python -B -m pytest -q -p no:cacheprovider \
    codex_coding/src/v0.1.20.62/test_prefill8192_graph.py -k metadata
GPU (main only, serial): CUDA_VISIBLE_DEVICES=4 python -B -m pytest -q \
    codex_coding/src/v0.1.20.62/test_prefill8192_graph.py -k gpu
The GPU cases reuse .61's TP4 per-rank BF16 eager/replay comparisons with
tracking=False then True; importing the helper does not collect its matrix.
Launcher bucket parsing is covered separately by main's tests.
"""

import importlib.util
import sys
from pathlib import Path

import pytest
import torch


ROOT = Path(__file__).resolve().parents[3]


def _load_source(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


GDNPrefillGraphMetadata = _load_source(
    "_prefill8192_metadata",
    ROOT / "main_lib/sglang/python/sglang/srt/model_executor/gdn_prefill_graph.py",
).GDNPrefillGraphMetadata


@pytest.fixture
def metadata():
    return GDNPrefillGraphMetadata.allocate(8192, 8, "cpu", state_capture=True)


def test_metadata_worst_case(metadata):
    lengths = [1] * 7 + [8185]
    metadata.fill(
        lengths, torch.arange(8, dtype=torch.int32), [896] * 8,
        track_mask=torch.tensor([False] * 7 + [True]),
        track_indices=torch.arange(8, 16),
        track_seqlens=torch.tensor([896 + n for n in lengths]),
    )
    assert all(t.device.type == "cpu" for t in metadata.tensors())
    assert metadata.chunk_indices.shape == (135, 2)
    assert metadata.output_chunk_indices.shape == (135, 2)
    assert metadata.query_start_loc.tolist() == list(range(8)) + [8192]
    assert metadata.chunk_offsets.tolist() == list(range(8)) + [135]
    assert metadata.state_indices.tolist() == list(range(8))
    assert metadata.has_initial_state.tolist() == [True] * 8
    expected = [[i, 0] for i in range(7)] + [[7, i] for i in range(128)]
    assert metadata.chunk_indices.tolist() == expected
    assert metadata.output_chunk_indices.tolist() == expected
    assert metadata.track_params.tolist() == [[-1, -1, -1]] * 7 + [[15, 134, 8128]]


def test_metadata_mixed_shapes(metadata):
    for lengths, ends, offsets in (
        ([64, 65, 63], [0, 64, 129, 192], [0, 1, 3, 4]),
        ([4096, 4096], [0, 4096, 8192], [0, 64, 128]),
        ([4095, 4097], [0, 4095, 8192], [0, 64, 129]),
    ):
        batch = len(lengths)
        prefixes = [896, 0, 896][:batch]
        metadata.fill(
            lengths, torch.tensor([3, 1, 6][:batch], dtype=torch.int32), prefixes,
            track_mask=torch.tensor([n >= 64 for n in lengths]),
            track_indices=torch.arange(8, 8 + batch),
            track_seqlens=torch.tensor([p + n for p, n in zip(prefixes, lengths)]),
        )
        assert metadata.query_start_loc.tolist() == ends + [ends[-1]] * (8 - batch)
        assert metadata.chunk_offsets.tolist() == offsets + [offsets[-1]] * (8 - batch)
        assert metadata.state_indices.tolist() == [3, 1, 6][:batch] + [-1] * (8 - batch)
        assert metadata.has_initial_state.tolist() == [p > 0 for p in prefixes] + [False] * (8 - batch)
        for buffer in (metadata.chunk_indices, metadata.output_chunk_indices):
            for row in range(batch):
                assert buffer[offsets[row]:offsets[row + 1]].tolist() == [
                    [row, chunk] for chunk in range(offsets[row + 1] - offsets[row])
                ]
            assert (buffer[offsets[-1]:] == -1).all().item()
        if lengths == [64, 65, 63]:
            assert metadata.track_params.tolist() == [[8, -1, 64], [9, 2, 64]] + [[-1] * 3] * 6
        elif lengths == [4096, 4096]:
            assert metadata.track_params.tolist() == [[8, -1, 4096], [9, -1, 4096]] + [[-1] * 3] * 6
        else:
            assert metadata.track_params.tolist() == [[8, 63, 4032], [9, 128, 4096]] + [[-1] * 3] * 6


def test_metadata_short_batch_clears_sentinels(metadata):
    metadata.fill(
        [1] * 7 + [8185], torch.arange(8, dtype=torch.int32), [896] * 8,
        track_mask=torch.tensor([False] * 7 + [True]),
        track_indices=torch.arange(8, 16),
        track_seqlens=torch.tensor([897] * 7 + [9081]),
    )
    pointers = [t.data_ptr() for t in metadata.tensors()]
    metadata.fill(
        [65], torch.tensor([2], dtype=torch.int32), [896],
        track_mask=torch.tensor([True]), track_indices=torch.tensor([8]),
        track_seqlens=torch.tensor([961]),
    )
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
    metadata.fill([8192], torch.tensor([0], dtype=torch.int32), [896])
    before = [t.clone() for t in metadata.tensors()]
    for lengths in ([8193], [1] * 7 + [8186]):
        with pytest.raises(ValueError, match="exceeds its captured capacity"):
            metadata.fill(lengths, torch.arange(len(lengths), dtype=torch.int32), [896] * len(lengths))
        for actual, expected in zip(metadata.tensors(), before):
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)


@pytest.mark.parametrize("tracking", [False, True], ids=["no_tracking", "state_tracking"])
def test_gpu_graph_matches_eager_8192(tracking):
    if not torch.cuda.is_available():
        pytest.skip("Main must allocate a CUDA device for the 8192 replay checks")
    helper = _load_source(
        "_prefill8192_tp4_helper",
        ROOT / "codex_coding/src/v0.1.20.61/test_gdn_tp4_graph.py",
    )
    helper.test_graph_matches_eager(8192, tracking)
