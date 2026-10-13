"""CPU-only synthetic calibration checks; no serving or GPU imports."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from chunk_prefill_cost import ChunkPrefillCost, EAGER_POINTS, GRAPH_BUCKETS, PREFIX_LENGTHS


def calibration():
    return {
        "schema_version": 1, "chunk_tokens": 8192,
        "max_context_tokens": 16384,
        "graph_buckets": list(GRAPH_BUCKETS),
        "graph_token_points": list(GRAPH_BUCKETS),
        "eager_token_points": list(EAGER_POINTS),
        "prefix_lengths": list(PREFIX_LENGTHS),
        "execution": {"model": "synthetic", "tp": 4, "head": {"dim": 128}},
        "metadata": {"source": "unit-test"},
        "points": [
            {"prefix_tokens": p, "active_tokens": t, "mode": mode,
             "bucket": t if mode == "graph" else 0,
             "cost_ms": (100 + t / 1024 if mode == "graph" else t / 1024) + p / 8192}
            for p in PREFIX_LENGTHS
            for mode, tokens in (("graph", GRAPH_BUCKETS), ("eager", EAGER_POINTS))
            for t in tokens
        ],
    }


class ChunkPrefillCostTests(unittest.TestCase):
    def setUp(self):
        self.data = calibration()
        self.evaluator = ChunkPrefillCost(self.data)

    def test_boundaries_and_padding(self):
        raw = np.array([0, 1, 16, 17, 4096, 4097, 8192, 8193, 14957])
        expected = [0, 100 + 16 / 1024, 100 + 16 / 1024,
                    100 + 32 / 1024, 104, 4097 / 1024, 8,
                    8 + 101 + 16 / 1024, 8 + 6765 / 1024 + 1]
        np.testing.assert_allclose(self.evaluator.cost(raw, 0), expected)

    def test_sequential_prefix_advance(self):
        self.assertEqual(self.evaluator.segments(14957, 100), ((100, 8192), (8292, 6765)))
        self.assertEqual(self.evaluator.segments(8193, 0), ((0, 8192), (8192, 1)))
        self.assertEqual(self.evaluator.segments(0, 16384), ())
        self.assertAlmostEqual(float(self.evaluator.cost(14957, 100)),
                               8 + 100 / 8192 + 6765 / 1024 + 8292 / 8192)

    def test_prefix_and_eager_interpolation(self):
        np.testing.assert_allclose(self.evaluator.cost([5000, 7000], 4096),
                                   np.array([5000, 7000]) / 1024 + 0.5)
        self.assertAlmostEqual(float(self.evaluator.cost(100, 12000)), 100 + 128 / 1024 + 12000 / 8192)

    def test_actual_curve_values_and_discontinuity_are_preserved(self):
        for row in self.data["points"]:
            if row["mode"] == "eager":
                row["cost_ms"] = {4097: 7, 6144: 3, 8192: 20}[row["active_tokens"]] + row["prefix_tokens"] / 8192
        evaluator = ChunkPrefillCost(self.data)
        np.testing.assert_allclose(evaluator.cost([4096, 4097, 6144, 8192], 0), [104, 7, 3, 20])
        self.assertAlmostEqual(float(evaluator.cost(7168, 4096)), 12)
        self.assertNotEqual(evaluator.key, self.evaluator.key)

    def test_shape_broadcasting_scalar_and_empty(self):
        result = self.evaluator.cost(np.array([[16], [4097]]), np.array([0, 4096, 8192]))
        self.assertEqual(result.shape, (2, 3))
        np.testing.assert_allclose(result, np.array([[100 + 16 / 1024], [4097 / 1024]]) + [0, 0.5, 1])
        scalar = self.evaluator.cost(16, 0)
        self.assertIsInstance(scalar, np.ndarray)
        self.assertEqual(scalar.shape, ())
        self.assertEqual(self.evaluator.cost(np.empty((0, 2)), 0).shape, (0, 2))
        with self.assertRaises(ValueError):
            self.evaluator.cost([1, 2], [0, 0, 0])

    def test_max_context(self):
        self.assertEqual(float(self.evaluator.cost(16384, 0)), 17)
        self.assertEqual(float(self.evaluator.cost(0, 16384)), 0)
        for raw, prefix in [(16384, 1), (1, 16384), (8193, 8192)]:
            with self.subTest(raw=raw, prefix=prefix), self.assertRaises(ValueError):
                self.evaluator.cost(raw, prefix)

    def test_invalid_lengths(self):
        for value in [-1, np.nan, np.inf, -np.inf, 1.5, True, "16", 1j, 10**30, 16385]:
            for raw, prefix in [(value, 0), (0, value)]:
                with self.subTest(value=value, raw=raw), self.assertRaises(ValueError):
                    self.evaluator.cost(raw, prefix)
        with self.assertRaises(ValueError):
            self.evaluator.segments([1], 0)

    def test_missing_duplicate_and_invalid_grid(self):
        mutations = [
            lambda d: d["points"].pop(),
            lambda d: d["points"].append(copy.deepcopy(d["points"][0])),
            lambda d: d["points"][0].update(bucket=0),
            lambda d: d["points"][-1].update(bucket=8192),
            lambda d: d["points"][0].update(active_tokens=17),
            lambda d: d["points"][0].update(prefix_tokens=1),
            lambda d: d["points"][0].update(mode="invalid"),
            lambda d: d["points"][0].update(cost_ms=-1),
            lambda d: d["points"][0].update(cost_ms=np.inf),
            lambda d: d["points"][0].update(cost_ms=True),
            lambda d: d.update(schema_version=True),
            lambda d: d.update(chunk_tokens=4096),
            lambda d: d.update(graph_buckets=[16, 4096]),
            lambda d: d.update(prefix_lengths=[0, 8192]),
            lambda d: d.update(execution={}),
        ]
        for index, mutate in enumerate(mutations):
            data = calibration()
            mutate(data)
            with self.subTest(index=index), self.assertRaises(ValueError):
                ChunkPrefillCost(data)

    def test_path_snapshot_and_immutable_fingerprint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "curve.json"
            path.write_text(json.dumps(self.data))
            self.assertEqual(ChunkPrefillCost(path).key, self.evaluator.key)
        reordered = dict(reversed(list(self.data.items())))
        self.assertEqual(ChunkPrefillCost(reordered).key, self.evaluator.key)
        original = self.evaluator.key
        self.data["execution"]["head"]["dim"] = 256
        self.data["points"][0]["cost_ms"] = 99
        self.assertEqual(self.evaluator.key, original)
        self.assertAlmostEqual(float(self.evaluator.cost(16, 0)), 100 + 16 / 1024)
        with self.assertRaises(AttributeError):
            self.evaluator.key = "replacement"
        for field in ["execution", "metadata", "points"]:
            data = calibration()
            if field == "execution":
                data[field]["tp"] = 2
            elif field == "metadata":
                data[field]["source"] = "different"
            else:
                data[field][0]["cost_ms"] += 1
            self.assertNotEqual(ChunkPrefillCost(data).key, original)


if __name__ == "__main__":
    unittest.main()
