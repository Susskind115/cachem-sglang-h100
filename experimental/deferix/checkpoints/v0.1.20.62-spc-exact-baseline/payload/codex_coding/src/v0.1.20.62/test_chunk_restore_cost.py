"""CPU checks for complete long-restore chain valuation."""

import copy
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from chunk_restore_cost import ChunkRestoreCost
from factor_restore_segments import BUCKETS, restore_segments


def calibration(scale=1.0):
    return dict(schema_version=1, segment_tokens=8192, max_restore_tokens=16384,
                restore_buckets=list(BUCKETS), physical_state_ms=0.25 * scale,
                chain_ms={key: scale * (index + 1)
                          for index, key in enumerate(
                              [str(b) for b in BUCKETS]
                              + [f"8192,{b}" for b in BUCKETS])},
                provenance={"source": "synthetic CPU fixture"})


class ChunkRestoreCostTests(unittest.TestCase):
    def test_boundaries_complete_chain_and_zero(self):
        model = ChunkRestoreCost(calibration())
        distances = np.array([[0, 8191, 8192], [8193, 14957, 16384]])
        np.testing.assert_array_equal(model.cost(distances),
                                      [[0.25, 10, 10], [11, 20, 20]])
        self.assertEqual(model.cost(0).shape, ())
        self.assertEqual(model.cost(8193), 11)
        self.assertEqual(model.cost(np.array([], dtype=int)).shape, (0,))
        np.testing.assert_array_equal(model.cost(np.zeros((2, 3))),
                                      np.full((2, 3), 0.25))

    def test_every_length_matches_shared_decomposition(self):
        source = calibration()
        distances = np.arange(16385)
        expected = [source["physical_state_ms"] if length == 0 else
                    source["chain_ms"][",".join(str(bucket) for _, _, bucket in
                                                 restore_segments(int(length)))]
                    for length in distances]
        np.testing.assert_array_equal(ChunkRestoreCost(source).cost(distances), expected)

    def test_invalid_distances(self):
        model = ChunkRestoreCost(calibration())
        for values in ([-1], [16385], [1.5], [np.nan], [np.inf], [True],
                       ["16"], [1 + 0j], np.array([2**64 - 1], dtype=np.uint64)):
            with self.subTest(values=values), self.assertRaises(ValueError):
                model.cost(values)

    def test_complete_grid_and_schema_validation(self):
        source = calibration()
        bad = []
        missing = copy.deepcopy(source)
        del missing["chain_ms"]["8192,16"]
        bad.append(missing)
        extra = copy.deepcopy(source)
        extra["chain_ms"]["16,16"] = 1.0
        bad.append(extra)
        for field, value in (("schema_version", True), ("segment_tokens", 4096),
                             ("max_restore_tokens", 32768), ("restore_buckets", [16]),
                             ("physical_state_ms", -1), ("physical_state_ms", True),
                             ("physical_state_ms", float("inf")), ("provenance", "fixture")):
            bad.append({**source, field: value})
        for value in (-1, float("nan"), float("inf"), True, "1"):
            invalid = copy.deepcopy(source)
            invalid["chain_ms"]["8192,8192"] = value
            bad.append(invalid)
        for invalid in bad:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                ChunkRestoreCost(invalid)

    def test_fingerprint_path_order_metadata_and_snapshot(self):
        source = calibration()
        model = ChunkRestoreCost(source)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "chain.json"
            path.write_text(json.dumps(source))
            self.assertEqual(model.key, ChunkRestoreCost(path).key)
        self.assertEqual(model.key, ChunkRestoreCost(dict(reversed(list(source.items())))).key)
        source["chain_ms"]["8192,16"] += 0.5
        self.assertNotEqual(model.key, ChunkRestoreCost(source).key)
        self.assertEqual(model.cost(8193), 11)
        metadata = calibration()
        metadata["provenance"]["source"] = "another run"
        self.assertNotEqual(model.key, ChunkRestoreCost(metadata).key)
        with self.assertRaises(AttributeError):
            model.key = "replacement"


if __name__ == "__main__":
    unittest.main()
