"""CPU lookup of measured complete restore chains including one final transfer."""

from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np

from sglang.srt.mem_cache.full_factor.factor_restore_segments import BUCKETS, restore_segments


class ChunkRestoreCost:
    """Load schema v1 from a path or mapping without summing segment costs."""

    def __init__(self, source):
        if isinstance(source, Mapping):
            source = dict(source)
        else:
            with Path(source).open() as stream:
                source = json.load(stream)
        if not isinstance(source, dict):
            raise ValueError("calibration must be a JSON object")
        try:
            canonical = json.dumps(source, sort_keys=True, separators=(",", ":"),
                                   allow_nan=False)
            data = json.loads(canonical)
        except (TypeError, ValueError) as exc:
            raise ValueError("calibration must contain finite JSON values") from exc
        expected = dict(schema_version=1, segment_tokens=8192,
                        max_restore_tokens=16384, restore_buckets=list(BUCKETS))
        for name, value in expected.items():
            actual = data.get(name)
            values = actual if isinstance(actual, list) else [actual]
            if actual != value or any(type(v) is not int for v in values):
                raise ValueError(f"{name} must be {value!r}")
        if not isinstance(data.get("provenance"), dict):
            raise ValueError("provenance must be an object")
        lengths = (*BUCKETS, *(8192 + bucket for bucket in BUCKETS))
        signatures = [",".join(str(segment[2]) for segment in restore_segments(length))
                      for length in lengths]
        chains = data.get("chain_ms")
        if not isinstance(chains, dict) or chains.keys() != set(signatures):
            raise ValueError("chain_ms must contain the complete 20-chain measured grid")
        costs = [data.get("physical_state_ms"), *(chains[key] for key in signatures)]
        if any(isinstance(cost, bool) or not isinstance(cost, Real)
               or not math.isfinite(cost) or cost < 0 for cost in costs):
            raise ValueError("restore costs must be finite and nonnegative")
        self.physical_state_ms = float(costs[0])
        self._values = np.asarray(costs[1:], dtype=float)
        self._values.flags.writeable = False
        self._key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def key(self):
        """Read-only fingerprint of the complete calibration snapshot."""
        return self._key

    def cost(self, distances):
        """Return an ndarray of complete chain costs with the input shape."""
        distances = np.asarray(distances)
        if (distances.dtype.kind not in "iuf" or np.any(~np.isfinite(distances))
                or np.any(distances < 0) or np.any(distances > 16384)
                or np.any(distances != np.floor(distances))):
            raise ValueError("distances must contain finite nonnegative integer lengths <= 16384")
        lengths = distances.astype(np.int64)
        result = np.full(lengths.shape, self.physical_state_ms, dtype=float)
        positive = lengths > 0
        pending = lengths[positive]
        second = pending > 8192
        columns = np.searchsorted(BUCKETS, pending - second * 8192)
        result[positive] = self._values[columns + second * len(BUCKETS)]
        return result
