"""CPU evaluator for calibrated standalone B1 sequential chunk prefill costs.

Graph lookup assumes padding to the next captured bucket; calibration must
verify that assumption for the execution configuration recorded in the curve.
Measured costs are preserved, including graph/eager discontinuities and noise.
"""

from collections.abc import Mapping
import hashlib
import json
import math
from numbers import Real
from pathlib import Path

import numpy as np


GRAPH_BUCKETS = (16, 32, 64, 128, 256, 512, 1024, 2048, 4096)
EAGER_POINTS = (4097, 6144, 8192)
PREFIX_LENGTHS = (0, 8192, 16384)


class ChunkPrefillCost:
    """Load schema v1 from a JSON path or mapping; costs are milliseconds.

    ``key`` is a read-only SHA256 fingerprint of the entire JSON snapshot,
    including execution configuration, grids, measured rows and metadata.
    No monotonic smoothing or extrapolation is performed.
    """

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
        expected = {
            "schema_version": 1,
            "chunk_tokens": 8192,
            "max_context_tokens": 16384,
            "graph_buckets": list(GRAPH_BUCKETS),
            "graph_token_points": list(GRAPH_BUCKETS),
            "eager_token_points": list(EAGER_POINTS),
            "prefix_lengths": list(PREFIX_LENGTHS),
        }
        for name, value in expected.items():
            actual = data.get(name)
            values = actual if isinstance(actual, list) else [actual]
            if actual != value or any(type(v) is not int for v in values):
                raise ValueError(f"{name} must be {value!r}")
        if not isinstance(data.get("execution"), dict) or not data["execution"]:
            raise ValueError("execution must be a nonempty configuration object")
        rows = data.get("points")
        if not isinstance(rows, list):
            raise ValueError("points must contain the complete measured grid")
        grid = {}
        for row in rows:
            if not isinstance(row, dict):
                raise ValueError("each point must be an object")
            prefix, active, bucket = (row.get(k) for k in
                                      ("prefix_tokens", "active_tokens", "bucket"))
            mode, cost = row.get("mode"), row.get("cost_ms")
            if any(type(v) is not int for v in (prefix, active, bucket)):
                raise ValueError("point lengths and bucket must be integers")
            if prefix not in PREFIX_LENGTHS or mode not in ("graph", "eager"):
                raise ValueError("point prefix or mode is outside the measured grid")
            tokens = GRAPH_BUCKETS if mode == "graph" else EAGER_POINTS
            if active not in tokens or bucket != (active if mode == "graph" else 0):
                raise ValueError("point active_tokens/bucket is inconsistent with mode")
            if (isinstance(cost, bool) or not isinstance(cost, Real)
                    or not math.isfinite(cost) or cost < 0):
                raise ValueError("cost_ms must be finite and nonnegative")
            identity = (prefix, mode, active)
            if identity in grid:
                raise ValueError(f"duplicate point {identity}")
            grid[identity] = float(cost)
        required = {(p, mode, t) for p in PREFIX_LENGTHS
                    for mode, tokens in (("graph", GRAPH_BUCKETS), ("eager", EAGER_POINTS))
                    for t in tokens}
        if grid.keys() != required:
            raise ValueError("points must contain the complete measured grid")
        self._graph = np.array([[grid[p, "graph", t] for t in GRAPH_BUCKETS]
                                for p in PREFIX_LENGTHS])
        self._eager = np.array([[grid[p, "eager", t] for t in EAGER_POINTS]
                                for p in PREFIX_LENGTHS])
        self._graph.flags.writeable = False
        self._eager.flags.writeable = False
        self._key = hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    @property
    def key(self):
        return self._key

    @staticmethod
    def _lengths(value, name):
        values = np.asarray(value)
        if (values.dtype.kind not in "iuf" or np.any(~np.isfinite(values))
                or np.any(values < 0) or np.any(values > 16384)
                or np.any(values != np.floor(values))):
            raise ValueError(f"{name} must contain finite nonnegative integer lengths <= 16384")
        return values.astype(np.int64)

    def _inputs(self, raw, prefix):
        raw, prefix = np.broadcast_arrays(self._lengths(raw, "raw"),
                                          self._lengths(prefix, "prefix"))
        if np.any(raw + prefix > 16384):
            raise ValueError("prefix + raw exceeds max_context_tokens=16384")
        return raw, prefix

    def segments(self, raw: int, prefix: int):
        """Return immutable (prefix_tokens, active_tokens) pairs for one request."""
        raw, prefix = self._inputs(raw, prefix)
        if raw.ndim != 0:
            raise ValueError("segments requires scalar lengths")
        remaining, cursor = int(raw), int(prefix)
        result = []
        while remaining:
            active = min(remaining, 8192)
            result.append((cursor, active))
            cursor += active
            remaining -= active
        return tuple(result)

    def _chunk_cost(self, active, prefix):
        # Interpolate prefix rows after mode-specific token lookup. Endpoints
        # are bounded by _inputs; no np.interp endpoint extrapolation is used.
        row = np.minimum(prefix // 8192, 1)
        weight = (prefix - row * 8192) / 8192.0
        graph = active <= 4096
        low = np.empty(active.shape, dtype=float)
        high = np.empty(active.shape, dtype=float)
        buckets = np.searchsorted(GRAPH_BUCKETS, active[graph], side="left")
        low[graph] = self._graph[row[graph], buckets]
        high[graph] = self._graph[row[graph] + 1, buckets]
        eager = ~graph
        column = np.minimum(np.searchsorted(EAGER_POINTS, active[eager], side="right") - 1, 1)
        tokens = np.asarray(EAGER_POINTS)
        fraction = ((active[eager] - tokens[column]) /
                    (tokens[column + 1] - tokens[column]))
        for output, indices in ((low, row), (high, row + 1)):
            output[eager] = (self._eager[indices[eager], column] * (1 - fraction)
                             + self._eager[indices[eager], column + 1] * fraction)
        return low * (1 - weight) + high * weight

    def cost(self, raw, prefix):
        """Return a float ndarray with the broadcast shape of raw and prefix."""
        raw, prefix = self._inputs(raw, prefix)
        remaining, cursor = raw.ravel().copy(), prefix.ravel().copy()
        total = np.zeros(remaining.shape, dtype=float)
        while np.any(remaining):
            pending = remaining > 0
            active = np.minimum(remaining[pending], 8192)
            total[pending] += self._chunk_cost(active, cursor[pending])
            remaining[pending] -= active
            cursor[pending] += active
        return total.reshape(raw.shape)
