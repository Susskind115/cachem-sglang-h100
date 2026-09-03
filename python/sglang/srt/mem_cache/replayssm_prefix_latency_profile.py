"""Load measured ReplaySSM latency surfaces for asynchronous planning."""

from __future__ import annotations

import json
from pathlib import Path

from sglang.srt.mem_cache.replayssm_prefix_milp_protocol import (
    ReplaySSMLatencyProfilePoint,
)


def load_replayssm_latency_profile(
    path: str,
) -> tuple[ReplaySSMLatencyProfilePoint, ...]:
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    if payload.get("schema_version") != 1:
        raise ValueError("ReplaySSM latency profile schema_version must be 1")
    raw_points = payload.get("points")
    if not isinstance(raw_points, list) or not raw_points:
        raise ValueError("ReplaySSM latency profile must contain measured points")
    points = tuple(
        ReplaySSMLatencyProfilePoint(
            recovery_tokens=int(point["recovery_tokens"]),
            factor_tokens=int(point["factor_tokens"]),
            new_tokens=int(point["new_tokens"]),
            state_loaded=bool(point["state_loaded"]),
            latency_ms=float(point["latency_ms"]),
        )
        for point in raw_points
    )
    keys = {
        (
            point.recovery_tokens,
            point.factor_tokens,
            point.new_tokens,
            point.state_loaded,
        )
        for point in points
    }
    if len(keys) != len(points):
        raise ValueError("ReplaySSM latency profile contains duplicate coordinates")
    return points
