"""JSON-only inputs for replaying the unchanged State-only linear build.

Schema 1: {schema_version, config, restore_table, data, runtime}.
Family counts use [endpoint, suffix, weight] rows, preserving iteration order.
Runtime states use [integer endpoint, scalar value] pairs, preserving values.
No model, menu, source-site synthesis, package stubs, or runtime hooks live here.
"""

from dataclasses import asdict, fields
import json
import math


SCHEMA_VERSION = 1


def _json_copy(value):
    return json.loads(json.dumps(value, allow_nan=False))


def _integer(value, name):
    if type(value) is not int:
        raise ValueError(f"{name} must be an integer, got {value!r}")
    return value


def _state_value(value):
    if value is not None and type(value) not in (bool, int, float, str):
        raise ValueError("State values must be JSON scalars; tensors/objects are unsupported")
    if type(value) is float and not math.isfinite(value):
        raise ValueError("State values must be finite")
    return value


def _check_fields(value, cls):
    expected = {item.name for item in fields(cls)}
    if set(value) != expected:
        raise ValueError(f"{cls.__name__} fields differ: {set(value) ^ expected}")


def _pairs(rows, *, triples=False):
    result = {}
    for row in rows:
        if triples:
            endpoint, suffix, value = row
            key = (_integer(endpoint, "endpoint"), _integer(suffix, "suffix"))
        else:
            endpoint, value = row
            key = _integer(endpoint, "State endpoint")
            value = _state_value(value)
        if key in result:
            raise ValueError(f"duplicate input key: {key!r}")
        result[key] = value
    return result


def freeze_input(core, data, runtime):
    """Copy exactly the linear build's CPU inputs into detached JSON data.

    State IDs, capture counters and prefix identities are not consumed by this
    build. Empty Factor maps are recreated by UnifiedRuntimeFamily defaults;
    nonempty maps or allocated Factor pages are rejected, never silently lost.
    """
    if core.config.enable_factors:
        raise ValueError("linear snapshot requires enable_factors=False")
    if runtime.factors or runtime.pending_factors or runtime.allocated_factor_pages:
        raise ValueError("linear snapshot refuses Factor inventory")
    family = asdict(data.family)
    family["endpoint_suffix_counts"] = [
        [_integer(e, "endpoint"), _integer(s, "suffix"), weight]
        for (e, s), weight in data.family.endpoint_suffix_counts.items()
    ]
    frozen_data = {item.name: getattr(data, item.name) for item in fields(data)}
    frozen_data["family"] = family
    frozen_data["demand_snapshot"] = (
        asdict(data.demand_snapshot) if data.demand_snapshot is not None else None
    )
    return _json_copy(dict(
        schema_version=SCHEMA_VERSION,
        config=asdict(core.config),
        restore_table=core.restore_table,
        data=frozen_data,
        runtime=dict(
            family_id=runtime.family_id,
            states=[[_integer(e, "State endpoint"), _state_value(value)]
                    for e, value in runtime.states.items()],
            pending_states=sorted(_integer(e, "pending State") for e in runtime.pending_states),
        ),
    ))


def thaw_input(payload):
    """Return (core, data, runtime) using ordinary CPU-importable SGLang types."""
    from sglang.srt.mem_cache.convreplay_demand_profile import DemandSnapshot
    from sglang.srt.mem_cache.convreplay_unified_value import (
        FamilyPlanInput, UnifiedFamilyStats, UnifiedPlannerConfig,
        UnifiedRuntimeFamily, UnifiedValuePlanner,
    )

    payload = _json_copy(payload)
    if set(payload) != {"schema_version", "config", "restore_table", "data", "runtime"}:
        raise ValueError("unexpected linear snapshot fields")
    if type(payload["schema_version"]) is not int or payload["schema_version"] != SCHEMA_VERSION:
        raise ValueError("unsupported linear input schema")
    config = payload["config"]
    _check_fields(config, UnifiedPlannerConfig)
    if config["enable_factors"] is not False:
        raise ValueError("linear snapshot requires enable_factors=False")
    data = payload["data"]
    _check_fields(data, FamilyPlanInput)
    family = data["family"]
    _check_fields(family, UnifiedFamilyStats)
    family["endpoint_suffix_counts"] = _pairs(family["endpoint_suffix_counts"], triples=True)
    data["family"] = UnifiedFamilyStats(**family)
    data["native_history"] = tuple(data["native_history"])
    snapshot = data["demand_snapshot"]
    if snapshot is not None:
        _check_fields(snapshot, DemandSnapshot)
        snapshot["joint_counts"] = tuple(
            (tuple(key), weight) for key, weight in snapshot["joint_counts"]
        )
        for key in ("prompt_length_counts", "miss_length_counts"):
            snapshot[key] = tuple(tuple(row) for row in snapshot[key])
        data["demand_snapshot"] = DemandSnapshot(**snapshot)
    runtime = payload["runtime"]
    if set(runtime) != {"family_id", "states", "pending_states"}:
        raise ValueError("unexpected runtime fields; only State inventory is supported")
    runtime["states"] = _pairs(runtime["states"])
    pending = runtime["pending_states"]
    runtime["pending_states"] = {_integer(e, "pending State") for e in pending}
    if len(runtime["pending_states"]) != len(pending):
        raise ValueError("duplicate pending State")
    core = UnifiedValuePlanner(
        config=UnifiedPlannerConfig(**config),
        restore_table=tuple(tuple(row) for row in payload["restore_table"]),
    )
    return core, FamilyPlanInput(**data), UnifiedRuntimeFamily(**runtime)


def freeze_menu(options):
    """Serialize every LayoutOption dataclass field in its original order."""
    if any(option.factors for option in options):
        raise ValueError("linear snapshot refuses Factor options")
    return _json_copy([asdict(option) for option in options])
