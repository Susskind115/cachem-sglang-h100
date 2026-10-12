"""CPU-only environment and runtime snapshots for the 16/32 MiB AR comparison."""


def configure_env(base: dict, extended: bool) -> dict:
    """Return a clean copy to apply before importing SGLang in a fresh process.

    Both modes retain the 16 MiB workspace cap. Extended mode overrides only
    pull capacity and its dispatch ceiling; push keeps the tuned configuration.
    """
    env = base.copy()
    for name in (
        "SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PUSH_SIZE_KB",
        "SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB",
        "SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB",
        "SGLANG_USE_JIT_ALL_REDUCE",
    ):
        env.pop(name, None)
    env["SGLANG_OPT_USE_CUSTOM_ALL_REDUCE_V2"] = "1"
    env["SGLANG_CUSTOM_ALL_REDUCE_V2_MAX_SIZE_KB"] = "16384"
    if extended:
        env["SGLANG_FORCE_CUSTOM_ALL_REDUCE_V2_PULL_SIZE_KB"] = "32768"
    return env


def _snapshot(value):
    if hasattr(value, "_asdict"):
        value = value._asdict()
    if isinstance(value, dict):
        return {key: _snapshot(item) for key, item in value.items()}
    if isinstance(value, (tuple, list)):
        return [_snapshot(item) for item in value]
    return value


def describe_communicator(comm) -> dict:
    """Snapshot actual workspace bytes and heuristics without constructing a comm.

    Missing fields are null, including for an unavailable or disabled instance.
    Heuristic NamedTuples (including nested multicast ranges) become JSON objects.
    """
    config = getattr(comm, "config", None)
    return {
        "class": type(comm).__name__,
        "max_pull_size": getattr(comm, "max_pull_size", None),
        "max_push_size": getattr(comm, "max_push_size", None),
        "config": {
            "graph": _snapshot(getattr(config, "graph", None)),
            "eager": _snapshot(getattr(config, "eager", None)),
        },
    }
