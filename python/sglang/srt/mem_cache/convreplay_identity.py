"""Canonical ConvReplay prefix identity producers.

The default uint32 mode uses SGLang's native hash interface. Select the legacy
uint64 contract with SGLANG_CONVREPLAY_IDENTITY_MODE=uint64 before starting a
fresh process and fresh pools.
All ranks and planner workers must inherit the same setting. Existing uint64
records or frozen planner jobs must not be loaded into a uint32 process.
"""

from array import array
import hashlib
import os


UINT32_MAX = (1 << 32) - 1
IDENTITY_MODE = os.environ.get("SGLANG_CONVREPLAY_IDENTITY_MODE", "sglang_uint32")
if IDENTITY_MODE not in ("uint64", "sglang_uint32"):
    raise ValueError(f"unknown ConvReplay identity mode: {IDENTITY_MODE}")


def prefix_identity_mode() -> str:
    """Return the startup mode. Changing the environment cannot migrate live pools."""
    return IDENTITY_MODE


def _uint64_identity(tokens) -> str:
    digest = hashlib.sha256()
    for token in tokens:
        digest.update(int(token).to_bytes(8, "little", signed=False))
    return "sha256:" + digest.hexdigest()


def _uint32_native_identity(tokens) -> str:
    values = []
    for token in tokens:
        value = int(token)
        if value < 0 or value > UINT32_MAX:
            raise OverflowError("token id does not fit in uint32 identity mode")
        values.append(value)
    from sglang.srt.mem_cache.utils import get_hash_str

    digest = get_hash_str(array("I", values))
    if type(digest) is not str or len(digest) != 64:
        raise RuntimeError("SGLang native hash returned an invalid identity")
    return "sha256:" + digest


def canonical_prefix_identity(tokens, *, mode=None) -> str:
    """Return a ConvReplay identity using the startup or explicitly selected mode.

    The default is frozen at module import; live mode switching is unsupported.
    ``uint64`` preserves the existing runtime and planner byte contract.
    ``sglang_uint32`` is the default. Callers must select the same mode for
    every producer and consumer domain before using it online.
    """
    if mode is None:
        mode = IDENTITY_MODE
    if mode == "uint64":
        return _uint64_identity(tokens)
    if mode == "sglang_uint32":
        return _uint32_native_identity(tokens)
    raise ValueError(f"unknown ConvReplay identity mode: {mode}")
