"""Canonical ConvReplay prefix identity producers.

The uint64 mode is the current compatibility contract. The uint32 mode is an
explicit opt-in bridge to SGLang's native hash interface; it is not enabled by
runtime defaults and must not be mixed with uint64 identities in one pool or
planner epoch.
"""

from array import array
import hashlib


UINT32_MAX = (1 << 32) - 1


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


def canonical_prefix_identity(tokens, *, mode="uint64") -> str:
    """Return the versioned ConvReplay identity with an explicit mode.

    ``uint64`` preserves the existing runtime and planner byte contract.
    ``sglang_uint32`` is a migration candidate only; callers must select the
    same mode for every producer and consumer domain before using it online.
    """
    if mode == "uint64":
        return _uint64_identity(tokens)
    if mode == "sglang_uint32":
        return _uint32_native_identity(tokens)
    raise ValueError(f"unknown ConvReplay identity mode: {mode}")
