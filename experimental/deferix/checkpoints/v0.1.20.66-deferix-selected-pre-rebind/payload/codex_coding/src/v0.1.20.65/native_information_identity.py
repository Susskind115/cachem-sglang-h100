"""Opt-in R2 input adapter for the existing SGLang flat uint32 identity.

This module does not install hooks or change the canonical identity mode.
Only input preparation changes; native conversion and SHA256 still run.
"""

from array import array


def canonical_integer_sequence_identity(tokens: tuple) -> str:
    """Hash an exact tuple produced from standard integer input.

    Callers inherit the integer-element contract at creation/slicing, never
    infer it from tuple type or token equality. SGLang's array adapter still
    enforces uint32 bounds. Generic int()-coercible inputs keep the old path.
    """
    if type(tokens) is not tuple:
        raise TypeError("integer identity requires a producer-owned tuple")
    from sglang.srt.mem_cache.utils import get_hash_str

    digest = get_hash_str(tokens)
    if type(digest) is not str or len(digest) != 64:
        raise RuntimeError("SGLang native hash returned an invalid identity")
    return "sha256:" + digest


def canonical_buffer_identity(buffer: array, stop: int | None = None) -> str:
    """Hash the stable range [0, stop) as the canonical uint32 identity.

    Accept only exact standard-library arrays with typecode q/I/Q/L (no
    subclasses, RadixKey, memoryview, sequence, bigram or chained/page mode).
    None means the full length. An explicit stop must be an exact int, not
    bool, with 0 <= stop <= len(buffer); invalid lengths are never clamped.
    Native range checks reject negative or above-UINT32_MAX values within
    the selected range. Values outside that range are not read or checked.

    The caller MUST keep the selected contents and the buffer's allocation
    stable throughout this call: C++ releases the GIL while reading. This
    function does not lock, copy, freeze or retain the mutable input. When
    saving a tuple snapshot, freeze it from the same array first and keep
    the contents unchanged across both tuple creation and this call. An
    unchanged object address/length alone does not establish that contract.

    Passing the array and logical length directly avoids Python per-token
    conversion and RadixKey.raw_token_ids() slicing. Native uint64-to-uint32
    conversion may still allocate and scan; this is not a zero-copy promise.
    """
    if type(buffer) is not array or buffer.typecode not in ("q", "I", "Q", "L"):
        raise TypeError("buffer must be a standard array with typecode q/I/Q/L")
    if stop is None:
        stop = len(buffer)
    elif type(stop) is not int:
        raise TypeError("stop must be an int (not bool) or None")
    if not 0 <= stop <= len(buffer):
        raise ValueError("stop must satisfy 0 <= stop <= len(buffer)")

    from sglang.srt.mem_cache.cpp_utils.native_hash import _load_native_hash_module

    try:
        digest = _load_native_hash_module().get_hash(buffer, stop, 1, False, None, None)
    except IndexError as exc:
        # pybind maps the existing C++ uint32 out_of_range check to IndexError.
        raise OverflowError("token id does not fit in uint32 identity mode") from exc
    if type(digest) is not str or len(digest) != 64:
        raise RuntimeError("SGLang native hash returned an invalid identity")
    return "sha256:" + digest
