"""CPU-only candidate for the existing uint64 little-endian token encoding.

Install after bootstrap imports both cache modules, before observer hooks.
The runtime and restore aliases retain their original functions.
"""

from array import array
from functools import partial
import hashlib
import sys

from sglang.srt.mem_cache.convreplay_identity import prefix_identity_mode


def fast_identity(original, tokens):
    """Hash exact builtin int sequences; delegate all other input semantics."""
    if prefix_identity_mode() != "uint64":
        return original(tokens)
    if type(tokens) not in (list, tuple):
        return original(tokens)
    if not all(type(token) is int for token in tokens):
        return original(tokens)
    try:
        buffer = array("Q", tokens)
    except OverflowError:
        # Preserve int.to_bytes' exception type, message, and failure order.
        return original(tokens)
    if buffer.itemsize != 8:
        return original(tokens)
    if sys.byteorder == "big":
        buffer.byteswap()
    return "sha256:" + hashlib.sha256(buffer).hexdigest()


def install(base=None):
    """Patch only already imported management aliases, once; return base.

    Each installed callable has _factor_management_candidate=True and exposes
    its original through functools.partial.args[0] for reports and checks.
    Missing modules are skipped without importing any serving dependencies.
    """
    for name in ("tree_factor_cache", "full_factor_paged_cache"):
        module = sys.modules.get(name)
        if module is None:
            continue
        original = getattr(module, "_token_prefix_identity", None)
        if not callable(original):
            continue
        if getattr(original, "_factor_management_candidate", False):
            continue
        candidate = partial(fast_identity, original)
        candidate._factor_management_candidate = True
        module._token_prefix_identity = candidate
    return base
