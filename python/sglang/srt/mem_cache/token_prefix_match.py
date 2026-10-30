"""Exact raw-token matching shared by radix keys and Factor coverage."""

from collections.abc import Sequence


def match_token_prefix(left: Sequence[int], right: Sequence[int], limit: int) -> int:
    """Match same-type token sequences up to a caller-bounded raw length.

    Callers own namespace, page/bigram semantics, and length validation. Inputs
    are borrowed; only the compared windows are sliced, without normalization.
    """
    lo = 0
    step = 1
    while lo < limit:
        hi = lo + step if lo + step < limit else limit
        if left[lo:hi] != right[lo:hi]:
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if left[lo:mid] == right[lo:mid]:
                    lo = mid
                else:
                    hi = mid
            return lo
        lo = hi
        step *= 2
    return limit
