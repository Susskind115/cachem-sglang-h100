"""Geometry for a State anchor and a retained continuous Factor suffix."""

import math


class AdaptiveSuffixTail:
    """One streaming upper-quantile estimate in each of two units."""
    up = 2 ** (9 / 64)
    down = 2 ** (-1 / 64)

    def __init__(self, mode, ratio):
        self.mode = mode
        self.ratio = self.initial_ratio = ratio
        self.tokens = None
        self.samples = 0

    def predict(self, length):
        relative = length * self.ratio
        if self.tokens is None:
            return relative
        return (min if self.mode == "adaptive_min" else max)(relative, self.tokens)

    @classmethod
    def _step(cls, value, sample):
        if sample > value:
            return value * cls.up
        return value * cls.down if sample < value else value

    def observe(self, length, evidence, state_tokens, alignment):
        if evidence is None or not evidence.exact or not state_tokens < evidence.matched_tokens < length:
            return
        tail = length - evidence.matched_tokens // alignment * alignment
        initial = length * self.initial_ratio if self.tokens is None else self.tokens
        self.tokens = max(1., self._step(initial, tail))
        self.ratio = min(1., self._step(self.ratio, tail / length))
        self.samples += 1


def suffix_anchor(length, ratio, state_tokens, alignment=64, *, max_tokens=0):
    displaced = length * (1 - ratio)
    if max_tokens:
        displaced = max(displaced, length - max_tokens)
    return aligned_anchor(length, displaced, state_tokens, alignment)


def aligned_anchor(length, displaced, state_tokens, alignment):
    if displaced <= state_tokens:
        return 0
    boundary = math.ceil(displaced / alignment) * alignment
    return boundary if 0 < boundary < length and length - boundary >= 64 else 0


def missing_intervals(start, stop, occupied):
    """Subtract ordered valid intervals; never refill intentionally omitted heads."""
    cursor = start
    result = []
    for lo, hi in occupied:
        if hi <= cursor:
            continue
        if lo >= stop:
            break
        if cursor < lo:
            result.append((cursor, min(lo, stop)))
        cursor = max(cursor, min(hi, stop))
    if cursor < stop:
        result.append((cursor, stop))
    return result
