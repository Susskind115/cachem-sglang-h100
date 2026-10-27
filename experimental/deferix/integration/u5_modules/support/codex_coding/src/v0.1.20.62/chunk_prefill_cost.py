"""Compatibility import for the core Full Factor implementation."""

import sys as _sys
from sglang.srt.mem_cache.full_factor import chunk_prefill_cost as _implementation

_sys.modules[__name__] = _implementation
