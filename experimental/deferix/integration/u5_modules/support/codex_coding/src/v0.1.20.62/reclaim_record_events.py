"""Compatibility import for the core Full Factor implementation."""

import sys as _sys
from sglang.srt.mem_cache.full_factor import reclaim_record_events as _implementation

_sys.modules[__name__] = _implementation
