"""Compatibility import for the core Full Factor planner."""

import sys as _sys
from sglang.srt.mem_cache.full_factor import factor_aware_async as _implementation

_sys.modules[__name__] = _implementation
