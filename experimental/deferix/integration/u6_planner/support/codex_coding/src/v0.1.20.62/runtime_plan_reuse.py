"""Compatibility import for the core Full Factor planner."""

import sys as _sys
from sglang.srt.mem_cache.full_factor import runtime_plan_reuse as _implementation

_sys.modules[__name__] = _implementation
