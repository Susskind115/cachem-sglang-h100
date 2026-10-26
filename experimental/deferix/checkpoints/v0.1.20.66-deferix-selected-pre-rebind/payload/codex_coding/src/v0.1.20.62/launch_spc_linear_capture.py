"""Diagnostic-only frozen State-menu inputs; never used for plain TTFT timing."""

from dataclasses import asdict
import functools
import json
import os
from pathlib import Path
import sys
import time

import launch_spc_relax_linear as linear
from spc_linear_snapshot import freeze_input


def install_capture(base):
    hooks = base.base.budget.hooks
    rows, decisions, latest = [], [], {}
    original_build = linear.build_linear_family_options

    @functools.wraps(original_build)
    def build(core, data, runtime, model):
        if hooks.rank() != 0:
            return original_build(core, data, runtime, model)
        payload = freeze_input(core, data, runtime)
        started = time.perf_counter_ns()
        result = original_build(core, data, runtime, model)
        sequence = len(rows)
        group = data.family.family_id
        latest[group] = sequence
        rows.append(dict(sequence=sequence, group=group, measured=bool(hooks.ENABLED),
                         payload=payload, model=model.receipt(),
                         options=[asdict(option) for option in result],
                         build_wall_ms=(time.perf_counter_ns() - started) / 1e6))
        return result

    linear.build_linear_family_options = build
    from sglang.srt.mem_cache.convreplay_online_planner import ConvReplayOnlinePlanner
    original_observe = ConvReplayOnlinePlanner.observe

    @functools.wraps(original_observe)
    def observe(planner, *args, **kwargs):
        generation = planner.generation
        result = original_observe(planner, *args, **kwargs)
        if hooks.rank() == 0 and hooks.ENABLED and planner.generation != generation:
            decisions.append(dict(
                generation=planner.generation, menu_sequences=dict(latest),
                layouts={group: list(value[0]) for group, value in planner._global_layouts.items()},
            ))
        return result

    ConvReplayOnlinePlanner.observe = observe
    accounting = base.base.budget.accounting
    original_snapshot = accounting.memory_snapshot

    @functools.wraps(original_snapshot)
    def snapshot(runtime, *args, **kwargs):
        result = original_snapshot(runtime, *args, **kwargs)
        if hooks.rank() == 0 and hooks.ENABLED:
            path = Path(os.environ["LIFECYCLE_OUTPUT"]) / "spc_linear_snapshots_rank0.json"
            with path.open("x") as stream:
                json.dump(dict(schema_version=1, diagnostic=True, rows=rows,
                               decisions=decisions), stream, indent=2)
                stream.write("\n")
            result["spc_linear_snapshot_capture"] = dict(
                path=str(path), builds=len(rows), decisions=len(decisions),
                measured_builds=sum(row["measured"] for row in rows),
            )
        return result

    accounting.memory_snapshot = snapshot


if __name__ in ("__main__", "__mp_main__"):
    base = linear.bootstrap(sys.argv[1:])
    install_capture(base)
    if __name__ == "__main__":
        from sglang.launch_server import run_server
        from sglang.srt.plugins import load_plugins
        from sglang.srt.server_args import prepare_server_args
        from sglang.srt.utils import kill_process_tree

        load_plugins()
        try:
            run_server(prepare_server_args(base.serving_argv))
        finally:
            base.base.budget.hooks.flush()
            kill_process_tree(os.getpid(), include_parent=False)
