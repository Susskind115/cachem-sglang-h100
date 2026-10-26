"""Record rejected planner inputs without altering costs or decisions."""

import json
import os
from pathlib import Path
import sys

import launch_chunk_prefill_planner as configured


def diagnostic_worker(requests, results, config, cost_path):
    import chunk_prefill_planner as planner

    parent = planner.ChunkPrefillFactorAwarePlanner

    class DiagnosticPlanner(parent):
        def service_components(self, totals, targets, endpoints, data):
            try:
                return super().service_components(totals, targets, endpoints, data)
            except ValueError as exc:
                row = dict(error=str(exc), family=data.family.family_id,
                    current_prefix_limit=data.current_prefix_limit,
                    totals=totals.tolist(), targets=targets.tolist(), endpoints=endpoints.tolist(),
                    raw=(totals-targets).tolist(), coverage=dict(self._coverage),
                    family_endpoint_suffix_counts=[[*k,v] for k,v in data.family.endpoint_suffix_counts.items()])
                path = Path(os.environ['LIFECYCLE_OUTPUT'])/'rejected_cost_input.json'
                path.write_text(json.dumps(row,indent=2)+'\n')
                raise

    planner.ChunkPrefillFactorAwarePlanner = DiagnosticPlanner
    planner.worker(requests,results,config,cost_path)


configured.base.async_module._worker = diagnostic_worker

if __name__=='__main__':
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        configured.reuse.save()
        configured.base.hooks.flush()
        kill_process_tree(os.getpid(),include_parent=False)
