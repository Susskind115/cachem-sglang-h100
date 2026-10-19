"""Attribute intermittent planner stalls to GC using callbacks and a control."""

import gc
import json
import logging
import statistics
import time
from dataclasses import replace

import audit_quality_comb_planner_cpu as audit


def main():
    logging.disable(logging.CRITICAL)
    events, _ = audit.read_trace("dp")
    planner, snapshots = audit.reconstruct(events)
    data = dict(snapshots)[527]
    result = []
    pending, collections = {}, []

    def callback(phase, info):
        generation = info["generation"]
        if phase == "start":
            pending[generation] = time.perf_counter()
        else:
            collections.append(dict(generation=generation,
                ms=(time.perf_counter()-pending.pop(generation))*1000,
                collected=info["collected"]))

    # Alternate enabled/disabled blocks. This is a diagnostic only: production
    # GC policy and all planner implementations remain unchanged.
    gc.callbacks.append(callback)
    try:
        for enabled in (True,False,True,False):
            (gc.enable if enabled else gc.disable)()
            model = audit.UnifiedValuePlanner(restore_table=planner._unified_planner.restore_table,
                                             config=planner._unified_planner.config)
            stock = audit.UnifiedRuntimeFamily(data.family.family_id)
            signatures = []
            for step in range(10):
                current = replace(data,effective_sample_size=data.effective_sample_size+step)
                offset = len(collections)
                cpu_started = time.thread_time()
                started = time.perf_counter()
                options = model.build_family_options(current,stock)
                elapsed = (time.perf_counter()-started)*1000
                cpu_ms = (time.thread_time()-cpu_started)*1000
                signatures.append(audit.signature(options))
                result.append(dict(gc_enabled=enabled,step=step,cold=step==0,
                    elapsed_ms=elapsed,thread_cpu_ms=cpu_ms,collections=collections[offset:],
                    gc_ms=sum(c["ms"] for c in collections[offset:])))
            if len(result)==10:
                reference = signatures
            else:
                assert signatures==reference
    finally:
        gc.enable()
        gc.callbacks.remove(callback)
    summary = {str(enabled):dict(
        warm_median_ms=statistics.median(r["elapsed_ms"] for r in result if r["gc_enabled"]==enabled and not r["cold"]),
        warm_max_ms=max(r["elapsed_ms"] for r in result if r["gc_enabled"]==enabled and not r["cold"]),
        total_ms=sum(r["elapsed_ms"] for r in result if r["gc_enabled"]==enabled),
        gc_total_ms=sum(r["gc_ms"] for r in result if r["gc_enabled"]==enabled),
        gen2_collections=sum(c["generation"]==2 for r in result if r["gc_enabled"]==enabled for c in r["collections"]))
        for enabled in (True,False)}
    output=dict(summary=summary,measurements=result,identical_options_across_controls=True,
        limitations=["Isolated CPU reproduction; online GC was not instrumented.",
            "Disabling cyclic GC here is diagnostic, not a proposed production configuration."])
    audit.save("gc_probe.json",output)
    print(json.dumps(summary,indent=2),flush=True)


if __name__=="__main__":
    main()
