"""Replay frozen AR32 arrivals once with opt-in request timeline observers."""

import argparse
import asyncio
from copy import deepcopy
from pathlib import Path

import run_custom_ar32_serving_acceptance as acceptance
import run_factor_reclaim_minimal as driver

paired = acceptance.paired
HERE, RESULTS = paired.HERE, paired.RESULTS
ROOT = paired.ROOT
EXPERIMENTAL_CORE = {
    str(ROOT / relative)
    for relative in (
        "main_lib/sglang/python/sglang/srt/server_args.py",
        "main_lib/sglang/python/sglang/srt/managers/schedule_batch.py",
        "main_lib/sglang/python/sglang/srt/model_executor/forward_batch_info.py",
        "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_plan_transition.py",
        "main_lib/sglang/python/sglang/srt/mem_cache/replayssm_convreplay_runtime.py",
        "main_lib/sglang/python/sglang/srt/mem_cache/convreplay_ab_planner.py",
    )
}


async def main(args):
    output = RESULTS / args.tag
    if output.exists():
        raise FileExistsError(output)
    reference = RESULTS / "custom_ar32_serving_acceptance_r1"
    frozen = paired.read(reference / "configuration.json")
    facts_mode = getattr(args, "tree_facts", None)
    coverage_mode = getattr(args, "coverage_summary", None)
    record_cache = getattr(args, "record_facts_cache", None)
    if record_cache is not None:
        assert facts_mode == coverage_mode == "on", "Record cache holds prior optimizations enabled"
    if coverage_mode is not None:
        assert facts_mode == "on", "Coverage comparison holds tree facts enabled"
    allowed = {str(HERE / name) for name in ("tree_factor_cache.py", "factor_reclaim_value.py")} if facts_mode is not None else set()
    intentional_changes = {}
    allowed_core = set()
    if getattr(args, "state_capture", None) == "leftsnap" or getattr(args, "factor_capacity", None) is not None:
        allowed_core = EXPERIMENTAL_CORE | {str(HERE / "launch_toolmind_paged_full.py")}
    for path, expected in frozen["sources"].items():
        actual = paired.sha(Path(path))
        if actual != expected:
            assert path in allowed or path in allowed_core, f"Baseline source drift: {path}"
            intentional_changes[path] = dict(baseline=expected, current=actual)
    source = Path(frozen["input"])
    assert paired.sha(source) == frozen["input_sha256"]
    jobs = paired.read(source)["jobs"]
    arrivals = paired.read(RESULTS / "batch_bucket_probe_r3/arrival_contract.json")
    offsets = arrivals["offsets"]
    assert len(jobs) == len(offsets) == 132
    template = deepcopy(frozen["template"])
    management = getattr(args, "management", False) or facts_mode is not None
    diagnostic = not getattr(args, "no_observer", False)
    candidate = getattr(args, "candidate", False)
    launcher = "launch_factor_management.py" if management else "launch_focused_tail.py"
    template["argv"][1] = str(HERE / launcher)
    template["argv"][template["argv"].index("--port") + 1] = str(args.port)
    if diagnostic:
        template["environment"]["DEFERIX_FOCUSED_TAIL_DIR"] = str(output / "state_plain")
        template["environment"]["DEFERIX_FOCUSED_TAIL_CUDA"] = "0" if management else "1"
        if getattr(args, "cuda_events", None) is not None:
            template["environment"]["DEFERIX_FOCUSED_TAIL_CUDA"] = "1"
            template["environment"]["DEFERIX_FOCUSED_TAIL_CUDA_ALL"] = str(int(args.cuda_events == "all"))
        if getattr(args, "host_probe", False):
            template["environment"]["DEFERIX_TP_HOST_PROBE"] = "1"
        if getattr(args, "cpu_frequency", False):
            template["environment"]["DEFERIX_TP_CPU_FREQUENCY"] = "1"
        if getattr(args, "nsys", False):
            template["environment"]["DEFERIX_TP_NSYS"] = "1"
        if getattr(args, "coarse_only", False):
            template["environment"]["DEFERIX_FACTOR_MANAGEMENT_DETAIL"] = "0"
        if getattr(args, "management_counts", False):
            template["environment"]["DEFERIX_FACTOR_MANAGEMENT_COUNTS"] = "1"
            template["environment"]["DEFERIX_FACTOR_MANAGEMENT_DETAIL"] = "0"
        if getattr(args, "cpu_inputs", None):
            assert record_cache == "off", "Capture accepted OFF inputs for differential replay"
            template["environment"]["DEFERIX_CPU_INPUT_CAPTURE_RID"] = args.cpu_inputs
    if candidate:
        assert management
        template["argv"].append("--factor-management-candidate")
    if facts_mode is not None:
        template["argv"].extend(["--factor-tree-facts", facts_mode])
    state_capture = getattr(args, "state_capture", None)
    if state_capture is not None:
        if state_capture not in ("exact", "leftsnap"):
            raise ValueError("state_capture must be exact or leftsnap")
        template["argv"].extend(["--convreplay-state-capture", state_capture])
    factor_capacity = getattr(args, "factor_capacity", None)
    if factor_capacity is not None:
        if factor_capacity <= 0 or factor_capacity % 16:
            raise ValueError("factor_capacity must be a positive multiple of 16")
        for flag in ("--convreplay-full-factor-token-capacity",):
            if flag in template["argv"]:
                template["argv"][template["argv"].index(flag) + 1] = str(factor_capacity)
        pool_flag = "--convreplay-factor-pool-pages"
        if pool_flag in template["argv"]:
            template["argv"][template["argv"].index(pool_flag) + 1] = str(factor_capacity // 16)
        template["environment"]["FULL_FACTOR_CAPACITY"] = str(factor_capacity)
    if coverage_mode is not None:
        template["argv"].extend(["--factor-coverage-summary", coverage_mode])
    if record_cache is not None:
        template["argv"].extend(["--factor-record-facts-cache", record_cache])
    group_reuse = getattr(args, "reclaim_group_reuse", None)
    if group_reuse is not None:
        assert facts_mode == coverage_mode == "on" and record_cache == "off"
        template["argv"].extend(["--factor-reclaim-group-reuse", group_reuse])
    placement = getattr(args, "tp_main_cpus", None)
    if placement is not None:
        assert management, "Explicit TP placement requires the management launcher"
        template["argv"].extend(["--tp-main-cpus", *map(str, placement)])
        template["environment"]["DEFERIX_CPU_PLACEMENT_DIR"] = str(output / "state_plain")
    if getattr(args, "nsys", False):
        template["argv"] = ["nsys", "profile", "--trace=cuda,nvtx", "--sample=none", "--cpuctxsw=none",
                            "--cuda-graph-trace=node", "--capture-range=cudaProfilerApi",
                            "--capture-range-end=stop", "--kill=none", "--export=sqlite",
                            "-o", str(output / "trace"), *template["argv"]]
    sources = {path: paired.sha(Path(path)) for path in frozen["sources"]}
    for name in ("run_focused_tail.py", "launch_focused_tail.py", "focused_tail_observer.py",
                 "factor_timeline_ingress.py", "factor_timeline_events.py"):
        path = HERE / name
        sources[str(path)] = paired.sha(path)
    if management:
        for name in (launcher, "factor_management_observer.py"):
            sources[str(HERE / name)] = paired.sha(HERE / name)
    if candidate:
        sources[str(HERE / "factor_management_candidate.py")] = paired.sha(HERE / "factor_management_candidate.py")
    if facts_mode is not None:
        sources[str(HERE / "tree_factor_facts.py")] = paired.sha(HERE / "tree_factor_facts.py")
    if getattr(args, "host_probe", False):
        sources[str(HERE / "tp_host_probe.py")] = paired.sha(HERE / "tp_host_probe.py")
    if getattr(args,"cpu_inputs",None):
        sources[str(HERE / "snapshot_cpu_capture.py")] = paired.sha(HERE / "snapshot_cpu_capture.py")
    if placement is not None:
        sources[str(HERE / "tp_main_cpu_placement.py")] = paired.sha(HERE / "tp_main_cpu_placement.py")
    if getattr(args, "management_counts", False):
        sources[str(HERE / "factor_management_counts.py")] = paired.sha(HERE / "factor_management_counts.py")
    if group_reuse is not None:
        for name in ("reclaim_group_reuse.py", "reclaim_group_reuse_install.py"):
            sources[str(HERE / name)] = paired.sha(HERE / name)
    config = dict(frozen, template=template, sources=sources, engine=paired.engine(),
        normal_entrypoint=False, diagnostic=diagnostic, candidate=candidate, reference=str(reference),
        tree_facts=facts_mode, intentional_source_changes=intentional_changes,
        coverage_summary=coverage_mode,
        record_facts_cache=record_cache,
        state_capture=state_capture,
        factor_capacity=factor_capacity,
        cpu_frequency=getattr(args, "cpu_frequency", False),
        tp_main_cpus=placement,
        management_counts=getattr(args, "management_counts", False),
        reclaim_group_reuse=group_reuse,
        focus_rids=[f"life_state_{i}" for i in (3, 4, 5, 6, 7, 8, 9, 122)],
        scope="Frozen132-request replay; diagnostic and candidate flags explicitly recorded.")
    output.mkdir()
    paired.save(output / "configuration.json", config)
    snapshot = output / "diagnostic_sources"
    snapshot.mkdir()
    for path, expected in sources.items():
        if Path(path).parent == HERE and Path(path).name in (
            "run_focused_tail.py", launcher, "focused_tail_observer.py",
            "factor_management_observer.py", "factor_management_candidate.py",
            "tree_factor_cache.py", "tree_factor_facts.py", "factor_reclaim_value.py", "tp_host_probe.py", "snapshot_cpu_capture.py", "tp_main_cpu_placement.py", "factor_management_counts.py", "reclaim_group_reuse.py", "reclaim_group_reuse_install.py"):
            (snapshot / Path(path).name).write_bytes(Path(path).read_bytes())
    paired.save(output / "arrival_contract.json", arrivals)
    serving, runner = driver.serving, driver.serving.runner
    paired.save(output / "gpu_before.json", await driver.idle())
    old = paired.read(RESULTS / "batch_bucket_probe_r3/configuration.json")
    serving.CHUNK_SIZE = 8192
    serving.PREFILL_COST, serving.RESTORE_COST = Path(old["prefill_cost"]), Path(old["restore_cost"])
    serving.SOURCE_HASHES = sources
    serving.template = lambda key: deepcopy(template)
    serving.ACTIVE_METHOD = "full_factor"
    serving.TEMPLATES["full_factor"] = HERE / launcher
    old_send = runner.h.runner.send

    async def send(session, job, rid, *pos, **kwargs):
        if rid in ("warmup_lifecycle", "control_start", "control_stop"):
            job = serving.baseline.control_job(jobs)
        result = await old_send(session, job, rid, *pos, **kwargs)
        if rid == "warmup_lifecycle":
            await serving.warm.prime(session, output / "execution_warmup.json")
        if rid.startswith("life_state_"):
            result["source_original_index"] = job["source_original_index"]
        return result

    runner.launch, runner.h.runner.send, runner.OUT = serving.launch, send, output
    try:
        await asyncio.wait_for(runner.run("state", False, argparse.Namespace(
            requests=132, rate=8, only="plain", port_base=args.port), jobs, offsets), 1800)
    finally:
        paired.save(output / "gpu_after.json", serving.gpu_snapshot())
    lane = output / "state_plain"
    assert paired.read(lane / "status.json") == dict(status="completed", requests=132)
    rows = paired.read(lane / "requests.json")
    assert len(rows) == 132
    for row, job, offset in zip(rows, jobs, offsets):
        acceptance.validate_row(row, job, offset)
    if getattr(args,"cpu_inputs",None):
        for rank in range(4):
            receipt = paired.read(lane / "cpu_inputs" / f"cpu_inputs_rank{rank}.json")
            assert receipt["rank"] == rank and receipt["target"] == args.cpu_inputs
            assert receipt["snapshots"] > 0 and receipt["hashes"] > 0 and not receipt["errors"]
    assert len(paired.read(output / "execution_warmup.json")["rows"]) == 9
    for rank in range(4):
        for edge in ("start", "stop"):
            snap = paired.read(lane / f"memory_rank{rank}_{edge}.json")
            assert snap["state_capacity"] == 16 and snap["kv_token_capacity"] == 524288
            assert snap["full_factor"]["capacity_tokens"] == 32768
            assert snap["shared_storage"]["ownership"]["reader_refs"] == 0
            assert snap["full_factor"]["chunk_continuations"] == 0
            assert snap["prefill_graph"]["buckets"] == acceptance.BUCKETS
            assert snap["custom_all_reduce_v2"]["max_pull_size"] == 32 * 1024 * 1024
            if edge == "stop" and facts_mode is not None:
                stats = snap["full_factor"]["reclaim_value"]
                if facts_mode == "on":
                    assert stats.get("tree_fact_snapshots", 0) > 0
                    assert stats.get("tree_fact_geometry_rows", 0) > 0
                else:
                    assert stats.get("tree_fact_snapshots", 0) == 0
                if coverage_mode == "on":
                    assert stats.get("coverage_summary_builds", 0) > 0
                    assert stats.get("coverage_summary_rows", 0) > 0
                elif coverage_mode == "off":
                    assert stats.get("coverage_summary_builds", 0) == 0
                if record_cache == "on":
                    assert stats.get("tree_static_cache_hits", 0) > 0
                    assert stats.get("tree_static_cache_misses", 0) > 0
                elif record_cache == "off":
                    assert stats.get("tree_static_cache_hits", 0) == 0
                    assert stats.get("tree_static_cache_misses", 0) == 0
    assert all(paired.sha(Path(path)) == expected for path, expected in sources.items())
    paired.save(output / "validation.json", dict(status="passed", requests=132,
        frozen_inputs=True, frozen_arrivals=True, sources_unchanged=True,
        diagnostic=diagnostic, candidate=candidate, tree_facts=facts_mode,
        coverage_summary=coverage_mode, record_facts_cache=record_cache,
        state_capture=state_capture,
        factor_capacity=factor_capacity,
        metrics=acceptance.metrics(rows)))
    print(f"Completed diagnostic replay: {output}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tag", default="focused_tail_r1")
    parser.add_argument("--port", type=int, default=31900)
    parser.add_argument("--management", action="store_true")
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--no-observer", action="store_true")
    parser.add_argument("--cuda-events", choices=("focus", "all"))
    parser.add_argument("--host-probe", action="store_true")
    parser.add_argument("--cpu-frequency", action="store_true",
                        help="Read current-CPU frequency at coarse host phase boundaries")
    parser.add_argument("--nsys", action="store_true")
    parser.add_argument("--coarse-only", action="store_true")
    parser.add_argument("--management-counts", action="store_true",
                        help="Coarse Factor root counters and snapshot invalidation reasons")
    parser.add_argument("--cpu-inputs", help="RID whose CPU snapshot and hash inputs are captured")
    parser.add_argument("--tp-main-cpus", type=int, nargs=4,
                        help="Opt-in scheduler-thread CPU placement for controlled comparisons")
    parser.add_argument("--tree-facts", choices=("on", "off"))
    parser.add_argument("--coverage-summary", choices=("on", "off"))
    parser.add_argument("--record-facts-cache", choices=("on", "off"))
    parser.add_argument("--reclaim-group-reuse", choices=("on", "off"))
    parser.add_argument("--state-capture", choices=("exact", "leftsnap"))
    parser.add_argument("--factor-capacity", type=int)
    args = parser.parse_args()
    if args.cpu_frequency and not args.host_probe:
        parser.error("CPU frequency sampling requires --host-probe")
    if args.management_counts and not (args.management or args.tree_facts is not None):
        parser.error("Management counts require the management launcher")
    if args.no_observer and (args.cuda_events or args.host_probe or args.nsys or args.coarse_only or args.cpu_inputs or args.cpu_frequency or args.management_counts):
        parser.error("Timing probes require the diagnostic observer")
    if Path(args.tag).name != args.tag or args.tag in (".", ".."):
        parser.error("tag must be a single new directory name")
    asyncio.run(main(args))
