"""CPU-only analysis of one tree-owned Factor lane against frozen historical controls."""

import argparse
from copy import deepcopy
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys

sys.dont_write_bytecode = True
import analyze_factor_cost_reclaim as cost
from analyze_toolmind_four_family import FIELDS, check, read, sha

previous = cost.previous
ROOT = previous.ROOT
HERE = Path(__file__).resolve().parent
HISTORICAL = ROOT / "codex_coding/results/v0.1.20.62/cost32768_r3"
BASE = HISTORICAL.with_name("tree_factor32768_r1")
ARM = "full_factor_tree"
PORT = 32960
ENGINE = ROOT / "main_lib/sglang"
CORE_EXCEPTIONS = tuple(str(ENGINE / "python/sglang" / name) for name in (
    "srt/mem_cache/replayssm_convreplay_factor.py",
    "srt/mem_cache/unified_cache/components/mamba_component.py"))
LAUNCHER_EXCEPTION = str(HERE / "launch_toolmind_paged_full.py")
EXISTING_SOURCE_EXCEPTIONS = CORE_EXCEPTIONS + (LAUNCHER_EXCEPTION,)
OPTIONAL_SOURCES = tuple(str(HERE / name) for name in (
    "tree_factor_cache.py", "launch_tree_factor.py"))
REQUIRED_SOURCES = CORE_EXCEPTIONS + tuple(str(HERE / name) for name in (
    "run_tree_factor_serving.py", "analyze_tree_factor_serving.py"))
MATCHED_KEYS = tuple(k for k in cost.MATCHED_KEYS if k != "engine_tracked_diff_sha256")
LIMITS = [
    "Only one current tree lane; SPC272, wholeFull, prefixFull and costFullr3 are historical measurements.",
    "Real SSE TTFT; goodput=count(TTFT<=500ms)/(last finish-first send); one132-request trial, weak tails.",
    "State temporal + Factor raw quotas matched; auxiliary allocations and graphs reported separately.",
    "Output token differences are reported without numerical precision certification.",
    "Core exceptions are exactly the two named existing files; the existing paged launcher may add tree wiring. Baseline manifest hashes govern changes, not git diff versus HEAD.",
    "mamba_component.py has no hash in the original r3 manifest; its current hash/diff are recorded, not a reconstructed historical hash.",
    "Tree counters retain the producer's field names; absent counters are unavailable, never synthesized as zero.",
]


def baseline_contract():
    prior, jobs, offsets = cost.historical_contract(cost.HISTORICAL)
    old = cost.contract(HISTORICAL, prior, jobs, offsets)
    check(old["name"] == "cost32768_r3", "Expected original cost32768_r3")
    check(old["warmup_shapes"] == [[1, 1024]] + [[n, 128] for n in range(1, 9)],
          "Expected nine frozen execution warmups")
    return old, jobs, offsets


def engine_record():
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ENGINE, text=True).strip()
    diff = subprocess.check_output(["git", "diff", "--binary", "HEAD"], cwd=ENGINE)
    return dict(engine_head=head, engine_tracked_diff_sha256=hashlib.sha256(diff).hexdigest(),
                engine_tracked_diff=diff.decode("utf-8"))


def source_manifest(old):
    paths = set(old["source_hashes"]) | set(REQUIRED_SOURCES)
    paths.update(p for p in OPTIONAL_SOURCES if Path(p).is_file())
    sources = {p: sha(Path(p)) for p in sorted(paths)}
    changes = {p: dict(historical=h, current=sources[p])
               for p, h in old["source_hashes"].items() if h != sources[p]}
    check(set(changes) <= set(EXISTING_SOURCE_EXCEPTIONS),
          "Sources changed outside two-core-file/launcher scope: " + str(sorted(set(changes) - set(EXISTING_SOURCE_EXCEPTIONS))))
    return sources, changes


def expected_template(old, sources):
    receipt = deepcopy(old["launch_templates"]["full_factor_cost"])
    receipt["argv"][1] = str(HERE / "launch_tree_factor.py")
    receipt["argv"][receipt["argv"].index("--port") + 1] = str(PORT)
    receipt["environment"]["FULL_FACTOR_RECLAIM_MODE"] = "tree"
    receipt["experiment_sources"] = sources
    return receipt


def normalized(receipt):
    return cost.normalized(receipt)


def contract(base, old, jobs, offsets, verify_live=False, analysis_only=False):
    config = read(base / "configuration.json")
    check(all(config[k] == old[k] for k in MATCHED_KEYS), "Frozen model/workload/calibration/budget/HEAD changed")
    check(config["name"] == base.name and config["port"] == PORT, "Tag/port changed")
    check(read(base / "arrival_contract.json") == read(HISTORICAL / "arrival_contract.json"), "Arrival contract changed")
    check(config["historical_reference"] == str(HISTORICAL) and
          config["historical_contract_sha256"] == sha(HISTORICAL / "configuration.json") and
          config["historical_arrival_sha256"] == sha(HISTORICAL / "arrival_contract.json"), "Original r3 contract changed")
    check(config["selected_arms"] == config["serial_order"] == [ARM], "Only one tree lane is supported")
    check(config["methods"] == {ARM: dict(old["methods"]["full_factor_cost"], reclaim_strategy="tree_intervals")},
          "Serving policy changed beyond storage variant")
    sources = config["source_hashes"]
    allowed = set(old["source_hashes"]) | set(REQUIRED_SOURCES) | set(OPTIONAL_SOURCES)
    check(set(REQUIRED_SOURCES) | set(old["source_hashes"]) <= set(sources) <= allowed,
          "Incomplete or out-of-scope source manifest")
    changes = {p: dict(historical=h, current=sources[p])
               for p, h in old["source_hashes"].items() if sources[p] != h}
    check(set(changes) <= set(EXISTING_SOURCE_EXCEPTIONS) and config["historical_sources_changed"] == changes,
          "Baseline source hash differences exceed two-core-file/launcher exception")
    check(config["core_source_exceptions"] == list(CORE_EXCEPTIONS), "Expanded core exception scope")
    check(config["existing_launcher_exception"] == LAUNCHER_EXCEPTION, "Expanded launcher exception scope")
    check(config["optional_sources_missing"] == [p for p in OPTIONAL_SOURCES if p not in sources],
          "Optional source inventory differs from manifest")
    check(config["launch_templates"] == {ARM: expected_template(old, sources)}, "Frozen launch changed")
    check(hashlib.sha256(config["engine_tracked_diff"].encode()).hexdigest() ==
          config["engine_tracked_diff_sha256"], "Actual diff receipt/hash disagreement")
    check(len(jobs) == len(offsets) == 132, "Wrong request count")
    if verify_live:
        check(engine_record() == {k: config[k] for k in engine_record_keys()}, "Engine changed after preparation")
        source_integrity(config, allow_analysis_update=analysis_only)
        check([p for p in OPTIONAL_SOURCES if p not in sources] ==
              [p for p in OPTIONAL_SOURCES if not Path(p).is_file()], "Optional sources appeared after preparation; use a fresh tag")
    return config


def source_integrity(config, allow_analysis_update=False):
    analyzer = str(Path(__file__).resolve())
    current = sha(Path(analyzer))
    for p, digest in config["source_hashes"].items():
        if allow_analysis_update and p == analyzer:
            continue
        check(sha(Path(p)) == digest, f"Source changed after preparation: {p}")
    return dict(analysis_current_sha=current, captured_sha=config["source_hashes"][analyzer],
                analyzer_changed=current != config["source_hashes"][analyzer],
                allowed_analysis_exception=analyzer if allow_analysis_update else None,
                other_source_hashes_verified=len(config["source_hashes"]) - int(allow_analysis_update))


def engine_record_keys():
    return ("engine_head", "engine_tracked_diff_sha256", "engine_tracked_diff")


def storage_audit(snap):
    shared, factor = snap["shared_storage"], snap["full_factor"]
    check(shared["same_raw_and_state_storage"] and shared["protected_state_slots"] == 16 and
          shared["factor_page_capacity"] == 2048 and shared["page_tokens"] == 16, "Shared arena quota/page changed")
    check(snap["state_capacity"] == 16 and snap["kv_token_capacity"] == 524288 and
          factor["capacity_tokens"] == 32768, "State/Factor/KV capacity changed")
    account = snap["budget_accounting"]
    check(account["state_to_factor_tokens"] == 128 and account["dominant_capacity_bytes"] ==
          272 * account["state_temporal_bytes_per_slot"] ==
          snap["components"]["persistent_state_arena_bytes"] + account["full_factor_raw_bytes"], "Budget components disagree")
    check(shared["ownership"]["reader_refs"] == 0, "Outstanding pool readers")
    check(factor["chunk_continuations"] == 0, "Outstanding capture continuations")
    check(factor["reclaim_strategy"] == "tree_intervals", "Wrong live reclaim strategy")
    for key in ("capture_continuations", "pending_capture_continuations"):
        if key in factor:
            check(factor[key] == 0, f"Outstanding {key}")
    return factor


LOG_PREFIX = re.compile(r"^\[\d{4}-\d\d-\d\d [^\]]+\] ")
ERROR_SIGNAL = re.compile(
    r"Traceback \(most recent call last\):|\w*(?:Error|Exception):|CUDA error:|Fatal Python error:|what\(\):|"
    r"\b(?:ERROR|FATAL)\b|allocator (?:error|failed|failure)|crashed with exit code|SIGQUIT received")
OPTIONAL_CODEC = re.compile(
    r"Ignore import error when loading sglang\.srt\.multimodal\.processors\."
    r"(?:mimo_audio|mimo_v2|mimo_v2_asr): Could not load libtorchcodec\. Likely causes:")
OPTIONAL_VISION = re.compile(
    r"Ignore import error when loading sglang\.srt\.(?:multimodal\.processors|models)\.sarashina2_vision: "
    r"cannot import name 'MultimodalDataItem' from 'sglang\.srt\.managers\.mm_utils' \([^\n]+\)")
CODEC_TRACE = re.compile(
    r'Traceback \(most recent call last\):\n'
    r'(?:  File "[^"\n]+/(?:torch/_ops\.py|ctypes/__init__\.py|torchcodec/_internally_replaced_utils\.py)", '
    r'line \d+, in (?:load_library|__init__|load_torchcodec_shared_libraries)\n(?:    [^\n]*\n)*)+'
    r'OSError: (?:libavutil\.so\.\d+: cannot open shared object file: No such file or directory|'
    r'Could not load this library: /[^\n]+/torchcodec/libtorchcodec_core[4-8]\.so)(?=\n|$)')


def classify_server_log(log, completed=False):
    """Suppress only recognized caught import traces, preserving line-numbered evidence."""
    lines = log.splitlines()
    ignored, warnings = set(), []
    for i, line in enumerate(lines):
        message = LOG_PREFIX.sub("", line)
        if OPTIONAL_VISION.fullmatch(message):
            warnings.append(dict(kind="ignored_optional_import", line=i + 1, message=line))
        if not OPTIONAL_CODEC.fullmatch(message):
            continue
        # A timestamped/interleaved record or missing end marker terminates the exemption.
        end = i + 1
        while end < len(lines) and not LOG_PREFIX.match(lines[end]):
            if lines[end] == "[end of libtorchcodec loading traceback].":
                break
            end += 1
        if end == len(lines) or lines[end] != "[end of libtorchcodec loading traceback].":
            continue
        body = "\n".join(lines[i + 1:end])
        if body.count("[start of libtorchcodec loading traceback]") != 1:
            continue
        traces = list(CODEC_TRACE.finditer(body))
        remaining = CODEC_TRACE.sub("", body)
        # Unexpected errors even inside an ignored import block remain fatal.
        if not traces or ERROR_SIGNAL.search(remaining):
            continue
        for match in traces:
            first = i + 1 + body[:match.start()].count("\n")
            ignored.update(range(first, first + match.group().count("\n") + 1))
        warnings.append(dict(kind="ignored_optional_torchcodec_import", first_line=i + 1,
            last_line=end + 1, message=line, tracebacks=len(traces),
            block_sha256=hashlib.sha256("\n".join(lines[i:end + 1]).encode()).hexdigest(),
            exceptions=[s for s in lines[i:end + 1] if s.startswith("OSError:")]))

    errors, stopped, terminating, child_terminated = [], False, False, False
    for i, line in enumerate(lines):
        message = LOG_PREFIX.sub("", line)
        if "TP0] ReqTimeStats(rid=control_stop," in line:
            stopped = True
        orderly = False
        if completed and stopped and message == "SIGTERM received. signum=None frame=None. Draining requests and shutting down...":
            terminating = orderly = True
        elif terminating and re.fullmatch(
                r"Subprocess (?:detokenizer|scheduler_[0-3]) \(pid=\d+\) crashed with exit code -15\. Triggering SIGQUIT for cleanup\.\.\.", message):
            child_terminated = orderly = True
        elif child_terminated and message == "SIGQUIT received. signum=None, frame=None. It usually means one child failed.":
            orderly = True
        if orderly:
            warnings.append(dict(kind="post_completion_shutdown", line=i + 1, message=line))
        elif i not in ignored and ERROR_SIGNAL.search(line) and not line.lstrip().startswith(("File ", "frame #")):
            errors.append(dict(line=i + 1, message=line))
    return dict(server_errors=list(dict.fromkeys(e["message"].strip() for e in errors)),
                server_error_evidence=errors, diagnostic_warnings=warnings)


def audit_server_log(run):
    path = Path(run["path"]) / "server/server.log"
    run["legacy_server_errors"] = run.get("server_errors", [])
    if path.is_file():
        run.update(classify_server_log(path.read_text(errors="replace"), completed=run["status"] == "completed"))


def analyze_historical(base, config, arm, jobs, offsets):
    run, rows = cost.analyze(base, config, arm, jobs, offsets, "historical")
    audit_server_log(run)
    if rows is not None and run["server_errors"]:
        run.update(status="invalid", metrics=None)
        run["issues"].append("Server errors in historical lane")
        rows = None
    return run, rows


def analyze_candidate(base, config, jobs, offsets):
    run, rows = previous.analyze(base, ARM, config["methods"][ARM], jobs, offsets)
    run.update(measurement="current", comparison_key=f"current/{ARM}", reclaim_strategy="tree_intervals")
    audit_server_log(run)
    if rows is None:
        return run, None
    try:
        launch = run["launch"]
        check(normalized(launch) == normalized(config["launch_templates"][ARM]), "Actual frozen launch differs")
        check(launch["environment"]["FULL_FACTOR_RECLAIM_MODE"] == "tree" and
              launch["environment"]["LIFECYCLE_REQUESTS"] == "132" and
              launch["argv"][launch["argv"].index("--port") + 1] == str(PORT), "Live mode/count/port differs")
        check(launch["experiment_sources"] == config["source_hashes"], "Launch/source manifest differs")
        warmup_path = base / "rate8" / f"{ARM}_r1/execution_warmup.json"
        warmup = read(warmup_path)
        check(warmup["shapes"] == config["warmup_shapes"] and len(warmup["rows"]) == 9 and
              warmup["synthetic_input"] is True and warmup["observation_disabled"] is True and
              warmup["cache_flush_follows"] is True, "Warmup/flush contract differs")
        for row, (batch, length) in zip(warmup["rows"], config["warmup_shapes"]):
            check(row["batch"] == batch and row["tokens_per_request"] == length and
                  len(row["response_metadata"]) == batch and all(
                      m["completion_tokens"] == 1 and m["prompt_tokens"] == length
                      for m in row["response_metadata"]), "Warmup response shape differs")
        run["evidence_sha256"][str(warmup_path.relative_to(base))] = sha(warmup_path)
        run["allocator_no_readers"], run["tree_stats_by_rank"] = {}, {}
        for edge, snapshots in run["memory"].items():
            check(len(snapshots) == 4, "Incomplete TP memory evidence")
            for snap in snapshots:
                factor = storage_audit(snap)
                run["allocator_no_readers"][f"rank{snap['rank']}_{edge}"] = snap["shared_storage"]["ownership"]
                if edge == "stop":
                    run["tree_stats_by_rank"][str(snap["rank"])] = factor
        check(read(Path(run["path"]) / "status.json") == dict(status="completed", requests=132), "Incomplete lane")
        check(not run["server_errors"], "Server errors in completed lane")
    except (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError) as error:
        run.update(status="invalid", metrics=None)
        run["issues"].append(f"{type(error).__name__}: {error}")
        rows = None
    return run, rows


def summarize(base, check_structure=False):
    old, jobs, offsets = baseline_contract()
    config = contract(base, old, jobs, offsets, verify_live=check_structure, analysis_only=True)
    provenance = source_integrity(config, allow_analysis_update=True)
    summary = dict(status="incomplete_measurement", configuration=config, runs=[], comparisons={},
                   output_token_mismatches={}, issues=[], limits=LIMITS,
                   reclaim_strategy="tree_intervals", previous_deferix="historical/full_factor_cost",
                   improvement_vs_spc=None, improvement_vs_previous=None, analysis_provenance=provenance)
    pairs = {}
    # Revalidate immutable raw evidence; no live-source equality is imposed on historical runs.
    for arm in previous.ARMS:
        run, rows = analyze_historical(cost.HISTORICAL, read(cost.HISTORICAL / "configuration.json"),
                                       arm, jobs, offsets)
        key = f"historical/{arm}"
        summary["runs"].append(dict(run, comparison_key=key))
        pairs[key] = rows
    run, rows = analyze_historical(HISTORICAL, old, "full_factor_cost", jobs, offsets)
    summary["runs"].append(dict(run, comparison_key="historical/full_factor_cost"))
    pairs["historical/full_factor_cost"] = rows
    candidate, candidate_rows = analyze_candidate(base, config, jobs, offsets)
    summary["runs"].append(candidate)
    if candidate_rows is not None:
        for control in summary["runs"][:-1]:
            key = control["comparison_key"]
            if pairs[key] is None:
                summary["comparisons"][key] = None
                summary["output_token_mismatches"][key] = None
                continue
            check(all(all(a[k] == b[k] for k in (*FIELDS, "arrival_offset_s", "prompt_tokens", "sampling_params"))
                      for a, b in zip(pairs[key], candidate_rows)), f"Historical input/order pairing differs: {key}")
            comparison = previous.improvement(control["metrics"], candidate["metrics"])
            active = control["metrics"]["active_token_total"]
            comparison["active_prefill_tokens_reduction_pct"] = (
                100 * (active - candidate["metrics"]["active_token_total"]) / active if active else None)
            summary["comparisons"][key] = comparison
            indices = [a["original_index"] for a, b in zip(pairs[key], candidate_rows)
                       if a["output_token_ids"] != b["output_token_ids"]]
            summary["output_token_mismatches"][key] = dict(pairs=132, count=len(indices), indices=indices,
                                                          precision_certified=False)
        summary["improvement_vs_spc"] = summary["comparisons"].get("historical/spc_state_only")
        summary["improvement_vs_previous"] = summary["comparisons"].get("historical/full_factor_cost")
        summary["status"] = "complete" if all(r["metrics"] for r in summary["runs"]) else "candidate_complete_missing_controls"
    elif check_structure:
        check(all(r["metrics"] for r in summary["runs"][:-1]), "Historical evidence validation failed")
        check(candidate["status"] == "missing", "Existing candidate evidence failed validation")
        summary["status"] = "structure_passed_candidate_unmeasured"
    return summary


def render(summary):
    lines = ["# Tree-owned Factor serving", "", "Qwen3.5-35B-A3B; TP4; GPUs4-7; rate8; ToolMind132/four families; "
             "State16+Factor32768; page16; KV524288; chunk8192; nine warmups then flush.", "",
             "Status: " + summary["status"], "Reclaim strategy: tree_intervals", "",
             "| Measurement | Arm | Status/completed | Mean TTFT ms | P50 ms | P99 ms | <=500ms goodput req/s | Active prefill tokens |",
             "| --- | --- | --- | ---: | ---: | ---: | ---: | ---: |"]
    for r in summary["runs"]:
        m = r["metrics"]
        numbers = (f"{m['ttft_ms']['mean']:.3f} | {m['ttft_ms']['p50']:.3f} | {m['ttft_ms']['p99']:.3f} | "
                   f"{m['slo_goodput_rps']:.6f} | {m['active_token_total']}" if m else
                   "unavailable | unavailable | unavailable | unavailable | unavailable")
        lines.append(f"| {r['measurement']} | {r['arm']} | {r['status']}/{r['completed_journal_requests']} | {numbers} |")
    lines += ["", "Improvements against historical controls: " + json.dumps(summary["comparisons"]),
              "Output token mismatches: " + json.dumps(summary["output_token_mismatches"]), "",
              "Analysis provenance: " + json.dumps(summary.get("analysis_provenance")), "",
              "All tree/storage counters and evidence paths are preserved in summary.json.", "",
              *["- " + text for text in LIMITS]]
    for r in summary["runs"]:
        lines += ["", r["comparison_key"] + ": " + r["path"], "Issues: " + json.dumps(r["issues"]),
                  "Diagnostic warnings: " + str(len(r.get("diagnostic_warnings", []))) + "; details in summary.json."]
    return "\n".join(lines) + "\n"


def self_test():
    """Read-only contract regression checks; synthetic mutations are never measurements."""
    from types import SimpleNamespace
    from unittest.mock import patch
    import run_tree_factor_serving as runner

    old, jobs, offsets = baseline_contract()
    base, config, _, _ = runner.prepare(SimpleNamespace(
        tag="_tree_factor_readonly_self_test", run_prepared=False), write=False)
    original_read = read

    def verify(candidate):
        def fixture(path):
            if path == base / "configuration.json":
                return candidate
            if path == base / "arrival_contract.json":
                return original_read(HISTORICAL / "arrival_contract.json")
            return original_read(path)
        with patch(__name__ + ".read", side_effect=fixture):
            contract(base, old, jobs, offsets, verify_live=True)

    verify(config)
    rejected = []
    try:
        runner.prepare(SimpleNamespace(tag=HISTORICAL.name, run_prepared=False), write=False)
    except ValueError:
        rejected.append("overwrite_original_results")
    else:
        raise ValueError("Existing result directory was accepted for overwrite")
    mutations = {
        "rate": lambda c: c.update(rate=9),
        "input_order_contract": lambda c: c.update(input_sha256="0" * 64),
        "budget": lambda c: c["methods"][ARM].update(factor_capacity=16384),
        "extra_lane": lambda c: c["selected_arms"].append("spc_state_only"),
        "launch_chunk": lambda c: c["launch_templates"][ARM]["argv"].__setitem__(
            c["launch_templates"][ARM]["argv"].index("--chunked-prefill-size") + 1, "4096"),
        "expanded_core_exceptions": lambda c: c["core_source_exceptions"].append("scheduler.py"),
        "expanded_launcher_exception": lambda c: c.update(existing_launcher_exception="another_launcher.py"),
        "outside_scope_hash": lambda c: c["source_hashes"].__setitem__(old["prefill_cost"], "0" * 64),
        "source_changed_after_prepare": lambda c: c["source_hashes"].__setitem__(
            str(HERE / "run_tree_factor_serving.py"), "0" * 64),
    }
    for name, mutate in mutations.items():
        changed = deepcopy(config)
        mutate(changed)
        try:
            verify(changed)
        except ValueError:
            rejected.append(name)
        else:
            raise ValueError("Invalid contract accepted: " + name)
    snapshot = read(HISTORICAL / "rate8/full_factor_cost_r1/state_plain/memory_rank0_stop.json")
    synthetic = deepcopy(snapshot)
    synthetic["full_factor"]["reclaim_strategy"] = "tree_intervals"
    storage_audit(synthetic)
    for label, section, key in (
        ("outstanding_readers", "ownership", "reader_refs"),
        ("capture_continuations", "full_factor", "chunk_continuations"),
        ("wrong_live_strategy", "full_factor", "reclaim_strategy")):
        changed = deepcopy(synthetic)
        target = changed["shared_storage"][section] if section == "ownership" else changed[section]
        target[key] = "whole" if key == "reclaim_strategy" else 1
        try:
            storage_audit(changed)
        except ValueError:
            rejected.append(label)
        else:
            raise ValueError("Invalid storage accepted: " + label)
    historical = []
    for directory, cfg, arms in (
        (cost.HISTORICAL, read(cost.HISTORICAL / "configuration.json"), previous.ARMS),
        (HISTORICAL, old, ("full_factor_cost",))):
        for arm in arms:
            run, rows = analyze_historical(directory, cfg, arm, jobs, offsets)
            check(rows is not None, f"Historical evidence invalid: {arm}: {run['issues']}")
            historical.append(dict(arm=arm, measurement="historical", completed=len(rows)))
    log_checks = self_test_logs(old, jobs, offsets)
    check(not any(n == "torch" or n.startswith("sglang") for n in sys.modules), "CPU test imported server/GPU modules")
    print(json.dumps(dict(status="cpu_self_test_passed", rejected_cases=rejected,
                          log_checks=log_checks, historical_controls=historical,
                          artifacts_written=False, gpu_launched=False)))
    return 0


def self_test_logs(old, jobs, offsets):
    """Inject failures through the selected run without changing evidence files."""
    from unittest.mock import patch

    config = contract(BASE, old, jobs, offsets)
    path = BASE / f"rate8/{ARM}_r1/state_plain/server/server.log"
    log = path.read_text()
    evidence_before = {p: sha(p) for p in BASE.rglob("*") if p.is_file()}
    classification = classify_server_log(log, completed=True)
    check(not classification["server_errors"] and classification["diagnostic_warnings"],
          "Known ignored imports/orderly shutdown misclassified")
    run, rows = analyze_candidate(BASE, config, jobs, offsets)
    check(rows is not None and len(rows) == 132, "Original r1 analysis failed: " + str(run["issues"]))
    failures = {
        "runtime_traceback": log + "\nTraceback (most recent call last):\n",
        "allocator_error": log + "\nRuntimeError: allocator ownership invariant failed\n",
        "error_inside_optional_block": log.replace("[start of libtorchcodec loading traceback]",
            "[start of libtorchcodec loading traceback]\nTraceback (most recent call last):\n"
            '  File "/engine/allocator.py", line 1, in allocate\n'
            "RuntimeError: allocator failed", 1),
        "unhandled_codec_error": log + "\nRuntimeError: Could not load libtorchcodec\n",
        "orphan_library_error": log + "\nOSError: libavutil.so.60: cannot open shared object file: No such file or directory\n",
        "unterminated_optional_block": log.replace("[end of libtorchcodec loading traceback].", "", 1),
        "unexpected_shutdown_crash": log + "\nSubprocess detokenizer (pid=123) crashed with exit code -11. Triggering SIGQUIT for cleanup...\n",
        "unexpected_scheduler_crash": log + "\nSubprocess scheduler_0 (pid=123) crashed with exit code -11. Triggering SIGQUIT for cleanup...\n",
        "scheduler_termination_before_stop": "Subprocess scheduler_0 (pid=123) crashed with exit code -15. Triggering SIGQUIT for cleanup...\n" + log,
    }
    original_read_text = Path.read_text
    rejected = []
    for name, injected in failures.items():
        def fixture(file, *args, **kwargs):
            return injected if file == path else original_read_text(file, *args, **kwargs)
        with patch.object(Path, "read_text", new=fixture):
            failed, rows = analyze_candidate(BASE, config, jobs, offsets)
        check(rows is None and failed["status"] == "invalid" and failed["metrics"] is None and
              failed["server_errors"], "Injected runtime failure accepted: " + name)
        rejected.append(name)
    provenance = source_integrity(config, allow_analysis_update=True)
    original_sha = sha
    for source in (CORE_EXCEPTIONS[0], str(HERE / "tree_factor_cache.py"), str(HERE / "run_tree_factor_serving.py")):
        with patch(__name__ + ".sha", side_effect=lambda p: "0" * 64 if str(p) == source else original_sha(p)):
            try:
                source_integrity(config, allow_analysis_update=True)
            except ValueError:
                rejected.append("changed_runtime_source:" + Path(source).name)
            else:
                raise ValueError("Analyzer hash exception hid a runtime source change: " + source)
    check(all(sha(p) == digest for p, digest in evidence_before.items()) and
          set(evidence_before) == {p for p in BASE.rglob("*") if p.is_file()}, "Self-check changed original evidence")
    return dict(original_completed=132, diagnostic_warnings=len(classification["diagnostic_warnings"]),
                rejected=rejected, analysis_provenance=provenance, original_evidence_unchanged=True)


def main():
    global BASE
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base", type=Path, default=BASE)
    parser.add_argument("--check-imports", action="store_true")
    parser.add_argument("--self-test", action="store_true", help="Read-only CPU negative checks and historical raw validation")
    parser.add_argument("--check-structure", action="store_true", help="Read-only CPU validation, including live source hashes")
    parser.add_argument("--stdout", action="store_true", help="Print JSON without writing artifacts")
    parser.add_argument("--output", type=Path, help="New analysis directory; existing directories are refused")
    args = parser.parse_args()
    if args.self_test:
        BASE = args.base.resolve()
        return self_test()
    if args.check_imports:
        check(not any(n == "torch" or n.startswith("sglang") for n in sys.modules), "GPU/server import")
        print("CPU-only imports passed")
        return 0
    try:
        summary = summarize(args.base.resolve(), args.check_structure)
    except (OSError, ValueError, KeyError, TypeError, AssertionError, IndexError) as error:
        summary = dict(status="invalid_contract", runs=[], comparisons={}, output_token_mismatches={},
                       issues=[f"{type(error).__name__}: {error}"], limits=LIMITS)
    payload = json.dumps(summary, indent=2, allow_nan=False) + "\n"
    if args.stdout:
        print(payload, end="")
    elif args.check_structure:
        print(json.dumps(dict(status=summary["status"], issues=summary["issues"],
            runs=[dict(arm=r["arm"], measurement=r["measurement"], status=r["status"], issues=r["issues"])
                  for r in summary["runs"]])))
    else:
        output = args.output or args.base / "analysis" / datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        output.mkdir(parents=True, exist_ok=False)
        with (output / "summary.json").open("x") as stream:
            stream.write(payload)
        with (output / "report.md").open("x") as stream:
            stream.write(render(summary))
        print(f"{summary['status']}: {output}")
    return 0 if summary["status"] in ("complete", "candidate_complete_missing_controls", "structure_passed_candidate_unmeasured") else 1


if __name__ == "__main__":
    sys.exit(main())
