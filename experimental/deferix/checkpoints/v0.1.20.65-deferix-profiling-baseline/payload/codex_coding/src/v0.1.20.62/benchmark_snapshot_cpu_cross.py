"""Bounded interleaved two-process/four-core crossover of frozen CPU inputs.

raw.jsonl: one sample with worker/pid/native_tid/cpu/rotation/block_position/
block_id/capsule/round/sample_position/operation/mode/wall_ms/cpu_ms, plus GC
and active_worker/inactive_worker/pair_worker_position/input_position. Modes
are off/on_warm; operation is capture/prefix_hash (control ignores cache mode).
Worker/rotation/positions
are zero-based; capsule and hash_id are original capture indices, not positions.
blocks.jsonl: start and complete events with context identities, verification,
affinity, process CPU, selected-core/SMT /proc/stat deltas and frequency snapshots.
dispatch.jsonl: controller start/complete events with inactive-process CPU ticks.
summary.json: status, provenance and derived sums of per-input medians. Raw
samples buffer per block and flush before verification or during failure cleanup.
A forced SIGKILL can lose the active block; previously flushed blocks survive.
"""

import argparse
from collections import defaultdict
import gc
import hashlib
import json
from multiprocessing import Pipe
from multiprocessing.connection import Connection
import os
from pathlib import Path
import signal
import statistics
import subprocess
import sys
import threading
import time
import traceback

from audit_snapshot_cpu_inputs import digest, input_components, load
from benchmark_snapshot_cpu import time_call

ROOT = Path(__file__).resolve().parents[3]
DEFAULT_CAPTURE = ROOT / "codex_coding/results/v0.1.20.62/cpu_inputs_req84_r2/state_plain/cpu_inputs"
STAT_FIELDS = ("user", "nice", "system", "idle", "iowait", "irq", "softirq", "steal", "guest", "guest_nice")
INITIALIZATION_CPU = 40


def require(condition, message):
    if not condition:
        raise ValueError(message)


def cpu_list(text):
    cpus = set()
    for item in text.strip().split(","):
        bounds = item.split("-")
        start, end = int(bounds[0]), int(bounds[-1])
        require(len(bounds) <= 2 and 0 <= start <= end, "Invalid CPU list")
        cpus.update(range(start, end + 1))
    return cpus


def validate_topology(cpus, allowed, root=Path("/sys/devices/system/cpu")):
    """Refuse unavailable CPUs, SMT aliases, mixed sockets or mixed NUMA nodes."""
    require(len(cpus) == 4 and len(set(cpus)) == 4, "Exactly four distinct CPUs required")
    require(set(cpus) <= set(allowed), "Selected CPUs outside inherited affinity")
    online = cpu_list((root / "online").read_text())
    require(set(cpus) <= online, "Selected CPU offline")
    rows = []
    for cpu in cpus:
        directory = root / f"cpu{cpu}"
        topology = directory / "topology"
        nodes = sorted(int(p.name[4:]) for p in directory.glob("node[0-9]*"))
        require(len(nodes) == 1, f"CPU {cpu}: unambiguous NUMA node required")
        siblings = cpu_list((topology / "thread_siblings_list").read_text())
        require(cpu in siblings, f"CPU {cpu}: invalid SMT receipt")
        rows.append(dict(cpu=cpu, numa_node=nodes[0],
                         socket=int((topology / "physical_package_id").read_text()),
                         physical_core=int((topology / "core_id").read_text()),
                         siblings=sorted(siblings), online_siblings=sorted(siblings & online)))
    require(len({r["numa_node"] for r in rows}) == 1, "CPUs must share NUMA node")
    require(len({r["socket"] for r in rows}) == 1, "CPUs must share socket")
    require(len({(r["socket"], r["physical_core"]) for r in rows}) == 4,
            "CPUs must occupy distinct physical cores")
    require(all(set(r["siblings"]) & set(cpus) == {r["cpu"]} for r in rows),
            "Selected CPUs include SMT siblings")
    return rows


def core_schedule(cpus):
    require(len(cpus) == 4 and len(set(cpus)) == 4, "Four distinct CPUs required")
    base = list(cpus)
    return [base[rotation:] + base[:rotation] for rotation in range(4)]


def input_order(count, block_id):
    base = list(range(count))
    offset = block_id % count
    return base[offset:] + base[:offset]


def mode_order(block_id):
    require(block_id >= 0, "Nonnegative block id required")
    return (False, True, True, False) if block_id % 2 == 0 else (True, False, False, True)


def distribution(values):
    return dict(n=len(values), mean=statistics.mean(values), median=statistics.median(values),
                minimum=min(values), maximum=max(values))


def aggregate(samples, rounds):
    """Never pool processes, cores or control hashes into capture totals."""
    cells = defaultdict(lambda: defaultdict(list))
    pooled = defaultdict(lambda: defaultdict(list))
    for row in samples:
        identity = row["capsule"] if row["operation"] == "capture" else row["hash_id"]
        key = (row["worker"], row["cpu"], row["rotation"], row["block_position"],
               row["operation"], identity)
        cells[key][row["mode"]].append(row)
        pooled[(row["worker"], row["cpu"], row["operation"], identity)][row["mode"]].append(row)

    def describe(groups, per_mode, per_block):
        inputs, totals = [], defaultdict(list)
        for key, modes in sorted(groups.items()):
            worker, cpu = key[:2]
            operation, identity = key[-2:]
            entry = dict(worker=worker, cpu=cpu, operation=operation, input_id=identity,
                         complete=set(modes) == {"off", "on_warm"} and
                         all(len(rows) == per_mode for rows in modes.values()))
            if per_block:
                entry.update(rotation=key[2], block_position=key[3])
            for mode, rows in modes.items():
                entry[mode] = {metric: distribution([r[metric] for r in rows])
                               for metric in ("wall_ms", "cpu_ms")}
            inputs.append(entry)
            if operation == "capture":
                totals[key[:-2]].append(entry)
        capture = []
        for key, rows in sorted(totals.items()):
            entry = dict(worker=key[0], cpu=key[1], capsules=len(rows),
                         complete=len(rows) == 8 and all(r["complete"] for r in rows))
            if per_block:
                entry.update(rotation=key[2], block_position=key[3])
            if entry["complete"]:
                for metric in ("wall_ms", "cpu_ms"):
                    off, on = (sum(r[m][metric]["median"] for r in rows)
                               for m in ("off", "on_warm"))
                    entry[metric] = dict(off_median_sum=off, on_warm_median_sum=on,
                                         reduction_pct=(1 - on / off) * 100 if off else None)
            capture.append(entry)
        return dict(inputs=inputs, capture=capture)

    return dict(blocks=describe(cells, 2 * rounds, True),
                core_process=describe(pooled, 8 * rounds, False),
                interpretation="Sums of per-capsule medians, not measured sequence latency; "
                               "core_process pools four equally scheduled rotations per input.")


def file_hashes(paths):
    return {str(path.resolve()): hashlib.sha256(path.read_bytes()).hexdigest() for path in paths}


def source_hashes():
    paths = {Path(__file__).resolve()}
    for module in tuple(sys.modules.values()):
        path = getattr(module, "__file__", None)
        # torch.classes and torch.ops expose synthetic relative __file__ names.
        if not isinstance(path, (str, os.PathLike)) or not Path(path).is_absolute():
            continue
        source = Path(path).resolve()
        if source.suffix == ".py" and source.is_relative_to(ROOT):
            require(source.is_file(), f"Project source missing: {source}")
            paths.add(source)
    return file_hashes(sorted(paths))


def input_hashes(directory):
    return file_hashes([directory / f"cpu_inputs_rank{rank}.{suffix}"
                        for rank in range(4) for suffix in ("pkl", "json")])


def frozen_inputs(directory):
    payloads = load(directory)
    require([p["rank"] for p in payloads] == list(range(4)), "Four audited ranks required")
    require(all(len(p["snapshots"]) == 8 for p in payloads), "Exactly eight capsules required")
    require(len({c["index"] for c in payloads[0]["snapshots"]}) == 8, "Duplicate capsule index")
    for position in range(8):
        capsules = [p["snapshots"][position] for p in payloads]
        require(len({digest(input_components(c)) for c in capsules}) == 1,
                f"Rank inputs differ at capsule {position}")
        require(len({digest(c["expected"]) for c in capsules}) == 1,
                f"Rank outputs differ at capsule {position}")
    return payloads[0]


def representative_hashes(payload):
    rows = sorted(payload["hashes"], key=lambda r: (len(r["tokens"]), r["index"]))
    require(len(rows) >= 3, "Three real hash inputs required for control")
    return [rows[i] for i in (0, len(rows) // 2, len(rows) - 1)]


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    temporary.replace(path)


def emit(stream, value):
    stream.write(json.dumps(value, allow_nan=False) + "\n")
    stream.flush()


def flush_raw(stream, pending):
    for row in pending:
        stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()
    pending.clear()


def gc_receipt():
    return dict(counts=list(gc.get_count()), stats=gc.get_stats(), enabled=gc.isenabled(),
                thresholds=list(gc.get_threshold()))


def pin_worker(cpu):
    # Imported libraries can leave idle native threads; migrate their affinities too.
    for task in Path("/proc/self/task").iterdir():
        try:
            os.sched_setaffinity(int(task.name), {cpu})
        except ProcessLookupError:
            pass
    require(os.sched_getaffinity(0) == {cpu}, "Migration affinity mismatch")


def host_receipt(topology):
    selected = {cpu for row in topology for cpu in row["siblings"]}
    stats = {}
    for line in Path("/proc/stat").read_text().splitlines():
        parts = line.split()
        if parts and parts[0].startswith("cpu") and parts[0][3:].isdigit():
            cpu = int(parts[0][3:])
            if cpu in selected:
                stats[str(cpu)] = dict(zip(STAT_FIELDS, map(int, parts[1:])))
    frequency = {}
    for cpu in sorted(selected):
        path = Path(f"/sys/devices/system/cpu/cpu{cpu}/cpufreq/scaling_cur_freq")
        try:
            frequency[str(cpu)] = dict(scaling_cur_freq_khz=int(path.read_text()), error=None)
        except (OSError, ValueError) as error:
            frequency[str(cpu)] = dict(scaling_cur_freq_khz=None, error=str(error))
    thread_affinity = {}
    for task in Path("/proc/self/task").iterdir():
        try:
            thread_affinity[task.name] = sorted(os.sched_getaffinity(int(task.name)))
        except ProcessLookupError:
            pass
    return dict(pid=os.getpid(), native_tid=threading.get_native_id(),
                affinity=sorted(os.sched_getaffinity(0)), thread_affinity=thread_affinity,
                monotonic_ns=time.perf_counter_ns(), process_cpu_s=time.process_time(),
                thread_cpu_s=time.thread_time(), gc=gc_receipt(), cpu_stat=stats,
                frequency_snapshot=frequency, frequency_attribution=False,
                clock_ticks=os.sysconf("SC_CLK_TCK"))


def stat_deltas(before, after):
    return {cpu: {field: value - before["cpu_stat"][cpu][field]
                  for field, value in fields.items()}
            for cpu, fields in after["cpu_stat"].items() if cpu in before["cpu_stat"]}


def interrupted(signum, frame):
    raise RuntimeError(f"Worker interrupted by signal {signum}")


def worker_main(args):
    # Pin before imports so newly created native threads inherit a single CPU.
    original_affinity = os.sched_getaffinity(0)
    topology = validate_topology(args.cpus, original_affinity)
    require(INITIALIZATION_CPU in args.cpus, "Initialization CPU40 must be among selected cores")
    schedule = core_schedule(args.cpus)
    os.sched_setaffinity(0, {INITIALIZATION_CPU})
    signal.signal(signal.SIGTERM, interrupted)
    channel = Connection(args.channel_fd)
    result = dict(schema=1, worker=args.worker, pid=os.getpid(), status="running",
                  topology=topology, schedule=schedule, rounds=args.rounds,
                  capsule_count=8, input_rank=0, completed_blocks=0,
                  initialization_cpu=INITIALIZATION_CPU)
    write_json(args.output / "summary.json", result)
    previous_switch = None
    facts = None
    raw = None
    pending = []
    try:
        from snapshot_cpu_replay import reconstruct, reset, execute, verify
        import tree_factor_facts as facts
        import torch

        torch.set_num_threads(1)
        torch.set_num_interop_threads(1)
        require(not torch.cuda.is_initialized(), "CUDA must remain uninitialized")
        previous_switch = facts.use_record_fact_cache
        result["original_cache_default"] = previous_switch
        initial_inputs = input_hashes(args.capture_dir)
        payload = frozen_inputs(args.capture_dir)
        contexts = [reconstruct(c) for c in payload["snapshots"]]
        controls = representative_hashes(payload) if args.hash_control else []
        functions = {}
        if controls:
            from factor_reclaim_value import _identity
            from sglang.srt.mem_cache.replayssm_convreplay_runtime import _token_prefix_identity

            functions = {"valuation_identity": _identity, "tree_descriptor_identity": _token_prefix_identity}
            require(all(row["function"] in functions for row in controls), "Unknown prefix hash function")
        initial_sources = source_hashes()
        result.update(input_hashes=initial_inputs, source_hashes=initial_sources,
                      capsule_hashes=[dict(index=c["index"], input_sha=digest(input_components(c)),
                                           output_sha=digest(c["expected"])) for c in payload["snapshots"]],
                      context_ids=[id(c) for c in contexts],
                      hash_inputs=[dict(index=r["index"], function=r["function"],
                                        tokens=len(r["tokens"]), input_sha=digest(r["tokens"])) for r in controls],
                      gc_policy="Default GC retained; no forced collections. GC receipt windows include "
                                "receipt allocations outside timers; timers include only in-call collections.")
        write_json(args.output / "summary.json", result)

        def verify_all():
            receipts = [dict(capsule=c.capsule["index"], **verify(c)) for c in contexts]
            for row in controls:
                require(functions[row["function"]](row["tokens"]) == row["output"],
                        "Prefix hash differs from captured output")
            return receipts

        result["initial_verification"] = verify_all()
        initial_sources = source_hashes()
        result["source_hashes"] = initial_sources
        pin_worker(INITIALIZATION_CPU)
        result["initialization_receipt"] = host_receipt(topology)
        write_json(args.output / "summary.json", result)
        channel.send(dict(event="ready", worker=args.worker, pid=os.getpid(),
                          initialization_cpu=INITIALIZATION_CPU))
        raw = (args.output / "raw.jsonl").open("x")
        with (args.output / "blocks.jsonl").open("x") as blocks:
            while True:
                command = channel.recv()
                if command["event"] == "stop":
                    break
                require(command["event"] == "block", "Unexpected worker command")
                rotation, position, cpu = (command[k] for k in ("rotation", "block_position", "cpu"))
                block_id = rotation * 4 + position
                require(block_id == result["completed_blocks"] and schedule[rotation][position] == cpu,
                        "Worker block exceeds fixed Latin schedule")
                pin_worker(cpu)
                metadata = dict(worker=args.worker, pid=os.getpid(), native_tid=threading.get_native_id(),
                                active_worker=args.worker, inactive_worker=1 - args.worker,
                                pair_worker_position=command["pair_worker_position"],
                                cpu=cpu, rotation=rotation, block_position=position, block_id=block_id)
                verification_before = verify_all()
                # Real OFF/ON executions prewarm each persistent context AFTER migration.
                for context in contexts:
                    for enabled in (False, True):
                        facts.use_record_fact_cache = enabled
                        reset(context)
                        output = execute(context)
                        del output
                for row in controls:
                    functions[row["function"]](row["tokens"])
                before = host_receipt(topology)
                require(before["affinity"] == [cpu], "Block entry affinity mismatch")
                emit(blocks, dict(metadata, event="start", before=before,
                                  verification_before=verification_before, context_ids=[id(c) for c in contexts],
                                  capsule_order=input_order(8, block_id),
                                  mode_order=["on_warm" if enabled else "off" for enabled in mode_order(block_id)]))

                def measure(operation, identity, function, call_args, input_position, context=None):
                    for round_id in range(args.rounds):
                        for sample_position, enabled in enumerate(mode_order(block_id)):
                            if context is not None:
                                reset(context)
                            facts.use_record_fact_cache = enabled
                            gc_before = gc_receipt()
                            output, wall_ms, cpu_ms = time_call(function, *call_args)
                            gc_after = gc_receipt()
                            require(output is not None, "Measured function returned no output")
                            del output
                            pending.append(dict(metadata, operation=operation, input_position=input_position,
                                capsule=identity if operation == "capture" else None,
                                hash_id=identity if operation == "prefix_hash" else None,
                                cache_applies=operation == "capture", round=round_id,
                                sample_position=sample_position, mode="on_warm" if enabled else "off",
                                wall_ms=wall_ms, cpu_ms=cpu_ms, gc_before=gc_before, gc_after=gc_after,
                                gc_collections=[a["collections"] - b["collections"]
                                                for a, b in zip(gc_after["stats"], gc_before["stats"])]))

                for input_position, index in enumerate(input_order(8, block_id)):
                    context = contexts[index]
                    measure("capture", context.capsule["index"], execute, (context,), input_position, context)
                for input_position, index in enumerate(input_order(len(controls), block_id) if controls else ()):
                    row = controls[index]
                    measure("prefix_hash", row["index"], functions[row["function"]], (row["tokens"],), input_position)
                after = host_receipt(topology)
                require(after["affinity"] == [cpu], "Block exit affinity mismatch")
                flush_raw(raw, pending)
                verification_after = verify_all()
                emit(blocks, dict(metadata, event="complete", after=after,
                                  verification_after=verification_after,
                                  process_cpu_s=after["process_cpu_s"] - before["process_cpu_s"],
                                  thread_cpu_s=after["thread_cpu_s"] - before["thread_cpu_s"],
                                  cpu_stat_deltas=stat_deltas(before, after),
                                  stat_scope="All four selected logical CPUs and their SMT siblings; ticks.",
                                  cpu_receipt_scope="Includes reset, raw buffering and receipts; excludes disk flush, verification/prewarm.",
                                  gc_collections=[a["collections"] - b["collections"] for a, b in
                                                  zip(after["gc"]["stats"], before["gc"]["stats"])]))
                result["completed_blocks"] += 1
                write_json(args.output / "summary.json", result)
                channel.send(dict(event="block_complete", **metadata))
        require(result["completed_blocks"] == 16, "Worker stopped before completing fixed matrix")
        require(input_hashes(args.capture_dir) == initial_inputs, "Inputs changed during worker")
        require(file_hashes([Path(p) for p in initial_sources]) == initial_sources,
                "Sources changed during worker")
        require(not torch.cuda.is_initialized(), "Worker initialized CUDA")
        result.update(status="complete", input_hashes_stable=True, source_hashes_stable=True)
    except BaseException:
        result.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        if raw is not None:
            try:
                flush_raw(raw, pending)
                raw.close()
            except OSError as error:
                result.update(status="failed", raw_flush_error=str(error))
                # Continue restoring cache/affinity even if the output filesystem failed.
        if facts is not None and previous_switch is not None:
            facts.use_record_fact_cache = previous_switch
            result["cache_default_restored"] = facts.use_record_fact_cache == previous_switch
        for task in Path("/proc/self/task").iterdir():
            try:
                os.sched_setaffinity(int(task.name), original_affinity)
            except ProcessLookupError:
                pass
        result["affinity_restored"] = sorted(os.sched_getaffinity(0)) == sorted(original_affinity)
        write_json(args.output / "summary.json", result)
        channel.close()


def read_samples(output):
    rows = []
    partial = []
    for worker in range(2):
        path = output / f"worker{worker}/raw.jsonl"
        if path.exists():
            for number, line in enumerate(path.read_text().splitlines(), 1):
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    partial.append(dict(path=str(path), line=number))
    return rows, partial


def stop_worker(process):
    if process is not None and process.poll() is None:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait(timeout=5)


def worker_pair_order(block_id):
    return (0, 1) if block_id % 2 == 0 else (1, 0)


def process_ticks(pid):
    fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
    return dict(user_ticks=int(fields[11]), system_ticks=int(fields[12]),
                clock_ticks=os.sysconf("SC_CLK_TCK"))


def receive(channel, process, timeout, expected):
    if not channel.poll(timeout):
        raise TimeoutError(f"Worker PID {process.pid}: timeout awaiting {expected}")
    message = channel.recv()
    require(message["event"] == expected and message["pid"] == process.pid, "Invalid worker reply")
    return message


def controller_main(args):
    args.output.mkdir(parents=True, exist_ok=False)
    result = dict(schema=1, status="running", commands=sys.argv, python=sys.executable,
                  capture_dir=str(args.capture_dir), rounds=args.rounds, cpus=args.cpus,
                  worker_limit=2, rotation_limit=4, cores_per_rotation=4,
                  workers=[], hash_control=args.hash_control, initialization_cpu=INITIALIZATION_CPU,
                  scope=dict(capture="Real _capture valuation with frozen READY inventory; excludes inventory producer.",
                             timing="Shared corrected time_call; reset, verification, output release and buffering excluded. "
                                    "Raw samples flush after each timed block, before verification; also flush on failure.",
                             design="Two persistent workers initialized serially on CPU40; shared Latin core schedule; "
                                    "alternating worker order per core block; inactive worker blocked on Pipe.recv. "
                                    "Both workers share capsule and ABBA/BAAB order within each paired block; "
                                    "orders rotate by block, independently of worker identity.",
                             frequency="Read-only scaling_cur_freq snapshots; no actual frequency attribution.",
                             limitations="Two sessions leave worker/session and initialization-order residuals; "
                                         "no general process-population inference. Shared block orders reduce carryover "
                                         "confounding; nonlinear order effects can remain. No OS-wide exclusivity, "
                                         "GPU validation, live TTFT or State-only comparison."))
    processes, channels, logs = [], [], []
    try:
        result["topology"] = validate_topology(args.cpus, os.sched_getaffinity(0))
        require(INITIALIZATION_CPU in args.cpus, "Initialization CPU40 must be among selected cores")
        result["input_hashes"] = input_hashes(args.capture_dir)
        result["source_hashes"] = source_hashes()
        write_json(args.output / "summary.json", result)
        env = dict(os.environ, CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                   OPENBLAS_NUM_THREADS="1", NUMEXPR_NUM_THREADS="1", PYTHONUNBUFFERED="1",
                   PYTHONDONTWRITEBYTECODE="1")
        for worker in range(2):
            directory = args.output / f"worker{worker}"
            directory.mkdir()
            channel, child_channel = Pipe(duplex=True)
            channels.append(channel)
            command = [sys.executable, "-B", str(Path(__file__).resolve()), "--capture-dir", str(args.capture_dir),
                       "--output", str(directory), "--cpus", *map(str, args.cpus),
                       "--rounds", str(args.rounds), "--worker", str(worker),
                       "--channel-fd", str(child_channel.fileno())]
            if args.hash_control:
                command.append("--hash-control")
            receipt = dict(worker=worker, command=command, status="initializing")
            result["workers"].append(receipt)
            log = (directory / "process.log").open("x")
            logs.append(log)
            try:
                process = subprocess.Popen(command, env=env, stdout=log, stderr=subprocess.STDOUT,
                                           pass_fds=(child_channel.fileno(),))
            finally:
                child_channel.close()
            processes.append(process)
            receipt["pid"] = process.pid
            write_json(args.output / "summary.json", result)
            receipt["ready"] = receive(channel, process, args.timeout, "ready")
            receipt["status"] = "ready"
            worker_result = json.loads((directory / "summary.json").read_text())
            require(worker_result["input_hashes"] == result["input_hashes"], "Worker inputs differ")
            require(worker_result["initialization_receipt"]["affinity"] == [INITIALIZATION_CPU],
                    "Worker first-touch affinity differs")
            if worker == 0:
                result["worker_source_hashes"] = worker_result["source_hashes"]
            else:
                require(worker_result["source_hashes"] == result["worker_source_hashes"], "Worker sources differ")
                require(receipt["pid"] != result["workers"][0]["pid"], "Fresh worker PID required")
            write_json(args.output / "summary.json", result)
        result["schedule"] = core_schedule(args.cpus)
        with (args.output / "dispatch.jsonl").open("x") as dispatch:
            for rotation, cpus in enumerate(result["schedule"]):
                for position, cpu in enumerate(cpus):
                    block_id = rotation * 4 + position
                    for pair_position, worker in enumerate(worker_pair_order(block_id)):
                        inactive = 1 - worker
                        require(all(p.poll() is None for p in processes), "Persistent worker exited early")
                        before = process_ticks(processes[inactive].pid)
                        command = dict(event="block", worker=worker, cpu=cpu, rotation=rotation,
                                       block_position=position, pair_worker_position=pair_position)
                        result["workers"][worker]["status"] = "active"
                        emit(dispatch, dict(command, event="start", active_worker=worker,
                                            active_pid=processes[worker].pid, inactive_worker=inactive,
                                            inactive_pid=processes[inactive].pid, inactive_before=before))
                        channels[worker].send(command)
                        reply = receive(channels[worker], processes[worker], args.timeout, "block_complete")
                        result["workers"][worker]["status"] = "parked"
                        after = process_ticks(processes[inactive].pid)
                        require(reply["worker"] == worker and reply["cpu"] == cpu and reply["block_id"] == block_id,
                                "Worker block reply differs from dispatch")
                        emit(dispatch, dict(reply, event="complete", inactive_pid=processes[inactive].pid,
                                            inactive_before=before, inactive_after=after,
                                            inactive_cpu_delta_ticks={k: after[k] - before[k]
                                                                      for k in ("user_ticks", "system_ticks")}))
        for worker, (channel, process) in enumerate(zip(channels, processes)):
            channel.send(dict(event="stop"))
            returncode = process.wait(timeout=args.timeout)
            directory = args.output / f"worker{worker}"
            receipt = result["workers"][worker]
            receipt["returncode"] = returncode
            require(returncode == 0, f"Worker {worker} failed; see {directory / 'process.log'}")
            worker_result = json.loads((directory / "summary.json").read_text())
            require(worker_result["status"] == "complete" and worker_result["completed_blocks"] == 16
                    and worker_result.get("cache_default_restored") and worker_result.get("affinity_restored"),
                    "Worker completion/restoration receipt invalid")
            receipt.update(status="complete", summary=str(directory / "summary.json"))
            write_json(args.output / "summary.json", result)
        require(input_hashes(args.capture_dir) == result["input_hashes"], "Controller inputs changed")
        require(file_hashes([Path(p) for p in result["source_hashes"]]) == result["source_hashes"],
                "Controller sources changed")
        require(file_hashes([Path(p) for p in result["worker_source_hashes"]]) == result["worker_source_hashes"],
                "Worker sources changed after initialization")
        result["status"] = "complete"
    except BaseException:
        result.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        for process in processes:
            stop_worker(process)
        for channel in channels:
            channel.close()
        for log in logs:
            log.close()
        samples, partial = read_samples(args.output)
        result.update(raw_samples=len(samples), partial_raw_lines=partial,
                      aggregation=aggregate(samples, args.rounds),
                      aggregation_scope="Raw-sample completeness only; require corresponding verified complete "
                                        "block receipts and successful run before performance interpretation.")
        write_json(args.output / "summary.json", result)


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--capture-dir", type=Path, default=DEFAULT_CAPTURE)
    cli.add_argument("--output", type=Path, required=True, help="New output directory; never overwrite")
    cli.add_argument("--cpus", type=int, nargs=4, default=[40, 61, 69, 157])
    cli.add_argument("--rounds", type=int, default=3, help="ABBA rounds per capsule per block (at least 3)")
    cli.add_argument("--hash-control", action="store_true", help="Include three real short/middle/long prefix hashes")
    cli.add_argument("--timeout", type=float, default=900, help="Seconds per initialization/block/stop; no retry")
    cli.add_argument("--worker", type=int, choices=(0, 1), help=argparse.SUPPRESS)
    cli.add_argument("--channel-fd", type=int, help=argparse.SUPPRESS)
    return cli


if __name__ == "__main__":
    cli = parser()
    arguments = cli.parse_args()
    if arguments.rounds < 3 or arguments.timeout <= 0:
        cli.error("--rounds must be >= 3 and --timeout must be positive")
    if (arguments.worker is None) != (arguments.channel_fd is None):
        cli.error("Worker and channel are internal controller arguments and must be supplied together")
    arguments.capture_dir = arguments.capture_dir.resolve()
    arguments.output = arguments.output.resolve()
    (controller_main if arguments.worker is None else worker_main)(arguments)
