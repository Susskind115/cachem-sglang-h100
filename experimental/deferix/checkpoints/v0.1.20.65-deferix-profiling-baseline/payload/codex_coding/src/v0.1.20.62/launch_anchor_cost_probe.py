"""Controlled B1 zero/deep/ideal restore probe; no engine or planner changes."""

import atexit
import functools
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time

if os.environ.get("LONG_RESTORE_MODE") != "bucket8192":
    raise RuntimeError("Anchor probe requires LONG_RESTORE_MODE=bucket8192")
if os.environ.get("FACTOR_MEMORY_METHOD") != "full_factor":
    raise RuntimeError("Anchor probe requires FACTOR_MEMORY_METHOD=full_factor")
if os.environ.get("FULL_FACTOR_RESTORE") != "direct":
    raise RuntimeError("Anchor probe requires FULL_FACTOR_RESTORE=direct")

OUTPUT = Path(os.environ["ANCHOR_PROBE_OUTPUT"])
if not OUTPUT.is_dir():
    raise RuntimeError(f"Anchor probe output directory does not exist: {OUTPUT}")
CONTRACT = json.loads(Path(os.environ["ANCHOR_PROBE_CONTRACT"]).read_text())
TRUNK = tuple(CONTRACT["trunk_tokens"])
ENDPOINT = int(CONTRACT["endpoint"])
ANCHOR = int(CONTRACT["anchor"])
if (len(TRUNK), ENDPOINT, ANCHOR) != (1024, 931, 896):
    raise ValueError("Anchor probe requires trunk1024, endpoint931, anchor896")
SUFFIXES = {int(item["length"]): tuple(item["tokens"]) for item in CONTRACT["suffixes"]}
if set(SUFFIXES) != {25, 64} or any(len(tokens) != length for length, tokens in SUFFIXES.items()):
    raise ValueError("Anchor probe requires exact 25/64 token suffixes")
if any(tokens[0] == TRUNK[ENDPOINT] for tokens in SUFFIXES.values()):
    raise ValueError("Suffix must diverge from the producer immediately after endpoint")
for key, expected in (("warmup_repeats", 4), ("rounds", 3), ("repeats", 10)):
    if int(CONTRACT[key]) != expected:
        raise ValueError(f"Unexpected anchor probe {key}: {CONTRACT[key]}")

import torch
import launch_long_restore_serving as long_launcher
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.model_executor.model_runner import ModelRunner

full = long_launcher.accounting.accounting.full
hooks = long_launcher.accounting.hooks
Store = full.FullFactorCache
RID = re.compile(r"^(warm_)?anchor_(zero|deep|ideal)_s(25|64)_r(\d+)_i(\d+)$")
ORACLE = None
ROWS = []


def flush():
    if ROWS:
        target = OUTPUT / f"probe_rank{hooks.rank()}.jsonl"
        with target.open("a") as stream:
            stream.writelines(json.dumps(row, separators=(",", ":")) + "\n" for row in ROWS)
        ROWS.clear()


atexit.register(flush)


def producer_record(store):
    candidates = [record for record in store.records.values() if record.valid and record.tokens == TRUNK]
    if (len(candidates) != 1 or len(store.records) != 1
            or len(candidates[0].slots) != len(TRUNK)
            or store.stats["captured_tokens"] != len(TRUNK)):
        raise RuntimeError("Expected exactly one valid, fully captured producer record")
    return candidates[0]


def parse_consumer(rid):
    match = RID.fullmatch(rid)
    if match is None:
        raise RuntimeError(f"Invalid anchor consumer rid: {rid}")
    warm, mode, length, round_id, index = match.groups()
    return warm is None, mode, int(length), int(round_id), int(index)


original_prepare = Store.prepare


@functools.wraps(original_prepare)
def prepare(store, requests):
    producers = []
    for req in requests:
        custom = req.sampling_params.custom_params or {}
        if custom.get("anchor_probe_role") == "producer":
            if (not custom.get("convreplay_disable_online_observation")
                    or tuple(req.origin_input_ids) != TRUNK
                    or len(req.prefix_indices) != 0
                    or req.extend_range.length != len(TRUNK)):
                raise RuntimeError("Producer must be an independent first-pass trunk1024")
            producers.append(custom)
    if len(producers) > 1:
        raise RuntimeError("Anchor fixture supports one producer per batch")
    try:
        for custom in producers:
            custom.pop("convreplay_disable_online_observation")
        result = original_prepare(store, requests)
        for custom in producers:
            if custom.get("convreplay_kv_keep_end") != len(TRUNK):
                raise RuntimeError("Producer did not retain full trunk KV")
        return result
    finally:
        for custom in producers:
            custom["convreplay_disable_online_observation"] = True


Store.prepare = prepare
original_request = Req.init_next_round_input


@functools.wraps(original_request)
def request(req, *args, **kwargs):
    global ORACLE
    custom = req.sampling_params.custom_params or {}
    role = custom.get("anchor_probe_role")
    if role in ("producer", "setup", "consumer"):
        if custom.get("convreplay_disable_online_observation") is not True:
            raise RuntimeError("Anchor requests must disable online observation")
    if role == "setup" and not getattr(req, "_anchor_setup_done", False):
        if len(req.origin_input_ids) != 32 or ORACLE is not None:
            raise RuntimeError("Expected one independent 32-token setup request")
        store = full.STORE
        record = producer_record(store)
        library = store.direct_library
        if (store.restore_mode != "direct" or library is None
                or len(library.graphs) != 10 or 8192 not in library.graphs):
            raise RuntimeError("Long restore graph warmup is incomplete")
        # Keep independent clones: the 1024-bucket graph reuses its output buffers.
        zero = tuple(x.clone() for x in store.recover(
            store.zero_state, store.zero_conv, record.slots[:ENDPOINT]))
        deep = tuple(x.clone() for x in store.recover(
            store.zero_state, store.zero_conv, record.slots[:ANCHOR]))
        ideal = tuple(x.clone() for x in store.recover(
            *deep, record.slots[ANCHOR:ENDPOINT]))
        torch.cuda.synchronize(device=store.raw.device)
        difference = [float((left - right).abs().max().item())
                      for left, right in zip(zero, ideal)]
        identity = hashlib.sha256(json.dumps(TRUNK, separators=(",", ":")).encode()).hexdigest()
        runtime = store.runtime
        if runtime._states or runtime._online_planner.families:
            raise RuntimeError("Setup must not create planner States or observed families")
        bytes_per_oracle = sum(t.numel() * t.element_size() for t in deep)
        evidence = dict(rank=hooks.rank(), record_hash=identity, record_group=record.group,
            record_generation=record.generation, record_valid=record.valid,
            record_slots=len(record.slots), record_unique_slots=len(set(record.slots)),
            record_slot_ids=list(record.slots), record_count=len(store.records),
            ready=True, states=len(runtime._states),
            families=len(runtime._online_planner.families),
            anchorsbytes=dict(deep=bytes_per_oracle, ideal=sum(t.numel() * t.element_size() for t in ideal),
                              total=bytes_per_oracle + sum(t.numel() * t.element_size() for t in ideal)),
            numgraphs=len(library.graphs), zero_deep_max_abs=dict(temporal=difference[0], conv=difference[1]),
            oracle_kind="diagnostic cloned tensors, not tree bindings or planner States")
        (OUTPUT / f"setup_rank{hooks.rank()}.json").write_text(json.dumps(evidence, indent=2) + "\n")
        ORACLE = (record.group, record.generation, deep, ideal)
        req._anchor_setup_done = True
    if role == "consumer" and not getattr(req, "_anchor_consumer_checked", False):
        timed, mode, length, round_id, index = parse_consumer(req.rid)
        if (custom.get("anchor_probe_mode") != mode
                or custom.get("anchor_probe_timed") is not timed
                or tuple(req.origin_input_ids) != TRUNK[:ENDPOINT] + SUFFIXES[length]):
            raise RuntimeError("Anchor consumer differs from fixed prefix/suffix or rid contract")
        if timed and not (0 <= round_id < CONTRACT["rounds"] and 0 <= index < CONTRACT["repeats"]):
            raise RuntimeError("Timed rid outside declared matrix")
        if ORACLE is None:
            raise RuntimeError("Anchor setup must complete before consumers")
        req._anchor_consumer_checked = True
    return original_request(req, *args, **kwargs)


Req.init_next_round_input = request
original_finish = UnifiedRadixCache.cache_finished_req


@functools.wraps(original_finish)
def finish(cache, req, is_insert=True, **kwargs):
    role = (req.sampling_params.custom_params or {}).get("anchor_probe_role")
    try:
        return original_finish(cache, req, is_insert=False if role in ("setup", "consumer") else is_insert, **kwargs)
    finally:
        if role == "consumer":
            flush()


UnifiedRadixCache.cache_finished_req = finish
original_restore = Store.restore


@functools.wraps(original_restore)
def restore(store, batch, readers):
    rids = list(getattr(batch, "rids", ()) or ())
    selected = [(row, rid, parse_consumer(rid)) for row, rid in enumerate(rids)
                if RID.fullmatch(rid)]
    if not selected:
        return original_restore(store, batch, readers)
    if len(selected) != 1 or len(rids) != 1 or batch.batch_size != 1 or ORACLE is None:
        raise RuntimeError("Anchor restore requires a single prepared consumer per forward")
    row, rid, (timed, mode, length, round_id, index) = selected[0]
    endpoints = batch.convreplay_restore_endpoints or []
    groups = batch.convreplay_restore_groups or []
    record = store.leases.get(rid)
    if (len(endpoints) != 1 or len(groups) != 1 or int(endpoints[row]) != ENDPOINT
            or record is None or not record.valid or groups[row] != record.group
            or (record.group, record.generation) != ORACLE[:2]
            or record.tokens != TRUNK or len(store.records) != 1):
        raise RuntimeError("UnifiedTree did not route consumer to the valid producer at endpoint931")
    if store.runtime.materialized_state_pool.transfer_graph is None:
        raise RuntimeError("Anchor probe requires the existing State transfer graph")
    source = {"zero": 0, "deep": ANCHOR, "ideal": ENDPOINT}[mode]
    begin = recovered = transferred = None
    cpu_start = wall_start = None
    if timed:
        begin, recovered, transferred = (torch.cuda.Event(enable_timing=True) for _ in range(3))
        cpu_start, wall_start = time.thread_time(), time.perf_counter()
        begin.record()
    if mode == "zero":
        temporal, conv = store.recover(store.zero_state, store.zero_conv, record.slots[:ENDPOINT])
    elif mode == "deep":
        temporal, conv = store.recover(*ORACLE[2], record.slots[ANCHOR:ENDPOINT])
    else:
        temporal, conv = ORACLE[3]
    if timed:
        recovered.record()
    cache = store.runtime.model_runner.req_to_token_pool.mamba_pool.mamba_cache
    store.runtime.materialized_state_pool.transfer_graph.copy(
        temporal, conv, cache.temporal, cache.conv[0], [row], store.runtime._restore_slots(batch))
    if timed:
        transferred.record()
        batch._anchor_measure = dict(rid=rid, mode=mode, endpoint=ENDPOINT, source=source,
            restore_tokens=ENDPOINT-source, graph_replays=0 if mode == "ideal" else 1,
            suffix_length=length, round=round_id, index=index,
            begin=begin, recovered=recovered, transferred=transferred,
            restore_cpu_ms=(time.thread_time()-cpu_start)*1000,
            restore_submit_wall_ms=(time.perf_counter()-wall_start)*1000)
    store.stats["restored_requests"] += 1
    store.stats["restore_groups"] += 1
    store.stats["replay_tokens"] += ENDPOINT-source


Store.restore = restore
original_forward = ModelRunner.forward


@functools.wraps(original_forward)
def forward(runner, batch, *args, **kwargs):
    rids = list(getattr(batch, "rids", ()) or ())
    timed = len(rids) == 1 and RID.fullmatch(rids[0]) and not rids[0].startswith("warm_")
    if (not timed or not batch.forward_mode.is_extend()
            or not getattr(batch, "convreplay_restore_endpoints", None)):
        return original_forward(runner, batch, *args, **kwargs)
    if batch.batch_size != 1:
        raise RuntimeError("Timed anchor consumer must run alone")
    begin, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    cpu_start, wall_start = time.thread_time(), time.perf_counter()
    begin.record()
    output = original_forward(runner, batch, *args, **kwargs)
    end.record()
    cpu_ms = (time.thread_time()-cpu_start)*1000
    submit_ms = (time.perf_counter()-wall_start)*1000
    end.synchronize()
    sync_ms = (time.perf_counter()-wall_start)*1000
    measure = getattr(batch, "_anchor_measure", None)
    if measure is None or measure["rid"] != rids[0]:
        raise RuntimeError("Timed consumer did not execute the anchor restore path")
    restore_ms = measure["begin"].elapsed_time(measure["recovered"])
    transfer_ms = measure["recovered"].elapsed_time(measure["transferred"])
    total_ms = begin.elapsed_time(end)
    bucket = (getattr(runner.prefill_cuda_graph_runner, "last_replay_num_tokens", 0)
              if output.can_run_graph else 0)
    ROWS.append(dict(
        rid=measure["rid"], mode=measure["mode"], endpoint=measure["endpoint"],
        source=measure["source"], restore_tokens=measure["restore_tokens"],
        graph_replays=measure["graph_replays"], B=batch.batch_size,
        raw=len(batch.input_ids), bucket=bucket, can_run_graph=bool(output.can_run_graph),
        suffix_length=measure["suffix_length"], round=measure["round"], index=measure["index"],
        restore_event_ms=restore_ms, transfer_event_ms=transfer_ms, total_event_ms=total_ms,
        suffix_event_ms=total_ms-restore_ms-transfer_ms,
        suffix_event_scope="model remainder including non-suffix overhead",
        restore_cpu_scope="recover and transfer submission, including host overhead",
        restore_cpu_ms=measure["restore_cpu_ms"],
        restore_submit_wall_ms=measure["restore_submit_wall_ms"],
        total_cpu_ms=cpu_ms, total_submit_wall_ms=submit_ms, total_sync_wall_ms=sync_ms))
    flush()
    return output


ModelRunner.forward = forward


if __name__ == "__main__":
    from sglang.launch_server import run_server
    from sglang.srt.plugins import load_plugins
    from sglang.srt.server_args import prepare_server_args
    from sglang.srt.utils import kill_process_tree

    load_plugins()
    try:
        run_server(prepare_server_args(sys.argv[1:]))
    finally:
        flush()
        long_launcher.accounting.hooks.flush()
        kill_process_tree(os.getpid(), include_parent=False)
