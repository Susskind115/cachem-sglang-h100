"""Cold three-system Poisson sweep with measured streaming TTFT."""

import argparse
import asyncio
from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import time

import aiohttp

ROOT = Path(__file__).resolve().parents[3]
SRC = Path(__file__).resolve().parent
sys.path.insert(0, str(SRC.parent / "v0.1.20.54"))
from prefill_graph_log import load_prefill_graph_config, parse_prefill_batches
from prefill_token_metrics import summarize_prefill_tokens

OUT = ROOT / "drafts/0925/datas"
WORKLOAD = ROOT / "codex_coding/results/v0.1.20.60/quality_comb_suffix64/workload.json"
PORT = 30060
URL = f"http://127.0.0.1:{PORT}"
SYSTEMS = ("sglang", "state_only", "deferix")
LABELS = dict(sglang="SGLang", state_only="SPC-style State-only", deferix="Deferix")
RATES = (4, 8, 16, 32)
CDF_RATE = 8
SEED = 25402
MODEL = Path('/home/wuhang/models/Qwen3.5-35B-A3B')
TP = 4
DEVICES = '4,5,6,7'
GLOBAL_ALLOCATOR = None
SERVER_ENTRYPOINT = SRC / 'launch_quality_comb_observed.py'


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2) + "\n")
    temporary.replace(path)


def percentile(values, fraction):
    return sorted(values)[round((len(values) - 1) * fraction)]


def distribution(values):
    return dict(mean=statistics.mean(values), median=statistics.median(values),
                min=min(values), max=max(values), values=values)


def launch(system, folder):
    repo = ROOT / ("lib_cite/sglang-baseline" if system == "sglang" else "main_lib/sglang")
    template = ROOT / (
        "codex_coding/results/v0.1.20.60/e107h18_family_b_cold_rate32/sglang/server/launch.json"
        if system == "sglang" else
        "codex_coding/results/v0.1.20.60/p9_global_dp_serving/dp/deferix/server/launch.json"
    )
    receipt = json.loads(template.read_text())
    argv = receipt["argv"][2:]

    def set_arg(name, value):
        if name in argv:
            argv[argv.index(name) + 1] = str(value)
        else:
            argv.extend([name, str(value)])

    set_arg("--port", PORT)
    set_arg("--model-path", MODEL)
    set_arg("--tp-size", TP)
    set_arg("--max-running-requests", 8)
    set_arg("--max-mamba-cache-size", 18 if system == "sglang" else 128)
    set_arg("--stream-interval", 1)
    set_arg("--chunked-prefill-size", -1)
    set_arg("--max-prefill-tokens", 32768)
    if "--skip-server-warmup" not in argv:
        argv.append("--skip-server-warmup")
    if system != "sglang":
        set_arg("--convreplay-online-global-allocator", GLOBAL_ALLOCATOR or ("greedy" if system == "state_only" else "dp"))
        if system == "state_only":
            argv.append("--convreplay-online-state-only")
    envname = "basecachem" if system == "sglang" else "cachem"
    argv = [f"/home/wuhang/miniconda3/envs/{envname}/bin/python",
            str(SERVER_ENTRYPOINT), *argv]
    env = {k: v for k, v in os.environ.items()
           if not k.startswith(("CONVREPLAY_", "DEFERIX_", "SGLANG_"))}
    env.update(receipt["environment"])
    env.update(CUDA_VISIBLE_DEVICES=DEVICES, OMP_NUM_THREADS="4",
               PYTHONPATH=str(repo / "python"), PYTHONDONTWRITEBYTECODE="1")
    folder.mkdir(parents=True, exist_ok=False)
    with socket.socket() as probe:
        probe.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        probe.bind(("127.0.0.1", PORT))
    log = (folder / "server.log").open("x")
    process = subprocess.Popen(argv, env=env, cwd=repo, stdout=log,
                               stderr=subprocess.STDOUT, start_new_session=True)
    log.close()
    save(folder / "launch.json", dict(
        argv=argv, repository=str(repo), pid=process.pid,
        head=subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True).strip(),
        environment={k: env[k] for k in ("CUDA_VISIBLE_DEVICES", "OMP_NUM_THREADS", "PYTHONPATH", "TRITON_CACHE_DIR")},
        utc=datetime.now(timezone.utc).isoformat(),
        observation="Identical host-only match/first-extend wrappers; engine sources unchanged",
        budget_note="18 shared active/tracking/cache slots" if system == "sglang" else
                    "18 persistent State equivalents; active/tracking separate; not total-byte matched",
    ))
    return process


async def stop(process):
    if process.poll() is None:
        os.killpg(process.pid, signal.SIGTERM)
    try:
        await asyncio.to_thread(process.wait, timeout=40)
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        await asyncio.to_thread(process.wait, timeout=15)
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


async def ready(process, log):
    started = time.monotonic()
    while time.monotonic() - started < 900:
        text = log.read_text(errors="replace")
        if "The server is fired up and ready to roll!" in text:
            return
        if process.poll() is not None:
            raise RuntimeError(text[-6000:])
        await asyncio.sleep(1)
    raise TimeoutError("Server startup timed out")


async def read_events(response):
    buffer = b""
    async for chunk in response.content.iter_any():
        received = time.perf_counter()
        buffer += chunk
        while b"\n" in buffer:
            line, buffer = buffer.split(b"\n", 1)
            line = line.rstrip(b"\r")
            if line.startswith(b"data:"):
                payload = line[5:].strip()
                if payload == b"[DONE]":
                    yield received, None
                elif payload:
                    yield received, json.loads(payload)
    if buffer.strip():
        raise ValueError("Incomplete SSE event")


async def send(session, job, rid, scheduled, epoch, warmup=False, custom_params=None):
    params = dict(temperature=0, max_new_tokens=1, ignore_eos=True)
    if warmup:
        params["custom_params"] = {"convreplay_disable_online_observation": True}
    if custom_params is not None:
        params.setdefault('custom_params', {}).update(custom_params)
    payload = dict(rid=rid, input_ids=job["tokens"], stream=True, sampling_params=params)
    begin = time.perf_counter()
    first = None
    final = None
    events = 0
    done = False
    async with session.post(URL + "/generate", json=payload) as response:
        response.raise_for_status()
        async for received, data in read_events(response):
            if data is None:
                done = True
                continue
            if "error" in data:
                raise RuntimeError(data["error"])
            events += 1
            if first is None and data.get("output_ids"):
                first = received
            final = data
    end = time.perf_counter()
    if first is None or not done or final is None:
        raise ValueError(f"Missing token or stream termination for {rid}")
    meta = final["meta_info"]
    ids = final["output_ids"]
    assert len(ids) == meta["completion_tokens"] == 1
    assert meta["prompt_tokens"] == len(job["tokens"])
    return dict(
        original_index=job["original_index"], rid=rid, family=job["family"],
        family_ordinal=job["family_ordinal"], role=job["role"], endpoint=job["endpoint"],
        suffix_tokens=job["suffix_tokens"], prompt_tokens=meta["prompt_tokens"],
        cached_tokens=meta["cached_tokens"], output_token_ids=ids,
        sampling_params=params, stream=True, arrival_offset_s=scheduled,
        actual_send_offset_s=begin-epoch, send_lag_ms=(begin-epoch-scheduled)*1000,
        client_sent_monotonic_s=begin, client_first_token_monotonic_s=first,
        client_finished_monotonic_s=end, ttft_ms=(first-begin)*1000,
        wall_ms=(end-begin)*1000, e2e_latency_ms=meta.get("e2e_latency", 0)*1000,
        stream_events=events,
    )


async def submit(session, jobs, rate, journal):
    rng = random.Random(SEED)
    offsets, elapsed = [], 0.0
    for _ in jobs:
        elapsed += rng.expovariate(rate)
        offsets.append(elapsed)
    epoch = time.perf_counter()
    async def one(index, job):
        await asyncio.sleep(max(0, epoch + offsets[index] - time.perf_counter()))
        row = await send(session, job, f"qc_r{rate}_{index}", offsets[index], epoch)
        journal.write(json.dumps(row) + "\n")
        journal.flush()
        return row
    tasks = [asyncio.create_task(one(i, job)) for i, job in enumerate(jobs)]
    try:
        rows = await asyncio.gather(*tasks)
    except BaseException:
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        raise
    return rows, (time.perf_counter()-epoch)*1000


def analyze(folder, jobs, rate, rows, wall, begin, end, config):
    log = folder / "server/server.log"
    text = log.read_bytes()[begin:end].decode(errors="replace")
    observed = re.findall(r"TP0\] QC_STRUCT rid=(\S+) x=(\d+) c=(\d+) prompt=(\d+)", text)
    for rank in range(1, TP):
        rank_rows = re.findall(rf"TP{rank}\] QC_STRUCT rid=(\S+) x=(\d+) c=(\d+) prompt=(\d+)", text)
        assert rank_rows == observed, f"Structural telemetry differs on TP{rank}"
    by_rid = {rid: (int(x), int(c), int(p)) for rid, x, c, p in observed}
    assert len(by_rid) == len(observed) == len(rows), (len(observed), len(rows))
    for row in rows:
        x, c, p = by_rid[row['rid']]
        assert 0 <= c <= x <= p and p == row['prompt_tokens'], row
        assert c == row['cached_tokens'], (row, c)
        row.update(endpoint_X=x, ready_recurrent_C=c, stranded_U=x-c,
                   actual_suffix_Q=p-x, effective_reuse_min_X_C=min(x,c))
    graph = parse_prefill_batches(log, begin, end, config['buckets'])
    prefill = summarize_prefill_tokens(rows, graph)
    prefill['definitions']['scope'] = 'All measured consumers including cold starts; no setup producers; excludes technical warmup'
    assert graph['batch_count'] > 0
    assert prefill['logged_active_tokens_match_request_total'], prefill
    latencies = [r['ttft_ms'] for r in rows]
    good = sum(t <= 500 for t in latencies)
    planning = [float(x) for x in re.findall(r'TP0\].*planner_cpu_ms=([\d.]+)', text)]
    budgets = [tuple(map(int, values)) for values in re.findall(
        r'TP0\] ConvReplay budget snapshot budget=(\d+) states=(\d+) factor_pages=(\d+) hot_frames=(\d+)', text)]
    assert all(states + pages / 8 <= budget for budget, states, pages, _ in budgets)
    summary = dict(
        requests=len(rows), ttft_mean_ms=statistics.mean(latencies),
        ttft_p50_ms=percentile(latencies,.50), ttft_p95_ms=percentile(latencies,.95),
        ttft_p99_ms=percentile(latencies,.99), completion_wall_ms=wall,
        goodput_requests_per_s=good/(wall/1000), sla_meet_count=good,
        sla_miss_count=len(rows)-good, offered_requests_per_s=rate,
        goodput_by_nominal_window_requests_per_s=good/(len(rows)/rate),
        active_tokens_total=prefill['active_tokens_total'],
        cold_kv_misses=sum(r['endpoint_X']==0 for r in rows),
        send_lag_p99_ms=percentile([r['send_lag_ms'] for r in rows],.99),
    )
    return dict(
        status='completed', system=folder.name, summary=summary, rows=rows,
        prefill_graph=graph, prefill_tokens=prefill, log_window=dict(start=begin,end=end),
        planner_cpu_ms_total=sum(planning),
        planner_cpu_ms_per_request=sum(planning)/len(rows),
        budget_snapshots=budgets,
        state_actions=dict(Counter(re.findall(r'TP0\] ConvReplay State lifecycle action=(\w+)',text))),
        factor_actions=dict(Counter(re.findall(r'TP0\] ConvReplay Factor lifecycle action=(\w+)',text))),
        logical_routes=len(re.findall(r'TP0\] ConvReplay tree logical State route',text)),
        validation=dict(requests_completed=len(rows)==len(jobs), one_token=True,
                        structure_complete=True, tp_rank_structure_identical=True,
                        active_token_accounting=True),
    )


async def run_point(system, rate, workload, output, smoke):
    folder = output / ('smoke' if smoke else 'runs') / f'rate{rate}' / system
    if (folder / 'result.json').exists():
        print(f'SKIP completed {folder}',flush=True)
        return
    if folder.exists():
        raise FileExistsError(f'Incomplete run must be inspected, not overwritten: {folder}')
    folder.mkdir(parents=True)
    jobs = workload['jobs']
    if smoke:
        selected = {j['original_index']:j for j in jobs[:24]}
        longest = max(jobs,key=lambda j:len(j['tokens']))
        selected[longest['original_index']] = longest
        jobs = list(selected.values())
    save(output/'status.json',dict(status='running',system=system,rate=rate,smoke=smoke,
                                  result=str(folder/'result.json')))
    process = launch(system, folder/'server')
    try:
        await ready(process,folder/'server/server.log')
        config = load_prefill_graph_config(folder/'server/server.log')
        async with aiohttp.ClientSession(trust_env=False,
                timeout=aiohttp.ClientTimeout(total=1800),
                connector=aiohttp.TCPConnector(limit=0,force_close=True)) as session:
            warmup_jobs = [min(workload['jobs'],key=lambda j:len(j['tokens'])),
                           max(workload['jobs'],key=lambda j:len(j['tokens']))]
            warmup=[]
            for i,job in enumerate(warmup_jobs):
                epoch=time.perf_counter()
                warmup.append(await send(session,job,f'warmup_{i}',0,epoch,warmup=True))
            save(folder/'warmup.json',warmup)
            async with session.get(URL+'/flush_cache') as response:
                response.raise_for_status()
                await response.read()
            await asyncio.sleep(.2)
            begin=(folder/'server/server.log').stat().st_size
            with (folder/'requests.jsonl').open('x') as journal:
                rows,wall=await submit(session,jobs,rate,journal)
            await asyncio.sleep(.3)
            end=(folder/'server/server.log').stat().st_size
            result=analyze(folder,jobs,rate,rows,wall,begin,end,config)
            result['contract']=dict(
                workload=str(output/('quality_comb_workload.json' if workload['contract']['name']=='quality-comb' else 'toolbench_workload.json')),
                workload_name=workload['contract']['name'],
                workload_sha256=workload['contract']['tokens_sha256'],
                model=MODEL.name,model_path=str(MODEL),tp=TP,
                gpus=list(map(int,DEVICES.split(','))),rate=rate,
                arrival_process='Poisson',arrival_seed=SEED,runs=1,cold_start=True,
                max_new_tokens=1,client_ttft=True,server_max_running_requests=8,
                chunked_prefill_size=-1,max_prefill_tokens=32768,
                budget_state_equivalents=18,refresh_interval=8,
                global_allocator=GLOBAL_ALLOCATOR or ('greedy' if system=='state_only' else 'dp'),
                factor_candidates_enabled=system=='deferix',
                warmup='Shortest and longest input, observation disabled, then flush; fresh process per point',
                smoke=smoke,
            )
            save(folder/'result.json',result)
            print(json.dumps(dict(system=system,rate=rate,smoke=smoke,**result['summary'])),flush=True)
    finally:
        await stop(process)


async def main(args):
    global MODEL, TP, DEVICES, GLOBAL_ALLOCATOR
    MODEL, TP, DEVICES = args.model_path, args.tp_size, args.gpus
    GLOBAL_ALLOCATOR = args.global_allocator
    devices = list(map(int, DEVICES.split(',')))
    assert len(devices) == len(set(devices)) == TP
    workload=json.loads(args.workload.read_text())
    args.output.mkdir(parents=True,exist_ok=True)
    save(args.output/('quality_comb_workload.json' if workload['contract']['name']=='quality-comb' else 'toolbench_workload.json'),workload)
    for rate in args.rates:
        for system in args.systems:
            try:
                await run_point(system,rate,workload,args.output,args.smoke)
            except BaseException as exc:
                save(args.output/'status.json',dict(status='failed',system=system,
                     rate=rate,smoke=args.smoke,error=repr(exc)))
                raise
    save(args.output/'status.json',dict(status='completed',systems=args.systems,
                                      rates=args.rates,smoke=args.smoke))


if __name__ == '__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--systems',nargs='+',choices=SYSTEMS,default=list(SYSTEMS))
    parser.add_argument('--rates',nargs='+',type=int,choices=(4, 8, 16, 32, 64),default=list(RATES))
    parser.add_argument('--output',type=Path,default=OUT)
    parser.add_argument('--workload',type=Path,default=WORKLOAD)
    parser.add_argument('--model-path',type=Path,default=MODEL)
    parser.add_argument('--tp-size',type=int,default=TP)
    parser.add_argument('--gpus',default=DEVICES)
    parser.add_argument('--global-allocator',choices=('greedy','dp'),default=None)
    parser.add_argument('--smoke',action='store_true')
    asyncio.run(main(parser.parse_args()))
