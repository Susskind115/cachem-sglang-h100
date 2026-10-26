"""TP4 real-activation communication trial; three independent samples per cell."""

import argparse
from datetime import timedelta
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent
RESULTS = ROOT / "codex_coding/results/v0.1.20.62"
MODES = ("nccl_eager", "custom_eager", "nccl_graph", "custom_graph")


def save(path, value):
    with path.open("x") as stream:
        json.dump(value,stream,indent=2,allow_nan=False)


def worker(args):
    import torch
    import torch.distributed as dist
    import sglang.srt.distributed.parallel_state as ps
    from sglang.srt.distributed.device_communicators.custom_all_reduce_v2 import CustomAllReduceV2
    from sglang.srt.distributed.device_communicators.pynccl import PyNcclCommunicator
    from custom_ar32_config import describe_communicator
    from custom_ar32_numeric import compare, reference_sum, resize_activation

    torch.set_num_threads(4)
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    dist.init_process_group("gloo", timeout=timedelta(seconds=240))
    ps._WORLD = coord = ps.init_world_group(list(range(4)), local_rank, "nccl")
    group = coord.cpu_group
    device = torch.device("cuda", local_rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    comm = CustomAllReduceV2(group, device)
    assert not comm.disabled and comm.max_pull_size == 32*1024*1024
    nccl = PyNcclCommunicator(group, device)
    assert not nccl.disabled or nccl.available
    activations = [torch.load(args.input_dir/f"communication_rank{i}.pt",map_location="cpu",weights_only=True)["local_projection"]
                   for i in range(4)]
    report = dict(rank=local_rank, communicator=describe_communicator(comm), sizes={},
        input_semantics="Cyclic rows of real layer0 output-projection activations; a communication workload, not new model prompts.",
        samples_per_mode=3, warmups_per_mode=2, online_ttft_valid=False)
    try:
        for tokens in (4096,6144,8192):
            cpu_inputs = [resize_activation(x,tokens) for x in activations]
            expected = reference_sum(cpu_inputs).to(device)
            local = cpu_inputs[local_rank].to(device)
            buffers = {mode:torch.empty_like(local) for mode in MODES}
            graphs, outputs = {}, {}
            size = dict(bytes=local.numel()*local.element_size(), modes={}, rows=[], routes={})
            assert comm.should_custom_ar(local)
            for graph_mode in (False,True):
                algo,mode = comm._pick_algo(size["bytes"],can_use_graph=graph_mode)
                size["routes"]["graph" if graph_mode else "eager"] = dict(algo=algo.name,mode=mode.name)

            def raw(mode):
                if mode.startswith("custom"):
                    return comm.custom_all_reduce(buffers[mode])
                with nccl.change_state(enable=True):
                    nccl.all_reduce(buffers[mode])
                return buffers[mode]

            for mode in MODES:
                if not mode.endswith("graph"):
                    continue
                for _ in range(2):
                    buffers[mode].copy_(local)
                    raw(mode)
                    torch.cuda.synchronize()
                buffers[mode].copy_(local)
                torch.cuda.synchronize()
                dist.barrier(group=group)
                graphs[mode] = torch.cuda.CUDAGraph()
                if mode.startswith("custom"):
                    with comm.capture():
                        with torch.cuda.graph(graphs[mode],stream=torch.cuda.current_stream()):
                            outputs[mode] = raw(mode)
                else:
                    with torch.cuda.graph(graphs[mode],stream=torch.cuda.current_stream()):
                        outputs[mode] = raw(mode)
                torch.cuda.synchronize()

            def execute(mode):
                if mode.endswith("graph"):
                    graphs[mode].replay()
                    return outputs[mode]
                return raw(mode)

            for mode in MODES:
                for _ in range(2):
                    buffers[mode].copy_(local)
                    torch.cuda.synchronize()
                    dist.barrier(group=group)
                    out = execute(mode)
                    torch.cuda.synchronize()
                size["modes"][mode] = compare(out,expected)
                if mode.startswith("custom"):
                    assert size["modes"][mode]["exact_equal"], size["modes"][mode]
            begin,end = torch.cuda.Event(enable_timing=True),torch.cuda.Event(enable_timing=True)
            for round_id,order in enumerate((MODES,MODES[2:]+MODES[:2],tuple(reversed(MODES)))):
                for mode in order:
                    buffers[mode].copy_(local)
                    torch.cuda.synchronize()
                    dist.barrier(group=group)
                    start = time.perf_counter_ns()
                    begin.record()
                    out = execute(mode)
                    end.record()
                    end.synchronize()
                    size["rows"].append(dict(mode=mode,round=round_id,gpu_ms=begin.elapsed_time(end),
                                             wall_ms=(time.perf_counter_ns()-start)/1e6))
            report["sizes"][str(tokens)] = size
            dist.barrier(group=group)
        save(args.output_dir/f"rank{local_rank}.json",report)
    finally:
        torch.cuda.synchronize()
        dist.barrier(group=group)
        comm.close()
        dist.destroy_process_group()


def launch(args):
    from custom_ar32_config import configure_env
    args.output_dir.mkdir(exist_ok=False)
    env = configure_env(os.environ,True)
    env.update(CUDA_VISIBLE_DEVICES="4,5,6,7",OMP_NUM_THREADS="4",PYTHONDONTWRITEBYTECODE="1",
               PYTHONPATH=str(ROOT/"main_lib/sglang/python"))
    command = [sys.executable,"-m","torch.distributed.run","--standalone","--nproc-per-node=4",
        str(Path(__file__).resolve()),"--worker","--input-dir",str(args.input_dir.resolve()),
        "--output-dir",str(args.output_dir.resolve())]
    sources = [Path(__file__),HERE/"custom_ar32_config.py",HERE/"custom_ar32_numeric.py"]
    save(args.output_dir/"configuration.json",dict(command=command,gpus=[4,5,6,7],tp=4,
        env={k:v for k,v in env.items() if k.startswith("SGLANG_") or k in ("CUDA_VISIBLE_DEVICES","OMP_NUM_THREADS")},
        sizes=[4096,6144,8192],rounds=3,input_dir=str(args.input_dir),
        sources={str(p):hashlib.sha256(p.read_bytes()).hexdigest() for p in sources}))
    with (args.output_dir/"torchrun.log").open("x") as log:
        subprocess.run(command,env=env,stdout=log,stderr=subprocess.STDOUT,check=True,timeout=300)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--worker",action="store_true")
    parser.add_argument("--input-dir",type=Path,default=RESULTS/"prefill_precision_r2/state_plain")
    parser.add_argument("--output-dir",type=Path,default=RESULTS/"custom_ar32_micro_r1")
    args=parser.parse_args()
    worker(args) if args.worker else launch(args)
