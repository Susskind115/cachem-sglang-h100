"""Compare scalar CPU, vector CPU and CUDA on the same prepared scoring rows."""

import json
import os
import statistics
import time
from unittest import mock

import numpy as np
import torch

from benchmark_planner_cpu import references, history, OUT


def median_ms(function, repeats=30):
    samples = []
    result = None
    for _ in range(repeats):
        start = time.perf_counter()
        result = function()
        samples.append((time.perf_counter()-start)*1000)
    return statistics.median(samples), result


def main():
    assert os.environ.get("CUDA_VISIBLE_DEVICES") == "4"
    value, online = references()
    planner, stock, jobs = history(online.ConvReplayOnlinePlanner)
    group = next(iter(jobs))
    inputs = []
    def collect_input(data, runtime):
        if data.family.family_id == group:
            inputs.append((data, runtime))
        return []
    tokens, evidence = jobs[group]
    with mock.patch.object(planner._unified_planner, "build_family_options", side_effect=collect_input):
        planner.observe(tokens, evidence=evidence, native_depth=0, runtimes=stock)
    data, runtime = inputs[0]
    model = planner._unified_planner
    rows, native = model.posterior_demand(data)
    baseline = model.baseline_active(rows, expected_native=native)
    future = model.config.base_future_consumers+data.effective_sample_size
    bonus = min(model.config.exploration_bonus_ms, model.config.exploration_bonus_ms*data.exploration_score)
    original = model._factor_portfolios
    numeric = []
    def collect_rows(*args, **kwargs):
        for _, active, restore, action in original(*args, **kwargs):
            numeric.append((active, restore, action))
        return []
    start = time.perf_counter()
    with mock.patch.object(model, "_factor_portfolios", side_effect=collect_rows):
        model.build_family_options(data, runtime)
    prepare_ms = (time.perf_counter()-start)*1000
    start = time.perf_counter()
    matrix = np.asarray(numeric, dtype=np.float64)
    marshal_ms = (time.perf_counter()-start)*1000
    x = np.asarray([p[0] for p in value.BATCH_CURVE], dtype=np.float64)
    y = np.asarray([p[1] for p in value.BATCH_CURVE], dtype=np.float64)

    def scalar():
        return np.asarray([-future*(value.batch_ms(baseline)-value.batch_ms(a))+future*r+c-bonus for a,r,c in numeric])

    def vector():
        index = np.clip(np.searchsorted(x, matrix[:,0], side="right")-1, 0, len(x)-2)
        batch = y[index]+(matrix[:,0]-x[index])*(y[index+1]-y[index])/(x[index+1]-x[index])
        return -future*(value.batch_ms(baseline)-batch)+future*matrix[:,1]+matrix[:,2]-bonus

    tx = torch.as_tensor(x, device="cuda")
    ty = torch.as_tensor(y, device="cuda")
    device_matrix = torch.as_tensor(matrix, device="cuda")
    def gpu(payload):
        index = (torch.searchsorted(tx, payload[:,0].contiguous(), right=True)-1).clamp(0,len(x)-2)
        batch = ty[index]+(payload[:,0]-tx[index])*(ty[index+1]-ty[index])/(tx[index+1]-tx[index])
        return -future*(value.batch_ms(baseline)-batch)+future*payload[:,1]+payload[:,2]-bonus

    def gpu_roundtrip():
        return gpu(torch.as_tensor(matrix, device="cuda")).cpu().numpy()

    for _ in range(5):
        gpu_roundtrip()
    scalar_ms, expected = median_ms(scalar)
    vector_ms, actual = median_ms(vector)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)
    gpu_ms, actual = median_ms(gpu_roundtrip)
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-9)
    events = []
    for _ in range(20):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        gpu(device_matrix)
        end.record()
        end.synchronize()
        events.append(start.elapsed_time(end))
    report = {"physical_gpu":4,"rows":len(numeric),"dtype":"float64",
              "candidate_preparation_cpu_ms":prepare_ms,"array_marshalling_cpu_ms":marshal_ms,
              "scalar_cpu_score_ms":scalar_ms,"numpy_cpu_score_ms":vector_ms,
              "cuda_score_roundtrip_ms":gpu_ms,"cuda_resident_score_gpu_ms":statistics.median(events),
              "scores_match":True,
              "limits":["Scoring probe only: CUDA does not replace the Python candidate/Pareto construction or final selection.",
                        "Warm CUDA context; H2D, score kernels and D2H are included in the roundtrip timing.",
                        "GPU is idle here; inference contention is not represented."]}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT / "gpu_score_probe.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__ == "__main__":
    main()
