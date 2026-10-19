"""Full versus reader-only reconciliation and the actual Factor byte budget."""

import json
from pathlib import Path
import statistics
import sys
import time

ROOT=Path(__file__).resolve().parents[3]
sys.path.insert(0,str(ROOT/"main_lib/sglang/python"))
sys.path.insert(0,str(ROOT/"main_lib/sglang/test/registered/unit/mem_cache"))
from test_convreplay_factor_settlement import fixture

OUT=ROOT/"codex_coding/results/v0.1.20.60/factor_settlement_optimization"


def main():
    transition,pool,events,_=fixture()
    samples={"full":[],"released":[]}
    for _ in range(7):
        for name,fn in (("full",transition.settle),("released",transition.settle_released)):
            started=time.perf_counter()
            for _ in range(100):
                fn()
            samples[name].append((time.perf_counter()-started)*10)
    assert len(transition.entries)==808 and not events
    model=json.loads(Path("/home/wuhang/models/Qwen3.5-35B-A3B/config.json").read_text())["text_config"]
    layers=model["num_hidden_layers"]-model["num_hidden_layers"]//model["full_attention_interval"]
    h=model["linear_num_value_heads"]//4
    hk=model["linear_num_key_heads"]//4
    d=model["linear_key_head_dim"]
    c=(2*hk+h)*d
    count=layers*16
    current=count*(c*2+h*4+h*4)
    options={
        "current_raw_conv_bf16_g_fp32_beta_fp32":current,
        "beta_bf16_only":count*(c*2+h*4+h*2),
        "g_and_beta_bf16":count*(c*2+h*2+h*2),
        "postconv_kv_bf16_without_history":count*((hk+h)*d*2+h*8),
        "postconv_kv_bf16_with_all_raw_history":count*((hk+h)*d*2+h*8+c*2),
        "postconv_kv_page_boundary_windows_only":count*((hk+h)*d*2+h*8)+layers*c*3*2,
        "dkg_fp32_without_history":count*((hk+h)*d*4+h*4),
        "dkg_bf16_without_history":count*((hk+h)*d*2+h*4),
        "raw_conv_8bit_scale_fp32_per128_values":count*c+count*c//128*4+count*h*8,
        "hidden_bf16_before_qkv_projection":count*(model["hidden_size"]*2+h*8),
    }
    report=dict(entries=808,parents=8,views=800,
        timings={k:dict(median_ms=statistics.median(v),samples_ms=v) for k,v in samples.items()},
        geometry=dict(model="Qwen3.5-35B-A3B",tp=4,layers=layers,heads_v=h,heads_k=hk,head_dim=d,conv_dim=c),
        live_components_bytes=dict(conv_inputs=count*c*2,g=count*h*4,beta=count*h*4),
        shared_source_conv_window_bytes=layers*c*3*2,
        state_temporal_bytes=layers*h*d*d*4,
        representation_bytes={k:dict(bytes_per_page=v,ratio_to_current=v/current,
            saving_fraction=1-v/current) for k,v in options.items()},
        limits=["Byte counts are per TP rank and physical 16-token page; exclude metadata and graph workspaces.",
            "Actual serving explicitly uses FP32 beta despite TensorSpec's BF16 default.",
            "K/V or D/K/G rows without history are arithmetic lower bounds, not complete drop-in representations.",
            "Page-boundary-only windows lose arbitrary interior endpoint coverage.",
            "BF16 gates or D/K and 8-bit payload are precision-changing hypothetical layouts, not implemented.",
            "Full and incremental timings are a CPU steady-state metadata microbenchmark."])
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"micro_and_storage.json").write_text(json.dumps(report,indent=2)+"\n")
    print(json.dumps(report,indent=2))


if __name__=="__main__":
    main()
