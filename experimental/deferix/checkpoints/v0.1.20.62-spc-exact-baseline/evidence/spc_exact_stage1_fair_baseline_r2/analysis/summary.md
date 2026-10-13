# Stage 1 fair execution baseline

Qwen3.5-35B-A3B; TP4, GPUs[4, 5, 6, 7]; ToolMind four-family, 132 requests/run, 8 req/s; seeds 25402/42.
State272 vs State16+Factor32768; KV524288, chunk/prefill8192, 6K/8K graphs, AR32MiB; nine execution warmups then cold flush.
Current Full repeats the accepted implementation; this is not a new optimization. Historical SPC uses4K graphs and is unfair as an execution baseline.

| Measurement | Mean ms | P50 ms | P95 ms | P99 ms | Goodput req/s |
| --- | ---: | ---: | ---: | ---: | ---: |
| Historical accepted | 138.244 | 111.195 | 336.789 | 519.789 | 7.325 |
| Historical exact_replay | 137.775 | 109.876 | 338.454 | 519.237 | 7.308 |
| Historical spc_4k | 197.607 | 152.723 | missing | 513.249 | 7.229 |
| Current spc round1 | 137.559 | 105.025 | 340.677 | 453.704 | 7.459 |
| Current full round1 | 124.717 | 98.167 | 268.883 | 494.008 | 7.382 |
| Current full round2 | 130.857 | 110.811 | 326.323 | 518.081 | 7.325 |
| Current spc round2 | 128.684 | 100.679 | 323.173 | 381.090 | 7.454 |
| Current spc round3 | 136.179 | 105.652 | 333.876 | 440.588 | 7.459 |
| Current full round3 | 136.646 | 101.679 | 334.780 | 522.540 | 7.326 |
| Current spc pooled3 | 134.141 | 103.980 | 336.164 | 440.588 | 7.457 |
| Current full pooled3 | 130.740 | 102.878 | 326.323 | 518.081 | 7.344 |

Requests with TTFT <= 500ms / (last client finish - first client send); completion window, not offered rate.
Pooled request quantiles; sum of SLO-passed requests / sum of independent run completion windows.
statistics.median; P95/P99 sorted sample at round(q*(N-1)), matching existing P99.

| Comparison | Mean reduction % | P50 % | P95 % | P99 % | Goodput increase % |
| --- | ---: | ---: | ---: | ---: | ---: |
| full_vs_current_spc | 2.535 | 1.060 | 2.927 | -17.589 | -1.513 |
| spc_vs_historical_accepted | 2.968 | 6.489 | 0.186 | 15.237 | 1.807 |
| spc_vs_historical_exact_replay | 2.638 | 5.367 | 0.677 | 15.147 | 2.047 |
| spc_vs_historical_spc_4k | 32.117 | 31.916 | missing | 14.157 | 3.152 |
| full_vs_historical_accepted | 5.428 | 7.480 | 3.107 | 0.328 | 0.267 |
| full_vs_historical_exact_replay | 5.106 | 6.370 | 3.584 | 0.223 | 0.503 |
| full_vs_historical_spc_4k | 33.838 | 32.638 | missing | -0.942 | 1.592 |

Output token differences (differing requests / compared requests):
- Within spc r1/r2: 0/132
- Within spc r1/r3: 0/132
- Within spc r2/r3: 0/132
- Within full r1/r2: 0/132
- Within full r1/r3: 0/132
- Within full r2/r3: 0/132
- SPC/Full round1: 7/132
- SPC/Full round2: 7/132
- SPC/Full round3: 7/132

Hashed input, request identities/metadata and planned arrival offsets match all six runs. Actual sends are independently checked against timestamps and send lag; they need not be identical.
[{"round": 1, "max_abs_send_offset_delta_ms": 1.866465900093317}, {"round": 2, "max_abs_send_offset_delta_ms": 1.6852598637342453}, {"round": 3, "max_abs_send_offset_delta_ms": 1.8248497508466244}]

| Run/rank | Edge | State used/peak/cap | Factor used/cap | Dominant GiB | Allocated GiB | Reserved GiB | Peak allocated GiB | Peak reserved GiB | Device-used GiB |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| spc r1/TP0 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 37.490 |
| spc r1/TP1 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.359 |
| spc r1/TP2 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.359 |
| spc r1/TP3 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.078 |
| spc r1/TP0 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 38.443 |
| spc r1/TP1 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.312 |
| spc r1/TP2 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.312 |
| spc r1/TP3 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.031 |
| full r1/TP0 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 43.954 |
| full r1/TP1 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.824 |
| full r1/TP2 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.824 |
| full r1/TP3 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.543 |
| full r1/TP0 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 44.908 |
| full r1/TP1 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.777 |
| full r1/TP2 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.777 |
| full r1/TP3 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.496 |
| full r2/TP0 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 43.954 |
| full r2/TP1 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.824 |
| full r2/TP2 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.824 |
| full r2/TP3 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.543 |
| full r2/TP0 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 44.908 |
| full r2/TP1 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.777 |
| full r2/TP2 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.777 |
| full r2/TP3 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.496 |
| spc r2/TP0 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 37.490 |
| spc r2/TP1 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.359 |
| spc r2/TP2 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.359 |
| spc r2/TP3 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.078 |
| spc r2/TP0 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 38.443 |
| spc r2/TP1 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.312 |
| spc r2/TP2 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.312 |
| spc r2/TP3 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.031 |
| spc r3/TP0 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 37.490 |
| spc r3/TP1 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.359 |
| spc r3/TP2 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.359 |
| spc r3/TP3 | start | 0/0/272 | not applicable | 3.984 | 30.397 | 33.844 | 30.397 | 33.844 | 36.078 |
| spc r3/TP0 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 38.443 |
| spc r3/TP1 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.312 |
| spc r3/TP2 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.312 |
| spc r3/TP3 | stop | 31/31/272 | not applicable | 3.984 | 30.391 | 34.797 | 30.874 | 34.797 | 37.031 |
| full r3/TP0 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 43.954 |
| full r3/TP1 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.824 |
| full r3/TP2 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.824 |
| full r3/TP3 | start | 0/0/16 | 0/32768 | 3.984 | 32.444 | 40.307 | 32.444 | 40.307 | 42.543 |
| full r3/TP0 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 44.908 |
| full r3/TP1 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.777 |
| full r3/TP2 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.777 |
| full r3/TP3 | stop | 16/16/16 | 32640/32768 | 3.984 | 32.438 | 41.260 | 32.920 | 41.260 | 43.496 |

1 State = 128 raw Factor tokens; 272 State vs State16+Factor32768; g/beta/aux/graphs separate.
Per-rank start/stop allocated/reserved and allocator peaks; device-used endpoint snapshots are not device peaks.

Four-rank budget accounting (raw/g/beta/aux), component bytes, captured graph shapes/stats, AR configuration, SPC policy, work deltas, actual arrivals, commands and configuration/source manifests are retained in summary.json.

- spc r1: active prefill=304025; graph buckets={6144: 16, 4096: 26, 8192: 11, 1024: 15, 512: 11, 2048: 30, 128: 2, 256: 1, 64: 1}; Factor deltas=None
- full r1: active prefill=82921; graph buckets={6144: 2, 4096: 6, 8192: 3, 16: 27, 32: 12, 64: 28, 2048: 13, 1024: 10, 512: 4, 256: 4, 128: 4}; Factor deltas=[{'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}]
- full r2: active prefill=82921; graph buckets={6144: 2, 4096: 6, 8192: 3, 16: 27, 32: 12, 64: 28, 2048: 13, 1024: 10, 512: 4, 256: 4, 128: 4}; Factor deltas=[{'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}]
- spc r2: active prefill=304025; graph buckets={6144: 15, 4096: 26, 8192: 11, 2048: 31, 1024: 16, 512: 12, 128: 2, 256: 1, 64: 1}; Factor deltas=None
- spc r3: active prefill=304025; graph buckets={6144: 16, 4096: 26, 8192: 11, 512: 12, 1024: 15, 2048: 30, 128: 2, 256: 1, 64: 1}; Factor deltas=None
- full r3: active prefill=82921; graph buckets={6144: 2, 4096: 6, 8192: 3, 32: 13, 64: 29, 16: 25, 2048: 13, 1024: 10, 512: 4, 256: 4, 128: 4}; Factor deltas=[{'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}, {'captured_tokens': 73138, 'replay_tokens': 241712, 'restored_requests': 120}]
- Historical spc_4k: 4K graphs: unfair execution comparison; descriptive only.
- Historical spc_4k: Historical SPC P95 missing from recorded summary; not imputed

Three serial repeats do not establish whole-machine exclusivity, confidence intervals or numerical accuracy.
