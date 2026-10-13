# SPC exact baseline checkpoint

This checkpoint preserves the current SPC State-only exact baseline before the
Deferix leftsnap experiment. It is based on the accepted coverage-summary
checkpoint and adds the stage-one SPC runners, tests, contracts, raw evidence,
and analysis reports. It does not enable leftsnap and does not integrate new
runtime behavior.

## Official baseline

Qwen3.5-35B-A3B, TP4 on GPUs 4-7, ToolMind four-family132 at8 req/s,
State272, KV524288, chunked prefill8192, current 6144/8192 prefill graphs,
32 MiB custom all-reduce, nine execution warmups followed by cache flush.

- Mean TTFT: 134.140668 ms
- P95: 336.163525 ms
- P99: 440.587711 ms
- Goodput: 7.457242 req/s
- Active prefill tokens: 912075 across396 requests

The three ordinary runs and all raw evidence are under
`evidence/spc_exact_stage1_fair_baseline_r2/`.

## Diagnostic 4K reference

The same current source family with 4096 maximum prefill graphs and 16 MiB
custom all-reduce is preserved under `evidence/spc_execution_replay_r1/`.
Its pooled three-run mean is 152.352555 ms. It is a diagnostic execution
reference and is not the formal SPC baseline.

## Verify

Run from the original workspace:

```bash
/home/wuhang/miniconda3/envs/cachem/bin/python -B   main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-spc-exact-baseline/tools/restore_deferix_checkpoint.py   --checkpoint main_lib/sglang/experimental/deferix/checkpoints/v0.1.20.62-spc-exact-baseline   --workspace /home/wuhang/wuhang/cachem_wh --verify
```

The checkpoint manifest pins the core execution files and all added payload and
evidence bytes. `spc_baseline.json` records the official and diagnostic arms.
The restore tool never restores core files or Git state; the accepted coverage
checkpoint payload remains the source-preservation base for the external
runtime files. Models and native dependencies are external.
