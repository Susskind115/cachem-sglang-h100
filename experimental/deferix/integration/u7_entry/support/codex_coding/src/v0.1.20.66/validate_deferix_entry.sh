#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$TASK_ROOT"
TASK_RESULTS=${1:?Usage: bash validate_deferix_entry.sh NEW_RESULTS_DIR}
mkdir "$TASK_RESULTS"
export CUDA_VISIBLE_DEVICES='' SGLANG_CONVREPLAY_IDENTITY_MODE=sglang_uint32
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=1
export PATH=/home/wuhang/miniconda3/envs/cachem/bin:$PATH
export PYTHONPATH="$TASK_ROOT/main_lib/sglang/python:$TASK_ROOT/codex_coding/src/v0.1.20.65:$TASK_ROOT/codex_coding/src/v0.1.20.62:$TASK_ROOT/codex_coding/src/v0.1.20.61"
python -B -m pytest -q -s -p no:cacheprovider \
  codex_coding/src/v0.1.20.66/test_deferix_store_integration.py \
  codex_coding/src/v0.1.20.66/test_deferix_reporting.py \
  codex_coding/src/v0.1.20.66/test_deferix_config.py \
  codex_coding/src/v0.1.20.66/test_explicit_planner_boundaries.py \
  codex_coding/src/v0.1.20.66/test_deferix_group_selection.py \
  --junitxml="$TASK_RESULTS/entry.xml" > "$TASK_RESULTS/entry.log" 2>&1
python -B codex_coding/src/v0.1.20.66/test_deferix_entry_contract.py \
  > "$TASK_RESULTS/capture_and_cli.log" 2>&1
python -B -m doctest -v main_lib/sglang/python/sglang/srt/mem_cache/full_factor/observation.py \
  > "$TASK_RESULTS/observation.log" 2>&1
python -B codex_coding/src/v0.1.20.66/run_runtime_lease_cpu_regressions.py \
  --junitxml="$TASK_RESULTS/runtime.xml" > "$TASK_RESULTS/runtime.log" 2>&1
