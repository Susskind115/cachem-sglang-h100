#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$TASK_ROOT"
TASK_RESULTS=${1:?Usage: bash validate_restore_integration.sh NEW_RESULTS_DIR}
mkdir "$TASK_RESULTS"
export CUDA_VISIBLE_DEVICES='' SGLANG_CONVREPLAY_IDENTITY_MODE=sglang_uint32
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=1
export PATH=/home/wuhang/miniconda3/envs/cachem/bin:$PATH
export PYTHONPATH="$TASK_ROOT/main_lib/sglang/python:$TASK_ROOT/codex_coding/src/v0.1.20.65:$TASK_ROOT/codex_coding/src/v0.1.20.62:$TASK_ROOT/codex_coding/src/v0.1.20.61"
python -B -m pytest -q -p no:cacheprovider \
  codex_coding/src/v0.1.20.62/test_deferix_timing_probe.py \
  codex_coding/src/v0.1.20.65/test_restore_identity_reuse.py \
  codex_coding/src/v0.1.20.65/test_stage6_restore.py \
  --junitxml="$TASK_RESULTS/restore_regressions.xml" > "$TASK_RESULTS/restore_regressions.log" 2>&1
python -B -m pytest -q -p no:cacheprovider \
  codex_coding/src/v0.1.20.66/test_restore_entry_contract.py \
  codex_coding/src/v0.1.20.66/test_restore_runtime_differential.py \
  --junitxml="$TASK_RESULTS/restore_differential.xml" > "$TASK_RESULTS/restore_differential.log" 2>&1
bash codex_coding/src/v0.1.20.66/validate_lease_integration.sh "$TASK_RESULTS/u2_regressions"
