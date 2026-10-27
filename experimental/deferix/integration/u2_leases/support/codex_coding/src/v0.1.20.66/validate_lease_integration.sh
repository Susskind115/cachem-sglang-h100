#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$TASK_ROOT"
TASK_RESULTS=${1:?Usage: bash validate_lease_integration.sh NEW_RESULTS_DIR}
mkdir "$TASK_RESULTS"
export CUDA_VISIBLE_DEVICES=''
export SGLANG_CONVREPLAY_IDENTITY_MODE=sglang_uint32
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=1
export PATH=/home/wuhang/miniconda3/envs/cachem/bin:$PATH
export PYTHONPATH="$TASK_ROOT/main_lib/sglang/python"
python -B -m pytest -q -s -p no:cacheprovider \
  codex_coding/src/v0.1.20.66/test_lease_entry_contract.py \
  codex_coding/src/v0.1.20.66/test_lease_factor_differential.py \
  codex_coding/src/v0.1.20.66/test_prepare_entry_contract.py \
  codex_coding/src/v0.1.20.66/test_prepare_factor_differential.py \
  codex_coding/src/v0.1.20.65/test_factor_coarse_management_probe.py \
  --junitxml="$TASK_RESULTS/lease_and_prepare.xml" \
  > "$TASK_RESULTS/lease_and_prepare.log" 2>&1
python -B codex_coding/src/v0.1.20.66/run_runtime_lease_cpu_regressions.py \
  --junitxml="$TASK_RESULTS/runtime_fixture_r2.xml" \
  > "$TASK_RESULTS/runtime_fixture_r2.log" 2>&1
