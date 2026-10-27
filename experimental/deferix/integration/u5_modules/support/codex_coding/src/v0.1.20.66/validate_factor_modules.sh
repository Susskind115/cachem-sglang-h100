#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
cd "$TASK_ROOT"
TASK_RESULTS=${1:?Usage: bash validate_factor_modules.sh NEW_RESULTS_DIR}
mkdir "$TASK_RESULTS"
export CUDA_VISIBLE_DEVICES='' SGLANG_CONVREPLAY_IDENTITY_MODE=sglang_uint32
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MAX_JOBS=1
export PATH=/home/wuhang/miniconda3/envs/cachem/bin:$PATH
export PYTHONPATH="$TASK_ROOT/main_lib/sglang/python:$TASK_ROOT/codex_coding/src/v0.1.20.65:$TASK_ROOT/codex_coding/src/v0.1.20.62:$TASK_ROOT/codex_coding/src/v0.1.20.61"
python -B -m pytest -q -s -p no:cacheprovider \
  codex_coding/src/v0.1.20.66/test_factor_module_contract.py \
  codex_coding/src/v0.1.20.66/test_factor_module_identity.py \
  --junitxml="$TASK_RESULTS/modules.xml" > "$TASK_RESULTS/modules.log" 2>&1
python -B -m pytest -q -p no:cacheprovider \
  codex_coding/src/v0.1.20.62/test_full_factor_paged_cache.py \
  codex_coding/src/v0.1.20.62/test_tree_factor_cache.py \
  codex_coding/src/v0.1.20.62/test_factor_reclaim_value.py \
  codex_coding/src/v0.1.20.62/test_factor_reclaim_candidates.py \
  codex_coding/src/v0.1.20.62/test_reclaim_candidate_reuse.py \
  codex_coding/src/v0.1.20.62/test_reclaim_candidate_eligibility.py \
  codex_coding/src/v0.1.20.62/test_tree_factor_tail_reclaim.py \
  codex_coding/src/v0.1.20.62/test_reclaim_group_reuse.py \
  codex_coding/src/v0.1.20.65/test_lightweight_split_publish.py \
  codex_coding/src/v0.1.20.65/test_cross_transaction_group_rows.py \
  codex_coding/src/v0.1.20.65/test_native_information_value.py \
  -k 'not test_default_off_no_added_allocations_against_original_source' \
  --junitxml="$TASK_RESULTS/management.xml" > "$TASK_RESULTS/management.log" 2>&1
SGLANG_CONVREPLAY_IDENTITY_MODE=uint64 python -B -m pytest -q -p no:cacheprovider \
  codex_coding/src/v0.1.20.62/test_tree_factor_facts.py \
  --junitxml="$TASK_RESULTS/legacy_hash.xml" > "$TASK_RESULTS/legacy_hash.log" 2>&1
python -B -m pytest -q -p no:cacheprovider \
  codex_coding/src/v0.1.20.65/test_group_rows_key_rebind_e2e.py \
  --junitxml="$TASK_RESULTS/code_selection.xml" > "$TASK_RESULTS/code_selection.log" 2>&1
bash codex_coding/src/v0.1.20.66/validate_publication_integration.sh "$TASK_RESULTS/lifecycle"
