#!/usr/bin/env bash
set -euo pipefail

if [[ $# -lt 7 ]]; then
  echo "Usage: $0 <result_root> <model> <attn_type> <dtype> <retrieval_budget> <estimation_budget> <task1> [task2 ...]"
  exit 1
fi

RESULT_ROOT="$1"
MODEL="$2"
ATTN_TYPE="$3"
DTYPE="$4"
RETRIEVAL_BUDGET="$5"
ESTIMATION_BUDGET="$6"
shift 6
TASKS=("$@")

PYTHON_BIN="${PYTHON_BIN:-/tmp/retroinfer-venv-ssp/bin/python}"
DEVICE="${DEVICE:-cuda:0}"

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

export RETRO_LONGBENCH_RESULT_ROOT="${RESULT_ROOT}"

for TASK in "${TASKS[@]}"; do
  echo "Running force-sparse model=${MODEL} task=${TASK} attn=${ATTN_TYPE} dtype=${DTYPE} retrieval=${RETRIEVAL_BUDGET} estimation=${ESTIMATION_BUDGET}"
  "${PYTHON_BIN}" -u pred.py \
    --task "${TASK}" \
    --model "${MODEL}" \
    --dtype "${DTYPE}" \
    --device "${DEVICE}" \
    --num_examples -1 \
    --attn_type "${ATTN_TYPE}" \
    --retrieval_budget "${RETRIEVAL_BUDGET}" \
    --estimation_budget "${ESTIMATION_BUDGET}" \
    --force_sparse_short_input
done

"${PYTHON_BIN}" -u eval.py \
  --attn_type "${ATTN_TYPE}" \
  --model "${MODEL}"
