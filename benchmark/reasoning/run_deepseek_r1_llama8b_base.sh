#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "${SCRIPT_DIR}"

PYTHON_BIN="${PYTHON_BIN:-/tmp/retroinfer-venv-ssp/bin/python}"
MODEL_PATH="${MODEL_PATH:-/workspace/datasets/models/DeepSeek-R1-Distill-Llama-8B}"
DATA_NAMES="${DATA_NAMES:-aime24,gpqa}"
ATTN_TYPE="${ATTN_TYPE:-Full_Flash_Attn}"
OUTPUT_DIR="${OUTPUT_DIR:-/tmp/reasoning_deepseek_r1_llama8b_base_$(date +%Y%m%d_%H%M%S)}"
NUM_TEST_SAMPLE="${NUM_TEST_SAMPLE:--1}"
START="${START:-0}"
MAX_LENGTH="${MAX_LENGTH:-65536}"
MAX_TOKENS_PER_CALL="${MAX_TOKENS_PER_CALL:-32768}"
BATCH_SIZE="${BATCH_SIZE:-8}"
N_SAMPLING="${N_SAMPLING:-8}"
TEMPERATURE="${TEMPERATURE:-0.6}"
TOP_P="${TOP_P:-0.95}"
TOP_K="${TOP_K:-20}"
DTYPE="${DTYPE:-bf16}"
RETRIEVAL_BUDGET="${RETRIEVAL_BUDGET:-0.018}"
ESTIMATION_BUDGET="${ESTIMATION_BUDGET:-0.232}"

if [[ -n "${CUDA_VISIBLE_DEVICES:-}" ]]; then
  echo "[GPU] CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES}"
fi

if [[ ! -d "${MODEL_PATH}" ]]; then
  echo "[ERROR] MODEL_PATH does not exist: ${MODEL_PATH}" >&2
  echo "Set MODEL_PATH=/path/to/DeepSeek-R1-Distill-Llama-8B after download." >&2
  exit 1
fi

mkdir -p "${OUTPUT_DIR}"
export TOKENIZERS_PARALLELISM=false
export PYTHONPATH="${SCRIPT_DIR}/latex2sympy:${PYTHONPATH:-}"

echo "[RUN] model=${MODEL_PATH}"
echo "[RUN] data_names=${DATA_NAMES} attn=${ATTN_TYPE} dtype=${DTYPE}"
echo "[RUN] output_dir=${OUTPUT_DIR}"

"${PYTHON_BIN}" -u math_eval.py \
  --model_name_or_path "${MODEL_PATH}" \
  --data_names "${DATA_NAMES}" \
  --data_dir "./data" \
  --output_dir "${OUTPUT_DIR}" \
  --split "test" \
  --prompt_type "orz" \
  --num_test_sample "${NUM_TEST_SAMPLE}" \
  --max_tokens_per_call "${MAX_TOKENS_PER_CALL}" \
  --seed 2025 \
  --n_sampling "${N_SAMPLING}" \
  --temperature "${TEMPERATURE}" \
  --top_p "${TOP_P}" \
  --top_k "${TOP_K}" \
  --start "${START}" \
  --end -1 \
  --save_outputs \
  --overwrite \
  --attn_type "${ATTN_TYPE}" \
  --retrieval_budget "${RETRIEVAL_BUDGET}" \
  --estimation_budget "${ESTIMATION_BUDGET}" \
  --do_sample \
  --dtype "${DTYPE}" \
  --batch_size "${BATCH_SIZE}" \
  --max_length "${MAX_LENGTH}" \
  ${EXTRA_GENERATE_ARGS:-}
