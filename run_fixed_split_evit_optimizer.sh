#!/usr/bin/env bash
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/home/jiwon/miniconda3/envs/sfl/bin/python}"
SCRIPT="${SCRIPT:-SFLV1_EViT_Optimizer.py}"
RESULTS_DIR="${RESULTS_DIR:-fixed_split_result_optimizer}"
SINGLE_PLOT_CONFIG="${SINGLE_PLOT_CONFIG:-analysis/configs/round_accuracy_acc_test.yaml}"

DATA_DIR="${DATA_DIR:-data}"
NUM_USERS="${NUM_USERS:-5}"
EPOCHS="${EPOCHS:-100}"
FRAC="${FRAC:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-256}"
LOCAL_EP="${LOCAL_EP:-1}"
LR="${LR:-0.0003}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.05}"
CLIENT_LAYERS="${CLIENT_LAYERS:-3}"
KEEP_RATE="${KEEP_RATE:-0.7}"
FUSE_TOKEN="${FUSE_TOKEN:-0}"
SEED="${SEED:-1234}"
MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-}"
MAX_TEST_SAMPLES="${MAX_TEST_SAMPLES:-}"

keep_rate_tag="${KEEP_RATE//./p}"
RUN_NAME="${RUN_NAME:-split_point_${CLIENT_LAYERS}_keep_rate_${keep_rate_tag}}"
RUN_DIR="${RESULTS_DIR}/${RUN_NAME}"
LOG_DIR="${RESULTS_DIR}/logs"
LOG_FILE="${LOG_DIR}/${RUN_NAME}.log"

mkdir -p "${RESULTS_DIR}" "${LOG_DIR}"

extra_args=()
if [[ "${FUSE_TOKEN}" == "1" ]]; then
  extra_args+=(--fuse-token)
fi
if [[ -n "${MAX_TRAIN_SAMPLES}" ]]; then
  extra_args+=(--max-train-samples "${MAX_TRAIN_SAMPLES}")
fi
if [[ -n "${MAX_TEST_SAMPLES}" ]]; then
  extra_args+=(--max-test-samples "${MAX_TEST_SAMPLES}")
fi

echo "[$(date '+%F %T')] start ${RUN_NAME}"
echo "split_point=${CLIENT_LAYERS}, keep_rate=${KEEP_RATE}, fuse_token=${FUSE_TOKEN}"

"${PYTHON_BIN}" "${SCRIPT}" \
  --data-dir "${DATA_DIR}" \
  --num-users "${NUM_USERS}" \
  --epochs "${EPOCHS}" \
  --frac "${FRAC}" \
  --batch-size "${BATCH_SIZE}" \
  --local-ep "${LOCAL_EP}" \
  --lr "${LR}" \
  --weight-decay "${WEIGHT_DECAY}" \
  --client-layers "${CLIENT_LAYERS}" \
  --keep-rate "${KEEP_RATE}" \
  --seed "${SEED}" \
  --results-dir "${RESULTS_DIR}" \
  --run-name "${RUN_NAME}" \
  "${extra_args[@]}" \
  2>&1 | tee "${LOG_FILE}"

cp "${RUN_DIR}/metrics.csv" "${RESULTS_DIR}/${RUN_NAME}.csv"
cp "${RUN_DIR}/communication.csv" "${RESULTS_DIR}/${RUN_NAME}_communication.csv"
cp "${RUN_DIR}/args.json" "${RESULTS_DIR}/${RUN_NAME}_args.json"

if "${PYTHON_BIN}" -m analysis.line_plot \
  --config "${SINGLE_PLOT_CONFIG}" \
  --input-path "${RUN_DIR}/metrics.csv" \
  --output-path "${RUN_DIR}/round_accuracy.png" \
  >> "${LOG_FILE}" 2>&1; then
  echo "[$(date '+%F %T')] saved ${RUN_DIR}/round_accuracy.png"
else
  echo "[$(date '+%F %T')] warning: failed to save ${RUN_DIR}/round_accuracy.png"
fi

echo "[$(date '+%F %T')] done ${RUN_NAME}"
