#!/usr/bin/env bash
set -euo pipefail

WAIT_PID="${WAIT_PID:-}"
PYTHON_BIN="${PYTHON_BIN:-/home/imes-server6/miniconda3/envs/centralized_fl/bin/python3.10}"
SCRIPT="${SCRIPT:-SFLV1_EViT_Optimizer.py}"
RESULTS_DIR="${RESULTS_DIR:-layer_compare_result_optimizer}"
LOG_DIR="${LOG_DIR:-${RESULTS_DIR}/logs}"
SINGLE_PLOT_CONFIG="${SINGLE_PLOT_CONFIG:-analysis/configs/round_accuracy_acc_test.yaml}"
MULTI_PLOT_CONFIG="${MULTI_PLOT_CONFIG:-analysis/configs/layer_compare_optimizer_round_accuracy.yaml}"

DATA_DIR="${DATA_DIR:-data}"
NUM_USERS="${NUM_USERS:-5}"
EPOCHS="${EPOCHS:-100}"
FRAC="${FRAC:-1.0}"
BATCH_SIZE="${BATCH_SIZE:-256}"
KEEP_RATE="${KEEP_RATE:-1.0}"
SEED="${SEED:-1234}"
START_LAYER="${START_LAYER:-1}"
END_LAYER="${END_LAYER:-11}"

mkdir -p "${RESULTS_DIR}" "${LOG_DIR}"

if [[ -n "${WAIT_PID}" ]]; then
  echo "Waiting for PID ${WAIT_PID} before layer comparison..."
  while kill -0 "${WAIT_PID}" 2>/dev/null; do
    sleep 60
  done
  echo "PID ${WAIT_PID} finished. Starting layer comparison."
fi

for split_point in $(seq "${START_LAYER}" "${END_LAYER}"); do
  run_name="split_point_${split_point}"
  run_dir="${RESULTS_DIR}/${run_name}"
  log_file="${LOG_DIR}/${run_name}.log"

  echo "[$(date '+%F %T')] start ${run_name}" | tee -a "${LOG_DIR}/layer_compare.log"

  "${PYTHON_BIN}" "${SCRIPT}" \
    --data-dir "${DATA_DIR}" \
    --num-users "${NUM_USERS}" \
    --epochs "${EPOCHS}" \
    --frac "${FRAC}" \
    --batch-size "${BATCH_SIZE}" \
    --client-layers "${split_point}" \
    --keep-rate "${KEEP_RATE}" \
    --seed "${SEED}" \
    --results-dir "${RESULTS_DIR}" \
    --run-name "${run_name}" \
    > "${log_file}" 2>&1

  cp "${run_dir}/metrics.csv" "${RESULTS_DIR}/${run_name}.csv"
  cp "${run_dir}/communication.csv" "${RESULTS_DIR}/${run_name}_communication.csv"
  cp "${run_dir}/args.json" "${RESULTS_DIR}/${run_name}_args.json"

  if "${PYTHON_BIN}" -m analysis.line_plot \
    --config "${SINGLE_PLOT_CONFIG}" \
    --input-path "${run_dir}/metrics.csv" \
    --output-path "${run_dir}/round_accuracy.png" \
    >> "${log_file}" 2>&1; then
    echo "[$(date '+%F %T')] saved ${run_dir}/round_accuracy.png" | tee -a "${LOG_DIR}/layer_compare.log"
  else
    echo "[$(date '+%F %T')] warning: failed to save ${run_dir}/round_accuracy.png" | tee -a "${LOG_DIR}/layer_compare.log"
  fi

  echo "[$(date '+%F %T')] done ${run_name}" | tee -a "${LOG_DIR}/layer_compare.log"
done

if "${PYTHON_BIN}" -m analysis.line_plot --config "${MULTI_PLOT_CONFIG}" >> "${LOG_DIR}/layer_compare.log" 2>&1; then
  echo "[$(date '+%F %T')] saved ${RESULTS_DIR}/line_plot.png" | tee -a "${LOG_DIR}/layer_compare.log"
else
  echo "[$(date '+%F %T')] warning: failed to save ${RESULTS_DIR}/line_plot.png" | tee -a "${LOG_DIR}/layer_compare.log"
fi

echo "[$(date '+%F %T')] all layer comparison runs finished" | tee -a "${LOG_DIR}/layer_compare.log"
