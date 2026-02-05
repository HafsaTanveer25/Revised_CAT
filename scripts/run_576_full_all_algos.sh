#!/usr/bin/env bash
set -euo pipefail

# =========================
# REQUIRED ENV VARS
# =========================
IMAGENET_PATH="${IMAGENET_PATH:-}"
CKPT_DIR="${CKPT_DIR:-}"

# =========================
# DEFAULTS (HARD-SET AS YOU REQUESTED)
# =========================
PYTHON_BIN="${PYTHON_BIN:-python3}"
NUM_SEEDS="${NUM_SEEDS:-10}"           # <-- fixed default: 10 seeds
START_SEED="${START_SEED:-1000}"       # <-- fixed default: start at 1000

USE_ENHANCED_CAT="${USE_ENHANCED_CAT:-1}"   # add --use_enhanced_cat
CONTINUE_ON_ERROR="${CONTINUE_ON_ERROR:-1}" # continue even if one run fails
SLEEP_SEC="${SLEEP_SEC:-0}"
DRY_RUN="${DRY_RUN:-0}"                     # print commands only
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d_%H%M%S)}"

# Output dirs
BASE_OUT="${BASE_OUT:-runs/${RUN_TAG}}"
LOG_DIR="${LOG_DIR:-${BASE_OUT}/logs}"
CSV_DIR="${CSV_DIR:-${BASE_OUT}/csv}"
mkdir -p "$LOG_DIR" "$CSV_DIR"

SUMMARY_CSV="${SUMMARY_CSV:-${BASE_OUT}/summary.csv}"
if [[ ! -f "$SUMMARY_CSV" ]]; then
  echo "run_tag,algo,model,w_bits,a_bits,k,pca,alpha,num_seeds,start_seed,exit_code,top1,top5,log_file,run_csv" > "$SUMMARY_CSV"
fi

echo "[INFO] NUM_SEEDS=$NUM_SEEDS  START_SEED=$START_SEED  (seeds: ${START_SEED}..$((START_SEED+NUM_SEEDS-1)))"
echo "[INFO] RUN_TAG=$RUN_TAG"
echo "[INFO] LOG_DIR=$LOG_DIR"
echo "[INFO] CSV_DIR=$CSV_DIR"
echo "[INFO] SUMMARY_CSV=$SUMMARY_CSV"

# =========================
# Auto-activate venv (if present)
# =========================
if [[ -z "${VIRTUAL_ENV:-}" && -d ".venv" ]]; then
  # shellcheck disable=SC1091
  source .venv/bin/activate
fi

# =========================
# Sanity checks
# =========================
if [[ -z "$IMAGENET_PATH" ]]; then
  echo "ERROR: IMAGENET_PATH not set."
  exit 1
fi
if [[ ! -d "$IMAGENET_PATH/train" || ! -d "$IMAGENET_PATH/val" ]]; then
  echo "ERROR: IMAGENET_PATH must contain train/ and val/."
  echo "IMAGENET_PATH=$IMAGENET_PATH"
  exit 1
fi
if [[ -z "$CKPT_DIR" || ! -d "$CKPT_DIR" ]]; then
  echo "ERROR: CKPT_DIR not set or folder missing."
  echo "CKPT_DIR=$CKPT_DIR"
  exit 1
fi

# =========================
# Experiment grid (576 runs)
# =========================
MODELS=(resnet18 resnet50 mobilenetv2 regnetx_600m regnetx_3200m mnasnet)
BIT_PAIRS=("2 2" "2 4" "4 2" "4 4")
ALGOS=(kmeans minibatch_kmeans gmm spectral agglomerative dbscan)

# 4 configs per bit setting (K, PCA, alpha)
declare -A CFG
CFG["2_2"]="2 50 0.4
4 50 0.4
2 10 0.4
2 50 0.6"

CFG["4_2"]="4 50 0.3
8 50 0.3
4 10 0.3
4 50 0.4"

CFG["2_4"]="4 50 0.3
8 50 0.3
4 20 0.3
4 50 0.4"

CFG["4_4"]="2 50 0.2
4 50 0.2
2 20 0.2
2 50 0.3"

alpha_tag () { echo "${1//./p}"; }

extract_metric () {
  # usage: extract_metric "Top-1 Accuracy" "$log_file"
  local label="$1"
  local file="$2"
  local val
  val="$(grep -E "${label}[: ]" "$file" 2>/dev/null \
        | tail -n 1 \
        | sed -E 's/.*[: ]([0-9]+(\.[0-9]+)?).*/\1/' || true)"
  if [[ "$val" =~ ^[0-9]+(\.[0-9]+)?$ ]]; then
    echo "$val"
  else
    echo ""
  fi
}

run_one () {
  local algo="$1" model="$2" w="$3" a="$4" k="$5" pca="$6" alpha="$7"

  # Spectral safety (also protected in code, but enforce here)
  if [[ "$algo" == "spectral" && "$k" -lt 2 ]]; then
    k=2
  fi

  local atag; atag="$(alpha_tag "$alpha")"
  local run_id="${algo}__${model}__w${w}a${a}__k${k}__pca${pca}__alpha${atag}__seed${START_SEED}__n${NUM_SEEDS}"

  local log_file="${LOG_DIR}/${run_id}.log"
  local run_csv="${CSV_DIR}/${run_id}.csv"

  # Resume-friendly skip
  if [[ -f "$run_csv" && -f "$log_file" ]]; then
    echo "[SKIP] $run_id"
    echo "${RUN_TAG},${algo},${model},${w},${a},${k},${pca},${alpha},${NUM_SEEDS},${START_SEED},SKIP,,,${log_file},${run_csv}" >> "$SUMMARY_CSV"
    return 0
  fi

  local cmd=(
    "$PYTHON_BIN" run_script_seed.py "$model"
    --w_bits "$w" --a_bits "$a"
    --data_path "$IMAGENET_PATH"
    --num_seeds "$NUM_SEEDS" --start_seed "$START_SEED"
    --clustering_algorithm "$algo"
    --num_clusters "$k"
    --pca_dim "$pca"
    --alpha "$alpha"
  )

  if [[ "$USE_ENHANCED_CAT" == "1" ]]; then
    cmd+=( --use_enhanced_cat )
  fi

  echo "============================================================"
  echo "[RUN] $run_id"
  printf "CMD: %q " "${cmd[@]}"; echo
  echo "LOG: $log_file"
  echo "CSV: $run_csv"
  echo "============================================================"

  if [[ "$DRY_RUN" == "1" ]]; then
    {
      echo "run_tag,algo,model,w_bits,a_bits,k,pca,alpha,num_seeds,start_seed,exit_code,top1,top5,log_file"
      echo "${RUN_TAG},${algo},${model},${w},${a},${k},${pca},${alpha},${NUM_SEEDS},${START_SEED},DRY_RUN,,,${log_file}"
    } > "$run_csv"
    echo "${RUN_TAG},${algo},${model},${w},${a},${k},${pca},${alpha},${NUM_SEEDS},${START_SEED},DRY_RUN,,,${log_file},${run_csv}" >> "$SUMMARY_CSV"
    return 0
  fi

  set +e
  "${cmd[@]}" > "$log_file" 2>&1
  local ec=$?
  set -e

  local top1 top5
  top1="$(extract_metric "Top-1 Accuracy" "$log_file")"
  top5="$(extract_metric "Top-5 Accuracy" "$log_file")"

  {
    echo "run_tag,algo,model,w_bits,a_bits,k,pca,alpha,num_seeds,start_seed,exit_code,top1,top5,log_file"
    echo "${RUN_TAG},${algo},${model},${w},${a},${k},${pca},${alpha},${NUM_SEEDS},${START_SEED},${ec},${top1},${top5},${log_file}"
  } > "$run_csv"

  echo "${RUN_TAG},${algo},${model},${w},${a},${k},${pca},${alpha},${NUM_SEEDS},${START_SEED},${ec},${top1},${top5},${log_file},${run_csv}" >> "$SUMMARY_CSV"

  if [[ "$ec" -ne 0 ]]; then
    echo "[FAIL] exit=$ec -> $log_file"
    if [[ "$CONTINUE_ON_ERROR" != "1" ]]; then
      exit "$ec"
    fi
  else
    echo "[OK]"
  fi

  if [[ "$SLEEP_SEC" -gt 0 ]]; then
    sleep "$SLEEP_SEC"
  fi
}

# =========================
# Main loop (576 runs)
# =========================
for model in "${MODELS[@]}"; do
  for pair in "${BIT_PAIRS[@]}"; do
    read -r w a <<< "$pair"
    key="${w}_${a}"

    while read -r k pca alpha; do
      [[ -z "${k:-}" ]] && continue
      for algo in "${ALGOS[@]}"; do
        run_one "$algo" "$model" "$w" "$a" "$k" "$pca" "$alpha"
      done
    done <<< "${CFG[$key]}"
  done
done

echo "DONE"
echo "Logs:    $LOG_DIR"
echo "CSVs:    $CSV_DIR"
echo "Summary: $SUMMARY_CSV"

