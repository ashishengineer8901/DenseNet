#!/usr/bin/env bash
set -euo pipefail

OUTPUT_DIR="./results"
GPU_ENABLED="true"

while [[ $# -gt 0 ]]; do
  case "$1" in
    --output-dir)
      OUTPUT_DIR="$2"; shift 2;;
    --gpu-enabled)
      GPU_ENABLED="$2"; shift 2;;
    *)
      echo "Unknown arg: $1"; exit 1;;
  esac
done

mkdir -p "$OUTPUT_DIR" logs data

echo "[1/4] Building Docker image..."
docker build -t densenet-bench:latest .

RUN_GPU_FLAG=()
if [[ "$GPU_ENABLED" == "true" ]]; then
  if docker run --help | grep -q "\--gpus"; then
    RUN_GPU_FLAG=(--gpus all)
  fi
fi

echo "[2/4] Launching TensorBoard service (docker compose)..."
docker compose up -d tensorboard

echo "[3/4] Running benchmarking container..."
docker run --rm \
  "${RUN_GPU_FLAG[@]}" \
  -e GPU_ENABLED="$GPU_ENABLED" \
  -e BATCH_SIZES="1,4,8,16,32" \
  -e OPTIMIZATIONS="baseline,amp_channels_last,fp16_static,compile,torchscript" \
  -e VAL_DATASET="CIFAR10" \
  -e VAL_DATA_DIR="/app/data/val" \
  -e EVAL_SAMPLES=1000 \
  -e LOG_DIR="/app/logs/tensorboard" \
  -e RESULTS_DIR="/app/results" \
  -e PROFILES_DIR="/app/results/profiles" \
  -e MODELS_DIR="/app/results/models" \
  -v "$(pwd)/logs":/app/logs \
  -v "$(pwd)/data":/app/data \
  -v "$(realpath "$OUTPUT_DIR")":/app/results \
  --name densenet-benchmark-run \
  densenet-bench:latest

CSV="$OUTPUT_DIR/benchmark_results.csv"

echo "[4/4] Summary"
if [[ -f "$CSV" ]]; then
  echo -e "\nLast 20 rows of $CSV:" && tail -n 20 "$CSV"
else
  echo "No CSV found at $CSV. Something went wrong."
  exit 2
fi

echo -e "\nTensorBoard is available at http://localhost:6006 (logs: ./logs/tensorboard)"
