#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

LOCAL_MODEL_DIR="${LOCAL_MODEL_DIR:-${MODEL_ROOT}/kyutai/moshiko-pytorch-bf16}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8998}"
DEVICE="${DEVICE:-cuda}"
GPU_ID="${GPU_ID:-0}"
PID_FILE="$DUPLEXLEDGER_ROOT/outputs/moshi_server.pid"

test -x "$CONDA_BIN"
test -x "$MOSHI_ENV/bin/python"
for file in "$LOCAL_MODEL_DIR/model.safetensors" "$LOCAL_MODEL_DIR/tokenizer-e351c8d8-checkpoint125.safetensors" "$LOCAL_MODEL_DIR/tokenizer_spm_32k_3.model"; do
  test -f "$file" || { echo "Missing Moshi asset: $file" >&2; exit 2; }
done
mkdir -p "$DUPLEXLEDGER_ROOT/outputs/logs"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
nohup "$CONDA_BIN" run --no-capture-output -p "$MOSHI_ENV" python -m moshi.server \
  --host "$HOST" --port "$PORT" --device "$DEVICE" \
  --hf-repo kyutai/moshiko-pytorch-bf16 \
  --moshi-weight "$LOCAL_MODEL_DIR/model.safetensors" \
  --mimi-weight "$LOCAL_MODEL_DIR/tokenizer-e351c8d8-checkpoint125.safetensors" \
  --tokenizer "$LOCAL_MODEL_DIR/tokenizer_spm_32k_3.model" \
  "$@" > "$DUPLEXLEDGER_ROOT/outputs/logs/moshi_server.log" 2>&1 &
echo $! > "$PID_FILE"
echo "Moshi server PID $(cat "$PID_FILE"), GPU $GPU_ID, log $DUPLEXLEDGER_ROOT/outputs/logs/moshi_server.log"
