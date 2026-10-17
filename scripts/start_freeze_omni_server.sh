#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

FREEZE_REPO="${EXTERNALS:?Set EXTERNALS_ROOT}/Freeze-Omni"
RUNTIME_SERVER="$DUPLEXLEDGER_ROOT/runtime/freeze_omni/server.py"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8081}"
GPU_ID="${GPU_ID:-0}"
PID_FILE="$DUPLEXLEDGER_ROOT/outputs/freeze_omni_server.pid"

test -x "$CONDA_BIN"
test -x "$FREEZE_OMNI_ENV/bin/python"
test -f "$RUNTIME_SERVER"
mkdir -p "$DUPLEXLEDGER_ROOT/outputs/logs"
cd "$FREEZE_REPO"
export PYTHONPATH="$FREEZE_REPO:$DUPLEXLEDGER_ROOT/runtime/freeze_omni:${PYTHONPATH:-}"
export CUDA_VISIBLE_DEVICES="$GPU_ID"
export FREEZE_OMNI_VAD_THRESHOLD="${FREEZE_OMNI_VAD_THRESHOLD:-0.35}"
export FREEZE_OMNI_VAD_MIN_SILENCE_MS="${FREEZE_OMNI_VAD_MIN_SILENCE_MS:-1200}"
export FREEZE_OMNI_FORCE_GENERATE_ON_STOP=1
nohup "$CONDA_BIN" run --no-capture-output -p "$FREEZE_OMNI_ENV" python "$RUNTIME_SERVER" \
  --ip "$HOST" --port "$PORT" --max_users 1 --llm_exec_nums 1 --timeout 1200 \
  --model_path ./checkpoints --llm_path ./Qwen2-7B-Instruct \
  --top_p 0.0 --top_k 1 --temperature 1.0 "$@" \
  > "$DUPLEXLEDGER_ROOT/outputs/logs/freeze_omni_server.log" 2>&1 &
echo $! > "$PID_FILE"
echo "Freeze-Omni server PID $(cat "$PID_FILE"), GPU $GPU_ID, log $DUPLEXLEDGER_ROOT/outputs/logs/freeze_omni_server.log"
