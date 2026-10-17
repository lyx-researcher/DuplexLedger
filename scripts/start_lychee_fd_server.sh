#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

# The Alibaba PAI/ModelScope DLC platform image exports VLLM_USE_MODELSCOPE=True globally,
# which makes vllm try to `import modelscope` (not installed in lychee_duplex) and fail the
# preflight. Force it off so the patched vLLM source tree imports cleanly.
export VLLM_USE_MODELSCOPE=0

REPO="${LYCHEE_FD_REPO:-${EXTERNALS:?Set EXTERNALS_ROOT}/Lychee-FD}"
MODEL_ROOT="${MODEL_ROOT:?Set MODEL_ROOT}"
MODEL_PATH="${MODEL_PATH:-$MODEL_ROOT/HIT-TMG/Lychee-FD/lychee_full_duplex}"
TOKEN2WAV_PATH="${TOKEN2WAV_PATH:-$MODEL_ROOT/HIT-TMG/Lychee-FD/token2wav}"
BACKEND_GPU_ID="${BACKEND_GPU_ID:-6}"
TOKEN2WAV_GPU_ID="${TOKEN2WAV_GPU_ID:-7}"
BACKEND_MODE="${LYCHEEFD_BACKEND:-vllm}"
AUTO_FALLBACK_HF="${LYCHEEFD_AUTO_FALLBACK_HF:-1}"
# Importing the patched vLLM source tree costs ~50s when four slots cold-start
# concurrently, so the preflight needs far more headroom than a single warm import.
PREFLIGHT_TIMEOUT_S="${LYCHEEFD_VLLM_PREFLIGHT_TIMEOUT_S:-300}"
BACKEND_PORT="${BACKEND_PORT:-7860}"
TOKEN2WAV_PORT="${TOKEN2WAV_PORT:-8091}"
INSTANCE_ID="${LYCHEEFD_INSTANCE_ID:-default}"
LOG_DIR="${LYCHEEFD_LOG_DIR:-$DUPLEXLEDGER_ROOT/outputs/logs}"
BACKEND_LOG_FILE="${LYCHEEFD_BACKEND_LOG_FILE:-$LOG_DIR/lychee_fd_backend_${INSTANCE_ID}.log}"
TOKEN2WAV_LOG_FILE="${LYCHEEFD_TOKEN2WAV_LOG_FILE:-$LOG_DIR/lychee_fd_token2wav_${INSTANCE_ID}.log}"
PREFLIGHT_LOG_FILE="${LYCHEEFD_PREFLIGHT_LOG_FILE:-$LOG_DIR/lychee_fd_vllm_preflight_${INSTANCE_ID}.log}"
BACKEND_PID_FILE="${LYCHEEFD_BACKEND_PID_FILE:-$DUPLEXLEDGER_ROOT/outputs/lychee_fd_backend_${INSTANCE_ID}.pid}"
TOKEN2WAV_PID_FILE="${LYCHEEFD_TOKEN2WAV_PID_FILE:-$DUPLEXLEDGER_ROOT/outputs/lychee_fd_token2wav_${INSTANCE_ID}.pid}"
FOREGROUND="${LYCHEEFD_FOREGROUND:-0}"

test -x "$LYCHEE_FD_PYTHON"
test -f "$MODEL_PATH/config.json"
test -d "$TOKEN2WAV_PATH"
mkdir -p "$LOG_DIR"

cleanup_failed_start() {
  status=$?
  if [[ "$status" -ne 0 ]]; then
    bash "$DUPLEXLEDGER_ROOT/scripts/stop_lychee_fd_server.sh" >/dev/null 2>&1 || true
  fi
  return "$status"
}
trap cleanup_failed_start EXIT

export STEPAUDIO2_SOURCE_DIR="$REPO/third_party/Step-Audio2"
export LYCHEEFD_VLLM_SOURCE_DIR="$REPO/third_party/vllm"
export LYCHEEFD_CONDA_ENV_PATH="$LYCHEE_FD_ENV"

CUDA_VISIBLE_DEVICES="$TOKEN2WAV_GPU_ID" \
PYTHON_BIN="$LYCHEE_FD_PYTHON" \
LYCHEEFD_T2W_SERVER_PORT="$TOKEN2WAV_PORT" \
LYCHEEFD_T2W_MODEL_PATH="$TOKEN2WAV_PATH" \
nohup "$REPO/scripts/start_token2wav_server.sh" \
  > "$TOKEN2WAV_LOG_FILE" 2>&1 &
echo $! > "$TOKEN2WAV_PID_FILE"

token2wav_ready=0
for _ in $(seq 1 180); do
  if curl -fsS -X POST "http://127.0.0.1:$TOKEN2WAV_PORT/v1/token2wav/health" | grep -q '"ok":true'; then
    token2wav_ready=1
    break
  fi
  if ! kill -0 "$(cat "$TOKEN2WAV_PID_FILE")" 2>/dev/null; then
    echo "Lychee-FD Token2Wav exited; inspect outputs/logs/lychee_fd_token2wav.log" >&2
    exit 3
  fi
  sleep 2
done
if [[ "$token2wav_ready" != 1 ]]; then
  echo "Lychee-FD Token2Wav did not become healthy within 360 seconds" >&2
  exit 4
fi

if [[ "$BACKEND_MODE" == "vllm" ]]; then
  if ! CUDA_VISIBLE_DEVICES="$BACKEND_GPU_ID" PYTHONPATH="$REPO/third_party/vllm:$REPO${PYTHONPATH:+:$PYTHONPATH}" \
    timeout "${PREFLIGHT_TIMEOUT_S}s" "$LYCHEE_FD_PYTHON" -c 'import torch; assert torch.cuda.is_available(); from vllm.config import DeviceConfig; assert DeviceConfig().device_type == "cuda"' \
    > "$PREFLIGHT_LOG_FILE" 2>&1; then
    if [[ "$AUTO_FALLBACK_HF" == 1 ]]; then
      echo "Lychee-FD vLLM preflight failed; falling back to HF realtime backend" >&2
      BACKEND_MODE="hf"
    else
      echo "Lychee-FD vLLM preflight failed; inspect $PREFLIGHT_LOG_FILE" >&2
      exit 5
    fi
  fi
fi

CUDA_VISIBLE_DEVICES="$BACKEND_GPU_ID" \
LYCHEEFD_SERVER_PORT="$BACKEND_PORT" \
LYCHEEFD_MODEL_PATH="$MODEL_PATH" \
LYCHEEFD_T2W_MODEL_PATH="$TOKEN2WAV_PATH" \
LYCHEEFD_T2W_REMOTE_ENABLED=1 \
LYCHEEFD_T2W_REMOTE_URL="http://127.0.0.1:$TOKEN2WAV_PORT" \
LYCHEEFD_T2W_REMOTE_FALLBACK=0 \
LYCHEEFD_REALTIME_STRICT_INFER_WINDOW=1 \
LYCHEEFD_VLLM_MAX_MODEL_LEN="${LYCHEEFD_VLLM_MAX_MODEL_LEN:-8192}" \
LYCHEEFD_VLLM_GPU_MEMORY_UTILIZATION="${LYCHEEFD_VLLM_GPU_MEMORY_UTILIZATION:-0.70}" \
LYCHEEFD_BACKEND="$BACKEND_MODE" nohup "$REPO/scripts/start_backend.sh" stable "$BACKEND_MODE" \
  > "$BACKEND_LOG_FILE" 2>&1 &
echo $! > "$BACKEND_PID_FILE"

backend_pid="$(cat "$BACKEND_PID_FILE")"
backend_ready=0
for _ in $(seq 1 300); do
  if curl -fsS --max-time 2 "http://127.0.0.1:$BACKEND_PORT/api/realtime/voices" >/dev/null; then
    backend_ready=1
    break
  fi
  if ! kill -0 "$backend_pid" 2>/dev/null; then
    echo "Lychee-FD backend exited; inspect $BACKEND_LOG_FILE" >&2
    exit 6
  fi
  sleep 2
done
if [[ "$backend_ready" != 1 ]]; then
  echo "Lychee-FD backend did not become reachable within 600 seconds" >&2
    exit 7
fi

echo "Lychee-FD backend PID $backend_pid GPU $BACKEND_GPU_ID"
echo "Lychee-FD Token2Wav PID $(cat "$TOKEN2WAV_PID_FILE") GPU $TOKEN2WAV_GPU_ID"
if [[ "$FOREGROUND" == 1 ]]; then
  while kill -0 "$backend_pid" 2>/dev/null && kill -0 "$(cat "$TOKEN2WAV_PID_FILE")" 2>/dev/null; do
    sleep 5
  done
  exit 1
fi
trap - EXIT
