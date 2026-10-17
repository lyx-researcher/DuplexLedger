#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

LOCAL_MODEL_DIR="${LOCAL_MODEL_DIR:-${MODEL_ROOT}/nvidia/PersonaPlex-7B-v1}"
HOST="${HOST:-0.0.0.0}"
PORT="${PORT:-8999}"
DEVICE="${DEVICE:-cuda}"
GPU_ID="${GPU_ID:-6}"
INSTANCE_ID="${PERSONAPLEX_INSTANCE_ID:-default}"
PID_FILE="${PERSONAPLEX_PID_FILE:-$DUPLEXLEDGER_ROOT/outputs/personaplex_server_${INSTANCE_ID}.pid}"
LOG_DIR="${PERSONAPLEX_LOG_DIR:-$DUPLEXLEDGER_ROOT/outputs/logs}"
LOG_FILE="${PERSONAPLEX_LOG_FILE:-$LOG_DIR/personaplex_server_${INSTANCE_ID}.log}"
SSL_DIR="${PERSONAPLEX_SSL_DIR:-$DUPLEXLEDGER_ROOT/outputs/personaplex_ssl_${INSTANCE_ID}}"
VOICE_DIR="$LOCAL_MODEL_DIR/voices"
VOICE_PROMPT="${VOICE_PROMPT:-NATF2.pt}"
FOREGROUND="${PERSONAPLEX_FOREGROUND:-0}"

test -x "$PERSONAPLEX_PYTHON"
for file in model.safetensors tokenizer-e351c8d8-checkpoint125.safetensors tokenizer_spm_32k_3.model voices.tgz; do
  test -f "$LOCAL_MODEL_DIR/$file" || {
    echo "Missing gated PersonaPlex asset: $LOCAL_MODEL_DIR/$file" >&2
    echo "Accept https://huggingface.co/nvidia/personaplex-7b-v1 and rerun scripts/download_new_model_weights.sh." >&2
    exit 2
  }
done
if [[ ! -d "$VOICE_DIR" ]]; then
  tar -xzf "$LOCAL_MODEL_DIR/voices.tgz" -C "$LOCAL_MODEL_DIR"
fi
test -s "$VOICE_DIR/$VOICE_PROMPT" || {
  echo "Missing PersonaPlex voice prompt: $VOICE_DIR/$VOICE_PROMPT" >&2
  exit 5
}
mkdir -p "$LOG_DIR" "$SSL_DIR"
cleanup_failed_start() {
  status=$?
  if [[ "$status" -ne 0 ]]; then
    bash "$DUPLEXLEDGER_ROOT/scripts/stop_personaplex_server.sh" >/dev/null 2>&1 || true
  fi
  return "$status"
}
trap cleanup_failed_start EXIT
if [[ ! -f "$SSL_DIR/cert.pem" || ! -f "$SSL_DIR/key.pem" ]]; then
  openssl req -x509 -newkey rsa:2048 -nodes -days 3650 \
    -keyout "$SSL_DIR/key.pem" -out "$SSL_DIR/cert.pem" \
    -subj "/CN=localhost" -addext "subjectAltName=DNS:localhost,IP:127.0.0.1" >/dev/null 2>&1
fi

export CUDA_VISIBLE_DEVICES="$GPU_ID"
# All PersonaPlex weights, tokenizer and voice prompts are supplied from the
# local gated-checkpoint directory above.  Tell the patched local server not to
# make an unnecessary Hugging Face metadata request.
export PERSONAPLEX_LOCAL_ONLY=1
"$PERSONAPLEX_PYTHON" -m moshi.server \
  --host "$HOST" --port "$PORT" --device "$DEVICE" --ssl "$SSL_DIR" --static none \
  --hf-repo nvidia/personaplex-7b-v1 \
  --voice-prompt-dir "$VOICE_DIR" \
  --moshi-weight "$LOCAL_MODEL_DIR/model.safetensors" \
  --mimi-weight "$LOCAL_MODEL_DIR/tokenizer-e351c8d8-checkpoint125.safetensors" \
  --tokenizer "$LOCAL_MODEL_DIR/tokenizer_spm_32k_3.model" \
  "$@" > "$LOG_FILE" 2>&1 &
echo $! > "$PID_FILE"
server_pid="$(cat "$PID_FILE")"
ready=0
for _ in $(seq 1 300); do
  http_code="$(curl -ksS --max-time 2 -o /dev/null -w '%{http_code}' "https://127.0.0.1:$PORT/" || true)"
  if [[ "$http_code" == "200" || "$http_code" == "404" ]]; then
    ready=1
    break
  fi
  if ! kill -0 "$server_pid" 2>/dev/null; then
    echo "PersonaPlex server exited; inspect outputs/logs/personaplex_server.log" >&2
    exit 3
  fi
  sleep 2
done
if [[ "$ready" != 1 ]]; then
  echo "PersonaPlex server did not become reachable within 600 seconds" >&2
  exit 4
fi
echo "PersonaPlex server PID $server_pid, instance $INSTANCE_ID, GPU $GPU_ID, log $LOG_FILE"
if [[ "$FOREGROUND" == 1 ]]; then
  wait "$server_pid"
fi
trap - EXIT
