#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

INSTANCE_ID="${PERSONAPLEX_INSTANCE_ID:-default}"
PID_FILE="${PERSONAPLEX_PID_FILE:-$DUPLEXLEDGER_ROOT/outputs/personaplex_server_${INSTANCE_ID}.pid}"
if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE")"
  kill "$pid" 2>/dev/null || true
  for _ in $(seq 1 50); do
    if ! kill -0 "$pid" 2>/dev/null; then
      break
    fi
    sleep 0.2
  done
  if kill -0 "$pid" 2>/dev/null; then
    kill -9 "$pid" 2>/dev/null || true
  fi
  rm -f "$PID_FILE"
  echo "Stopped PersonaPlex PID $pid"
else
  echo "No PersonaPlex PID file"
fi
