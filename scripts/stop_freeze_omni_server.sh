#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

PID_FILE="$DUPLEXLEDGER_ROOT/outputs/freeze_omni_server.pid"
if [[ -f "$PID_FILE" ]]; then
  pid="$(cat "$PID_FILE")"
  kill "$pid" 2>/dev/null || true
  rm -f "$PID_FILE"
  echo "Stopped Freeze-Omni PID $pid"
else
  echo "No Freeze-Omni PID file"
fi
