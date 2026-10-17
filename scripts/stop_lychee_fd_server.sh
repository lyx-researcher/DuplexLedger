#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

INSTANCE_ID="${LYCHEEFD_INSTANCE_ID:-default}"
for name in backend token2wav; do
  pid_file="$DUPLEXLEDGER_ROOT/outputs/lychee_fd_${name}_${INSTANCE_ID}.pid"
  if [[ -f "$pid_file" ]]; then
    pid="$(cat "$pid_file")"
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
    rm -f "$pid_file"
    echo "Stopped Lychee-FD $name PID $pid"
  fi
done
