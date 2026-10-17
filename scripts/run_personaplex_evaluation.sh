#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

exec "$ASR_PYTHON" "$DUPLEXLEDGER_ROOT/evaluation/scripts/run_evaluation.py" --model personaplex "$@"
