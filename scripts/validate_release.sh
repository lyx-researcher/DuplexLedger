#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

test -x "$ASR_PYTHON"
"$ASR_PYTHON" "$DUPLEXLEDGER_ROOT/construction/scripts/validate_release.py" --data-root "$DUPLEXLEDGER_ROOT/data" "$@"
