#!/usr/bin/env bash
set -euo pipefail

source ${DUPLEXLEDGER_ROOT}/scripts/_env.sh

test -x "$MFA_PYTHON"
test -n "$CONSTRUCTION_SOURCE" || { echo "Set CONSTRUCTION_SOURCE_ROOT before building the release." >&2; exit 2; }
test -n "$RELEASE_SOURCE" || { echo "Set RELEASE_SOURCE_ROOT before building the release." >&2; exit 2; }
exec "$MFA_PYTHON" "$DUPLEXLEDGER_ROOT/construction/scripts/build_dataset.py" \
  --construction-source "$CONSTRUCTION_SOURCE" \
  --release-source "$RELEASE_SOURCE" \
  --output-root "$DUPLEXLEDGER_ROOT/data" \
  --link-mode symlink \
  "$@"
