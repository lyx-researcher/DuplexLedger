#!/usr/bin/env bash
set -euo pipefail

ROOT="${DUPLEXLEDGER_ROOT:?Set DUPLEXLEDGER_ROOT}"
ACT_ROOT="$ROOT/ACT-Mem"
CKPT="${ACTMEM_CHECKPOINT:-$ACT_ROOT/runs/adapt/best.pt}"
OUT="${ACTMEM_OUTPUT_ROOT:-$ACT_ROOT/runs/inference_219}"
MANIFEST_ROOT="${ACTMEM_MANIFEST_ROOT:-$ROOT/data}"
export PYTHONPATH="$ACT_ROOT/code:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_VISIBLE_DEVICES="${ACTMEM_GPUS:-0,1,2,3,4,5,6,7}"

mapfile -t IDS < <(python - "$MANIFEST_ROOT" <<'PY'
import json
import sys
from pathlib import Path
root = Path(sys.argv[1])
manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
rows = [row for row in manifest.get("samples", []) if row.get("split") in {"heldout", "held-out", "test"}]
print("\n".join(str(row["dialogue_id"]) for row in rows[:219]))
PY
)

GPU_COUNT=$(awk -F, '{print NF}' <<< "$CUDA_VISIBLE_DEVICES")
for i in "${!IDS[@]}"; do
  gpu_index=$((i % GPU_COUNT))
  gpu=$(cut -d, -f$((gpu_index + 1)) <<< "$CUDA_VISIBLE_DEVICES")
  (
    CUDA_VISIBLE_DEVICES="$gpu" python "$ACT_ROOT/code/scripts/run_actmem_sample.py" \
      --sample-id "${IDS[$i]}" \
      --checkpoint "$CKPT" \
      --data-root "${ACTMEM_DATA_ROOT:?Set ACTMEM_DATA_ROOT}" \
      --output-root "$OUT" \
      --manifest-root "$MANIFEST_ROOT" "$@"
  ) &
  if (( (i + 1) % GPU_COUNT == 0 )); then wait; fi
done
wait
