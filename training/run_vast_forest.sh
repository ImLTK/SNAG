#!/usr/bin/env bash
# Vast.ai RTX 4090 runner for SNAG 5-Channels (forest / forest_hard)
# Exports ONLY best.pt and last.pt under $OUTPUT_ROOT/<scenario>/seed_<seed>/
# Usage:
#   bash run_vast_forest.sh forest
#   bash run_vast_forest.sh forest_hard
#   bash run_vast_forest.sh both
set -euo pipefail
cd "$(dirname "$0")"

TARGET="${1:-both}"
DATA_ROOT="${DATA_ROOT:-/workspace/data/treefinder}"
OUTPUT_ROOT="${OUTPUT_ROOT:-/workspace/results/snag_5ch_forest_v2}"
LOG_DIR="${LOG_DIR:-/workspace/logs}"
SEED="${SEED:-42}"

# Reuse local .venv or a shared Vast .venv if already compiled
if [[ -n "${VENV_PY:-}" ]]; then
  PY="$VENV_PY"
elif [[ -x "$PWD/.venv/bin/python" ]]; then
  PY="$PWD/.venv/bin/python"
elif [[ -x "/workspace/vast_single_gpu/.venv/bin/python" ]]; then
  PY="/workspace/vast_single_gpu/.venv/bin/python"
else
  echo "ERROR: Python 3.11 .venv not found. Run: bash setup_4090.sh" >&2
  exit 1
fi

case "$TARGET" in
  forest)      SCENARIOS=(forest) ;;
  forest_hard) SCENARIOS=(forest_hard) ;;
  both)        SCENARIOS=(forest_hard forest) ;;
  *) echo "Usage: bash run_vast_forest.sh [forest|forest_hard|both]"; exit 2 ;;
esac

test -f "$DATA_ROOT/tile_info224_v3.csv" || { echo "ERROR: Missing $DATA_ROOT/tile_info224_v3.csv"; exit 1; }
test -f "$DATA_ROOT/tile_info224_v3_aux.csv" || { echo "ERROR: Missing $DATA_ROOT/tile_info224_v3_aux.csv"; exit 1; }

echo "=== Preflight check ($PY) ==="
CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" preflight.py

mkdir -p "$LOG_DIR" "$OUTPUT_ROOT"
for SC in "${SCENARIOS[@]}"; do
  RUN_DIR="$OUTPUT_ROOT/$SC/seed_$SEED"
  if [[ -f "$RUN_DIR/best.pt" && -f "$RUN_DIR/last.pt" ]]; then
    echo "SKIP completed 5-Channels $SC seed=$SEED ($RUN_DIR/best.pt + last.pt)"
    continue
  fi
  LOG="$LOG_DIR/5ch_${SC}_seed${SEED}_$(date -u +%Y%m%dT%H%M%SZ).log"
  echo "=== [SNAG 5-Channels] Starting/Resuming scenario=$SC seed=$SEED -> $RUN_DIR (checkpoints-only) ==="
  CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}" "$PY" -u run_task.py \
    --scenario "$SC" \
    --seed "$SEED" \
    --data "$DATA_ROOT" \
    --output "$OUTPUT_ROOT" \
    --checkpoints-only 2>&1 | tee -a "$LOG"

  if [[ -f "$RUN_DIR/best.pt" && -f "$RUN_DIR/last.pt" ]]; then
    echo ">>> READY 5-Channels $SC (seed=$SEED):"
    ls -lh "$RUN_DIR/best.pt" "$RUN_DIR/last.pt"
  fi
done

echo "=== All requested SNAG 5-Channels Vast runs finished (output: $OUTPUT_ROOT) ==="
