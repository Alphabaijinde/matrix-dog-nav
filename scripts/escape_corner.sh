#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

BACK_SECONDS="${BACK_SECONDS:-2.5}"
BACK_SPEED="${BACK_SPEED:-0.22}"
TURN_SECONDS="${TURN_SECONDS:-2.0}"
TURN_SPEED="${TURN_SPEED:-0.6}"
BEFORE_IMAGE="${BEFORE_IMAGE:-/tmp/dog_before_escape.jpg}"
AFTER_IMAGE="${AFTER_IMAGE:-/tmp/dog_after_escape.jpg}"

cd "$PROJECT_ROOT"

echo "[escape] ensuring MATRiX readiness..."
bash scripts/ensure_matrix_ready.sh

echo "[escape] standing up..."
python scripts/control_dog.py stand_up

source scripts/env_matrix.sh
echo "[escape] capturing before image: $BEFORE_IMAGE"
python scripts/capture_frame.py "$BEFORE_IMAGE"

echo "[escape] backing up for ${BACK_SECONDS}s at ${BACK_SPEED} m/s..."
python scripts/control_dog.py move backward "$BACK_SECONDS" --speed "$BACK_SPEED"

echo "[escape] turning left for ${TURN_SECONDS}s at ${TURN_SPEED} rad/s..."
python scripts/control_dog.py turn left "$TURN_SECONDS" --speed "$TURN_SPEED"

source scripts/env_matrix.sh
echo "[escape] capturing after image: $AFTER_IMAGE"
python scripts/capture_frame.py "$AFTER_IMAGE"

echo "[escape] done"
echo "[escape] compare images:"
echo "  before: $BEFORE_IMAGE"
echo "  after:  $AFTER_IMAGE"
