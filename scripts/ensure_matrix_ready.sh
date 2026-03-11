#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"

cd "$PROJECT_ROOT"
source "$SCRIPT_DIR/env_matrix.sh"

python scripts/preflight_check.py || true
bash scripts/start_dog_sdk_server.sh
python scripts/preflight_check.py
