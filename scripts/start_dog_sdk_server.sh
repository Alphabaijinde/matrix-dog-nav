#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "$SCRIPT_DIR/.." && pwd)"
SUPERVISOR="/home/user/.openclaw/workspace/run_dog_sdk_server_supervised.sh"
CFG="${1:-/home/user/.openclaw/workspace/dog_sdk_config_nojoy.yaml}"
SERVER_PATTERN="/home/user/Downloads/dog_sdk/server/build_local/dog_sdk_server"

if pgrep -af "$SERVER_PATTERN" >/dev/null; then
  echo "dog_sdk_server already running"
  pgrep -af "$SERVER_PATTERN"
  exit 0
fi

if [[ ! -x "$SUPERVISOR" ]]; then
  echo "Supervisor script not found/executable: $SUPERVISOR" >&2
  exit 1
fi

cd "$PROJECT_ROOT"
nohup "$SUPERVISOR" "$CFG" > "$PROJECT_ROOT/dog_sdk_server.supervisor.log" 2>&1 &
sleep 1

if pgrep -af "$SERVER_PATTERN" >/dev/null; then
  echo "dog_sdk_server started"
  pgrep -af "$SERVER_PATTERN"
  exit 0
fi

echo "dog_sdk_server failed to start; check dog_sdk_server.supervisor.log" >&2
exit 1
