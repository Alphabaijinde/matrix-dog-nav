#!/usr/bin/env python3
"""
Preflight checks for MATRiX + dog_sdk_server control.

Use this before any OpenClaw or manual motion command.
"""

from __future__ import annotations

import subprocess
import sys

from control_dog import connect_sdk


def check_server_process() -> bool:
    result = subprocess.run(
        ["pgrep", "-af", "dog_sdk_server"],
        capture_output=True,
        text=True,
    )
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if not lines:
        print("FAIL: dog_sdk_server process not found")
        return False

    print("OK: dog_sdk_server process found")
    for line in lines:
        print(f"  {line}")
    return True


def check_live_state() -> bool:
    sdk = None
    try:
        sdk, _cfg = connect_sdk(require_live_state=True)
        state = sdk.state
        print("OK: live robot state received from dog_sdk_server")
        print(
            "  "
            f"control_mode={state.control_mode} motion_mode={state.motion_mode} "
            f"battery={state.battery} position={state.position} standing={state.is_standing}"
        )
        return True
    except RuntimeError as exc:
        print(f"FAIL: {exc}")
        return False
    finally:
        if sdk is not None:
            sdk.disconnect()


def main() -> int:
    print("== MATRiX preflight ==")
    process_ok = check_server_process()
    state_ok = check_live_state()

    if process_ok and state_ok:
        print("PRECHECK PASSED")
        return 0

    print("PRECHECK FAILED")
    print("Hint: run `bash scripts/start_dog_sdk_server.sh`, then rerun this check.")
    return 1


if __name__ == "__main__":
    sys.exit(main())
