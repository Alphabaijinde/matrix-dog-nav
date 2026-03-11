#!/usr/bin/env python3
"""
Direct dog control CLI for openclaw skill usage.

Usage: python scripts/control_dog.py <command> [args...]
"""

import sys
import time
import argparse
from pathlib import Path

import yaml
from dog_sdk import DogSDK

PROJECT_ROOT = Path(__file__).parent.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"


def has_live_state(sdk: DogSDK) -> bool:
    """Detect whether we received any non-default state from dog_sdk_server."""
    state = sdk.state
    return any(
        [
            bool(getattr(state, "control_mode", 0)),
            bool(getattr(state, "motion_mode", 0)),
            bool(getattr(state, "battery", 0)),
            any(abs(v) > 1e-6 for v in getattr(state, "position", [])),
            any(abs(v) > 1e-6 for v in getattr(state, "rpy", [])),
            abs(getattr(state, "vx", 0.0)) > 1e-6,
            abs(getattr(state, "vy", 0.0)) > 1e-6,
            abs(getattr(state, "yaw_rate", 0.0)) > 1e-6,
        ]
    )


def wait_for_live_state(sdk: DogSDK, timeout: float = 2.5) -> bool:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if has_live_state(sdk):
            return True
        time.sleep(0.1)
    return False


def connect_sdk(require_live_state: bool = True) -> tuple[DogSDK, dict]:
    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)
    sdk = DogSDK(
        host=cfg["dog_sdk"]["host"],
        send_port=cfg["dog_sdk"]["send_port"],
        recv_port=cfg["dog_sdk"]["recv_port"],
        heartbeat_interval=cfg["dog_sdk"]["heartbeat_interval"],
    )
    if not sdk.connect():
        raise RuntimeError("Failed to connect to dog_sdk_server")
    sdk.switch_to_sdk()
    time.sleep(0.3)
    if require_live_state and not wait_for_live_state(sdk):
        sdk.disconnect()
        raise RuntimeError(
            "Connected UDP sockets, but no live state arrived from dog_sdk_server. "
            "Start/restart dog_sdk_server before sending motion commands."
        )
    return sdk, cfg


def load_sdk() -> tuple[DogSDK, dict]:
    try:
        return connect_sdk(require_live_state=True)
    except RuntimeError as exc:
        print(f"ERROR: {exc}")
        sys.exit(1)


def ensure_standing_for_motion(sdk: DogSDK, stand_wait: float = 2.5) -> None:
    """Best-effort preflight before any motion/action command."""
    time.sleep(0.8)
    state = sdk.state
    is_standing = getattr(state, "is_standing", None)
    print(f"Preflight: standing={is_standing}")

    if not is_standing:
        print("Preflight: sending stand_up before motion...")
        sdk.stand_up()
        time.sleep(stand_wait)

    sdk.move_mode()
    time.sleep(0.5)


def cmd_stand_up(sdk: DogSDK, _args):
    print("Standing up...")
    sdk.stand_up()
    time.sleep(2.5)
    print("Done.")


def cmd_stand_down(sdk: DogSDK, _args):
    print("Standing down...")
    sdk.stand_down()
    time.sleep(2.5)
    print("Done.")


def cmd_stop(sdk: DogSDK, _args):
    print("Stopping...")
    sdk.stop()
    time.sleep(0.3)
    print("Done.")


def cmd_move(sdk: DogSDK, args):
    direction_map = {
        "forward":  (args.speed, 0.0, 0.0),
        "backward": (-args.speed, 0.0, 0.0),
        "left":     (0.0, args.speed, 0.0),
        "right":    (0.0, -args.speed, 0.0),
    }
    vx, vy, yaw = direction_map[args.direction]
    print(f"Moving {args.direction} for {args.seconds}s at {args.speed} m/s...")
    ensure_standing_for_motion(sdk)
    end_time = time.time() + args.seconds
    while time.time() < end_time:
        sdk.move(vx=vx, vy=vy, yaw_rate=yaw)
        time.sleep(0.02)
    sdk.stop()
    print("Done.")


def cmd_turn(sdk: DogSDK, args):
    yaw_rate = args.speed if args.direction == "left" else -args.speed
    print(f"Turning {args.direction} for {args.seconds}s at {args.speed} rad/s...")
    ensure_standing_for_motion(sdk)
    end_time = time.time() + args.seconds
    while time.time() < end_time:
        sdk.move(vx=0.0, vy=0.0, yaw_rate=yaw_rate)
        time.sleep(0.02)
    sdk.stop()
    print("Done.")


def cmd_action(sdk: DogSDK, args):
    action_map = {
        "jump":          sdk.jump,
        "front_jump":    sdk.front_jump,
        "back_flip":     sdk.back_flip,
        "greet":         sdk.greet,
        "two_leg_stand": sdk.two_leg_stand,
    }
    print(f"Executing action: {args.name}...")
    ensure_standing_for_motion(sdk)
    action_map[args.name]()
    time.sleep(3.5)
    print("Done.")


def cmd_status(sdk: DogSDK, _args):
    time.sleep(1.2)
    s = sdk.state
    print("\n=== Dog Status ===")
    print(f"Control Mode: {s.control_mode}")
    print(f"Motion Mode:  {s.motion_mode}")
    print(f"Battery:      {s.battery}%")
    print(f"Position:     {s.position}")
    print(f"RPY:          {s.rpy}")
    print(f"Velocity:     vx={s.vx:.2f}  vy={s.vy:.2f}  yaw={s.yaw_rate:.2f}")
    print(f"Standing:     {s.is_standing}")
    print(f"Moving:       {s.is_moving}")
    print("==================")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Direct UDP control of the quadruped robot"
    )
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("stand_up",   help="Command dog to stand up")
    sub.add_parser("stand_down", help="Command dog to lie down")
    sub.add_parser("stop",       help="Stop all movement immediately")
    sub.add_parser("status",     help="Show current robot state")

    move_p = sub.add_parser("move", help="Move in a direction for N seconds")
    move_p.add_argument("direction", choices=["forward", "backward", "left", "right"])
    move_p.add_argument("seconds",   type=float, default=2.0, nargs="?",
                        help="Duration (default: 2.0 s)")
    move_p.add_argument("--speed",   type=float, default=0.3,
                        help="Speed in m/s (default: 0.3)")

    turn_p = sub.add_parser("turn", help="Turn in place for N seconds")
    turn_p.add_argument("direction", choices=["left", "right"])
    turn_p.add_argument("seconds",   type=float, default=2.0, nargs="?",
                        help="Duration (default: 2.0 s)")
    turn_p.add_argument("--speed",   type=float, default=0.5,
                        help="Yaw rate in rad/s (default: 0.5)")

    action_p = sub.add_parser("action", help="Execute a special action")
    action_p.add_argument("name",
                          choices=["jump", "front_jump", "back_flip", "greet", "two_leg_stand"])

    return parser


HANDLERS = {
    "stand_up":   cmd_stand_up,
    "stand_down": cmd_stand_down,
    "stop":       cmd_stop,
    "move":       cmd_move,
    "turn":       cmd_turn,
    "action":     cmd_action,
    "status":     cmd_status,
}


def main():
    parser = build_parser()
    args = parser.parse_args()

    sdk, _cfg = load_sdk()
    try:
        HANDLERS[args.command](sdk, args)
    except KeyboardInterrupt:
        print("\nInterrupted.")
    finally:
        sdk.disconnect()


if __name__ == "__main__":
    main()
