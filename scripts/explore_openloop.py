#!/usr/bin/env python3
"""Open-loop max-stride exploration.

Why this exists:
- The ROS2 sensor topics (LiDAR/cameras) are sometimes present but not publishing,
  causing scripts/explore.py to block or abort.
- Using DogSDK directly keeps the heartbeat thread alive for the whole run,
  preventing the dog from entering a safety idle state after reaching a point.

Strategy:
- Maintain a visited grid using the robot's reported (x, y) position.
- Execute large forward bursts at high vx, then perform alternating turn sweeps
  (a coarse lawnmower / spiral hybrid) to cover area.
- Detect "stuck" when the visited-cell count doesn't increase for a while and
  change heading aggressively.

This is open-loop: it does NOT avoid obstacles.
"""

from __future__ import annotations

import argparse
import math
import time
from dataclasses import dataclass

import yaml
from dog_sdk import DogSDK


@dataclass
class Grid:
    cell: float = 1.0

    def __post_init__(self):
        self.visited: set[tuple[int, int]] = set()

    def _key(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self.cell)), int(math.floor(y / self.cell)))

    def mark(self, x: float, y: float) -> bool:
        k = self._key(x, y)
        if k in self.visited:
            return False
        self.visited.add(k)
        return True

    def count(self) -> int:
        return len(self.visited)


def load_cfg(path: str):
    with open(path, "r") as f:
        return yaml.safe_load(f)


def send_for(sdk: DogSDK, vx: float, vy: float, yaw_rate: float, seconds: float):
    end = time.time() + seconds
    while time.time() < end:
        sdk.move(vx=float(vx), vy=float(vy), yaw_rate=float(yaw_rate))
        time.sleep(0.02)


def stop_brief(sdk: DogSDK, seconds: float = 0.2):
    end = time.time() + seconds
    while time.time() < end:
        sdk.stop()
        time.sleep(0.05)


def main():
    ap = argparse.ArgumentParser(description="Open-loop exploration (max stride).")
    ap.add_argument("--config", default="/home/user/work/workspace/matrix-dog-nav/config/config.yaml")
    ap.add_argument("--duration", type=float, default=60 * 45, help="max seconds (default 45min)")
    ap.add_argument("--vx", type=float, default=0.6, help="forward speed m/s (default 0.6)")
    ap.add_argument("--forward", type=float, default=6.0, help="forward burst seconds (default 6.0)")
    ap.add_argument("--turn-rate", type=float, default=0.9, help="yaw rate rad/s (default 0.9)")
    ap.add_argument("--turn", type=float, default=1.2, help="turn burst seconds (default 1.2)")
    ap.add_argument("--grid", type=float, default=1.0, help="visited grid cell metres (default 1.0)")
    ap.add_argument("--stuck-seconds", type=float, default=180.0, help="no new cells for this long => recover")
    args = ap.parse_args()

    cfg = load_cfg(args.config)
    sdk = DogSDK(
        host=cfg["dog_sdk"]["host"],
        send_port=cfg["dog_sdk"]["send_port"],
        recv_port=cfg["dog_sdk"]["recv_port"],
        heartbeat_interval=cfg["dog_sdk"]["heartbeat_interval"],
    )

    if not sdk.connect():
        raise SystemExit("ERROR: connect() failed")

    try:
        sdk.switch_to_sdk()
        time.sleep(0.2)
        sdk.stand_up()
        time.sleep(2.5)
        sdk.move_mode()
        time.sleep(0.5)

        grid = Grid(cell=args.grid)

        t0 = time.time()
        last_new = t0
        last_count = 0

        # Alternate large arcs to broaden coverage.
        sweep = 0

        while True:
            now = time.time()
            if now - t0 > args.duration:
                print(f"[ExploreOpen] DONE: reached duration {args.duration:.0f}s", flush=True)
                break

            st = sdk.state
            x, y, _z = st.position
            if grid.mark(x, y):
                last_new = now

            cnt = grid.count()
            if cnt != last_count:
                print(f"[ExploreOpen] visited={cnt} pos=({x:.1f},{y:.1f})", flush=True)
                last_count = cnt

            # If stuck (not expanding visited set), do a big heading change.
            if now - last_new > args.stuck_seconds:
                print("[ExploreOpen] STUCK: no new cells, doing recovery spin", flush=True)
                # big spin + nudge
                send_for(sdk, 0.0, 0.0, args.turn_rate, 3.5)
                stop_brief(sdk, 0.3)
                send_for(sdk, args.vx, 0.0, 0.0, 2.0)
                stop_brief(sdk, 0.3)
                last_new = now
                continue

            # Main pattern: long forward + alternating turns.
            send_for(sdk, args.vx, 0.0, 0.0, args.forward)
            stop_brief(sdk, 0.15)

            # Alternate left/right sweeps; every few sweeps, do a larger arc.
            side = +1.0 if (sweep % 2 == 0) else -1.0
            turn_dur = args.turn if (sweep % 5 != 4) else (args.turn * 2.2)
            send_for(sdk, 0.0, 0.0, side * args.turn_rate, turn_dur)
            stop_brief(sdk, 0.15)

            sweep += 1

    except KeyboardInterrupt:
        print("[ExploreOpen] interrupted")
    finally:
        try:
            sdk.stop()
            time.sleep(0.2)
        finally:
            sdk.disconnect()


if __name__ == "__main__":
    main()
