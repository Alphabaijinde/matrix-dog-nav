"""
Autonomous exploration for matrix-dog-nav.

Inspired by dimos frontier_exploration/wavefront_frontier_goal_selector.py.

Strategy:
  - 0.5m grid tracks visited cells (coverage map)
  - LiDAR sectors drive obstacle avoidance
  - Frontier bias: prefer turning toward sides with more unvisited cells
  - Depth center supplements LiDAR for close frontal obstacles
  - SpatialMemory records any objects seen during exploration (optional VLM)

State machine:
  FORWARD  → move, record cells
  TURN     → obstacle ahead; choose best side (clearance + frontier score)
  RECOVER  → cornered; back up then turn
  DONE     → timeout or stuck

Usage:
  python scripts/explore.py [--duration 900] [--vlm]
"""

import argparse
import json
import math
import sys
import time
from enum import Enum, auto
from pathlib import Path
from typing import Optional

import numpy as np
import rclpy
import yaml
from nav_msgs.msg import Odometry
from rclpy.node import Node

# ── project paths ────────────────────────────────────────────────────────────
SCRIPT_DIR = Path(__file__).parent
PROJECT_ROOT = SCRIPT_DIR.parent
CONFIG_PATH = PROJECT_ROOT / "config" / "config.yaml"
DATA_DIR = PROJECT_ROOT / "data"

sys.path.insert(0, str(SCRIPT_DIR))

from depth_reader import DepthSubscriber, center_depth, DEPTH_MIN, DEPTH_MAX
from dog_controller import DogController
from lidar_reader import LidarSubscriber, SectorDistances
from rgb_reader import RgbSubscriber
from spatial_memory import PoseTracker, SpatialMemory
from stair_climb_local_vision import stair_sig
from stuck_detector import StuckDetector, StuckLevel
from occupancy_grid import OccupancyGrid, world_to_cell

# ── tuning parameters ────────────────────────────────────────────────────────

# Obstacle thresholds (metres)
# Aggressive profile: turn later (smaller thresholds) to keep forward momentum.
OBS_FRONT = 0.55      # start turning
OBS_SIDE  = 0.40      # side too close
COR_FRONT = 0.34      # cornered (front)
COR_SIDE  = 0.30      # cornered (both sides)

# Forward speeds (m/s) based on minimum clearance
# Aggressive profile: faster cruise.
VX_FAST   = 0.45      # clearance > 2.0 m
VX_MED    = 0.35      # clearance 1.2~2.0 m
VX_SLOW   = 0.25      # clearance < 1.2 m

# Step durations (seconds)
# Aggressive profile: longer forward bursts for faster coverage.
STEP_FAST = 3.8
STEP_MED  = 3.0
STEP_SLOW = 2.0
TURN_DUR  = 1.2       # turn step duration
RECOVER_BACK_DUR  = 2.2
RECOVER_TURN_DUR  = 1.6

# Coverage grid
CELL_SIZE = 0.5       # metres per cell

# Frontier scoring
FRONTIER_RADIUS = 3   # cells: how far to look for unvisited cells per direction

# Stuck detection
STUCK_TIMEOUT = 4 * 60   # seconds without new cell → give up
STAIR_CONFIRM_FRAMES = 6
STAIR_MIN_AREA = 0.012

# Cliff / stair-edge guard (depth-based)
# If the bottom-left or bottom-right region has mostly "no return" or very-far
# depth, we may be near a drop (e.g., stair side) → turn away.
CLIFF_FAR_M = 6.0
CLIFF_MIN_VALID_RATIO = 0.10
CLIFF_CONFIRM_FRAMES = 2

# When cliff risk is detected, mark a local "danger" buffer in reachability map
# so reachable coverage ignores areas that are unsafe (e.g., stair edges).
DANGER_RADIUS_CELLS = 2

# Stair/ledge push detection (commanded forward but not moving)
PUSH_MIN_CMD_VX = 0.18
PUSH_MAX_ACTUAL_VX = 0.04
PUSH_CONFIRM_SEC = 2.0

# Bridge/stair traversal (cautious)
TRAVERSAL_CHECK_INTERVAL = 2.0  # seconds between stair-sig checks
TRAVERSAL_MIN_AREA = 0.010
TRAVERSAL_MAX_CX_ERR = 0.30
TRAVERSAL_ALIGN_YAW_GAIN = 0.9
TRAVERSAL_ALIGN_YAW_MAX = 0.35
TRAVERSAL_VX = 0.14
TRAVERSAL_SEC = 5.0


# ── coverage grid ─────────────────────────────────────────────────────────────

class CoverageGrid:
    """0.5m resolution visited-cell tracker."""

    def __init__(self, cell_size: float = CELL_SIZE):
        self.cell_size = cell_size
        self._visited: set[tuple[int, int]] = set()

    def _to_cell(self, x: float, y: float) -> tuple[int, int]:
        return (int(math.floor(x / self.cell_size)),
                int(math.floor(y / self.cell_size)))

    def mark(self, x: float, y: float) -> bool:
        """Mark cell as visited. Returns True if this is a new cell."""
        cell = self._to_cell(x, y)
        if cell in self._visited:
            return False
        self._visited.add(cell)
        return True

    def count(self) -> int:
        return len(self._visited)

    def frontier_score(
        self, x: float, y: float, heading_deg: float, side: str
    ) -> int:
        """
        Count unvisited cells in a cone ahead-and-to-the-given-side.
        Higher score = more unexplored territory that way.
        """
        cx, cy = self._to_cell(x, y)
        # Cone angles relative to world
        if side == "left":
            base_angle = heading_deg + 60
        elif side == "right":
            base_angle = heading_deg - 60
        else:
            base_angle = heading_deg

        score = 0
        for dr in range(1, FRONTIER_RADIUS + 1):
            for da in (-30, 0, 30):
                angle_rad = math.radians(base_angle + da)
                nx = cx + int(round(dr * math.cos(angle_rad)))
                ny = cy + int(round(dr * math.sin(angle_rad)))
                if (nx, ny) not in self._visited:
                    score += 1
        return score

    def to_dict(self) -> dict:
        return {
            "cell_size": self.cell_size,
            "visited_count": len(self._visited),
            "cells": [list(c) for c in self._visited],
        }


# ── ROS2 sensor node ──────────────────────────────────────────────────────────

class SensorNode(Node):
    """Aggregates odom, lidar, depth into thread-safe state."""

    def __init__(self):
        super().__init__("explorer")

        self._x: float = 0.0
        self._y: float = 0.0
        self._yaw: float = 0.0
        self._actual_vx: float = 0.0
        self._distances: Optional[SectorDistances] = None
        self._depth_frame: Optional[np.ndarray] = None

        self._odom_sub = self.create_subscription(
            Odometry, "/odom/mujoco_odom", self._odom_cb, 10
        )
        # Delegate lidar/depth/rgb to their own subscriber nodes
        self._lidar_node = LidarSubscriber()
        self._depth_node = DepthSubscriber()
        self._rgb_node = RgbSubscriber()

    def _odom_cb(self, msg: Odometry) -> None:
        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._x = pos.x
        self._y = pos.y
        # yaw from quaternion
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self._yaw = math.atan2(siny_cosp, cosy_cosp)
        self._actual_vx = msg.twist.twist.linear.x

    def get_pose(self) -> tuple[float, float, float]:
        return self._x, self._y, self._yaw

    def get_actual_vx(self) -> float:
        return self._actual_vx

    def get_distances(self) -> Optional[SectorDistances]:
        return self._lidar_node.get_distances()

    def get_lidar_points_xy(self) -> Optional[list[tuple[float, float]]]:
        return self._lidar_node.get_points_xy()

    def get_depth_frame(self) -> Optional[np.ndarray]:
        return self._depth_node.get_frame()

    def get_rgb_frame(self) -> Optional[np.ndarray]:
        return self._rgb_node.get_frame()


# ── state machine ─────────────────────────────────────────────────────────────

class State(Enum):
    FORWARD  = auto()
    TURN     = auto()
    RECOVER  = auto()
    DONE     = auto()


def _region_depth(frame, y0, y1, x0, x1):
    roi = frame[y0:y1, x0:x1]
    valid = roi[(roi > DEPTH_MIN) & (roi <= DEPTH_MAX) & np.isfinite(roi)]
    if valid.size == 0:
        return float('inf'), 0.0
    return float(np.median(valid)), float(valid.size / roi.size)


def cliff_risk(depth_frame: Optional[np.ndarray]) -> tuple[bool, bool]:
    """Return (left_risk, right_risk) based on bottom-image depth."""
    if depth_frame is None:
        return False, False
    h, w = depth_frame.shape
    # Bottom band is most relevant for foot placement / ledges
    y0, y1 = int(h * 0.65), int(h * 0.95)
    # Use outer quarters to detect side drops
    l_med, l_ratio = _region_depth(depth_frame, y0, y1, int(w*0.00), int(w*0.25))
    r_med, r_ratio = _region_depth(depth_frame, y0, y1, int(w*0.75), int(w*1.00))
    left_risk = (l_ratio < CLIFF_MIN_VALID_RATIO) or (l_med >= CLIFF_FAR_M)
    right_risk = (r_ratio < CLIFF_MIN_VALID_RATIO) or (r_med >= CLIFF_FAR_M)
    return left_risk, right_risk


def choose_turn_direction(
    dists: SectorDistances,
    x: float,
    y: float,
    yaw_deg: float,
    grid: CoverageGrid,
) -> tuple[str, float]:
    """
    Pick turn direction and yaw_rate.

    Priority:
      1. Force away from very-close side obstacle
      2. Frontier score (more unexplored = preferred)
      3. Simple clearance (more space = preferred)

    Returns (side, yaw_rate).
    """
    left_clear  = dists.left  if dists.left  != float("inf") else 10.0
    right_clear = dists.right if dists.right != float("inf") else 10.0

    # Force: if one side is dangerously close, turn away from it
    if left_clear < COR_SIDE and right_clear >= COR_SIDE:
        return "right", -0.45
    if right_clear < COR_SIDE and left_clear >= COR_SIDE:
        return "left", +0.45

    # Frontier score
    left_score  = grid.frontier_score(x, y, yaw_deg, "left")
    right_score = grid.frontier_score(x, y, yaw_deg, "right")

    # Combined score: frontier weight + clearance bonus
    left_total  = left_score  * 2 + left_clear
    right_total = right_score * 2 + right_clear

    if left_total >= right_total:
        return "left", +0.45
    else:
        return "right", -0.45


def forward_params(dists: SectorDistances, stride_scale: float = 1.0) -> tuple[float, float]:
    """Return (vx, step_duration) based on minimum lateral clearance."""
    min_clear = min(
        dists.front if dists.front != float("inf") else 10.0,
        dists.left  if dists.left  != float("inf") else 10.0,
        dists.right if dists.right != float("inf") else 10.0,
    )
    if min_clear > 2.0:
        return VX_FAST * stride_scale, STEP_FAST * stride_scale
    elif min_clear > 1.2:
        return VX_MED * stride_scale, STEP_MED * stride_scale
    else:
        return VX_SLOW * stride_scale, STEP_SLOW * stride_scale


# ── main ──────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="Autonomous exploration")
    parser.add_argument(
        "--duration", type=int, default=25 * 60,
        help="Max exploration time in seconds (default: 1500)"
    )
    parser.add_argument(
        "--vlm", action="store_true",
        help="Enable periodic VLM object detection during exploration"
    )
    parser.add_argument(
        "--keepalive", action="store_true",
        help=(
            "Keep the process alive after exploration ends to maintain dog SDK keepalive. "
            "NOTE: exploration will be finished; ROS nodes will be destroyed and ROS will be shutdown."
        ),
    )
    parser.add_argument(
        "--keepalive_interval", type=float, default=30.0,
        help="In keepalive mode, print status every N seconds (default: 30)."
    )
    parser.add_argument(
        "--find_stairs", action="store_true",
        help="Stop exploration early once stairs are detected reliably."
    )
    parser.add_argument(
        "--traverse_stairs", action="store_true",
        help=(
            "When stairs/bridge-like pattern is detected, attempt a cautious traversal "
            "(align + slow forward) and then continue exploring."
        ),
    )
    parser.add_argument(
        "--stride_scale", type=float, default=1.25,
        help="Scale forward step speed/duration during exploration (default: 1.25)."
    )
    args = parser.parse_args()

    with open(CONFIG_PATH) as f:
        cfg = yaml.safe_load(f)

    dog = DogController(CONFIG_PATH)
    grid = CoverageGrid()
    occ = OccupancyGrid(cell_size=CELL_SIZE)
    start_cell: tuple[int, int] | None = None

    tracker = PoseTracker()
    memory = SpatialMemory(persist_path=str(DATA_DIR / "spatial_memory.json"))
    stuck = StuckDetector()

    # Optional VLM (semantic memory)
    vision = None
    if args.vlm:
        try:
            from vision_analyzer import VisionAnalyzer
            vision = VisionAnalyzer(CONFIG_PATH)
            print("[VLM] Enabled — will scan for objects every 30s")
        except Exception as e:
            vision = None
            print(f"[VLM] Disabled ({e})")

    if args.find_stairs:
        print("[Explore] Stair finder enabled")
    if args.traverse_stairs:
        print("[Explore] Stair/bridge traversal enabled")

    if not rclpy.ok():
        rclpy.init()
    sensors = SensorNode()

    def spin_sensors(timeout: float = 0.05) -> None:
        rclpy.spin_once(sensors, timeout_sec=timeout)
        rclpy.spin_once(sensors._lidar_node, timeout_sec=timeout)
        rclpy.spin_once(sensors._depth_node, timeout_sec=timeout)
        rclpy.spin_once(sensors._rgb_node, timeout_sec=timeout)

    def send_vel(vx: float, yaw_rate: float) -> None:
        dog._send({"type": "velocity", "vx": float(vx), "vy": 0.0,
                   "yaw_rate": float(yaw_rate)})
        tracker.update(vx, 0.0, yaw_rate)
        stuck.notify_cmd(vx, 0.0, yaw_rate)

    def stop() -> None:
        send_vel(0.0, 0.0)

    # ── startup ───────────────────────────────────────────────────────────────
    print("Standing up...")
    dog.connect_and_stand()

    # Wait for robot to physically stand — poll status until v_world settles
    # or fall back to a generous fixed wait.
    print("Waiting for robot to stand...")
    stand_deadline = time.monotonic() + 6.0
    while time.monotonic() < stand_deadline:
        spin_sensors(0.1)
        state_msg = dog.latest_state()
        if state_msg and state_msg.get("stand_state") == 1:
            print("  Robot standing confirmed via state.")
            break
    else:
        # No explicit stand_state — just wait for LiDAR to show real distances
        print("  No stand_state feedback — waiting 4s for robot to settle...")
        settle_deadline = time.monotonic() + 4.0
        while time.monotonic() < settle_deadline:
            spin_sensors(0.1)

    print("Waiting for sensors...")
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        spin_sensors(0.1)
        d = sensors.get_distances()
        if d is not None:
            # NOTE: Some sim scenes report very-close LiDAR returns (~0.25–0.35m)
            # even when the robot is standing and able to move. The previous
            # >0.5m clearance gate caused false startup failures.
            break
    else:
        print("ERROR: LiDAR not available")
        rclpy.shutdown(); return

    print(f"Starting exploration (max {args.duration}s, cell={CELL_SIZE}m)")
    print(memory.summary())

    state = State.FORWARD
    start_time = time.monotonic()
    last_new_cell_time = start_time
    last_vlm_time = start_time

    # Fast "not making progress" detection: if we keep commanding forward but
    # the visited cell count doesn't change for too long, assume we are pushing
    # into an obstacle (e.g. stair riser) and trigger recovery.
    last_cells = grid.count()
    last_cell_change_time = start_time
    vlm_interval = 30.0  # seconds between VLM scans
    stair_seen_frames = 0
    stair_detection = None

    cliff_left_frames = 0
    cliff_right_frames = 0

    # Odom/cell debug printing
    last_odom_print_t = 0.0
    last_odom_cell = None

    # Recover oscillation control
    recover_streak = 0
    last_recover_time = 0.0
    last_recover_dir = None  # "left"|"right"|None
    last_recover_cell = None

    # Push detection: forward commands that don't result in motion
    push_start_time = None

    # Traversal loop control
    last_traversal_check_t = 0.0

    try:
        while state != State.DONE:
            spin_sensors()

            elapsed = time.monotonic() - start_time
            if elapsed >= args.duration:
                print(f"[Explore] Time limit reached ({elapsed:.0f}s)")
                state = State.DONE
                break

            if time.monotonic() - last_new_cell_time > STUCK_TIMEOUT:
                print("[Explore] Stuck — no new cells in 4 min")
                state = State.DONE
                break

            # Additional faster progress guard: if the map cell count is frozen
            # for >20s, do a recover instead of blindly pushing forward.
            cur_cells = grid.count()
            if cur_cells != last_cells:
                last_cells = cur_cells
                last_cell_change_time = time.monotonic()
            elif time.monotonic() - last_cell_change_time > 20.0:
                print(f"[Explore] No new cells for {(time.monotonic()-last_cell_change_time):.0f}s → RECOVER")
                last_cell_change_time = time.monotonic()
                state = State.RECOVER
                continue

            dists = sensors.get_distances()
            if dists is None:
                time.sleep(0.1)
                continue

            stuck.update_actual(sensors.get_actual_vx())
            stuck_level = stuck.check()
            if stuck_level >= StuckLevel.MODERATE:
                dur = stuck.stuck_duration()
                print(f"[Explore] Stuck {stuck_level.name} ({dur:.1f}s) → RECOVER")
                stuck.reset()
                state = State.RECOVER
                continue
            elif stuck_level == StuckLevel.MINOR:
                # Small yaw nudge to break contact, then continue
                dur = stuck.stuck_duration()
                print(f"[Explore] Stuck MINOR ({dur:.1f}s) — nudging")
                send_vel(0.0, 0.30)
                time.sleep(0.4)
                send_vel(0.0, 0.0)
                stuck.reset()

            x, y, yaw = sensors.get_pose()
            yaw_deg = math.degrees(yaw)

            # Sync pose tracker to odom so SpatialMemory coordinates remain consistent
            # even if other scripts also moved the robot.
            tracker.set_pose(x, y, yaw)

            # Initialize start cell for reachable-coverage metrics.
            if start_cell is None:
                start_cell = world_to_cell(x, y, CELL_SIZE)

            # Update occupancy/free-space estimate from LiDAR points.
            pts = sensors.get_lidar_points_xy()
            if pts is not None:
                occ.observe_lidar_points(
                    robot_x=x,
                    robot_y=y,
                    robot_yaw=yaw,
                    points_xy=pts,
                    r_max=10.0,
                    occ_padding_m=0.10,
                )

            # Debug: print odom→cell mapping periodically and on cell change
            cur_cell = grid._to_cell(x, y)
            now_t = time.monotonic()
            if (cur_cell != last_odom_cell) or (now_t - last_odom_print_t >= 2.0):
                last_odom_cell = cur_cell
                last_odom_print_t = now_t
                print(
                    f"[Odom] x={x:.2f} y={y:.2f} yaw={yaw_deg:.0f}deg "
                    f"cell=({cur_cell[0]},{cur_cell[1]}) actual_vx={sensors.get_actual_vx():.2f}"
                )
            front = dists.front if dists.front != float("inf") else 10.0
            left  = dists.left  if dists.left  != float("inf") else 10.0
            right = dists.right if dists.right != float("inf") else 10.0

            # Supplement front reading with depth center + cliff guard
            depth_frame = sensors.get_depth_frame()
            if depth_frame is not None:
                cd = center_depth(depth_frame)
                front = min(front, cd)

            left_cliff, right_cliff = cliff_risk(depth_frame)
            cliff_left_frames = (cliff_left_frames + 1) if left_cliff else max(0, cliff_left_frames - 1)
            cliff_right_frames = (cliff_right_frames + 1) if right_cliff else max(0, cliff_right_frames - 1)

            # Stair/bridge traversal check (uses RGB+depth signature).
            # In this map, "stairs" may actually indicate a bridge on flat ground.
            if args.traverse_stairs and (time.monotonic() - last_traversal_check_t >= TRAVERSAL_CHECK_INTERVAL):
                last_traversal_check_t = time.monotonic()
                rgb_frame = sensors.get_rgb_frame()
                if rgb_frame is not None:
                    sig = stair_sig(rgb_frame, depth_frame)
                    if sig is not None:
                        area, cx = sig
                        cx_err = float(cx) - 0.5
                        if area >= TRAVERSAL_MIN_AREA and abs(cx_err) <= TRAVERSAL_MAX_CX_ERR:
                            print(f"[Explore] BRIDGE/STAIR SIGNATURE area={area:.3f} cx={cx:.2f} → traverse")
                            # Align by yaw then go slow forward for a short window.
                            align_deadline = time.monotonic() + 2.5
                            while time.monotonic() < align_deadline:
                                rgb2 = sensors.get_rgb_frame()
                                depth2 = sensors.get_depth_frame()
                                if rgb2 is None:
                                    break
                                sig2 = stair_sig(rgb2, depth2)
                                if sig2 is None:
                                    break
                                _, cx2 = sig2
                                yaw_rate = _clamp((float(cx2) - 0.5) * TRAVERSAL_ALIGN_YAW_GAIN, -TRAVERSAL_ALIGN_YAW_MAX, TRAVERSAL_ALIGN_YAW_MAX)
                                send_vel(0.0, yaw_rate)
                                time.sleep(0.12)
                                spin_sensors(0.03)

                            trav_deadline = time.monotonic() + TRAVERSAL_SEC
                            while time.monotonic() < trav_deadline:
                                # During traversal we intentionally do not trigger cliff-avoid turns.
                                send_vel(TRAVERSAL_VX, 0.0)
                                time.sleep(0.15)
                                spin_sensors(0.05)
                            stop()

            # If we might be at a side drop (stair edge), turn away immediately.
            if (cliff_left_frames >= CLIFF_CONFIRM_FRAMES) or (cliff_right_frames >= CLIFF_CONFIRM_FRAMES):
                side = "right" if cliff_left_frames >= CLIFF_CONFIRM_FRAMES else "left"
                print(f"[Explore] CLIFF RISK on {('left' if side=='right' else 'right')} → TURN {side}")

                # Mark local danger buffer so reachability/coverage ignores unsafe cliff edges.
                cx, cy = world_to_cell(x, y, CELL_SIZE)
                occ.mark_danger_disc(cx, cy, radius_cells=DANGER_RADIUS_CELLS)

                state = State.TURN
                # Bias the turn decision by making the risky side look "too close"
                if side == "right":
                    left = min(left, OBS_SIDE * 0.5)
                else:
                    right = min(right, OBS_SIDE * 0.5)

            rgb_frame = None
            if args.find_stairs:
                rgb_frame = sensors.get_rgb_frame()

                if rgb_frame is not None:
                    stair = stair_sig(rgb_frame, depth_frame)
                    if stair is not None:
                        area, cx = stair
                        if area >= STAIR_MIN_AREA:
                            stair_seen_frames += 1
                            if stair_seen_frames >= STAIR_CONFIRM_FRAMES:
                                stair_detection = {
                                    "label": "stairs",
                                    "area": round(float(area), 4),
                                    "cx": round(float(cx), 4),
                                    "pose": [round(x, 3), round(y, 3), round(yaw_deg, 2)],
                                    "elapsed_sec": round(elapsed, 1),
                                }
                                memory.record_sighting(
                                    label="stairs",
                                    bbox_center_x=float(cx) * rgb_frame.shape[1],
                                    image_width=rgb_frame.shape[1],
                                    bbox_area_ratio=float(area),
                                    pose_tracker=tracker,
                                    distance_m=None,
                                )
                                print(
                                    f"[Explore] STAIRS DETECTED area={area:.3f} cx={cx:.2f} "
                                    f"pose=({x:.1f},{y:.1f},{yaw_deg:.0f}deg)"
                                )
                                state = State.DONE
                                break
                        else:
                            stair_seen_frames = max(0, stair_seen_frames - 1)
                    else:
                        stair_seen_frames = max(0, stair_seen_frames - 1)

            # ── FORWARD ───────────────────────────────────────────────────────
            if state == State.FORWARD:
                # Corner check → RECOVER
                if front < COR_FRONT or (left < COR_SIDE and right < COR_SIDE):
                    print(f"[Explore] Cornered! front={front:.2f} L={left:.2f} R={right:.2f}")
                    state = State.RECOVER
                    continue

                # Detect "pushing" (e.g., stair riser): commanded forward previously,
                # but odom vx stays near zero for a while.
                actual_vx = sensors.get_actual_vx()
                if push_start_time is not None:
                    if abs(actual_vx) <= PUSH_MAX_ACTUAL_VX:
                        if (time.monotonic() - push_start_time) >= PUSH_CONFIRM_SEC:
                            print(
                                f"[Explore] PUSH DETECTED cmd_vx>={PUSH_MIN_CMD_VX:.2f} "
                                f"but actual_vx={actual_vx:.2f} for {PUSH_CONFIRM_SEC:.1f}s → RECOVER"
                            )
                            push_start_time = None
                            state = State.RECOVER
                            continue
                    else:
                        push_start_time = None

                # Obstacle ahead → TURN
                if front < OBS_FRONT or left < OBS_SIDE or right < OBS_SIDE:
                    state = State.TURN
                    continue

                # Move forward
                vx, step_dur = forward_params(dists, stride_scale=args.stride_scale)
                print(
                    f"[Explore] FWD vx={vx:.2f} dur={step_dur:.1f}s | "
                    f"cells={grid.count()} front={front:.2f} L={left:.2f} R={right:.2f}"
                )

                # Arm push detector if we intend to go forward meaningfully.
                if vx >= PUSH_MIN_CMD_VX:
                    push_start_time = time.monotonic()
                else:
                    push_start_time = None
                step_end = time.monotonic() + step_dur
                while time.monotonic() < step_end:
                    send_vel(vx, 0.0)
                    time.sleep(0.15)
                    spin_sensors(0.05)

                    # Early abort: pushing (cmd forward but odom says no)
                    if push_start_time is not None and abs(sensors.get_actual_vx()) <= PUSH_MAX_ACTUAL_VX:
                        if (time.monotonic() - push_start_time) >= PUSH_CONFIRM_SEC:
                            print(
                                f"[Explore] PUSH DETECTED mid-step actual_vx={sensors.get_actual_vx():.2f} "
                                f"for {PUSH_CONFIRM_SEC:.1f}s → abort step"
                            )
                            break

                    # Re-check obstacles mid-step
                    dists2 = sensors.get_distances()
                    if dists2:
                        f2 = dists2.front if dists2.front != float("inf") else 10.0
                        df = sensors.get_depth_frame()
                        if df is not None:
                            f2 = min(f2, center_depth(df))
                        if (f2 < OBS_FRONT or
                                (dists2.left  != float("inf") and dists2.left  < OBS_SIDE) or
                                (dists2.right != float("inf") and dists2.right < OBS_SIDE)):
                            break

                stop()
                time.sleep(0.1)
                push_start_time = None

                # Update grid and tracker
                x2, y2, yaw2 = sensors.get_pose()
                is_new = grid.mark(x2, y2)
                if is_new:
                    last_new_cell_time = time.monotonic()

                # Optional VLM scan
                if args.vlm and vision and camera:
                    if time.monotonic() - last_vlm_time >= vlm_interval:
                        _vlm_scan(camera, vision, memory, tracker, x2, y2)
                        last_vlm_time = time.monotonic()

            # ── TURN ──────────────────────────────────────────────────────────
            elif state == State.TURN:
                dists_now = sensors.get_distances() or dists
                side, yaw_rate = choose_turn_direction(
                    dists_now, x, y, yaw_deg, grid
                )
                print(f"[Explore] TURN {side} (yaw_rate={yaw_rate:+.2f})")

                turn_end = time.monotonic() + TURN_DUR
                while time.monotonic() < turn_end:
                    send_vel(0.0, yaw_rate)
                    time.sleep(0.1)
                    spin_sensors(0.05)

                stop()
                time.sleep(0.15)
                stuck.reset()
                state = State.FORWARD

            # ── RECOVER ───────────────────────────────────────────────────────
            elif state == State.RECOVER:
                now = time.monotonic()
                cur_cell = grid._to_cell(x, y)

                # Detect oscillation: multiple recovers within a short time, often same cell.
                same_cell = (last_recover_cell == cur_cell)
                if (now - last_recover_time) < 12.0 and same_cell:
                    recover_streak += 1
                else:
                    recover_streak = max(0, recover_streak - 1)

                last_recover_time = now
                last_recover_cell = cur_cell

                # Back up more aggressively if we're stuck oscillating.
                back_dur = RECOVER_BACK_DUR * (1.0 + 0.6 * min(3, recover_streak))
                back_vx = -0.18 - 0.04 * min(3, recover_streak)
                print(f"[Explore] RECOVER — backing up (streak={recover_streak}, dur={back_dur:.1f})")

                back_end = time.monotonic() + back_dur
                while time.monotonic() < back_end:
                    send_vel(back_vx, 0.0)
                    time.sleep(0.1)
                    spin_sensors(0.05)
                stop()
                time.sleep(0.2)

                # Turn toward the clearer side; if oscillating, force a bigger turn and flip
                # direction if we keep picking the same side.
                dists_now = sensors.get_distances() or dists
                left2  = dists_now.left  if dists_now.left  != float("inf") else 10.0
                right2 = dists_now.right if dists_now.right != float("inf") else 10.0
                side = "left" if left2 >= right2 else "right"

                if recover_streak >= 2 and last_recover_dir == side:
                    side = "right" if side == "left" else "left"

                yaw_rate = +0.55 if side == "left" else -0.55
                turn_dur = RECOVER_TURN_DUR * (1.0 + 0.7 * min(3, recover_streak))
                print(f"[Explore] RECOVER — turning ({side}, streak={recover_streak}, dur={turn_dur:.1f})")
                last_recover_dir = side

                trn_end = time.monotonic() + turn_dur
                while time.monotonic() < trn_end:
                    send_vel(0.0, yaw_rate)
                    time.sleep(0.1)
                    spin_sensors(0.05)

                stop()
                time.sleep(0.15)
                stuck.reset()
                state = State.FORWARD

    except KeyboardInterrupt:
        print("\n[Explore] Interrupted")
    finally:
        stop()
        _save_results(grid, occ, start_cell, memory, time.monotonic() - start_time)
        if stair_detection is not None:
            (DATA_DIR / "stair_detection.json").write_text(
                json.dumps(stair_detection, indent=2)
            )
        sensors.destroy_node()
        sensors._lidar_node.destroy_node()
        sensors._depth_node.destroy_node()
        sensors._rgb_node.destroy_node()
        rclpy.shutdown()

        # rgb is handled by SensorNode spinner; no extra shutdown needed

        if not args.keepalive:
            # Default behavior: exit cleanly to avoid misleading observers.
            print("[Explore] DONE — exiting (no keepalive).")
            dog.disconnect()
            return

        # Optional keepalive: make it explicit + observable that exploration is finished.
        print(
            "[Explore] KEEPALIVE MODE — exploration finished; ROS is shutdown; "
            "NO ROS subscriptions are active. Ctrl+C to disconnect and exit."
        )
        try:
            last_print = 0.0
            while True:
                now = time.monotonic()
                if now - last_print >= max(1.0, float(args.keepalive_interval)):
                    last_print = now
                    state_msg = dog.latest_state()
                    stand_state = None
                    if isinstance(state_msg, dict):
                        stand_state = state_msg.get("stand_state")
                    print(
                        f"[Explore][KEEPALIVE] status=IDLE stand_state={stand_state} "
                        f"(not exploring; ROS down; duration={args.duration}s)"
                    )
                time.sleep(1.0)
        except KeyboardInterrupt:
            dog.disconnect()


# ── helpers ───────────────────────────────────────────────────────────────────

def _vlm_scan(camera, vision, memory, tracker, x: float, y: float) -> None:
    """Capture frame, ask VLM for notable objects, record in memory."""
    frame = camera.get_frame()
    if frame is None:
        return


def _clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else hi if v > hi else v

    h, w, _ = frame.shape
    # Ask Claude to identify any notable objects
    prompt = "List any notable objects or landmarks you see (furniture, doors, stairs, signs). For each, return JSON: {\"objects\": [{\"label\": \"...\", \"box\": [x_min, y_min, x_max, y_max]}]}"

    import base64, cv2, json as _json
    _, buf = cv2.imencode(".jpg", frame)
    b64 = base64.b64encode(buf).decode()

    try:
        resp = vision.client.messages.create(
            model=vision.model,
            max_tokens=300,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": b64}},
                    {"type": "text", "text": prompt},
                ],
            }],
        )
        text = resp.content[0].text.strip()
        if text.startswith("```"):
            text = text.split("```")[1]
            if text.startswith("json"):
                text = text[4:]
        data = _json.loads(text)
        for obj in data.get("objects", []):
            label = obj.get("label", "")
            box = obj.get("box", [])
            if label and len(box) == 4:
                cx = ((box[0] + box[2]) / 2.0) * w
                area = (box[2] - box[0]) * (box[3] - box[1])
                memory.record_sighting(label, cx, w, area, tracker)
                print(f"[VLM] Saw '{label}' at ({x:.1f}, {y:.1f})")
    except Exception as e:
        print(f"[VLM] Scan error: {e}")


def _save_results(
    grid: CoverageGrid,
    occ: OccupancyGrid,
    start_cell: tuple[int, int] | None,
    memory: SpatialMemory,
    elapsed: float,
) -> None:
    DATA_DIR.mkdir(exist_ok=True)

    # Save visited coverage
    coverage_path = DATA_DIR / "coverage_map.json"
    data = grid.to_dict()
    data["elapsed_sec"] = round(elapsed, 1)
    data["area_m2"] = round(grid.count() * CELL_SIZE ** 2, 1)
    coverage_path.write_text(json.dumps(data, indent=2))

    # Save lightweight reachability map + metrics
    reach_path = DATA_DIR / "reachability_map.json"
    reach_data = occ.to_dict()
    reach_data["elapsed_sec"] = round(elapsed, 1)
    if start_cell is not None:
        metrics = occ.reachable_coverage(start_cell=start_cell, visited=set(grid._visited))
        reach_data["start_cell"] = list(start_cell)
        reach_data["reachable_free"] = metrics.reachable_free
        reach_data["visited_reachable"] = metrics.visited_reachable
        reach_data["reachable_coverage"] = round(metrics.coverage, 4)
    reach_path.write_text(json.dumps(reach_data, indent=2))

    memory.save()

    print(f"\n[Explore] Done!")
    print(f"  Elapsed:   {elapsed:.0f}s")
    print(f"  Cells:     {grid.count()} ({data['area_m2']} m²)")
    if start_cell is not None:
        print(
            f"  Reachable coverage: {reach_data.get('reachable_coverage', 0.0):.3f} "
            f"({reach_data.get('visited_reachable', 0)}/{reach_data.get('reachable_free', 0)})"
        )
    print(f"  Coverage:  {coverage_path}")
    print(f"  Reach:     {reach_path}")
    print(memory.summary())


if __name__ == "__main__":
    main()
