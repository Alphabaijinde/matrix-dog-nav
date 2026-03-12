"""Local-vision stair climber.

- Subscribes to ROS2 compressed camera topic and depth topic.
- P1-2: uses depth gradient to detect step edges (robust to lighting).
- Falls back to brightness heuristic when depth is unavailable.
- Controls the dog via DogController UDP JSON (through dog_sdk_server).
"""

import sys
import time
import json
from pathlib import Path
from datetime import datetime, timezone

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage
from nav_msgs.msg import Odometry

sys.path.insert(0, str(Path(__file__).parent))
from depth_reader import DepthSubscriber
from dog_controller import DogController
from lidar_reader import LidarSubscriber
from spatial_memory import SpatialMemory, PoseTracker

# Depth gradient threshold: vertical depth change > this → step edge (metres)
STEP_GRAD_THRESH = 0.12   # 12 cm height difference per pixel row
# ROI: lower portion of image where stairs appear
ROI_TOP_FRAC  = 0.40
ROI_LEFT_FRAC = 0.0
ROI_RIGHT_FRAC = 1.0      # use full width for depth (stairs can be anywhere)

# Startup alignment before committing to the climb loop.
ALIGN_OFFSET_THRESH = 0.08   # tighter than before — use vy for precision
ALIGN_CONFIRM_FRAMES = 4
SEARCH_YAW = 0.22
ALIGN_YAW_GAIN = 0.6         # gentler yaw; vy does the heavy lateral work
ALIGN_YAW_MAX = 0.28
LATERAL_GAIN = 0.35          # vy = -lateral_error * LATERAL_GAIN
LATERAL_MAX = 0.18           # m/s max lateral speed during alignment
MIN_STAIR_WIDTH_FRAC = 0.25  # stairs must span ≥25% of image width to be valid
CLIMB_GATE_OFFSET = 0.15     # tighter gate with vy available
CLIMB_GATE_CLOSE_OFFSET = 0.10
SIDE_PASS_OFFSET = 0.22
SIDE_PASS_LIMIT = 12
LOST_AFTER_CLOSE_LIMIT = 10
ATTEMPT_LOG_PATH = Path(__file__).parent.parent / "data" / "stair_attempts.jsonl"


class ImgSub(Node):
    def __init__(self, topic: str):
        super().__init__("stair_climb_local_vision")
        self.frame = None
        self.sub = self.create_subscription(CompressedImage, topic, self.cb, 10)

        # Odom (world pose)
        self._x = 0.0
        self._y = 0.0
        self._yaw = 0.0
        self._have_odom = False
        self._odom_sub = self.create_subscription(Odometry, "/odom/mujoco_odom", self.odom_cb, 10)

    def cb(self, msg: CompressedImage):
        arr = np.frombuffer(msg.data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        self.frame = img

    def odom_cb(self, msg: Odometry):
        pos = msg.pose.pose.position
        q = msg.pose.pose.orientation
        self._x = float(pos.x)
        self._y = float(pos.y)
        # yaw from quaternion
        siny_cosp = 2.0 * (q.w * q.z + q.x * q.y)
        cosy_cosp = 1.0 - 2.0 * (q.y * q.y + q.z * q.z)
        self._yaw = float(np.arctan2(siny_cosp, cosy_cosp))
        self._have_odom = True

    def have_odom(self) -> bool:
        return bool(self._have_odom)

    def get_pose(self) -> tuple[float, float, float]:
        return self._x, self._y, self._yaw


def stair_sig_depth(depth_frame: np.ndarray):
    """
    Detect step edges using vertical depth gradient.

    A stair step creates a sharp depth discontinuity along rows (vertical
    direction in image). We look for rows where adjacent pixels differ by
    more than STEP_GRAD_THRESH metres.

    Returns (signal_strength, cx_norm) or None if no step detected.
      signal_strength: fraction of ROI pixels that are step edges
      cx_norm:         horizontal center of detected edges, normalised [0,1]
    """
    h, w = depth_frame.shape
    r0 = int(h * ROI_TOP_FRAC)
    c0 = int(w * ROI_LEFT_FRAC)
    c1 = int(w * ROI_RIGHT_FRAC)
    roi = depth_frame[r0:h, c0:c1]

    # Replace invalid pixels (0, inf, nan) with local median to avoid false edges
    valid_mask = (roi > 0.1) & (roi <= 50.0) & np.isfinite(roi)
    if valid_mask.sum() < 100:
        return None

    # Vertical gradient (row-wise diff)
    grad = np.abs(np.diff(roi, axis=0))    # shape (h-1, w)
    edge_mask = grad > STEP_GRAD_THRESH

    # Only keep edges where both pixels are valid
    valid_pairs = valid_mask[:-1, :] & valid_mask[1:, :]
    edge_mask = edge_mask & valid_pairs

    signal = float(edge_mask.sum()) / edge_mask.size
    if signal < 0.002:   # less than 0.2% edge pixels → no stair
        return None

    ys, xs = np.where(edge_mask)
    cx = float(xs.mean()) / edge_mask.shape[1]
    return signal, cx


def stair_sig_brightness(frame: np.ndarray):
    """
    Fallback: brightness heuristic (original implementation).
    Used when depth is unavailable.
    """
    h, w, _ = frame.shape
    roi = frame[int(h * 0.56) : h, 0 : int(w * 0.65)]
    gray = cv2.cvtColor(roi, cv2.COLOR_BGR2GRAY)
    mask = cv2.inRange(gray, 195, 255)
    mask = cv2.medianBlur(mask, 5)
    area = float(np.sum(mask > 0)) / mask.size
    if area < 0.0012:
        return None
    ys, xs = np.where(mask > 0)
    cx = float(xs.mean()) / roi.shape[1]
    return area, cx


def stair_sig(frame: np.ndarray, depth_frame=None):
    """
    Unified stair signal: prefer depth gradient, fall back to brightness.
    Returns (signal_strength, cx_norm) or None.
    """
    if depth_frame is not None:
        result = stair_sig_depth(depth_frame)
        if result is not None:
            return result
    return stair_sig_brightness(frame)


def stair_bounds_depth(depth_frame: np.ndarray) -> tuple[float, float, float] | None:
    """
    Measure the horizontal extent of the staircase in the depth image.

    Uses the same vertical-gradient edge mask as stair_sig_depth, then finds
    the leftmost and rightmost columns that contain step-edge pixels.

    Returns (cx_norm, width_frac, signal) or None:
      cx_norm    — normalised center column [0, 1]; 0.5 = image centre
      width_frac — fraction of image width occupied by detected steps [0, 1]
      signal     — overall edge density (same metric as stair_sig_depth)

    Use cx_norm to command lateral (vy) correction:
      lateral_error = cx_norm - 0.5
      vy = -lateral_error * LATERAL_GAIN   (ROS: +y = left)
    """
    h, w = depth_frame.shape
    r0 = int(h * ROI_TOP_FRAC)
    roi = depth_frame[r0:h, :]

    valid_mask = (roi > 0.1) & (roi <= 50.0) & np.isfinite(roi)
    if valid_mask.sum() < 100:
        return None

    grad = np.abs(np.diff(roi, axis=0))
    edge_mask = (grad > STEP_GRAD_THRESH) & valid_mask[:-1, :] & valid_mask[1:, :]

    signal = float(edge_mask.sum()) / edge_mask.size
    if signal < 0.002:
        return None

    # Per-column edge count; require at least 10% of column's max to count
    col_edges = edge_mask.sum(axis=0)
    col_thresh = max(1, int(col_edges.max() * 0.10))
    active_cols = np.where(col_edges >= col_thresh)[0]

    if len(active_cols) < 3:
        return None

    left_col  = int(active_cols[0])
    right_col = int(active_cols[-1])
    cx_norm   = (left_col + right_col) / 2.0 / w
    width_frac = (right_col - left_col) / w

    # If the detected "stair" spans (almost) the full image width, it's often a
    # false positive in tunnels/under-bridge areas where depth gradients come
    # from walls/ceiling rather than step edges. Ignore these cases.
    if width_frac >= 0.95:
        return None

    return cx_norm, width_frac, signal


def align_to_stairs(
    node: ImgSub,
    depth_node: DepthSubscriber,
    lidar_node: LidarSubscriber,
    stop_fn,
    vel_fn,
) -> None:
    """
    Search for stairs and precisely center on them before climbing.

    Uses stair_bounds_depth() to measure the full horizontal extent of the
    staircase, then commands simultaneous vy (lateral crab-walk) + yaw_rate
    to center the robot on the stair middle — not just point at it.

    Confirms alignment for ALIGN_CONFIRM_FRAMES consecutive frames before
    handing control to the climb loop.
    """
    print("[Stair] Searching and centering on stairs (vy + yaw)...")
    aligned_frames = 0
    search_dir = 1.0

    while True:
        rclpy.spin_once(node, timeout_sec=0.10)
        rclpy.spin_once(depth_node, timeout_sec=0.05)
        rclpy.spin_once(lidar_node, timeout_sec=0.05)

        # Basic collision guard while searching/centering.
        dists = lidar_node.get_distances()
        if dists is not None:
            front = dists.front if dists.front != float("inf") else 10.0
            left = dists.left if dists.left != float("inf") else 10.0
            right = dists.right if dists.right != float("inf") else 10.0
            if front < 0.45 or left < 0.32 or right < 0.32:
                print(f"[Stair] LIDAR GUARD front={front:.2f} L={left:.2f} R={right:.2f} → backing off")
                stop_fn(0.10)
                vel_fn(-0.18, 0.0, 0.0)
                time.sleep(0.9)
                stop_fn(0.10)
                # small turn away from the closer side
                yaw = 0.28 if left < right else -0.28
                vel_fn(0.0, yaw, 0.0)
                time.sleep(0.7)
                stop_fn(0.10)

        frame = node.frame
        if frame is None:
            continue

        depth_frame = depth_node.get_frame()

        # Try precise width-based centering first
        bounds = stair_bounds_depth(depth_frame) if depth_frame is not None else None

        if bounds is None:
            # No stair detected — rotate to search
            aligned_frames = 0
            sig = stair_sig(frame, depth_frame)
            if sig is not None:
                _, cx = sig
                search_dir = -1.0 if cx > 0.5 else 1.0
            vel_fn(0.0, SEARCH_YAW * search_dir)
            continue

        cx_norm, width_frac, signal = bounds

        # Ignore signal if staircase appears too narrow (probably side view)
        if width_frac < MIN_STAIR_WIDTH_FRAC:
            aligned_frames = 0
            search_dir = -1.0 if cx_norm > 0.5 else 1.0
            vel_fn(0.0, SEARCH_YAW * search_dir)
            continue

        # Lateral error: positive = stair centre is to the right of image centre
        lateral_error = cx_norm - 0.5
        # Update search direction based on stair position
        if lateral_error > 0.05:
            search_dir = -1.0
        elif lateral_error < -0.05:
            search_dir = 1.0

        # Aligned enough?
        if abs(lateral_error) <= ALIGN_OFFSET_THRESH:
            aligned_frames += 1
            stop_fn(0.10)
            print(
                f"[Stair] Centered frame {aligned_frames}/{ALIGN_CONFIRM_FRAMES} "
                f"cx={cx_norm:.2f} width={width_frac:.2f} signal={signal:.3f}"
            )
            if aligned_frames >= ALIGN_CONFIRM_FRAMES:
                print("[Stair] Stairs centered. Entering climb loop.")
                return
            continue

        # Correct using vy (lateral) + yaw (heading)
        aligned_frames = 0
        # ROS convention: +vy = strafe left; stairs to right → need vy negative
        vy  = max(-LATERAL_MAX, min(LATERAL_MAX, -lateral_error * LATERAL_GAIN))
        yaw = max(-ALIGN_YAW_MAX, min(ALIGN_YAW_MAX, -lateral_error * ALIGN_YAW_GAIN))
        print(
            f"[Stair] Centering lateral_err={lateral_error:+.2f} "
            f"vy={vy:+.2f} yaw={yaw:+.2f} width={width_frac:.2f}"
        )
        vel_fn(0.0, yaw, vy)
        time.sleep(0.18)
        stop_fn(0.08)


def append_attempt_log(entry: dict) -> None:
    ATTEMPT_LOG_PATH.parent.mkdir(exist_ok=True)
    with ATTEMPT_LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(entry, ensure_ascii=True) + "\n")


def flush_attempt_once(attempt: dict) -> None:
    """Persist the current attempt exactly once, even if we abort early."""
    if attempt.get("_flushed"):
        return
    attempt["ended_at"] = datetime.now(timezone.utc).isoformat()
    append_attempt_log(attempt)
    attempt["_flushed"] = True


def main():
    script_dir = Path(__file__).parent
    project_root = script_dir.parent
    config_path = project_root / "config" / "config.yaml"

    dog = DogController(config_path)

    # ROS2 init
    rclpy.init()
    topic = dog.config["ros2"]["camera_topic"]
    node = ImgSub(topic)
    depth_node = DepthSubscriber()
    lidar_node = LidarSubscriber()
    print(f"Subscribed to {topic} + depth + lidar")

    tracker = PoseTracker()
    memory = SpatialMemory(persist_path=str(project_root / "data" / "spatial_memory.json"))

    def vel(vx: float, yaw: float, vy: float = 0.0):
        dog._send({"type": "velocity", "vx": float(vx), "vy": float(vy), "yaw_rate": float(yaw)})

    def stop(t: float = 0.15):
        vel(0.0, 0.0)
        time.sleep(t)

    def unstick(yaw: float):
        # Bigger reset: back off, re-aim.
        stop(0.25)
        vel(-0.22, 0.0)
        time.sleep(1.1)
        stop(0.25)
        vel(0.0, yaw if abs(yaw) > 0.08 else 0.30)
        time.sleep(0.9)
        stop(0.2)

    try:
        print("Standing up + move mode...")
        dog.connect_and_stand(stand_retries=3)
        align_to_stairs(node, depth_node, lidar_node, stop, vel)

        start = time.time()
        last_area = None
        stall = 0
        osc = 1
        close_seen = False
        lost_after_close = 0
        side_pass_frames = 0
        attempt = {
            "started_at": datetime.now(timezone.utc).isoformat(),
            "result": "running",
            "reason": None,
            "max_area": 0.0,
            "max_abs_offset": 0.0,
            "last_seen_cx": None,
            "events": ["aligned_before_climb"],
        }

        # Run until Ctrl+C
        while True:
            rclpy.spin_once(node, timeout_sec=0.10)
            rclpy.spin_once(depth_node, timeout_sec=0.05)
            rclpy.spin_once(lidar_node, timeout_sec=0.05)
            f = node.frame
            if f is None:
                continue

            # Safety: avoid pushing into walls during approach/climb.
            dists = lidar_node.get_distances()
            if dists is not None:
                front = dists.front if dists.front != float("inf") else 10.0
                left = dists.left if dists.left != float("inf") else 10.0
                right = dists.right if dists.right != float("inf") else 10.0
                if front < 0.38 or left < 0.28 or right < 0.28:
                    print(f"[Stair] LIDAR GUARD front={front:.2f} L={left:.2f} R={right:.2f} → unstick")
                    unstick(+0.25 if left < right else -0.25)
                    continue

            # Sync pose tracker from odom so SpatialMemory is consistent.
            if node.have_odom():
                ox, oy, oyaw = node.get_pose()
                tracker.set_pose(ox, oy, oyaw)

            depth_frame = depth_node.get_frame()
            sig = stair_sig(f, depth_frame)
            if sig is None:
                # Use spatial memory to bias search direction when we lose the target.
                heading = memory.get_best_heading("stairs", tracker, max_age_sec=600.0)
                if heading is not None:
                    _, _, cur_yaw = tracker.get_pose()
                    yaw_rate = memory.heading_to_turn_rate(heading, cur_yaw, max_yaw_rate=0.32, p_gain=1.1)
                    vel(0.0, yaw_rate)
                else:
                    vel(0.0, 0.22)  # default search left

                if close_seen:
                    lost_after_close += 1
                    if lost_after_close >= LOST_AFTER_CLOSE_LIMIT:
                        stop(0.15)
                        attempt["result"] = "aborted"
                        attempt["reason"] = "lost_stairs_after_close"
                        attempt["events"].append("lost_stairs_after_close")
                        flush_attempt_once(attempt)
                        print("[Stair] Abort: lost stair signal after close approach.")
                        break
                continue

            area, cx = sig
            offset = cx - 0.5
            yaw = max(-0.42, min(0.42, -offset * 1.1))

            # Record/update spatial memory for stairs using current odom pose.
            if node.have_odom():
                h, w, _ = f.shape
                memory.record_sighting(
                    label="stairs",
                    bbox_center_x=float(cx) * w,
                    image_width=w,
                    bbox_area_ratio=float(area),
                    pose_tracker=tracker,
                    distance_m=None,
                )
            attempt["max_area"] = max(attempt["max_area"], float(area))
            attempt["max_abs_offset"] = max(attempt["max_abs_offset"], abs(float(offset)))
            attempt["last_seen_cx"] = float(cx)
            lost_after_close = 0
            if area >= 0.05:
                close_seen = True

            if last_area is not None and area > 0.04 and abs(area - last_area) < 0.0008:
                stall += 1
            else:
                stall = max(0, stall - 1)
            last_area = area

            if stall > 10:
                unstick(yaw)
                stall = 0
                attempt["events"].append("unstick")
                continue

            # Approach
            if area < 0.02:
                side_pass_frames = 0
                vel(0.18, yaw)
                continue
            if area < 0.05:
                side_pass_frames = 0
                vel(0.22, yaw)
                continue

            # Hard gate: do not commit to climb pulses unless stairs are roughly centered.
            gate_thresh = CLIMB_GATE_CLOSE_OFFSET if area >= 0.08 else CLIMB_GATE_OFFSET
            if abs(offset) > gate_thresh:
                side_pass_frames = side_pass_frames + 1 if abs(offset) > SIDE_PASS_OFFSET else 0
                print(
                    f"[Stair] Gate climb: stairs not centered yet "
                    f"(area={area:.3f}, offset={offset:+.2f})"
                )
                vel(0.0, yaw)
                time.sleep(0.18)
                stop(0.08)
                if side_pass_frames >= SIDE_PASS_LIMIT:
                    stop(0.15)
                    attempt["result"] = "aborted"
                    attempt["reason"] = "side_pass_risk"
                    attempt["events"].append("side_pass_risk")
                    flush_attempt_once(attempt)
                    print("[Stair] Abort: side-pass risk while stairs remain off-center.")
                    break
                continue

            side_pass_frames = 0

            # Climb pulses
            # If steps are higher, we need more impulse. Scale pulse when we're
            # confidently close (area high) to avoid aggressive far-field pushes.
            dither = 0.10 if abs(offset) < 0.15 else 0.0
            yaw2 = yaw + dither * osc
            osc *= -1

            if area >= 0.10:
                vx_p, t_p, t_stop = 0.52, 0.85, 0.16
            else:
                vx_p, t_p, t_stop = 0.44, 0.72, 0.14

            vel(vx_p, yaw2)
            time.sleep(t_p)
            stop(t_stop)

        if attempt["result"] == "running":
            attempt["result"] = "completed_loop"
            attempt["reason"] = "interrupted_or_external_stop"

    except KeyboardInterrupt:
        print("Interrupted. Stopping (keeping stand keepalive until exit)...")
        dog.stop()
        if "attempt" in locals():
            attempt["result"] = "interrupted"
            attempt["reason"] = "keyboard_interrupt"
            flush_attempt_once(attempt)
    finally:
        if "attempt" in locals():
            flush_attempt_once(attempt)
        try:
            node.destroy_node()
            depth_node.destroy_node()
            rclpy.shutdown()
        except Exception:
            pass

        # User preference: stand in place when idle.
        print("Standing in place (keepalive active). Press Ctrl+C again to exit & disconnect.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            dog.disconnect()


if __name__ == "__main__":
    main()
