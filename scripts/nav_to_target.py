"""
Navigate to a target using:
  - Claude Haiku vision (locate bbox)
  - Depth sensor (real distance to target)
  - P0-1: dimos-style coupled visual servoing (turn_factor)
  - P0-2: depth-based arrival threshold
  - P0-3: spatial memory with real depth distances
"""
import sys
import time
from pathlib import Path
from typing import Optional

import numpy as np

# Setup paths
script_dir = Path(__file__).parent
project_root = script_dir.parent
config_path = project_root / "config" / "config.yaml"

from depth_reader import DepthClient
from dog_controller import DogController
from ros2_camera import CameraClient
from spatial_memory import PoseTracker, SpatialMemory
from vision_analyzer import VisionAnalyzer

MEMORY_PATH = project_root / "data" / "spatial_memory.json"

# Search behaviour thresholds
MEMORY_SEARCH_THRESHOLD = 3   # frames lost before using memory
MEMORY_TURN_FRAMES = 4        # max frames spent on memory-guided turn


def bbox_depth(
    depth_frame: np.ndarray,
    box: list[float],
    image_width: int,
    image_height: int,
) -> Optional[float]:
    """
    Return median depth (metres) inside the bounding box, or None if
    no valid pixels exist.

    Args:
        box: [x_min, y_min, x_max, y_max] normalised [0, 1]
    """
    x_min, y_min, x_max, y_max = box
    px0 = max(0, int(x_min * image_width))
    px1 = min(image_width, int(x_max * image_width))
    py0 = max(0, int(y_min * image_height))
    py1 = min(image_height, int(y_max * image_height))

    if px1 <= px0 or py1 <= py0:
        return None

    roi = depth_frame[py0:py1, px0:px1]
    valid = roi[(roi > 0.1) & (roi <= 50.0)]
    if valid.size == 0:
        return None
    return float(np.median(valid))


def visual_servo(
    box_center_x: float,
    image_width: int,
    distance_m: Optional[float],
    cfg: dict,
) -> tuple[float, float]:
    """
    P0-1: dimos-style coupled visual servoing.

    Returns (vx, yaw_rate) velocity commands.

    Control law:
      - x_norm in [-1, 1]: normalised horizontal error
      - yaw_rate = -x_norm * angular_gain
      - turn_factor: reduces forward speed proportionally to |x_norm|
      - vx = dist_error * linear_gain * turn_factor
      - back up if inside target radius * 0.5
    """
    nav = cfg["navigation"]
    max_vx = nav["max_vx"]
    max_yaw = nav["max_yaw_rate"]
    angular_gain = nav["angular_gain"]
    linear_gain = nav["linear_gain"]
    tf_mult = nav["turn_factor_multiplier"]
    tf_max = nav["turn_factor_max_reduction"]
    target_dist = nav["target_reached_distance_m"]

    x_norm = (box_center_x - image_width / 2.0) / (image_width / 2.0)
    x_norm = max(-1.0, min(1.0, x_norm))

    yaw_rate = -x_norm * angular_gain
    yaw_rate = max(-max_yaw, min(max_yaw, yaw_rate))

    # Reduce forward speed when turning sharply
    turn_factor = 1.0 - min(abs(x_norm) * tf_mult, tf_max)

    if distance_m is not None:
        if distance_m < target_dist * 0.6:
            # Too close — back up slowly
            vx = -0.08 * turn_factor
        else:
            dist_error = distance_m - target_dist
            vx = min(max_vx, dist_error * linear_gain) * turn_factor
            vx = max(0.0, vx)
    else:
        # Fallback: area-based (kept for compatibility when depth unavailable)
        target_area = cfg["vision"]["target_reached_area_ratio"]
        area_ratio = cfg.get("_current_area_ratio", 0.0)
        dist_error = 1.0 - (area_ratio / target_area)
        vx = max(0.0, min(max_vx, dist_error * max_vx)) * turn_factor

    return vx, yaw_rate


def main():
    if len(sys.argv) < 2:
        print('Usage: python nav_to_target.py "<target_description>"')
        sys.exit(1)

    target = sys.argv[1]
    print(f"Target: Navigate to '{target}'")

    # Load config once
    import yaml
    with open(config_path) as f:
        cfg = yaml.safe_load(f)

    nav_cfg = cfg["navigation"]
    target_dist = nav_cfg["target_reached_distance_m"]
    target_area = cfg["vision"]["target_reached_area_ratio"]

    # Initialise components
    dog = DogController(config_path)
    camera = CameraClient(config_path)
    depth = DepthClient()
    vision = VisionAnalyzer(config_path)
    tracker = PoseTracker()
    memory = SpatialMemory(persist_path=str(MEMORY_PATH))

    print(memory.summary())

    def send_velocity(vx: float, vy: float, yaw_rate: float) -> None:
        dog._send({"type": "velocity", "vx": vx, "vy": vy, "yaw_rate": yaw_rate})
        tracker.update(vx, vy, yaw_rate)

    try:
        dog.connect_and_stand()

        print("Waiting for camera frames...")
        frame = None
        for _ in range(50):
            frame = camera.get_frame()
            if frame is not None:
                break
            time.sleep(0.1)

        if frame is None:
            print("Failed to receive camera frames")
            return

        print("Starting navigation loop...")
        target_reached = False
        consecutive_not_found = 0
        memory_search_frames = 0

        while not target_reached:
            frame = camera.get_frame()
            if frame is None:
                time.sleep(0.1)
                continue

            height, width, _ = frame.shape

            print("Analyzing vision...")
            box = vision.locate_target(frame, target)

            # ── Target not visible ───────────────────────────────────────
            if box is None:
                consecutive_not_found += 1
                print(f"Target not found ({consecutive_not_found})")

                if consecutive_not_found >= MEMORY_SEARCH_THRESHOLD:
                    best_heading = memory.get_best_heading(target, tracker)

                    if best_heading is not None and memory_search_frames < MEMORY_TURN_FRAMES:
                        _, _, cur_heading = tracker.get_pose()
                        yaw_rate = memory.heading_to_turn_rate(
                            best_heading,
                            cur_heading,
                            max_yaw_rate=nav_cfg["max_yaw_rate"],
                        )
                        print(f"[Memory] Turning toward last known (yaw={yaw_rate:.2f})")
                        send_velocity(0.0, 0.0, yaw_rate)
                        memory_search_frames += 1
                    else:
                        memory_search_frames = 0
                        print("Rotating to search...")
                        send_velocity(0.0, 0.0, 0.3)
                else:
                    send_velocity(0.0, 0.0, 0.0)

                time.sleep(1.0)
                continue

            # ── Target visible ───────────────────────────────────────────
            consecutive_not_found = 0
            memory_search_frames = 0

            x_min, y_min, x_max, y_max = box
            box_center_x = ((x_min + x_max) / 2.0) * width
            box_area_ratio = (x_max - x_min) * (y_max - y_min)

            # P0-2: get real depth inside bbox
            depth_frame = depth.get_frame()
            distance_m = None
            if depth_frame is not None:
                distance_m = bbox_depth(depth_frame, box, width, height)

            dist_str = f"{distance_m:.2f}m" if distance_m is not None else "n/a"
            print(
                f"Target found! cx={box_center_x:.0f} area={box_area_ratio:.3f} "
                f"depth={dist_str}"
            )

            # P0-3: record sighting with real depth
            memory.record_sighting(
                label=target,
                bbox_center_x=box_center_x,
                image_width=width,
                bbox_area_ratio=box_area_ratio,
                pose_tracker=tracker,
                distance_m=distance_m,
            )

            # P0-1: coupled visual servoing
            cfg["_current_area_ratio"] = box_area_ratio
            vx, yaw_rate = visual_servo(box_center_x, width, distance_m, cfg)

            print(f"Command -> vx={vx:.2f} yaw={yaw_rate:.2f}")
            send_velocity(vx, 0.0, yaw_rate)

            # Arrival check: prefer depth, fall back to area
            if distance_m is not None:
                target_reached = distance_m <= target_dist
            else:
                target_reached = box_area_ratio >= target_area

            time.sleep(1.0)

        print(f"Target '{target}' reached!")
        print(memory.summary())
        dog.stop()

    except KeyboardInterrupt:
        print("\nInterrupted")
        print(memory.summary())
    except Exception as e:
        print(f"Error: {e}")
        raise
    finally:
        print("Cleaning up...")
        dog.stop()
        depth.shutdown()
        camera.shutdown()
        print("Standing (keepalive). Ctrl+C to exit.")
        try:
            while True:
                time.sleep(1.0)
        except KeyboardInterrupt:
            print("Disconnecting...")
            dog.disconnect()


if __name__ == "__main__":
    main()
