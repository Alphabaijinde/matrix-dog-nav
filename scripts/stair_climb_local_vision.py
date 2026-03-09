"""Local-vision stair climber.

- Subscribes to ROS2 compressed camera topic and depth topic.
- P1-2: uses depth gradient to detect step edges (robust to lighting).
- Falls back to brightness heuristic when depth is unavailable.
- Controls the dog via DogController UDP JSON (through dog_sdk_server).
"""

import sys
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import CompressedImage

sys.path.insert(0, str(Path(__file__).parent))
from depth_reader import DepthSubscriber
from dog_controller import DogController

# Depth gradient threshold: vertical depth change > this → step edge (metres)
STEP_GRAD_THRESH = 0.12   # 12 cm height difference per pixel row
# ROI: lower portion of image where stairs appear
ROI_TOP_FRAC  = 0.40
ROI_LEFT_FRAC = 0.0
ROI_RIGHT_FRAC = 1.0      # use full width for depth (stairs can be anywhere)


class ImgSub(Node):
    def __init__(self, topic: str):
        super().__init__("stair_climb_local_vision")
        self.frame = None
        self.sub = self.create_subscription(CompressedImage, topic, self.cb, 10)

    def cb(self, msg: CompressedImage):
        arr = np.frombuffer(msg.data, np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        self.frame = img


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
    print(f"Subscribed to {topic} + depth")

    def vel(vx: float, yaw: float):
        dog._send({"type": "velocity", "vx": float(vx), "vy": 0.0, "yaw_rate": float(yaw)})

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

        start = time.time()
        last_area = None
        stall = 0
        osc = 1

        # Run until Ctrl+C
        while True:
            rclpy.spin_once(node, timeout_sec=0.10)
            rclpy.spin_once(depth_node, timeout_sec=0.05)
            f = node.frame
            if f is None:
                continue

            depth_frame = depth_node.get_frame()
            sig = stair_sig(f, depth_frame)
            if sig is None:
                vel(0.0, 0.22)  # search left
                continue

            area, cx = sig
            offset = cx - 0.5
            yaw = max(-0.42, min(0.42, -offset * 1.1))

            if last_area is not None and area > 0.04 and abs(area - last_area) < 0.0008:
                stall += 1
            else:
                stall = max(0, stall - 1)
            last_area = area

            if stall > 10:
                unstick(yaw)
                stall = 0
                continue

            # Approach
            if area < 0.02:
                vel(0.18, yaw)
                continue
            if area < 0.05:
                vel(0.22, yaw)
                continue

            # Climb pulses
            dither = 0.10 if abs(offset) < 0.15 else 0.0
            yaw2 = yaw + dither * osc
            osc *= -1

            vel(0.36, yaw2)
            time.sleep(0.55)
            stop(0.12)

    except KeyboardInterrupt:
        print("Interrupted. Stopping (keeping stand keepalive until exit)...")
        dog.stop()
    finally:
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
