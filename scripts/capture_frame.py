#!/usr/bin/env python3
"""
Capture one frame from the ROS2 camera and save it to a file.

Usage: python scripts/capture_frame.py [output_path]

Default output: /tmp/dog_frame.jpg

Used by openclaw to inspect the robot's current view without an external API key:
  1. Run this script to grab the latest frame.
  2. Read the saved image directly (Claude Code has built-in vision).
  3. Decide on movement commands and call control_dog.py accordingly.
"""

import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent

# Ensure scripts dir is on path for ros2_camera import
sys.path.insert(0, str(Path(__file__).parent))

from ros2_camera import CameraClient
import cv2


DEFAULT_OUTPUT = "/tmp/dog_frame.jpg"


def main():
    output_path = sys.argv[1] if len(sys.argv) > 1 else DEFAULT_OUTPUT
    config_path = PROJECT_ROOT / "config" / "config.yaml"

    print(f"Waiting for camera frame...")
    camera = CameraClient(config_path)

    frame = None
    for _ in range(50):
        frame = camera.get_frame()
        if frame is not None:
            break
        time.sleep(0.1)

    camera.shutdown()

    if frame is None:
        print("ERROR: No frame received. Is the simulation running?")
        sys.exit(1)

    cv2.imwrite(output_path, frame)
    h, w = frame.shape[:2]
    print(f"Frame saved: {output_path}  ({w}x{h})")


if __name__ == "__main__":
    main()
