"""
Depth image reader for /front_depth/image_compressed.

The topic is named "image_compressed" but publishes sensor_msgs/msg/Image
(not CompressedImage). The publisher has a bug: width, height, and step are
all 0. This module handles that correctly.

Supported encoding: 32FC1 (float32, depth in metres).
"""

import threading
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Image

# Known resolutions for 32FC1 (bytes = width * height * 4)
_KNOWN_RESOLUTIONS: list[tuple[int, int]] = [
    (640, 480),
    (1280, 960),
    (848, 480),
    (424, 240),
    (320, 240),
]


def _infer_resolution(data_len: int, bytes_per_pixel: int) -> tuple[int, int]:
    """Infer (width, height) from raw data length when header fields are 0."""
    n_pixels = data_len // bytes_per_pixel
    for w, h in _KNOWN_RESOLUTIONS:
        if w * h == n_pixels:
            return w, h
    raise ValueError(
        f"Cannot infer resolution: {data_len} bytes / {bytes_per_pixel} "
        f"bytes-per-pixel = {n_pixels} pixels, no known resolution matches. "
        f"Known: {_KNOWN_RESOLUTIONS}"
    )


class DepthSubscriber(Node):
    TOPIC = "/front_depth/image_compressed"
    ENCODING = "32FC1"
    BYTES_PER_PIXEL = 4  # float32

    def __init__(self):
        super().__init__("depth_reader")
        self._frame: Optional[np.ndarray] = None
        self._shape: Optional[tuple[int, int]] = None
        self._lock = threading.Lock()
        self._sub = self.create_subscription(Image, self.TOPIC, self._cb, 10)

    def _cb(self, msg: Image) -> None:
        if msg.encoding != self.ENCODING:
            self.get_logger().warning(
                f"Unexpected depth encoding: {msg.encoding!r}, expected {self.ENCODING!r}"
            )

        w = msg.width
        h = msg.height

        # Publisher bug: width/height may be 0 — infer from data length
        if w == 0 or h == 0:
            w, h = _infer_resolution(len(msg.data), self.BYTES_PER_PIXEL)

        arr = np.frombuffer(bytes(msg.data), dtype=np.float32).reshape(h, w).copy()
        with self._lock:
            self._frame = arr
            self._shape = (h, w)

    def get_frame(self) -> Optional[np.ndarray]:
        """Return latest depth array (float32, metres) or None."""
        with self._lock:
            return self._frame.copy() if self._frame is not None else None

    def get_shape(self) -> Optional[tuple[int, int]]:
        """Return (height, width) of the depth image or None."""
        with self._lock:
            return self._shape


class DepthClient:
    """Thread-safe depth client with background ROS2 spin."""

    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        self._node = DepthSubscriber()
        self._thread = threading.Thread(
            target=rclpy.spin, args=(self._node,), daemon=True
        )
        self._thread.start()

    def get_frame(self) -> Optional[np.ndarray]:
        return self._node.get_frame()

    def get_shape(self) -> Optional[tuple[int, int]]:
        return self._node.get_shape()

    def shutdown(self) -> None:
        self._node.destroy_node()
        rclpy.shutdown()
        self._thread.join(timeout=1.0)


# ---------------------------------------------------------------------------
# Depth analysis helpers
# ---------------------------------------------------------------------------


DEPTH_MIN = 0.1   # metres — ignore near noise
DEPTH_MAX = 50.0  # metres — ignore simulation outliers (2% of pixels > 50m)


def center_depth(frame: np.ndarray, roi_fraction: float = 0.2) -> float:
    """
    Return p10 depth of the central ROI as a conservative "nearest obstacle" estimate.

    Args:
        frame: float32 depth array (metres), NaN/0/outlier = invalid
        roi_fraction: fraction of image width/height for center ROI

    Returns:
        Nearest valid depth in metres, or inf if no valid pixels.
    """
    h, w = frame.shape
    cy, cx = h // 2, w // 2
    dy = max(1, int(h * roi_fraction / 2))
    dx = max(1, int(w * roi_fraction / 2))
    roi = frame[cy - dy : cy + dy, cx - dx : cx + dx]
    valid = roi[(roi > DEPTH_MIN) & (roi <= DEPTH_MAX) & np.isfinite(roi)]
    if valid.size == 0:
        return float("inf")
    return float(np.percentile(valid, 10))


def depth_to_colormap(
    frame: np.ndarray,
    near_m: float = 0.5,
    far_m: float = 10.0,
) -> np.ndarray:
    """
    Convert float32 depth (metres) to a BGR colormap image for visualization.

    Uses COLORMAP_TURBO (perceptually uniform, better than JET) with:
      near_m → red/warm, far_m → blue/cool.

    Args:
        frame:  float32 depth array (metres)
        near_m: clip minimum — anything closer shows as max-warm
        far_m:  clip maximum — anything farther shows as max-cool

    Returns:
        uint8 BGR image suitable for cv2.imwrite / cv2.imshow
    """
    clipped = np.clip(frame, near_m, far_m)
    # Normalize so near=1.0, far=0.0 (high value = close = warm color)
    normalized = 1.0 - (clipped - near_m) / (far_m - near_m)
    gray = (normalized * 255).astype(np.uint8)
    return cv2.applyColorMap(gray, cv2.COLORMAP_TURBO)


def depth_to_grayscale(
    frame: np.ndarray,
    near_m: float = 0.5,
    far_m: float = 10.0,
) -> np.ndarray:
    """
    Convert float32 depth to an actual grayscale image.
    near=white (255), far=black (0).

    Returns:
        uint8 single-channel grayscale array
    """
    clipped = np.clip(frame, near_m, far_m)
    normalized = 1.0 - (clipped - near_m) / (far_m - near_m)
    return (normalized * 255).astype(np.uint8)


def depth_stats(frame: np.ndarray) -> dict:
    """Return basic statistics of a depth frame for diagnostics."""
    valid = frame[(frame > DEPTH_MIN) & (frame <= DEPTH_MAX) & np.isfinite(frame)]
    if valid.size == 0:
        return {"valid_pixels": 0}
    return {
        "valid_pixels": int(valid.size),
        "total_pixels": int(frame.size),
        "valid_ratio": float(valid.size / frame.size),
        "min": float(valid.min()),
        "p10": float(np.percentile(valid, 10)),
        "median": float(np.median(valid)),
        "p90": float(np.percentile(valid, 90)),
        "max": float(valid.max()),
    }
