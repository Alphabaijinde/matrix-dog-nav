"""
LiDAR sector reader for /front_lidar (sensor_msgs/msg/PointCloud2).

Computes nearest obstacle distance per sector (front, left, right, back).
Filters by height and max range to ignore ground noise and far points.
"""

import math
import struct
import threading
from dataclasses import dataclass
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import PointCloud2

TOPIC = "/front_lidar"

# Sector angle bounds (degrees, robot forward = 0°, left = +, right = -)
SECTORS = {
    "front": (-20.0, 20.0),
    "left": (20.0, 85.0),
    "right": (-85.0, -20.0),
    "back": (160.0, 180.0),  # simplified rear arc (positive side only)
}

# Filter parameters
Z_MIN = -0.4    # metres — ignore ground reflections below this
Z_MAX = 1.0     # metres — ignore above robot body
R_MIN = 0.25    # metres — ignore robot's own body/legs (within ~0.2m)
R_MAX = 10.0    # metres — ignore far background


@dataclass
class SectorDistances:
    front: float = float("inf")
    left: float = float("inf")
    right: float = float("inf")
    back: float = float("inf")

    def min_clearance(self) -> float:
        return min(self.front, self.left, self.right)

    def __str__(self) -> str:
        def fmt(v):
            return f"{v:.2f}m" if v != float("inf") else "∞"
        return (
            f"front={fmt(self.front)} left={fmt(self.left)} "
            f"right={fmt(self.right)} back={fmt(self.back)}"
        )


def _parse_point_cloud(msg: PointCloud2) -> list[tuple[float, float, float]]:
    """
    Extract (x, y, z) tuples from a PointCloud2 message.
    Assumes fields are float32 x, y, z at offsets 0, 4, 8.
    """
    fields = {f.name: f for f in msg.fields}
    if not all(k in fields for k in ("x", "y", "z")):
        return []

    x_off = fields["x"].offset
    y_off = fields["y"].offset
    z_off = fields["z"].offset
    point_step = msg.point_step
    data = bytes(msg.data)
    points = []

    for i in range(msg.width * msg.height):
        base = i * point_step
        x = struct.unpack_from("<f", data, base + x_off)[0]
        y = struct.unpack_from("<f", data, base + y_off)[0]
        z = struct.unpack_from("<f", data, base + z_off)[0]
        if math.isnan(x) or math.isnan(y) or math.isnan(z):
            continue
        points.append((x, y, z))
    return points


def _compute_sectors(points: list[tuple[float, float, float]]) -> SectorDistances:
    result = SectorDistances()
    mins = {"front": float("inf"), "left": float("inf"),
            "right": float("inf"), "back": float("inf")}

    for x, y, z in points:
        if z < Z_MIN or z > Z_MAX:
            continue
        r = math.hypot(x, y)
        if r < R_MIN or r > R_MAX:
            continue

        angle_deg = math.degrees(math.atan2(y, x))

        # Back sector: check both ±180 sides
        abs_angle = abs(angle_deg)
        if abs_angle >= 160.0:
            mins["back"] = min(mins["back"], r)
            continue

        for sector, (lo, hi) in SECTORS.items():
            if sector == "back":
                continue
            if lo <= angle_deg <= hi:
                mins[sector] = min(mins[sector], r)
                break

    result.front = mins["front"]
    result.left = mins["left"]
    result.right = mins["right"]
    result.back = mins["back"]
    return result


class LidarSubscriber(Node):
    def __init__(self):
        super().__init__("lidar_reader")
        self._distances: Optional[SectorDistances] = None
        self._points_xy: Optional[list[tuple[float, float]]] = None
        self._lock = threading.Lock()
        qos = QoSProfile(depth=10)
        qos.reliability = QoSReliabilityPolicy.BEST_EFFORT
        self._sub = self.create_subscription(
            PointCloud2, TOPIC, self._cb, qos
        )

    def _cb(self, msg: PointCloud2) -> None:
        points = _parse_point_cloud(msg)
        distances = _compute_sectors(points)
        # Keep a lightweight 2D slice (x,y) for mapping.
        pts2d: list[tuple[float, float]] = []
        for x, y, z in points:
            if z < Z_MIN or z > Z_MAX:
                continue
            r = math.hypot(x, y)
            if r < R_MIN or r > R_MAX:
                continue
            pts2d.append((x, y))
        with self._lock:
            self._distances = distances
            self._points_xy = pts2d

    def get_distances(self) -> Optional[SectorDistances]:
        with self._lock:
            return self._distances

    def get_points_xy(self) -> Optional[list[tuple[float, float]]]:
        with self._lock:
            # return a shallow copy so callers don't race on list mutation
            return list(self._points_xy) if self._points_xy is not None else None


class LidarClient:
    """Thread-safe LiDAR sector + point client with background ROS2 spin."""

    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        self._node = LidarSubscriber()
        self._thread = threading.Thread(
            target=rclpy.spin, args=(self._node,), daemon=True
        )
        self._thread.start()

    def get_distances(self) -> Optional[SectorDistances]:
        return self._node.get_distances()

    def get_points_xy(self) -> Optional[list[tuple[float, float]]]:
        return self._node.get_points_xy()

    def shutdown(self) -> None:
        self._node.destroy_node()
        rclpy.shutdown()
        self._thread.join(timeout=1.0)
