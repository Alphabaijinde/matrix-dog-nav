"""RGB camera subscriber for /front_camera/image_compressed (sensor_msgs/CompressedImage)."""

import threading
from typing import Optional

import cv2
import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CompressedImage


TOPIC = "/front_camera/image_compressed"


class RgbSubscriber(Node):
    def __init__(self):
        super().__init__("rgb_reader")
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()

        qos = QoSProfile(depth=10)
        qos.reliability = QoSReliabilityPolicy.BEST_EFFORT
        self._sub = self.create_subscription(CompressedImage, TOPIC, self._cb, qos)

    def _cb(self, msg: CompressedImage) -> None:
        np_arr = np.frombuffer(msg.data, np.uint8)
        frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
        if frame is None:
            return
        with self._lock:
            self._frame = frame

    def get_frame(self) -> Optional[np.ndarray]:
        with self._lock:
            return self._frame.copy() if self._frame is not None else None


class RgbClient:
    """Thread-safe RGB client with background ROS2 spin (optional)."""

    def __init__(self):
        if not rclpy.ok():
            rclpy.init()
        self._node = RgbSubscriber()
        import threading as _t
        self._thread = _t.Thread(target=rclpy.spin, args=(self._node,), daemon=True)
        self._thread.start()

    def get_frame(self) -> Optional[np.ndarray]:
        return self._node.get_frame()

    def shutdown(self) -> None:
        self._node.destroy_node()
        rclpy.shutdown()
        self._thread.join(timeout=1.0)
