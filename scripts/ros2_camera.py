import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import CompressedImage
import cv2
import numpy as np
import threading
import yaml


class ROS2CameraSubscriber(Node):
    def __init__(self, config_path):
        super().__init__("dog_vision_camera_subscriber")

        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        topic = self.config["ros2"]["camera_topic"]

        self.latest_frame = None
        self.lock = threading.Lock()

        qos = QoSProfile(depth=10)
        qos.reliability = QoSReliabilityPolicy.BEST_EFFORT

        self.subscription = self.create_subscription(
            CompressedImage, topic, self.image_callback, qos
        )
        print(f"Subscribed to {topic}")

    def image_callback(self, msg):
        np_arr = np.frombuffer(msg.data, np.uint8)
        image_np = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)

        with self.lock:
            self.latest_frame = image_np

    def get_latest_frame(self):
        with self.lock:
            if self.latest_frame is not None:
                return self.latest_frame.copy()
            return None


def start_ros2_spinner(node):
    rclpy.spin(node)


class CameraClient:
    def __init__(self, config_path):
        rclpy.init()
        self.node = ROS2CameraSubscriber(config_path)
        self.thread = threading.Thread(target=start_ros2_spinner, args=(self.node,))
        self.thread.daemon = True
        self.thread.start()

    def get_frame(self):
        return self.node.get_latest_frame()

    def shutdown(self):
        self.node.destroy_node()
        rclpy.shutdown()
        self.thread.join(timeout=1.0)
