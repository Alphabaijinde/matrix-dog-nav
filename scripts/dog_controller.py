import json
import socket
import threading
import time
import yaml


class DogController:
    def __init__(self, config_path):
        with open(config_path, "r") as f:
            self.config = yaml.safe_load(f)

        self.host = self.config["dog_sdk"]["host"]
        self.send_port = self.config["dog_sdk"]["send_port"]
        self.recv_port = self.config["dog_sdk"]["recv_port"]
        self.heartbeat_interval = self.config["dog_sdk"]["heartbeat_interval"]
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.sock.bind(("0.0.0.0", self.recv_port))
        self.sock.settimeout(0.2)
        self._running = False
        self._heartbeat_thread = None
        self._latest_state = None
        self._state_lock = threading.Lock()
        self.max_vx = self.config["navigation"]["max_vx"]
        self.max_yaw_rate = self.config["navigation"]["max_yaw_rate"]
        self.turn_p_gain = self.config["navigation"]["turn_p_gain"]

    def _send(self, payload):
        self.sock.sendto(
            json.dumps(payload).encode("utf-8"), (self.host, self.send_port)
        )

    def _heartbeat_loop(self):
        while self._running:
            self._send({"type": "heartbeat"})
            self._send({"type": "control_right", "right": "sdk"})
            try:
                data, _ = self.sock.recvfrom(65535)
                msg = json.loads(data.decode("utf-8"))
                if msg.get("type") == "state":
                    with self._state_lock:
                        self._latest_state = msg
            except Exception:
                pass
            time.sleep(self.heartbeat_interval)

    def latest_state(self):
        with self._state_lock:
            return self._latest_state

    def connect_and_stand(self, stand_retries: int = 3):
        """Start keepalive thread, take sdk control, stand up and enter move mode.

        Note: Keeping the keepalive thread running is REQUIRED to avoid the dog
        falling back to a safety state (often lying down) when the client exits.
        """
        if not self._running:
            self._running = True
            self._heartbeat_thread = threading.Thread(
                target=self._heartbeat_loop, daemon=True
            )
            self._heartbeat_thread.start()

        time.sleep(0.2)
        self._send({"type": "control_right", "right": "sdk"})
        time.sleep(0.1)

        # Be robust: in practice a single STAND_UP may be dropped.
        for _ in range(max(1, stand_retries)):
            self._send({"type": "cmd", "cmd": 0x7A})  # stand_up
            time.sleep(0.8)

        self._send({"type": "cmd", "cmd": 0x8A})  # move_mode
        time.sleep(0.4)
        return True

    def stop(self):
        self._send({"type": "velocity", "vx": 0.0, "vy": 0.0, "yaw_rate": 0.0})

    def disconnect(self):
        self.stop()
        self._running = False
        if self._heartbeat_thread and self._heartbeat_thread.is_alive():
            self._heartbeat_thread.join(timeout=1.0)
        self.sock.close()

    def rotate_search(self, yaw_rate):
        self._send({"type": "velocity", "vx": 0.0, "vy": 0.0, "yaw_rate": yaw_rate})

    def navigate_towards(self, box_center_x, image_width, box_area_ratio):
        center_offset = box_center_x - (image_width / 2.0)
        yaw_rate = -center_offset * self.turn_p_gain
        yaw_rate = max(-self.max_yaw_rate, min(self.max_yaw_rate, yaw_rate))

        vx = 0.0
        if abs(center_offset) < (image_width * 0.2):
            target_area = self.config["vision"]["target_reached_area_ratio"]
            if box_area_ratio < target_area:
                vx = self.max_vx * (1.0 - (box_area_ratio / target_area))
                vx = max(0.05, min(self.max_vx, vx))

        print(f"Command -> vx: {vx:.2f}, yaw_rate: {yaw_rate:.2f}")
        self._send({"type": "velocity", "vx": vx, "vy": 0.0, "yaw_rate": yaw_rate})

        return box_area_ratio >= self.config["vision"]["target_reached_area_ratio"]
