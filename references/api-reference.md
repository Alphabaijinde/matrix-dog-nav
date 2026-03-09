# API Reference

## DogSDK (simplified from `/home/user/Downloads/dog_sdk`)

### `DogSDK(host="127.0.0.1", send_port=8081, recv_port=8080)`
Creates a new UDP socket connection client for the matrix robot simulation.

- `connect()`: Establishes UDP sockets and threads. Returns `True` if successful.
- `disconnect()`: Stops threads and cleans up.
- `stand_up()`: Commands the robot to stand up.
- `stand_down()`: Commands the robot to sit/stand down.
- `move_mode()`: Puts the robot into the state ready for velocity commands.
- `move(vx: float, vy: float, yaw_rate: float)`:
  - `vx`: Forward velocity (m/s).
  - `vy`: Strafe velocity (m/s).
  - `yaw_rate`: Turning velocity (rad/s).
- `stop()`: Helper to send zero velocities.
- `state`: Property returning the `RobotState` object (control mode, motion mode, position, rpy, battery).

## VisionAnalyzer

- `locate_target(image: numpy.ndarray, target_description: str) -> list[float] | None`
  Encodes the image to base64 and prompts GPT-4o to return normalized bounding box coordinates for the specified object.

## CameraClient

- `get_frame() -> numpy.ndarray | None`
  Returns the most recently received image frame from the `/image_raw/compressed` ROS2 topic using an `rclpy` node running on a daemon thread.
