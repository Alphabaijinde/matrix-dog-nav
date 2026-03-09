import time
from pathlib import Path

script_dir = Path(__file__).parent
project_root = script_dir.parent
config_path = project_root / "config" / "config.yaml"

from dog_controller import DogController


def main():
    dog = DogController(config_path)

    try:
        dog.connect_and_stand()
        time.sleep(1.0)
        state = dog.latest_state()
        print("\n=== Dog Status ===")
        if state is None:
            print("No UDP state packet received from dog_sdk_server")
        else:
            print(f"Control Mode: {state.get('control_mode')}")
            print(f"Motion Mode:  {state.get('motion_mode')}")
            print(f"Battery:      {state.get('battery')}")
            print(f"Position:     {state.get('position')}")
            print(f"RPY:          {state.get('rpy')}")
        print("==================\n")

    finally:
        dog.disconnect()


if __name__ == "__main__":
    main()
