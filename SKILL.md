---
name: matrix-dog-nav
description: "Use this skill when openclaw should read camera topic frames, make navigation decisions, and control the MATRiX quadruped via UDP + dog_sdk_server + eCAL."
---

# Matrix Dog Navigation Skill (for openclaw)

Control the MATRiX quadruped from openclaw using:

- UDP commands from `scripts/control_dog.py`
- `dog_sdk_server` bridge
- eCAL to simulator MC

All commands run from:

`cd /home/user/work/workspace/matrix-dog-nav`

## Startup Order (must follow)

1. Start MATRiX simulation (`run_sim.sh`).
2. Start `dog_sdk_server`.
3. Run control scripts (`control_dog.py`, `capture_frame.py`, etc.).

If step 2 uses local patched server, use the rebuilt binary from:

`/home/user/Downloads/dog_sdk/server/build_local/dog_sdk_server`

## Quick Commands

- Check state: `python scripts/control_dog.py status`
- Stand up: `python scripts/control_dog.py stand_up`
- Stop now: `python scripts/control_dog.py stop`
- Move forward 2s: `python scripts/control_dog.py move forward 2`
- Turn left 1s: `python scripts/control_dog.py turn left 1`
- Move fast: `python scripts/control_dog.py move forward 2 --speed 0.5`

## openclaw Topic-Driven Navigation Loop

Use this as the default control mode:

1. Read latest image from ROS2 topic `/image_raw/compressed` (via `scripts/capture_frame.py` or equivalent topic fetch).
2. openclaw analyzes image and decides movement command.
3. Send one short motion command.
4. Repeat with next frame.

Decision policy:

- target not visible -> `python scripts/control_dog.py turn left 1`
- target on left side -> `python scripts/control_dog.py turn left 1`
- target on right side -> `python scripts/control_dog.py turn right 1`
- target centered and far -> `python scripts/control_dog.py move forward 1`
- target centered and close -> `python scripts/control_dog.py stop`

## Safe Control Rhythm

- Before movement: send `stand_up` once.
- Always use short bursts (`~1s`) and re-decide from a new frame.
- If uncertain, send `stop` first.
- If state looks stale, run `status_dog.py` for raw UDP state visibility.

## Transport Reference

- Client -> server: UDP `8081`
- Server -> client: UDP `8080`
- eCAL topics used by control path: `app_cmd`, `sdk_cmd`, `app_state`

Common UDP payloads:

- velocity: `{"type":"velocity","vx":0.3,"vy":0.0,"yaw_rate":0.0}`
- action: `{"type":"cmd","cmd":138}` (`0x8A` move_mode)
- control right: `{"type":"control_right","right":"sdk"}`

## Autonomous Exploration

Run systematic coverage exploration (saves map + memory):

```bash
python scripts/explore.py                  # default 25 min
python scripts/explore.py --duration 600   # 10 min
python scripts/explore.py --vlm            # + periodic VLM object detection
```

Outputs:
- `data/coverage_map.json` — visited grid cells (0.5m resolution)
- `data/spatial_memory.json` — object sightings (shared with nav_to_target)

## Troubleshooting (important)

If commands are sent but robot does not move:

1. Verify simulator publishes eCAL state (`app_state` at ~50Hz).
2. Verify `dog_sdk_server` is running and receiving UDP client heartbeat.
3. Verify command topics are connected on eCAL.
4. Check protobuf feedback `v_world` (from `app_state` / `sdk_robotstate`):
- `v_world` non-zero => MC is executing movement.
- `v_world` always zero => command path still not effective.

Note: `control_dog.py status` may show `Moving: False` at sampling instant even if the robot just moved. Use eCAL `v_world` as the stronger movement signal.
