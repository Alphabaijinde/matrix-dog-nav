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

Before any ROS2 command, load:

`source scripts/env_matrix.sh`

Preferred one-shot readiness command:

`bash scripts/ensure_matrix_ready.sh`

## Startup Order (must follow)

1. Start MATRiX simulation (`run_sim.sh`).
2. Start `dog_sdk_server` with `bash scripts/start_dog_sdk_server.sh`.
3. Run `python scripts/preflight_check.py` and require `PRECHECK PASSED`.
4. Run control scripts (`control_dog.py`, `capture_frame.py`, etc.).

The startup script uses the local supervisor:

`/home/user/.openclaw/workspace/run_dog_sdk_server_supervised.sh`

## Quick Commands

- Ensure env + sdk server + preflight: `bash scripts/ensure_matrix_ready.sh`
- Load ROS env: `source scripts/env_matrix.sh`
- Start dog sdk server: `bash scripts/start_dog_sdk_server.sh`
- Preflight: `python scripts/preflight_check.py`
- Escape wall/corner trap: `bash scripts/escape_corner.sh`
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

- Before any movement task, require `python scripts/preflight_check.py` to pass.
- Before movement: send `stand_up` once (or let `control_dog.py` preflight stand automatically).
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

Before launching exploration, inspect one fresh frame. If the robot is visibly
pressed against a wall, pillar, or narrow gap, do not start `explore.py`
immediately. Run:

```bash
bash scripts/escape_corner.sh
```

Then inspect the after-image. Only start exploration once the main view is no
longer dominated by near-field wall/pillar surfaces.

Run systematic coverage exploration (saves map + memory):

```bash
python scripts/explore.py                  # default 25 min
python scripts/explore.py --duration 600   # 10 min
python scripts/explore.py --vlm            # + periodic VLM object detection
python scripts/explore.py --find_stairs    # explore and stop early once stairs are found
```

Outputs:
- `data/coverage_map.json` — visited grid cells (0.5m resolution)
- `data/spatial_memory.json` — object sightings (shared with nav_to_target)
- `data/stair_detection.json` — latest stair detection pose when `--find_stairs` succeeds

Notes:
- `explore.py` now defaults to a larger stride (`--stride_scale 1.25`) to cover ground faster.
- For autonomous stair search, prefer:

```bash
source scripts/env_matrix.sh
python -u scripts/explore.py --duration 900 --keepalive --find_stairs
```

- In `--find_stairs` mode, exploration stops early only after stairs are detected
  reliably across multiple frames; a single noisy sighting is ignored.

## Stuck Detection (explore.py)

`explore.py` now integrates velocity-based stuck detection via `StuckDetector`.
Instead of waiting 4 minutes without a new coverage cell, it compares commanded
vs actual velocity from odometry every control cycle:

| Level | Threshold | Response |
|-------|-----------|----------|
| MINOR | 2s stuck | Small yaw nudge (0.3 rad/s × 0.4s), then continue |
| MODERATE | 5s stuck | → `RECOVER` state (back up + turn) |
| SEVERE | 10s stuck | → `RECOVER` state |
| CRITICAL | 20s stuck | → `RECOVER` state |

The 4-minute coverage-timeout fallback remains as a last resort (e.g. if odom
is unavailable or the robot is spinning in place visiting no new cells).

## Stair Climb

Recommended stair workflow:

1. `bash scripts/ensure_matrix_ready.sh`
2. If the current view is trapped against a wall/pillar, run `bash scripts/escape_corner.sh`
3. Turn/scan until the stairs are back in view
4. Run:

```bash
source scripts/env_matrix.sh
python -u scripts/stair_climb_local_vision.py
```

`stair_climb_local_vision.py` now performs a startup alignment phase before the
main climb loop. It uses depth gradient edge detection to measure the full
horizontal extent of the staircase (`stair_bounds_depth`), then commands
simultaneous **vy (lateral crab-walk) + yaw_rate** to center the robot on the
stair middle before climbing.

Alignment parameters:
- Lateral correction: `vy = -(cx_norm - 0.5) × 0.35`, capped at ±0.18 m/s
- Yaw correction: gain 0.6, max ±0.28 rad/s (supporting role)
- Alignment confirmed for 4 consecutive frames within ±0.08 of center
- Stairs must span ≥25% of image width to be valid (avoids side-view false positives)

Additional hard guards apply during the climb:
- If the stairs are still too far off-center, the script refuses to enter climb pulses.
- If the stairs were close and then disappear for too long, the script aborts instead of continuing blindly.
- If the robot keeps approaching from the side with a large offset, the script aborts with a side-pass risk.

Each stair attempt is appended to:

`data/stair_attempts.jsonl`

This log is intended to accumulate reusable failure patterns for future tuning
instead of relying on ad-hoc operator memory.
Abort cases such as `side_pass_risk` and `lost_stairs_after_close` are flushed
to this log immediately when triggered.

## Troubleshooting (important)

If commands are sent but robot does not move:

1. Verify simulator publishes eCAL state (`app_state` at ~50Hz).
2. Run `python scripts/preflight_check.py`.
3. Verify `dog_sdk_server` is running and receiving UDP client heartbeat.
4. Verify command topics are connected on eCAL.
5. Check protobuf feedback `v_world` (from `app_state` / `sdk_robotstate`):
- `v_world` non-zero => MC is executing movement.
- `v_world` always zero => command path still not effective.

OpenClaw rule:
- Do not send motion commands, `explore.py`, or stair-climb scripts until:
  1. `bash scripts/ensure_matrix_ready.sh`
  2. It ends with `PRECHECK PASSED`
- If the live frame shows the robot stuck against a wall/pillar, run
  `bash scripts/escape_corner.sh` before `explore.py`.

Note: `control_dog.py status` may show `Moving: False` at sampling instant even if the robot just moved. Use eCAL `v_world` as the stronger movement signal.
