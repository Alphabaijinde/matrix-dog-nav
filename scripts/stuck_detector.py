"""
Velocity-based stuck detector for matrix-dog-nav.

Compares commanded velocity vs actual odom velocity to detect wall contact
within 2 seconds — much faster than coverage-based detection (4 min).

Graded response levels:
  OK       — moving as expected
  MINOR    — 2s stuck  → small yaw correction
  MODERATE — 5s stuck  → back + turn (RECOVER)
  SEVERE   — 10s stuck → large spin (180°)
  CRITICAL — 20s stuck → stop + log, wait for human

Usage in a control loop:
    detector = StuckDetector()
    ...
    detector.notify_cmd(vx, vy, yaw_rate)   # every time you send a command
    detector.update_actual(odom_vx)          # every time you read odom
    level = detector.check()
    if level >= StuckLevel.MODERATE:
        # trigger RECOVER
"""

import time
from enum import IntEnum
from typing import Optional


class StuckLevel(IntEnum):
    OK       = 0
    MINOR    = 1   # 2s  — small correction
    MODERATE = 2   # 5s  — back + turn
    SEVERE   = 3   # 10s — large spin
    CRITICAL = 4   # 20s — stop and log


# Ordered longest-first for threshold lookup
_THRESHOLDS: list[tuple[float, StuckLevel]] = [
    (20.0, StuckLevel.CRITICAL),
    (10.0, StuckLevel.SEVERE),
    (5.0,  StuckLevel.MODERATE),
    (2.0,  StuckLevel.MINOR),
]

# Minimum commanded speed to consider "forward intent"
CMD_THRESHOLD = 0.12   # m/s

# Maximum actual speed that still counts as "stuck"
ACTUAL_THRESHOLD = 0.04  # m/s


class StuckDetector:
    def __init__(self):
        self._cmd_vx: float = 0.0
        self._actual_vx: float = 0.0
        self._stuck_since: Optional[float] = None

    # ------------------------------------------------------------------
    # Update interface
    # ------------------------------------------------------------------

    def notify_cmd(self, vx: float, vy: float = 0.0, yaw_rate: float = 0.0) -> None:
        """Call every time a velocity command is sent to the robot."""
        self._cmd_vx = vx
        if abs(vx) < CMD_THRESHOLD:
            # Not commanding forward — reset timer
            self._stuck_since = None

    def update_actual(self, actual_vx: float) -> None:
        """Call every time odom velocity is read."""
        self._actual_vx = actual_vx

    # ------------------------------------------------------------------
    # Check
    # ------------------------------------------------------------------

    def check(self) -> StuckLevel:
        """
        Return current stuck level based on cmd vs actual velocity.
        Call this in your control loop after update_actual().
        """
        cmd_vx = self._cmd_vx

        # No meaningful forward command — not stuck
        if abs(cmd_vx) < CMD_THRESHOLD:
            self._stuck_since = None
            return StuckLevel.OK

        # Check if moving in the commanded direction
        expected_sign = 1.0 if cmd_vx > 0 else -1.0
        motion_in_cmd_dir = self._actual_vx * expected_sign

        if motion_in_cmd_dir > ACTUAL_THRESHOLD:
            # Moving as expected — clear timer
            self._stuck_since = None
            return StuckLevel.OK

        # Stuck: velocity not matching command
        now = time.monotonic()
        if self._stuck_since is None:
            self._stuck_since = now

        duration = now - self._stuck_since
        for threshold_sec, level in _THRESHOLDS:
            if duration >= threshold_sec:
                return level

        return StuckLevel.OK

    def stuck_duration(self) -> float:
        """How long we've been stuck (0 if not stuck)."""
        if self._stuck_since is None:
            return 0.0
        return time.monotonic() - self._stuck_since

    def reset(self) -> None:
        """Call after a successful recovery manoeuvre."""
        self._stuck_since = None
        self._cmd_vx = 0.0
