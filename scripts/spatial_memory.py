"""
Spatial Memory for matrix-dog-nav.

Tracks object sightings with estimated robot pose (dead reckoning).
Provides search direction suggestions when a target is lost.

Inspired by dimos spatio-temporal memory architecture.
"""

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional


# ---------------------------------------------------------------------------
# Pose Tracker
# ---------------------------------------------------------------------------


class PoseTracker:
    """Pose provider.

    Default implementation estimates robot pose via dead reckoning from velocity
    commands, but it can also be *hard-synced* to an external pose source (e.g.
    Odometry) via set_pose().
    """

    def __init__(self):
        self.x: float = 0.0
        self.y: float = 0.0
        self.heading: float = 0.0  # radians, 0 = initial forward direction
        self._last_update: float = time.monotonic()

    def update(self, vx: float, vy: float, yaw_rate: float) -> None:
        """Integrate a velocity command to update pose estimate."""
        now = time.monotonic()
        dt = now - self._last_update
        self._last_update = now

        # Cap dt to avoid large jumps after pauses
        dt = min(dt, 2.0)

        # Rotate body-frame velocity to world frame
        cos_h = math.cos(self.heading)
        sin_h = math.sin(self.heading)
        world_vx = cos_h * vx - sin_h * vy
        world_vy = sin_h * vx + cos_h * vy

        self.x += world_vx * dt
        self.y += world_vy * dt
        self.heading += yaw_rate * dt
        # Normalize heading to [-pi, pi]
        self.heading = math.atan2(math.sin(self.heading), math.cos(self.heading))

    def get_pose(self) -> tuple[float, float, float]:
        """Return (x, y, heading_radians)."""
        return self.x, self.y, self.heading

    def set_pose(self, x: float, y: float, heading: float) -> None:
        """Hard-sync pose from an external source (e.g., /odom)."""
        self.x = float(x)
        self.y = float(y)
        self.heading = float(heading)
        self._last_update = time.monotonic()

    def reset(self) -> None:
        self.x = 0.0
        self.y = 0.0
        self.heading = 0.0
        self._last_update = time.monotonic()


# ---------------------------------------------------------------------------
# Sighting Record
# ---------------------------------------------------------------------------


@dataclass
class ObjectSighting:
    """A single observation of an object."""

    label: str
    robot_x: float
    robot_y: float
    robot_heading: float  # radians at time of sighting

    # Bearing to target in world frame (absolute angle)
    world_bearing: float  # radians

    # Rough distance proxy: 1 / sqrt(bbox_area_ratio)
    distance_estimate: float

    # Raw vision data
    bbox_center_x_norm: float  # normalized [0, 1] center x in image
    bbox_area_ratio: float

    timestamp: float = field(default_factory=time.time)

    def age(self) -> float:
        return time.time() - self.timestamp

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ObjectSighting":
        return cls(**d)


# ---------------------------------------------------------------------------
# Spatial Memory
# ---------------------------------------------------------------------------


class SpatialMemory:
    """
    Stores and queries object sightings with estimated spatial context.

    Usage:
        memory = SpatialMemory()

        # When a target is seen in nav loop:
        memory.record_sighting(
            label="red chair",
            bbox_center_x=320,
            image_width=640,
            bbox_area_ratio=0.08,
            pose_tracker=tracker,
        )

        # When target is lost, get suggested search heading:
        heading = memory.get_best_heading("red chair")
        if heading is not None:
            # turn robot toward `heading` (absolute world frame)
            ...
    """

    def __init__(self, persist_path: Optional[str] = None):
        self._sightings: list[ObjectSighting] = []
        self._persist_path = Path(persist_path) if persist_path else None
        if self._persist_path and self._persist_path.exists():
            self.load()

    # ------------------------------------------------------------------
    # Recording
    # ------------------------------------------------------------------

    def record_sighting(
        self,
        label: str,
        bbox_center_x: float,
        image_width: float,
        bbox_area_ratio: float,
        pose_tracker: PoseTracker,
        camera_hfov_deg: float = 70.0,
        distance_m: Optional[float] = None,
    ) -> None:
        """
        Record an observation of `label` from the current robot pose.

        Args:
            bbox_center_x:  pixel x of bbox center in the image
            image_width:    full image width in pixels
            bbox_area_ratio: normalized bbox area (0-1)
            pose_tracker:   current robot pose
            camera_hfov_deg: horizontal field of view of camera in degrees
            distance_m:     real depth-sensor distance (metres). When provided,
                            used directly; otherwise estimated from bbox_area_ratio.
        """
        x, y, heading = pose_tracker.get_pose()

        # Bearing of target relative to robot forward direction
        norm_offset = (bbox_center_x / image_width) - 0.5  # [-0.5, 0.5]
        hfov_rad = math.radians(camera_hfov_deg)
        relative_bearing = norm_offset * hfov_rad  # radians relative to forward

        # Absolute world bearing
        world_bearing = heading + relative_bearing
        world_bearing = math.atan2(math.sin(world_bearing), math.cos(world_bearing))

        # P0-3: use real depth when available, fall back to area-based estimate
        if distance_m is not None and distance_m > 0.1:
            distance_estimate = distance_m
            source = f"{distance_m:.2f}m (depth)"
        else:
            distance_estimate = 1.0 / math.sqrt(max(bbox_area_ratio, 1e-4))
            source = f"{distance_estimate:.1f}m (area est.)"

        sighting = ObjectSighting(
            label=label.lower(),
            robot_x=x,
            robot_y=y,
            robot_heading=heading,
            world_bearing=world_bearing,
            distance_estimate=distance_estimate,
            bbox_center_x_norm=bbox_center_x / image_width,
            bbox_area_ratio=bbox_area_ratio,
        )
        self._sightings.append(sighting)
        print(
            f"[Memory] Recorded '{label}' at pose ({x:.2f}, {y:.2f}) "
            f"bearing={math.degrees(world_bearing):.1f}° dist={source}"
        )

        if self._persist_path:
            self.save()

    # ------------------------------------------------------------------
    # Querying
    # ------------------------------------------------------------------

    def get_sightings(
        self, label: str, max_age_sec: float = 300.0
    ) -> list[ObjectSighting]:
        """Return all recent sightings of `label`, newest first."""
        label = label.lower()
        now = time.time()
        matches = [
            s
            for s in self._sightings
            if s.label == label and (now - s.timestamp) <= max_age_sec
        ]
        return sorted(matches, key=lambda s: s.timestamp, reverse=True)

    def get_best_heading(
        self,
        label: str,
        pose_tracker: PoseTracker,
        max_age_sec: float = 300.0,
    ) -> Optional[float]:
        """
        Return the absolute world heading (radians) toward the best known
        location of `label`, or None if no memory exists.

        Strategy: pick the most recent sighting with the largest bbox
        (most confident / closest observation) and compute heading from
        current robot position to the estimated target world position.
        """
        sightings = self.get_sightings(label, max_age_sec)
        if not sightings:
            return None

        # Score: recency * area_ratio (prefer recent + close sightings)
        best = max(
            sightings,
            key=lambda s: s.bbox_area_ratio / (1.0 + s.age() / 60.0),
        )

        # Target's estimated world position at time of sighting
        target_x = best.robot_x + best.distance_estimate * math.cos(best.world_bearing)
        target_y = best.robot_y + best.distance_estimate * math.sin(best.world_bearing)

        # Current robot position
        cur_x, cur_y, _ = pose_tracker.get_pose()

        # Heading from current position to estimated target position
        dx = target_x - cur_x
        dy = target_y - cur_y
        heading = math.atan2(dy, dx)

        age_str = f"{best.age():.0f}s ago"
        print(
            f"[Memory] Best candidate for '{label}': {age_str}, "
            f"area={best.bbox_area_ratio:.3f} → heading {math.degrees(heading):.1f}°"
        )
        return heading

    def heading_to_turn_rate(
        self,
        target_heading: float,
        current_heading: float,
        max_yaw_rate: float = 0.5,
        p_gain: float = 1.2,
    ) -> float:
        """Convert a target world heading to a yaw_rate command."""
        error = target_heading - current_heading
        # Normalize to [-pi, pi]
        error = math.atan2(math.sin(error), math.cos(error))
        rate = p_gain * error
        return max(-max_yaw_rate, min(max_yaw_rate, rate))

    def knows_about(self, label: str, max_age_sec: float = 300.0) -> bool:
        """True if there is at least one recent sighting of this label."""
        return len(self.get_sightings(label, max_age_sec)) > 0

    # ------------------------------------------------------------------
    # Maintenance
    # ------------------------------------------------------------------

    def forget_old(self, max_age_sec: float = 600.0) -> int:
        """Remove sightings older than max_age_sec. Returns count removed."""
        before = len(self._sightings)
        cutoff = time.time() - max_age_sec
        self._sightings = [s for s in self._sightings if s.timestamp >= cutoff]
        removed = before - len(self._sightings)
        if removed:
            print(f"[Memory] Pruned {removed} old sighting(s)")
        return removed

    def clear(self, label: Optional[str] = None) -> None:
        """Clear all sightings, or only those matching `label`."""
        if label:
            self._sightings = [
                s for s in self._sightings if s.label != label.lower()
            ]
        else:
            self._sightings = []

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: Optional[str] = None) -> None:
        target = Path(path) if path else self._persist_path
        if target is None:
            return
        target.parent.mkdir(parents=True, exist_ok=True)
        data = [s.to_dict() for s in self._sightings]
        target.write_text(json.dumps(data, indent=2))

    def load(self, path: Optional[str] = None) -> None:
        target = Path(path) if path else self._persist_path
        if target is None or not target.exists():
            return
        try:
            data = json.loads(target.read_text())
            self._sightings = [ObjectSighting.from_dict(d) for d in data]
            print(f"[Memory] Loaded {len(self._sightings)} sighting(s) from {target}")
        except Exception as e:
            print(f"[Memory] Failed to load {target}: {e}")

    # ------------------------------------------------------------------
    # Diagnostics
    # ------------------------------------------------------------------

    def summary(self) -> str:
        if not self._sightings:
            return "[Memory] Empty"

        from collections import Counter

        counts = Counter(s.label for s in self._sightings)
        lines = ["[Memory] Known objects:"]
        for label, count in counts.most_common():
            recent = self.get_sightings(label)
            if recent:
                last = recent[0]
                lines.append(
                    f"  '{label}': {count} sighting(s), "
                    f"last {last.age():.0f}s ago, "
                    f"area={last.bbox_area_ratio:.3f}"
                )
        return "\n".join(lines)
