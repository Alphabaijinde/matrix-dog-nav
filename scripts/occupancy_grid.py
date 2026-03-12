"""Occupancy grid utilities for exploration coverage metrics.

We maintain a lightweight 2D grid (CELL_SIZE aligned with explore.py) with:
- free cells: observed as traversable (LiDAR ray passes through)
- occupied cells: obstacle endpoints
- danger cells: treated as occupied for reachability (e.g., stair-edge/cliff buffer)

This is intentionally simple (not a full SLAM map). It is used to compute a
reasonable *reachable* denominator for coverage: visited ∩ reachable_free.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Iterable


def world_to_cell(x: float, y: float, cell_size: float) -> tuple[int, int]:
    return (int(math.floor(x / cell_size)), int(math.floor(y / cell_size)))


def bresenham_cells(x0: int, y0: int, x1: int, y1: int) -> list[tuple[int, int]]:
    """Integer grid traversal from (x0,y0) to (x1,y1) inclusive."""
    cells: list[tuple[int, int]] = []

    dx = abs(x1 - x0)
    dy = abs(y1 - y0)
    sx = 1 if x0 < x1 else -1
    sy = 1 if y0 < y1 else -1
    err = dx - dy

    x, y = x0, y0
    while True:
        cells.append((x, y))
        if x == x1 and y == y1:
            break
        e2 = 2 * err
        if e2 > -dy:
            err -= dy
            x += sx
        if e2 < dx:
            err += dx
            y += sy
    return cells


@dataclass
class ReachabilityMetrics:
    reachable_free: int
    visited_reachable: int
    coverage: float


class OccupancyGrid:
    def __init__(self, cell_size: float):
        self.cell_size = float(cell_size)
        self.free: set[tuple[int, int]] = set()
        self.occupied: set[tuple[int, int]] = set()
        self.danger: set[tuple[int, int]] = set()

    def mark_danger_disc(self, cx: int, cy: int, radius_cells: int) -> None:
        r = int(radius_cells)
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx * dx + dy * dy <= r * r:
                    self.danger.add((cx + dx, cy + dy))

    def observe_lidar_points(
        self,
        robot_x: float,
        robot_y: float,
        robot_yaw: float,
        points_xy: Iterable[tuple[float, float]],
        r_max: float,
        occ_padding_m: float = 0.10,
    ) -> None:
        """Update grid from LiDAR points in robot frame (x forward, y left)."""
        cyaw = math.cos(robot_yaw)
        syaw = math.sin(robot_yaw)
        ox, oy = world_to_cell(robot_x, robot_y, self.cell_size)

        for px, py in points_xy:
            r = math.hypot(px, py)
            if r <= 1e-6 or r > r_max:
                continue

            # transform endpoint to world
            wx = robot_x + (px * cyaw - py * syaw)
            wy = robot_y + (px * syaw + py * cyaw)
            ex, ey = world_to_cell(wx, wy, self.cell_size)

            ray = bresenham_cells(ox, oy, ex, ey)
            if not ray:
                continue

            # Mark free along ray excluding last cell (endpoint)
            for c in ray[:-1]:
                if c not in self.occupied and c not in self.danger:
                    self.free.add(c)

            # Mark occupied at endpoint, but don't overwrite danger
            end = ray[-1]
            if end not in self.danger:
                self.occupied.add(end)
                # occupied implies not free
                self.free.discard(end)

            # Optionally expand obstacle slightly (one-cell padding near endpoint)
            if occ_padding_m > 0:
                pad_cells = max(0, int(round(occ_padding_m / self.cell_size)))
                if pad_cells >= 1:
                    ex0, ey0 = end
                    for dx in range(-pad_cells, pad_cells + 1):
                        for dy in range(-pad_cells, pad_cells + 1):
                            cc = (ex0 + dx, ey0 + dy)
                            if cc not in self.danger:
                                self.occupied.add(cc)
                                self.free.discard(cc)

    def reachable_coverage(
        self,
        start_cell: tuple[int, int],
        visited: set[tuple[int, int]],
        max_cells: int = 200_000,
    ) -> ReachabilityMetrics:
        """Flood-fill reachable free space from start_cell."""
        # Allowed cells: free minus occupied/danger.
        blocked = self.occupied | self.danger

        if start_cell in blocked:
            # If start is blocked, treat as no reachable (shouldn't happen).
            return ReachabilityMetrics(reachable_free=0, visited_reachable=0, coverage=0.0)

        # BFS over 4-neighborhood.
        q = [start_cell]
        seen = {start_cell}
        reachable_free = 0
        visited_reachable = 0

        def is_free(c):
            return (c in self.free) and (c not in blocked)

        # We count only cells that have been observed free.
        if is_free(start_cell):
            reachable_free += 1
            if start_cell in visited:
                visited_reachable += 1

        while q and len(seen) < max_cells:
            x, y = q.pop(0)
            for nx, ny in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                c = (nx, ny)
                if c in seen or c in blocked:
                    continue
                # We only expand into observed-free cells.
                if c not in self.free:
                    continue
                seen.add(c)
                q.append(c)
                reachable_free += 1
                if c in visited:
                    visited_reachable += 1

        coverage = (visited_reachable / reachable_free) if reachable_free > 0 else 0.0
        return ReachabilityMetrics(
            reachable_free=reachable_free,
            visited_reachable=visited_reachable,
            coverage=float(coverage),
        )

    def to_dict(self) -> dict:
        return {
            "cell_size": self.cell_size,
            "free_count": len(self.free),
            "occupied_count": len(self.occupied),
            "danger_count": len(self.danger),
            "free": [list(c) for c in self.free],
            "occupied": [list(c) for c in self.occupied],
            "danger": [list(c) for c in self.danger],
        }
