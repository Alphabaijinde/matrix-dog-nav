"""Iterative staged exploration until reachable coverage target is met.

This wraps scripts/explore.py in repeated stages:
  - run exploration for N seconds
  - read data/reachability_map.json
  - stop if reachable_coverage >= target
  - otherwise repeat

Rationale: "阶段跑，不断迭代" and always re-evaluate safety/coverage between stages.

Usage:
  source scripts/env_matrix.sh
  python -u scripts/explore_iterate.py --stage_duration 900 --target 0.90
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
DATA_DIR = PROJECT_ROOT / "data"


def read_reachable_coverage() -> float | None:
    p = DATA_DIR / "reachability_map.json"
    if not p.exists():
        return None
    try:
        d = json.loads(p.read_text())
        return float(d.get("reachable_coverage"))
    except Exception:
        return None


def main() -> None:
    ap = argparse.ArgumentParser(description="Iterative staged exploration")
    ap.add_argument("--stage_duration", type=int, default=15 * 60, help="Seconds per stage (default 900)")
    ap.add_argument("--target", type=float, default=0.90, help="Target reachable coverage (default 0.90)")
    ap.add_argument("--max_stages", type=int, default=9999, help="Safety cap for number of stages")
    ap.add_argument("--stride_scale", type=float, default=0.85, help="Exploration stride scale (default 0.85)")
    ap.add_argument("--sleep_between", type=float, default=2.0, help="Seconds between stages")
    args = ap.parse_args()

    stage = 0
    while stage < args.max_stages:
        stage += 1
        print(f"\n[Iter] Stage {stage} — exploring {args.stage_duration}s stride_scale={args.stride_scale:.2f}")

        cmd = [
            "python",
            "-u",
            str(PROJECT_ROOT / "scripts" / "explore.py"),
            "--duration",
            str(args.stage_duration),
            "--stride_scale",
            str(args.stride_scale),
            "--traverse_stairs",
        ]

        t0 = time.time()
        p = subprocess.run(cmd)
        dt = time.time() - t0
        if p.returncode != 0:
            print(f"[Iter] explore.py exited with code={p.returncode} after {dt:.1f}s — stopping")
            return

        cov = read_reachable_coverage()
        if cov is None:
            print("[Iter] Missing reachable_coverage metric — stopping (need reachability_map.json)")
            return

        print(f"[Iter] Reachable coverage now: {cov:.3f} (target {args.target:.3f})")
        if cov >= args.target:
            print("[Iter] Target met — DONE")
            return

        time.sleep(args.sleep_between)

    print(f"[Iter] Reached max_stages={args.max_stages} without meeting target — stopping")


if __name__ == "__main__":
    main()
