#!/usr/bin/env python3
"""Render coverage_map.json to a heatmap PNG.

Usage:
  python scripts/render_coverage_heatmap.py \
    --in data/coverage_map.json \
    --out /tmp/coverage_heatmap.png

If the input only contains unique visited cells (no per-cell counts), this
renders a binary heatmap (visited=1). If a counts map is present, it renders
counts.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

# 256x3 Turbo colormap (approx, from Google's Turbo). Stored as ints 0-255.
_TURBO = [
    (48, 18, 59),(50, 21, 67),(51, 24, 74),(52, 27, 81),(53, 30, 88),(54, 33, 95),(55, 36, 102),(56, 39, 109),
    (57, 42, 115),(58, 45, 121),(59, 48, 127),(60, 51, 133),(61, 54, 139),(62, 57, 144),(63, 60, 150),(64, 63, 155),
    (65, 66, 160),(66, 69, 165),(67, 72, 170),(68, 75, 174),(69, 78, 179),(70, 81, 183),(71, 84, 187),(72, 87, 191),
    (73, 90, 195),(74, 93, 198),(75, 96, 202),(76, 99, 205),(77, 102, 208),(78, 105, 211),(79, 108, 214),(80, 111, 217),
    (81, 114, 219),(82, 117, 222),(83, 120, 224),(84, 123, 226),(85, 126, 228),(86, 129, 230),(87, 132, 232),(88, 135, 233),
    (89, 138, 235),(90, 141, 236),(91, 144, 237),(92, 147, 238),(93, 150, 239),(94, 153, 240),(95, 156, 241),(96, 159, 241),
    (97, 162, 242),(98, 165, 242),(99, 168, 243),(100, 171, 243),(101, 174, 243),(102, 177, 243),(103, 180, 243),(104, 183, 243),
    (105, 186, 243),(106, 188, 243),(107, 191, 243),(108, 194, 242),(109, 197, 242),(110, 200, 242),(111, 203, 241),(112, 206, 241),
    (113, 208, 240),(114, 211, 240),(115, 214, 239),(116, 217, 238),(117, 219, 237),(118, 222, 236),(119, 225, 235),(120, 227, 234),
    (121, 230, 233),(122, 232, 231),(123, 235, 230),(124, 237, 228),(125, 240, 227),(126, 242, 225),(127, 245, 223),(128, 247, 221),
    (129, 249, 219),(130, 251, 217),(131, 253, 215),(132, 255, 213),(133, 255, 210),(134, 255, 208),(135, 255, 205),(136, 255, 203),
    (137, 255, 200),(138, 255, 197),(139, 255, 194),(140, 255, 191),(141, 255, 188),(142, 255, 185),(143, 255, 182),(144, 255, 179),
    (145, 255, 176),(146, 255, 173),(147, 255, 169),(148, 255, 166),(149, 255, 163),(150, 255, 159),(151, 255, 156),(152, 255, 152),
    (153, 255, 149),(154, 255, 145),(155, 255, 142),(156, 255, 138),(157, 255, 134),(158, 255, 131),(159, 255, 127),(160, 255, 123),
    (161, 255, 120),(162, 255, 116),(163, 255, 112),(164, 255, 108),(165, 255, 104),(166, 255, 100),(167, 255, 96),(168, 255, 92),
    (169, 255, 88),(170, 255, 84),(171, 255, 80),(172, 255, 76),(173, 255, 72),(174, 255, 68),(175, 255, 64),(176, 255, 60),
    (177, 255, 56),(178, 255, 52),(179, 255, 48),(180, 255, 44),(181, 255, 40),(182, 255, 36),(183, 255, 32),(184, 255, 28),
    (185, 255, 24),(186, 255, 20),(187, 255, 16),(188, 255, 12),(189, 255, 8),(190, 255, 4),(191, 254, 0),(192, 252, 0),
    (193, 250, 0),(194, 248, 0),(195, 246, 0),(196, 244, 0),(197, 242, 0),(198, 240, 0),(199, 237, 0),(200, 235, 0),
    (201, 233, 0),(202, 231, 0),(203, 228, 0),(204, 226, 0),(205, 223, 0),(206, 221, 0),(207, 218, 0),(208, 216, 0),
    (209, 213, 0),(210, 210, 0),(211, 208, 0),(212, 205, 0),(213, 202, 0),(214, 199, 0),(215, 197, 0),(216, 194, 0),
    (217, 191, 0),(218, 188, 0),(219, 185, 0),(220, 182, 0),(221, 179, 0),(222, 176, 0),(223, 173, 0),(224, 170, 0),
    (225, 167, 0),(226, 164, 0),(227, 161, 0),(228, 158, 0),(229, 155, 0),(230, 152, 0),(231, 149, 0),(232, 146, 0),
    (233, 142, 0),(234, 139, 0),(235, 136, 0),(236, 133, 0),(237, 130, 0),(238, 126, 0),(239, 123, 0),(240, 120, 0),
    (241, 117, 0),(242, 113, 0),(243, 110, 0),(244, 107, 0),(245, 104, 0),(246, 100, 0),(247, 97, 0),(248, 94, 0),
    (249, 90, 0),(250, 87, 0),(251, 84, 0),(252, 81, 0),(253, 77, 0),(254, 74, 0),(255, 71, 0),(255, 68, 0),
    (255, 64, 0),(255, 61, 0),(255, 58, 0),(255, 55, 0),(255, 52, 0),(255, 49, 0),(255, 46, 0),(255, 43, 0),
    (255, 40, 0),(255, 37, 0),(255, 34, 0),(255, 31, 0),(255, 28, 0),(255, 25, 0),(255, 22, 0),(255, 19, 0),
    (255, 16, 0),(255, 13, 0),(255, 10, 0),(255, 7, 0),(255, 4, 0),(255, 1, 0),(252, 0, 0),(248, 0, 0),
    (244, 0, 0),(240, 0, 0),(236, 0, 0),(232, 0, 0),(228, 0, 0),(224, 0, 0),(220, 0, 0),(216, 0, 0),
    (212, 0, 0),(208, 0, 0),(204, 0, 0),(200, 0, 0),(196, 0, 0),(192, 0, 0),(188, 0, 0),(184, 0, 0),
    (180, 0, 0),(176, 0, 0),(172, 0, 0),(168, 0, 0),(164, 0, 0),(160, 0, 0),(156, 0, 0),(152, 0, 0),
    (148, 0, 0),(144, 0, 0),(140, 0, 0),(136, 0, 0),(132, 0, 0),(128, 0, 0),(124, 0, 0),(120, 0, 0),
]


def load_cells(data: dict):
    # Supported formats:
    # 1) {"cells": [[x,y], ...], "visited_count": N, "cell_size": 0.5}
    # 2) {"counts": {"x,y": n, ...}, ...}
    if "counts" in data and isinstance(data["counts"], dict):
        counts = {}
        for k, v in data["counts"].items():
            xs, ys = k.split(",")
            counts[(int(xs), int(ys))] = int(v)
        return counts

    cells = data.get("cells") or []
    counts = {}
    for c in cells:
        if not isinstance(c, (list, tuple)) or len(c) != 2:
            continue
        x, y = int(c[0]), int(c[1])
        counts[(x, y)] = counts.get((x, y), 0) + 1
    return counts


def render_heatmap(counts: dict[tuple[int, int], int], out_path: Path, title: str = "Coverage heatmap"):
    if not counts:
        raise SystemExit("No cells to render")

    xs = [p[0] for p in counts]
    ys = [p[1] for p in counts]
    min_x, max_x = min(xs), max(xs)
    min_y, max_y = min(ys), max(ys)

    w = max_x - min_x + 1
    h = max_y - min_y + 1

    grid = np.zeros((h, w), dtype=np.float32)
    for (x, y), n in counts.items():
        gx = x - min_x
        gy = y - min_y
        grid[gy, gx] = float(n)

    vmax = float(grid.max()) if grid.max() > 0 else 1.0
    norm = np.clip(grid / vmax, 0.0, 1.0)
    idx = (norm * 255).astype(np.uint8)

    # Map to RGB
    rgb = np.zeros((h, w, 3), dtype=np.uint8)
    lut = np.array(_TURBO + [_TURBO[-1]] * max(0, 256 - len(_TURBO)), dtype=np.uint8)
    rgb[:, :, :] = lut[idx]

    # Scale up for readability
    scale = 8 if max(w, h) < 220 else 4
    img = Image.fromarray(rgb, mode="RGB").resize((w * scale, h * scale), resample=Image.NEAREST)

    # Add a simple legend bar on the right
    bar_w = 18
    bar = np.zeros((h, bar_w, 3), dtype=np.uint8)
    for y in range(h):
        t = y / max(1, (h - 1))
        bar[y, :, :] = lut[int(t * 255)]
    bar_img = Image.fromarray(bar, mode="RGB").resize((bar_w * scale, h * scale), resample=Image.NEAREST)

    # Compose
    pad = 10
    canvas = Image.new("RGB", (img.width + bar_img.width + pad, img.height), (10, 10, 10))
    canvas.paste(img, (0, 0))
    canvas.paste(bar_img, (img.width + pad, 0))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--in", dest="in_path", default="data/coverage_map.json")
    ap.add_argument("--out", dest="out_path", default="/tmp/coverage_heatmap.png")
    ap.add_argument("--title", default="Coverage heatmap")
    args = ap.parse_args()

    in_path = Path(args.in_path)
    data = json.loads(in_path.read_text())
    counts = load_cells(data)
    render_heatmap(counts, Path(args.out_path), title=args.title)
    print(f"Wrote: {args.out_path} (cells={len(counts)})")


if __name__ == "__main__":
    main()
