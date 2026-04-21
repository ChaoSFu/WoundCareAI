"""Polygon conversion helpers for wound segmentation masks.

The early annotation workflow keeps binary masks for compatibility with
downstream tooling, but stores a polygon view as the editable wound boundary.
This is intentionally lightweight and dependency-free so it works in the base
workflow environment.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np

from .mask_io import compute_bbox

Point = list[float]


def largest_connected_component(mask: np.ndarray) -> np.ndarray:
    """Return only the largest 4-connected foreground component."""

    binary = (mask > 0).astype(np.uint8)
    height, width = binary.shape[:2]
    visited = np.zeros((height, width), dtype=bool)
    best: list[tuple[int, int]] = []

    for start_y, start_x in zip(*np.where(binary > 0), strict=False):
        if visited[start_y, start_x]:
            continue
        queue = [(int(start_y), int(start_x))]
        visited[start_y, start_x] = True
        component: list[tuple[int, int]] = []
        for y, x in queue:
            component.append((y, x))
            for next_y, next_x in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if (
                    0 <= next_y < height
                    and 0 <= next_x < width
                    and binary[next_y, next_x] > 0
                    and not visited[next_y, next_x]
                ):
                    visited[next_y, next_x] = True
                    queue.append((next_y, next_x))
        if len(component) > len(best):
            best = component

    output = np.zeros_like(binary)
    if best:
        ys, xs = zip(*best, strict=False)
        output[np.array(ys), np.array(xs)] = 1
    return output


def mask_to_primary_polygon(mask: np.ndarray, *, max_points: int = 72) -> list[Point]:
    """Approximate the largest mask component as one continuous polygon.

    This favors a practical editable boundary over exact pixel-level contour
    fidelity. If the contour is too small or sparse, it falls back to the
    component bounding box so the UI always has an editable polygon.
    """

    component = largest_connected_component(mask)
    ys, xs = np.where(component > 0)
    if len(xs) == 0 or len(ys) == 0:
        return []

    height, width = component.shape[:2]
    boundary: list[tuple[float, float]] = []
    for y, x in zip(ys, xs, strict=False):
        touches_background = (
            y == 0
            or x == 0
            or y == height - 1
            or x == width - 1
            or component[y - 1, x] == 0
            or component[min(y + 1, height - 1), x] == 0
            or component[y, x - 1] == 0
            or component[y, min(x + 1, width - 1)] == 0
        )
        if touches_background:
            boundary.append((float(x), float(y)))

    if not boundary:
        x1, y1, x2, y2 = compute_bbox(component)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]

    center_x = float(xs.mean())
    center_y = float(ys.mean())
    bin_count = max(12, min(max_points, int(np.sqrt(len(boundary)) * 1.8)))
    bins: list[tuple[float, float, float, float] | None] = [None] * bin_count
    for x, y in boundary:
        angle = float(np.arctan2(y - center_y, x - center_x))
        normalized = (angle + np.pi) / (2 * np.pi)
        index = min(bin_count - 1, int(normalized * bin_count))
        distance = float(np.hypot(x - center_x, y - center_y))
        current = bins[index]
        if current is None or distance > current[3]:
            bins[index] = (x, y, angle, distance)

    points = [[round(x, 2), round(y, 2)] for x, y, _angle, _distance in sorted(filter(None, bins), key=lambda p: p[2])]
    if len(points) < 3:
        x1, y1, x2, y2 = compute_bbox(component)
        return [[x1, y1], [x2, y1], [x2, y2], [x1, y2]]
    return points


def polygon_payload(
    *,
    image_id: str,
    mask: np.ndarray,
    mask_path: str = "",
    source: str = "mask",
    model_name: str = "",
) -> dict[str, Any]:
    """Build a JSON-serializable polygon payload for one mask."""

    polygon = mask_to_primary_polygon(mask)
    component = largest_connected_component(mask)
    height, width = mask.shape[:2]
    return {
        "image_id": image_id,
        "source": source,
        "model_name": model_name,
        "mask_path": mask_path,
        "image_size": {"width": int(width), "height": int(height)},
        "polygons": [
            {
                "label": "wound",
                "is_primary": True,
                "points": polygon,
                "bbox": compute_bbox(component),
                "area_px": int(component.sum()),
            }
        ]
        if polygon
        else [],
    }


def save_polygon_json(payload: dict[str, Any], path: Path) -> Path:
    """Write a polygon payload as UTF-8 JSON."""

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")
    return path
