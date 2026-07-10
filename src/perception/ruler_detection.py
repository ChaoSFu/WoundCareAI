"""Lightweight ruler detection for wound quantification calibration.

This detector intentionally avoids heavy CV dependencies. It targets the common
clinical capture pattern used by this project: an L-shaped paper/plastic ruler
visible near the wound. The returned points are candidates and should remain
editable in the UI.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any


def _contiguous_intervals(values, threshold: float, min_len: int) -> list[tuple[int, int, float]]:
    intervals: list[tuple[int, int, float]] = []
    start: int | None = None
    for idx, value in enumerate(values):
        if value >= threshold and start is None:
            start = idx
        is_last = idx == len(values) - 1
        if start is not None and (value < threshold or is_last):
            end = idx if value < threshold else idx + 1
            if end - start >= min_len:
                intervals.append((start, end, float(values[start:end].mean())))
            start = None
    return intervals


def _peak_band(values, *, window: int, min_len: int, threshold_floor: float) -> tuple[int, int, float]:
    import numpy as np

    if len(values) < window:
        raise ValueError("Projection signal is too short.")
    kernel = np.ones(window, dtype=float) / float(window)
    smoothed = np.convolve(np.asarray(values, dtype=float), kernel, mode="same")
    center = int(smoothed.argmax())
    threshold = max(threshold_floor, float(smoothed[center]) * 0.55)
    start = center
    while start > 0 and smoothed[start - 1] >= threshold:
        start -= 1
    end = center + 1
    while end < len(smoothed) and smoothed[end] >= threshold:
        end += 1
    if end - start < min_len:
        raise ValueError("Detected ruler band is too narrow.")
    return start, end, float(smoothed[start:end].mean())


def _fit_line_x_from_y(points: list[tuple[float, float]]) -> tuple[float, float]:
    import numpy as np

    ys = np.array([p[1] for p in points], dtype=float)
    xs = np.array([p[0] for p in points], dtype=float)
    slope, intercept = np.polyfit(ys, xs, 1)
    return float(slope), float(intercept)


def _fit_line_y_from_x(points: list[tuple[float, float]]) -> tuple[float, float]:
    import numpy as np

    xs = np.array([p[0] for p in points], dtype=float)
    ys = np.array([p[1] for p in points], dtype=float)
    slope, intercept = np.polyfit(xs, ys, 1)
    return float(slope), float(intercept)


def _intersection(
    vertical_line: tuple[float, float],
    horizontal_line: tuple[float, float],
) -> tuple[float, float]:
    # vertical line: x = a*y + b; horizontal line: y = c*x + d
    a, b = vertical_line
    c, d = horizontal_line
    denom = 1.0 - a * c
    if abs(denom) < 1e-6:
        raise ValueError("Detected ruler axes are nearly parallel.")
    y = (c * b + d) / denom
    x = a * y + b
    return float(x), float(y)


def _estimate_tick_spacing(signal, min_lag: int, max_lag: int) -> tuple[float, float]:
    import numpy as np

    values = np.asarray(signal, dtype=float)
    if values.size < max_lag * 3:
        raise ValueError("Ruler tick signal is too short.")
    values = values - values.mean()
    std = values.std()
    if std <= 1e-6:
        raise ValueError("Ruler tick signal is too flat.")
    values = values / std

    scores: list[tuple[float, int]] = []
    for lag in range(min_lag, max_lag + 1):
        left = values[:-lag]
        right = values[lag:]
        if left.size < 8:
            continue
        score = float((left * right).mean())
        scores.append((score, lag))
    if not scores:
        raise ValueError("Unable to estimate ruler tick spacing.")

    scores.sort(reverse=True)
    best_score, best_lag = scores[0]
    if best_score < 0.08:
        raise ValueError("Ruler tick spacing confidence is too low.")
    return float(best_lag), max(0.0, min(1.0, best_score))


def _unit_from_horizontal_line(line: tuple[float, float]) -> tuple[float, float]:
    slope, _ = line
    norm = math.hypot(1.0, slope)
    return 1.0 / norm, slope / norm


def _unit_from_vertical_line(line: tuple[float, float]) -> tuple[float, float]:
    slope, _ = line
    norm = math.hypot(slope, 1.0)
    # Move upward from the L-corner.
    return -slope / norm, -1.0 / norm


def detect_l_ruler_calibration(
    image_path: Path,
    *,
    real_x_mm: float = 50.0,
    real_y_mm: float = 50.0,
) -> dict[str, Any]:
    """Return an editable calibration candidate from an L-shaped ruler image."""

    import numpy as np
    from PIL import Image

    image = Image.open(image_path).convert("RGB")
    original_width, original_height = image.size
    max_dim = max(original_width, original_height)
    scale = 1.0
    if max_dim > 1400:
        scale = 1400.0 / max_dim
        image = image.resize(
            (int(original_width * scale), int(original_height * scale)),
            Image.Resampling.BILINEAR,
        )

    rgb = np.asarray(image, dtype=np.float32) / 255.0
    gray = np.asarray(image.convert("L"), dtype=np.float32)
    height, width = gray.shape
    max_rgb = rgb.max(axis=2)
    min_rgb = rgb.min(axis=2)
    saturation = (max_rgb - min_rgb) / (max_rgb + 1e-6)

    # Prefer bright, low-saturation ruler material. The previous relaxed mask
    # could absorb skin or background in dim photos and create bad candidates.
    paper_mask = (saturation < 0.24) & (gray > 105) & (gray < 245)
    if paper_mask.mean() < 0.01:
        paper_mask = (saturation < 0.28) & (gray > 85) & (gray < 245)
    col_ratio = paper_mask.mean(axis=0)
    row_ratio = paper_mask.mean(axis=1)
    try:
        vertical_band = _peak_band(
            col_ratio,
            window=max(24, width // 32),
            min_len=max(16, width // 90),
            threshold_floor=0.32,
        )
        horizontal_band = _peak_band(
            row_ratio,
            window=max(24, height // 32),
            min_len=max(16, height // 90),
            threshold_floor=0.32,
        )
    except ValueError:
        col_intervals = _contiguous_intervals(col_ratio, 0.24, max(16, width // 80))
        row_intervals = _contiguous_intervals(row_ratio, 0.24, max(16, height // 80))
        if not col_intervals or not row_intervals:
            raise ValueError("No ruler-like low-saturation bands were detected.")
        vertical_band = max(col_intervals, key=lambda item: (item[2], item[1] - item[0]))
        horizontal_band = max(row_intervals, key=lambda item: (item[2], item[1] - item[0]))
    vx0, vx1, v_score = vertical_band
    hy0, hy1, h_score = horizontal_band

    if vx1 - vx0 < width * 0.04 or hy1 - hy0 < height * 0.04:
        raise ValueError("Detected ruler bands are too small.")

    vertical_edges: list[tuple[float, float]] = []
    y_stop = min(hy0, height)
    for y in range(0, y_stop):
        xs = np.where(paper_mask[y, max(0, vx0 - 8) : min(width, vx1 + 20)])[0]
        if xs.size:
            vertical_edges.append((float(max(0, vx0 - 8) + xs.max()), float(y)))

    horizontal_edges: list[tuple[float, float]] = []
    x_start = max(vx1, 0)
    for x in range(x_start, width):
        ys = np.where(paper_mask[max(0, hy0 - 20) : min(height, hy1 + 8), x])[0]
        if ys.size:
            horizontal_edges.append((float(x), float(max(0, hy0 - 20) + ys.min())))

    used_edge_fallback = len(vertical_edges) < height * 0.08 or len(horizontal_edges) < width * 0.08
    if len(vertical_edges) >= 8:
        vertical_line = _fit_line_x_from_y(vertical_edges)
    else:
        # In low-contrast or shadowed captures the ruler material can still be
        # detected while its precise edge cannot. Return a conservative
        # editable candidate instead of failing the whole workflow.
        vertical_line = (0.0, float(vx1))
    if len(horizontal_edges) >= 8:
        horizontal_line = _fit_line_y_from_x(horizontal_edges)
    else:
        horizontal_line = (0.0, float(hy0))
    origin_x, origin_y = _intersection(vertical_line, horizontal_line)

    dark_mask = (gray < 105) & (saturation < 0.55)
    h_strip = dark_mask[max(0, hy0 - 8) : min(height, hy0 + max(45, (hy1 - hy0) // 2)), max(0, int(origin_x)) : width]
    v_strip = dark_mask[0 : min(height, int(origin_y)), max(0, vx1 - max(45, (vx1 - vx0) // 2)) : min(width, vx1 + 20)]
    try:
        tick_x, tick_conf_x = _estimate_tick_spacing(h_strip.mean(axis=0), 5, max(12, min(45, width // 16)))
    except ValueError as exc:
        raise ValueError(
            "Unable to reliably estimate horizontal ruler tick spacing. Please use manual calibration."
        ) from exc
    try:
        tick_y, tick_conf_y = _estimate_tick_spacing(v_strip.mean(axis=1), 5, max(12, min(45, height // 16)))
    except ValueError as exc:
        raise ValueError(
            "Unable to reliably estimate vertical ruler tick spacing. Please use manual calibration."
        ) from exc

    ux, uy = _unit_from_horizontal_line(horizontal_line)
    vx, vy = _unit_from_vertical_line(vertical_line)
    x_dist = tick_x * real_x_mm
    y_dist = tick_y * real_y_mm
    x_point = (origin_x + ux * x_dist, origin_y + uy * x_dist)
    y_point = (origin_x + vx * y_dist, origin_y + vy * y_dist)

    def unscale(point: tuple[float, float]) -> dict[str, float]:
        return {
            "x": round(point[0] / scale, 2),
            "y": round(point[1] / scale, 2),
        }

    quality = min(1.0, max(0.0, (v_score + h_score) / 2.0 * 0.6 + (tick_conf_x + tick_conf_y) / 2.0 * 0.4))
    if used_edge_fallback:
        quality *= 0.62
    quality = round(quality, 3)
    return {
        "method": "auto_l_ruler_candidate",
        "origin": unscale((origin_x, origin_y)),
        "x_point": unscale(x_point),
        "y_point": unscale(y_point),
        "real_x_mm": real_x_mm,
        "real_y_mm": real_y_mm,
        "scale_x_mm_per_pixel": round(real_x_mm / (x_dist / scale), 6),
        "scale_y_mm_per_pixel": round(real_y_mm / (y_dist / scale), 6),
        "pixel_dist_x": round(x_dist / scale, 2),
        "pixel_dist_y": round(y_dist / scale, 2),
        "quality_score": quality,
        "detection": {
            "tick_px_x": round(tick_x / scale, 2),
            "tick_px_y": round(tick_y / scale, 2),
            "tick_confidence_x": round(tick_conf_x, 3),
            "tick_confidence_y": round(tick_conf_y, 3),
            "ruler_band_score_x": round(float(h_score), 3),
            "ruler_band_score_y": round(float(v_score), 3),
            "used_edge_fallback": used_edge_fallback,
            "used_tick_fallback": False,
            "note": (
                "Low-confidence edge fallback; visually adjust and confirm before measurement."
                if used_edge_fallback
                else "Candidate only; visually confirm before measurement."
            ),
        },
    }
