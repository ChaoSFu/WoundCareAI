"""Geometric quantification of wound masks."""

from __future__ import annotations

import numpy as np


def compute_measurements(
    mask_array: np.ndarray,
    scale_x_mm_per_pixel: float,
    scale_y_mm_per_pixel: float,
) -> dict[str, float]:
    """Compute geometric measurements from a binary wound mask.

    Requires only numpy — no skimage or cv2.

    Args:
        mask_array: 2-D array (H x W), non-zero = wound.
        scale_x_mm_per_pixel: Horizontal mm per pixel from ruler calibration.
        scale_y_mm_per_pixel: Vertical mm per pixel from ruler calibration.

    Returns:
        Dict with area_cm2, perimeter_cm, max_length_cm, max_width_cm.
    """
    mask = mask_array.astype(bool)
    pixel_count = int(np.sum(mask))
    if pixel_count == 0:
        return {"area_cm2": 0.0, "perimeter_cm": 0.0, "max_length_cm": 0.0, "max_width_cm": 0.0}

    area_mm2 = pixel_count * scale_x_mm_per_pixel * scale_y_mm_per_pixel
    area_cm2 = round(area_mm2 / 100.0, 4)

    boundary = _count_boundary_pixels(mask)
    avg_scale_mm = (scale_x_mm_per_pixel + scale_y_mm_per_pixel) / 2.0
    perimeter_cm = round(boundary * avg_scale_mm / 10.0, 4)

    if pixel_count < 2:
        dim = round(avg_scale_mm / 10.0, 4)
        return {"area_cm2": area_cm2, "perimeter_cm": perimeter_cm, "max_length_cm": dim, "max_width_cm": dim}

    ys, xs = np.where(mask)
    coords = np.column_stack(
        [xs.astype(float) * scale_x_mm_per_pixel, ys.astype(float) * scale_y_mm_per_pixel]
    )
    centered = coords - coords.mean(axis=0)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    pc1 = vt[0]
    pc2 = vt[1] if vt.shape[0] >= 2 else np.array([-pc1[1], pc1[0]])
    proj1 = centered @ pc1
    proj2 = centered @ pc2
    max_length_cm = round(float(proj1.max() - proj1.min()) / 10.0, 4)
    max_width_cm = round(float(proj2.max() - proj2.min()) / 10.0, 4)

    return {
        "area_cm2": area_cm2,
        "perimeter_cm": perimeter_cm,
        "max_length_cm": max_length_cm,
        "max_width_cm": max_width_cm,
    }


def _count_boundary_pixels(mask: np.ndarray) -> int:
    """Count 4-connected boundary pixels (wound pixels with at least one background neighbor)."""
    padded = np.pad(mask, 1, constant_values=False)
    all_4_filled = (
        padded[:-2, 1:-1]
        & padded[2:, 1:-1]
        & padded[1:-1, :-2]
        & padded[1:-1, 2:]
    )
    return int(np.sum(mask & ~all_4_filled))
