"""Color-region quantification inside a human-confirmed wound mask."""

from __future__ import annotations

import numpy as np


REGION_COLORS: dict[str, tuple[int, int, int, int]] = {
    "black": (31, 41, 55, 176),
    "red": (239, 68, 68, 168),
    "yellow": (250, 204, 21, 176),
    "other": (20, 184, 166, 0),
}

REGION_LABELS: dict[str, str] = {
    "black": "黑色区域",
    "red": "红色区域",
    "yellow": "黄色区域",
    "other": "其他/不确定",
}

RYB_CLINICAL_BASIS: dict[str, str] = {
    "red": "红色通常代表血供较好、具有活性的组织，常见为健康肉芽组织或新生上皮，提示创面处于修复、增生阶段。",
    "yellow": "黄色多代表失活组织、纤维蛋白性腐肉、较多渗出物或脓性分泌物，可能提示炎症、细菌负荷增加或感染，需要进一步清创和评估。",
    "black": "黑色通常代表坏死组织或干性焦痂，提示组织缺血、失活程度较重，通常需要评估血供后决定是否清创。",
    "other": "其他/不确定区域仅表示当前图像规则无法稳定归入红、黄、黑三类，需结合原图和临床记录复核。",
}


def analyze_wound_color_regions(
    image_rgb: np.ndarray,
    mask_array: np.ndarray,
    scale_x_mm_per_pixel: float,
    scale_y_mm_per_pixel: float,
) -> dict[str, object]:
    """Estimate black/red/yellow wound regions and their physical areas.

    This intentionally works only inside the refined wound mask. The first
    version is a deterministic HSV/luminance classifier, which keeps the data
    reproducible and easy to audit before a supervised tissue model exists.
    """

    image = _validate_rgb(image_rgb)
    mask = mask_array.astype(bool)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Image/mask shape mismatch: image={image.shape[:2]}, mask={mask.shape}")

    wound_pixel_count = int(np.sum(mask))
    if wound_pixel_count == 0:
        raise ValueError("Cannot analyze color regions from an empty wound mask.")

    hue, sat, value, luminance = _rgb_to_hsv_luminance(image)

    black = mask & ((luminance < 0.26) | ((value < 0.36) & (sat > 0.16)))
    yellow = (
        mask
        & ~black
        & (hue >= 24)
        & (hue <= 86)
        & (value > 0.34)
        & ((sat > 0.16) | ((image[..., 0] > image[..., 2] * 1.12) & (image[..., 1] > image[..., 2] * 1.08)))
    )
    red = (
        mask
        & ~black
        & ~yellow
        & ((hue <= 24) | (hue >= 330))
        & (value > 0.24)
        & ((sat > 0.14) | ((image[..., 0] > image[..., 1] * 1.05) & (image[..., 0] > image[..., 2] * 1.05)))
    )
    classified = black | red | yellow
    other = mask & ~classified

    pixel_area_cm2 = (scale_x_mm_per_pixel * scale_y_mm_per_pixel) / 100.0
    regions: dict[str, dict[str, object]] = {}
    for key, region_mask in (("black", black), ("red", red), ("yellow", yellow), ("other", other)):
        pixel_count = int(np.sum(region_mask))
        regions[key] = {
            "label": REGION_LABELS[key],
            "clinical_basis": RYB_CLINICAL_BASIS[key],
            "pixel_count": pixel_count,
            "area_cm2": round(pixel_count * pixel_area_cm2, 4),
            "ratio": round(pixel_count / wound_pixel_count, 4),
            "overlay_rgba": REGION_COLORS[key],
        }

    wound_area_cm2 = round(wound_pixel_count * pixel_area_cm2, 4)
    return {
        "method": "hsv_anchor_wound_mask_v1",
        "classification_system": "RYB wound bed color classification",
        "clinical_basis": RYB_CLINICAL_BASIS,
        "wound_pixel_count": wound_pixel_count,
        "wound_area_cm2": wound_area_cm2,
        "regions": regions,
    }


def build_color_overlay(image_shape: tuple[int, int], regions: dict[str, np.ndarray]) -> np.ndarray:
    """Return an RGBA overlay image for color-region visualization."""

    height, width = image_shape
    overlay = np.zeros((height, width, 4), dtype=np.uint8)
    for key in ("other", "black", "red", "yellow"):
        mask = regions.get(key)
        if mask is None:
            continue
        overlay[mask.astype(bool)] = REGION_COLORS[key]
    return overlay


def classify_wound_color_masks(image_rgb: np.ndarray, mask_array: np.ndarray) -> dict[str, np.ndarray]:
    """Return per-class boolean masks using the same classifier as the metrics."""

    image = _validate_rgb(image_rgb)
    mask = mask_array.astype(bool)
    hue, sat, value, luminance = _rgb_to_hsv_luminance(image)
    black = mask & ((luminance < 0.26) | ((value < 0.36) & (sat > 0.16)))
    yellow = (
        mask
        & ~black
        & (hue >= 24)
        & (hue <= 86)
        & (value > 0.34)
        & ((sat > 0.16) | ((image[..., 0] > image[..., 2] * 1.12) & (image[..., 1] > image[..., 2] * 1.08)))
    )
    red = (
        mask
        & ~black
        & ~yellow
        & ((hue <= 24) | (hue >= 330))
        & (value > 0.24)
        & ((sat > 0.14) | ((image[..., 0] > image[..., 1] * 1.05) & (image[..., 0] > image[..., 2] * 1.05)))
    )
    other = mask & ~(black | red | yellow)
    return {"black": black, "red": red, "yellow": yellow, "other": other}


def _validate_rgb(image_rgb: np.ndarray) -> np.ndarray:
    image = image_rgb.astype(np.float32)
    if image.ndim != 3 or image.shape[2] < 3:
        raise ValueError("Expected an RGB image array with shape H x W x 3.")
    if image.max(initial=0) > 1.0:
        image = image[..., :3] / 255.0
    else:
        image = image[..., :3]
    return np.clip(image, 0.0, 1.0)


def _rgb_to_hsv_luminance(image: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    r = image[..., 0]
    g = image[..., 1]
    b = image[..., 2]
    maxc = np.maximum(np.maximum(r, g), b)
    minc = np.minimum(np.minimum(r, g), b)
    delta = maxc - minc
    hue = np.zeros_like(maxc)

    nonzero = delta > 1e-6
    r_is_max = nonzero & (maxc == r)
    g_is_max = nonzero & (maxc == g)
    b_is_max = nonzero & (maxc == b)
    hue[r_is_max] = (60.0 * ((g[r_is_max] - b[r_is_max]) / delta[r_is_max]) + 360.0) % 360.0
    hue[g_is_max] = 60.0 * ((b[g_is_max] - r[g_is_max]) / delta[g_is_max]) + 120.0
    hue[b_is_max] = 60.0 * ((r[b_is_max] - g[b_is_max]) / delta[b_is_max]) + 240.0

    sat = np.zeros_like(maxc)
    sat[maxc > 1e-6] = delta[maxc > 1e-6] / maxc[maxc > 1e-6]
    luminance = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return hue, sat, maxc, luminance
