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

REGION_LABEL_IDS: dict[str, int] = {
    "black": 1,
    "red": 2,
    "yellow": 3,
    "other": 4,
}

REGION_KEYS = ("black", "red", "yellow", "other")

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

    This intentionally works only inside the refined wound mask. The current
    version is a deterministic HSV/luminance classifier with
    connected-region cleanup, keeping the data reproducible and easy to audit
    before a supervised tissue model exists.
    """

    image = _validate_rgb(image_rgb)
    mask = mask_array.astype(bool)
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Image/mask shape mismatch: image={image.shape[:2]}, mask={mask.shape}")

    wound_pixel_count = int(np.sum(mask))
    if wound_pixel_count == 0:
        raise ValueError("Cannot analyze color regions from an empty wound mask.")

    class_masks = _classify_ryb_masks(image, mask)
    return _summarize_region_masks(
        class_masks,
        mask,
        scale_x_mm_per_pixel,
        scale_y_mm_per_pixel,
        method="ryb_adaptive_hsv_connected_regions_v3",
    )


def analyze_wound_color_label_mask(
    label_array: np.ndarray,
    mask_array: np.ndarray,
    scale_x_mm_per_pixel: float,
    scale_y_mm_per_pixel: float,
) -> dict[str, object]:
    """Summarize a human-refined RYB label mask.

    Label ids are stable training targets:
    1=black, 2=red, 3=yellow, 4=other/uncertain. Pixels outside the wound mask
    are ignored even if the label image contains values there.
    """

    mask = mask_array.astype(bool)
    if label_array.shape != mask.shape:
        raise ValueError(f"Label/mask shape mismatch: label={label_array.shape}, mask={mask.shape}")
    if int(np.sum(mask)) == 0:
        raise ValueError("Cannot analyze color regions from an empty wound mask.")
    return _summarize_region_masks(
        label_array_to_region_masks(label_array, mask),
        mask,
        scale_x_mm_per_pixel,
        scale_y_mm_per_pixel,
        method="ryb_manual_refined_regions_v1",
    )


def region_masks_to_label_array(region_masks: dict[str, np.ndarray], mask_array: np.ndarray) -> np.ndarray:
    """Convert per-region masks into a compact label PNG array."""

    mask = mask_array.astype(bool)
    labels = np.zeros(mask.shape, dtype=np.uint8)
    for key in ("red", "yellow", "black", "other"):
        region = region_masks.get(key)
        if region is None:
            continue
        labels[region.astype(bool) & mask] = REGION_LABEL_IDS[key]
    labels[mask & (labels == 0)] = REGION_LABEL_IDS["other"]
    labels[~mask] = 0
    return labels


def label_array_to_region_masks(label_array: np.ndarray, mask_array: np.ndarray) -> dict[str, np.ndarray]:
    """Convert a compact label image back into per-region boolean masks."""

    labels = label_array.astype(np.uint8)
    mask = mask_array.astype(bool)
    regions = {
        key: (labels == label_id) & mask
        for key, label_id in REGION_LABEL_IDS.items()
    }
    regions["other"] = regions["other"] | (mask & ~(
        regions["black"] | regions["red"] | regions["yellow"] | regions["other"]
    ))
    return regions


def _summarize_region_masks(
    class_masks: dict[str, np.ndarray],
    mask: np.ndarray,
    scale_x_mm_per_pixel: float,
    scale_y_mm_per_pixel: float,
    *,
    method: str,
) -> dict[str, object]:
    wound_pixel_count = int(np.sum(mask))
    if wound_pixel_count == 0:
        raise ValueError("Cannot analyze color regions from an empty wound mask.")

    pixel_area_cm2 = (scale_x_mm_per_pixel * scale_y_mm_per_pixel) / 100.0
    regions: dict[str, dict[str, object]] = {}
    for key in REGION_KEYS:
        region_mask = class_masks[key]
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
        "method": method,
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
    if mask.shape != image.shape[:2]:
        raise ValueError(f"Image/mask shape mismatch: image={image.shape[:2]}, mask={mask.shape}")
    return _classify_ryb_masks(image, mask)


def _classify_ryb_masks(image: np.ndarray, mask: np.ndarray) -> dict[str, np.ndarray]:
    """Classify wound-bed pixels with adaptive RYB rules and local cleanup."""

    hue, sat, value, luminance = _rgb_to_hsv_luminance(image)
    r = image[..., 0]
    g = image[..., 1]
    b = image[..., 2]
    red_hue = (hue <= 28) | (hue >= 335)
    yellow_hue = (hue >= 22) & (hue <= 96)
    red_dominance = r - np.maximum(g, b)
    yellow_dominance = np.minimum(r, g) - b
    wound_luminance = luminance[mask]
    wound_value = value[mask]
    dark_luminance_cut = float(min(0.34, max(0.20, np.percentile(wound_luminance, 24) + 0.025)))
    dark_value_cut = float(min(0.44, max(0.25, np.percentile(wound_value, 28) + 0.035)))

    # Yellow includes yellow slough, fibrin and pale cream areas. Keep this
    # before black so dark outlines do not eat the central yellow tissue.
    yellow = (
        mask
        & yellow_hue
        & (value > 0.28)
        & (r > b * 1.06)
        & (g > b * 1.02)
        & (
            ((sat > 0.12) & (yellow_dominance > 0.018))
            | ((luminance > 0.40) & (np.abs(r - g) < 0.24) & (yellow_dominance > -0.015))
        )
        & ~((r > g * 1.32) & (red_dominance > 0.075) & (sat > 0.26))
    )

    # Black/eschar should be a continuous dark or dark-brown/black region. The
    # threshold is adaptive to the current wound, which is more stable across
    # exposure changes than a single global luminance cutoff.
    dark_relative = (luminance <= dark_luminance_cut) & (value <= dark_value_cut)
    dark_brown = (
        (luminance < 0.34)
        & (value < 0.50)
        & (sat > 0.18)
        & ((hue <= 45) | (hue >= 335) | ((hue >= 45) & (hue <= 70) & (r > b * 1.02)))
        & (r < 0.56)
        & (g < 0.46)
    )
    black = mask & (
        ~yellow
        & (
            ((luminance < 0.18) & (value < 0.28))
            | dark_relative
            | dark_brown
        )
    )

    red = (
        mask
        & ~black
        & ~yellow
        & (value > 0.18)
        & (
            (red_hue & (sat > 0.10))
            | ((r > g * 1.03) & (r > b * 1.03))
            | ((hue <= 35) & (sat > 0.14) & (red_dominance > 0.02))
            | ((hue <= 55) & (sat > 0.10) & (r > b * 1.04))
        )
    )
    other = mask & ~(black | red | yellow)
    return _smooth_ryb_masks({"black": black, "red": red, "yellow": yellow, "other": other}, mask)


def _smooth_ryb_masks(class_masks: dict[str, np.ndarray], mask: np.ndarray) -> dict[str, np.ndarray]:
    """Prefer clinically readable continuous regions over pixel-level speckles."""

    labels = np.zeros(mask.shape, dtype=np.uint8)
    labels[class_masks["black"]] = 1
    labels[class_masks["red"]] = 2
    labels[class_masks["yellow"]] = 3

    wound_pixels = int(np.sum(mask))
    min_region_pixels = max(16, int(round(wound_pixels * 0.006)))
    min_dark_pixels = max(24, int(round(wound_pixels * 0.010)))

    for label, min_pixels in ((1, min_dark_pixels), (3, min_region_pixels), (2, min_region_pixels)):
        labels = _remove_small_components(labels, label, min_pixels, mask)

    for _ in range(3):
        counts = {label: _neighbor_count(labels == label) for label in (1, 2, 3)}

        # Small dark dots inside red/yellow tissue are usually texture, blood
        # crust shadow, or specular artifacts rather than a separate black bed.
        black_noise = (labels == 1) & mask & (counts[1] <= 4) & ((counts[2] >= 4) | (counts[3] >= 4))
        labels[black_noise & (counts[3] > counts[2])] = 3
        labels[black_noise & (counts[2] >= counts[3])] = 2

        for label in (1, 2, 3):
            current = (labels == label) & mask
            isolated = current & (counts[label] <= 2)
            if not np.any(isolated):
                continue
            best_label, best_count = _dominant_neighbor_label(counts)
            labels[isolated & (best_count > counts[label])] = best_label[isolated & (best_count > counts[label])]

    labels[~mask] = 0
    return {
        "black": labels == 1,
        "red": labels == 2,
        "yellow": labels == 3,
        "other": mask & (labels == 0),
    }


def _remove_small_components(
    labels: np.ndarray,
    target_label: int,
    min_pixels: int,
    valid_mask: np.ndarray,
) -> np.ndarray:
    cleaned = labels.copy()
    visited = np.zeros(labels.shape, dtype=bool)
    height, width = labels.shape

    for y in range(height):
        for x in range(width):
            if visited[y, x] or labels[y, x] != target_label:
                continue
            component = _trace_component(labels, target_label, y, x, visited)
            if len(component) >= min_pixels:
                continue
            replacement = _component_neighbor_label(labels, component, valid_mask, fallback=2)
            for cy, cx in component:
                cleaned[cy, cx] = replacement
    return cleaned


def _trace_component(
    labels: np.ndarray,
    target_label: int,
    start_y: int,
    start_x: int,
    visited: np.ndarray,
) -> list[tuple[int, int]]:
    height, width = labels.shape
    stack = [(start_y, start_x)]
    visited[start_y, start_x] = True
    component: list[tuple[int, int]] = []
    while stack:
        y, x = stack.pop()
        component.append((y, x))
        for ny in range(max(0, y - 1), min(height, y + 2)):
            for nx in range(max(0, x - 1), min(width, x + 2)):
                if visited[ny, nx] or labels[ny, nx] != target_label:
                    continue
                visited[ny, nx] = True
                stack.append((ny, nx))
    return component


def _component_neighbor_label(
    labels: np.ndarray,
    component: list[tuple[int, int]],
    valid_mask: np.ndarray,
    fallback: int,
) -> int:
    height, width = labels.shape
    counts = {1: 0, 2: 0, 3: 0}
    component_set = set(component)
    for y, x in component:
        for ny in range(max(0, y - 1), min(height, y + 2)):
            for nx in range(max(0, x - 1), min(width, x + 2)):
                if (ny, nx) in component_set or not valid_mask[ny, nx]:
                    continue
                label = int(labels[ny, nx])
                if label in counts:
                    counts[label] += 1
    best_label = max(counts, key=counts.get)
    return best_label if counts[best_label] > 0 else fallback


def _dominant_neighbor_label(counts: dict[int, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    stacked = np.stack([counts[1], counts[2], counts[3]], axis=0)
    best_index = np.argmax(stacked, axis=0)
    best_label = (best_index + 1).astype(np.uint8)
    best_count = np.take_along_axis(stacked, best_index[None, ...], axis=0)[0]
    return best_label, best_count


def _neighbor_count(mask: np.ndarray) -> np.ndarray:
    padded = np.pad(mask.astype(np.uint8), 1, mode="constant", constant_values=0)
    return (
        padded[:-2, :-2]
        + padded[:-2, 1:-1]
        + padded[:-2, 2:]
        + padded[1:-1, :-2]
        + padded[1:-1, 1:-1]
        + padded[1:-1, 2:]
        + padded[2:, :-2]
        + padded[2:, 1:-1]
        + padded[2:, 2:]
    )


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
