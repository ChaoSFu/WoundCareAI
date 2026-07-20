"""Tests for wound-bed RYB color analysis."""

from __future__ import annotations

import numpy as np

from src.perception.color_analysis import analyze_wound_color_regions, classify_wound_color_masks


def test_ryb_classifier_removes_tiny_dark_speckles() -> None:
    """Small isolated dark pixels should not become noisy black regions."""

    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, :] = [188, 78, 72]
    mask = np.zeros((80, 120), dtype=bool)
    mask[12:68, 18:102] = True

    image[26:54, 34:60] = [214, 184, 62]
    image[14, 20] = [18, 16, 14]
    image[31, 79] = [24, 18, 17]
    image[52, 86] = [12, 11, 10]

    masks = classify_wound_color_masks(image, mask)

    assert int(np.sum(masks["yellow"])) > 500
    assert int(np.sum(masks["red"])) > 3_000
    assert int(np.sum(masks["black"])) == 0


def test_ryb_classifier_keeps_large_dark_region() -> None:
    """A continuous dark bed region should remain black after cleanup."""

    image = np.zeros((80, 120, 3), dtype=np.uint8)
    image[:, :] = [182, 70, 65]
    mask = np.zeros((80, 120), dtype=bool)
    mask[10:70, 20:100] = True

    image[22:42, 28:54] = [30, 24, 22]
    image[40:58, 56:80] = [220, 190, 70]

    masks = classify_wound_color_masks(image, mask)
    analysis = analyze_wound_color_regions(image, mask, 0.1, 0.1)

    assert int(np.sum(masks["black"])) > 300
    assert int(np.sum(masks["yellow"])) > 250
    assert analysis["method"] == "ryb_adaptive_hsv_connected_regions_v3"


def test_ryb_classifier_keeps_dark_brown_wound_edge() -> None:
    """Dark-brown continuous wound edges should not be swallowed by red."""

    image = np.zeros((90, 130, 3), dtype=np.uint8)
    image[:, :] = [196, 104, 94]
    mask = np.zeros((90, 130), dtype=bool)
    mask[18:72, 24:108] = True

    image[24:58, 30:48] = [112, 48, 38]
    image[30:62, 48:74] = [220, 186, 76]
    image[34:66, 74:102] = [205, 72, 68]

    masks = classify_wound_color_masks(image, mask)
    wound_pixels = int(np.sum(mask))

    assert int(np.sum(masks["black"])) / wound_pixels > 0.08
    assert int(np.sum(masks["yellow"])) / wound_pixels > 0.10
    assert int(np.sum(masks["red"])) / wound_pixels > 0.20


def test_ryb_classifier_rejects_shape_mismatch() -> None:
    """Image and wound mask must describe the same pixel grid."""

    image = np.zeros((10, 12, 3), dtype=np.uint8)
    mask = np.zeros((10, 11), dtype=bool)

    try:
        classify_wound_color_masks(image, mask)
    except ValueError as exc:
        assert "Image/mask shape mismatch" in str(exc)
    else:
        raise AssertionError("Expected shape mismatch to raise ValueError.")
