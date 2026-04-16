"""Tests for pre-annotation comparison metrics."""

from __future__ import annotations

import numpy as np

from src.perception.segmentation.compare import compare_masks


def test_compare_masks_perfect_overlap() -> None:
    """Perfect overlap should produce Dice and IoU equal to one."""

    mask = np.array([[0, 1], [1, 1]], dtype=np.uint8)
    metrics = compare_masks(mask, mask, image_id="img_1", model_name="medsam2")
    assert metrics.dice == 1.0
    assert metrics.iou == 1.0
    assert metrics.foreground_area_difference == 0


def test_compare_masks_partial_overlap() -> None:
    """Partial overlap should produce scores between zero and one."""

    prediction = np.array([[1, 1], [0, 0]], dtype=np.uint8)
    refined = np.array([[1, 0], [1, 0]], dtype=np.uint8)
    metrics = compare_masks(prediction, refined, image_id="img_2", model_name="sam2")
    assert 0.0 < metrics.dice < 1.0
    assert 0.0 < metrics.iou < 1.0
