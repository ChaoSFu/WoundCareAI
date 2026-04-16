"""Tests for segmentation mask I/O helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.perception.segmentation.mask_io import ensure_matching_image_and_mask, load_mask_any, save_mask, save_mask_npy


def test_save_and_load_png_mask(tmp_path: Path) -> None:
    """PNG mask save and load should preserve binary content."""

    mask = np.zeros((6, 6), dtype=np.uint8)
    mask[1:4, 2:5] = 1
    mask_path = tmp_path / "mask.png"
    save_mask(mask, mask_path)
    loaded = load_mask_any(mask_path)
    assert loaded.sum() == mask.sum()


def test_save_and_load_npy_mask(tmp_path: Path) -> None:
    """NumPy mask save and load should preserve binary content."""

    mask = np.zeros((4, 4), dtype=np.uint8)
    mask[0:2, 0:2] = 1
    mask_path = tmp_path / "mask.npy"
    save_mask_npy(mask, mask_path)
    loaded = load_mask_any(mask_path)
    assert loaded.sum() == 4


def test_ensure_matching_image_and_mask(tmp_path: Path) -> None:
    """Image and mask shapes should be compared correctly."""

    image_path = tmp_path / "image.png"
    Image.fromarray(np.zeros((5, 7, 3), dtype=np.uint8)).save(image_path)
    mask_path = tmp_path / "mask.png"
    save_mask(np.zeros((5, 7), dtype=np.uint8), mask_path)
    matches, image_shape, mask_shape = ensure_matching_image_and_mask(image_path, mask_path)
    assert matches is True
    assert image_shape == (5, 7)
    assert mask_shape == (5, 7)
