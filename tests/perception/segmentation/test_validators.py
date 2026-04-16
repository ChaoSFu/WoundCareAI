"""Tests for refined-mask validation helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image

from src.perception.segmentation.mask_io import save_mask
from src.perception.segmentation.validators import validate_mask_file


def test_validate_mask_file_accepts_valid_mask(tmp_path: Path) -> None:
    """A binary non-empty mask with matching shape should validate."""

    image_path = tmp_path / "image.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    mask_path = tmp_path / "mask.png"
    mask = np.zeros((8, 8), dtype=np.uint8)
    mask[2:6, 2:6] = 1
    save_mask(mask, mask_path)
    result = validate_mask_file(image_path, mask_path, image_id="img_1")
    assert result.is_valid is True
    assert result.area_px == 16


def test_validate_mask_file_rejects_non_binary_values(tmp_path: Path) -> None:
    """Non-binary raw mask values should fail validation."""

    image_path = tmp_path / "image.png"
    Image.fromarray(np.zeros((8, 8, 3), dtype=np.uint8)).save(image_path)
    mask_path = tmp_path / "mask.png"
    raw_mask = np.zeros((8, 8), dtype=np.uint8)
    raw_mask[1:3, 1:3] = 127
    Image.fromarray(raw_mask).save(mask_path)
    result = validate_mask_file(image_path, mask_path, image_id="img_2")
    assert result.is_valid is False
    assert any("non-binary" in reason for reason in result.reasons)
