"""Mask input/output helpers for segmentation workflows."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image


def load_image_array(path: Path) -> np.ndarray:
    """Load an image into a numpy array without changing its spatial size."""

    with Image.open(path) as image:
        return np.array(image)


def load_mask(path: Path) -> np.ndarray:
    """Load a mask as a binary uint8 array."""

    with Image.open(path) as image:
        grayscale = image.convert("L")
        mask = np.array(grayscale) > 0
    return mask.astype(np.uint8)


def load_mask_grayscale(path: Path) -> np.ndarray:
    """Load a mask as raw grayscale values for validation checks."""

    with Image.open(path) as image:
        return np.array(image.convert("L"))


def save_mask(mask: np.ndarray, path: Path) -> Path:
    """Persist a binary mask to disk."""

    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray((mask > 0).astype(np.uint8) * 255, mode="L")
    image.save(path)
    return path


def save_mask_npy(mask: np.ndarray, path: Path) -> Path:
    """Persist a binary mask as a NumPy array."""

    path.parent.mkdir(parents=True, exist_ok=True)
    np.save(path, (mask > 0).astype(np.uint8))
    return path


def load_mask_any(path: Path) -> np.ndarray:
    """Load a mask from PNG-like image files or NumPy arrays."""

    if path.suffix.lower() == ".npy":
        return (np.load(path) > 0).astype(np.uint8)
    return load_mask(path)


def ensure_matching_image_and_mask(image_path: Path, mask_path: Path) -> tuple[bool, tuple[int, int], tuple[int, int]]:
    """Return whether image and mask share the same spatial size."""

    image_shape = load_image_array(image_path).shape[:2]
    mask_shape = load_mask_any(mask_path).shape[:2]
    return image_shape == mask_shape, image_shape, mask_shape


def compute_bbox(mask: np.ndarray) -> list[int]:
    """Compute an axis-aligned bounding box from a binary mask."""

    ys, xs = np.where(mask > 0)
    if len(xs) == 0 or len(ys) == 0:
        return [0, 0, 0, 0]
    return [int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max())]


def estimate_perimeter(mask: np.ndarray) -> int:
    """Estimate mask perimeter using neighbor transitions."""

    binary = (mask > 0).astype(np.uint8)
    horizontal = np.abs(np.diff(binary, axis=1)).sum()
    vertical = np.abs(np.diff(binary, axis=0)).sum()
    border = binary[0, :].sum() + binary[-1, :].sum() + binary[:, 0].sum() + binary[:, -1].sum()
    return int(horizontal + vertical + border)
