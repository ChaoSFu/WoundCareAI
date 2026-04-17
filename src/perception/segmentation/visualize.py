"""Visualization helpers for annotation review and pre-annotation comparison."""

from __future__ import annotations

from pathlib import Path

import numpy as np
from PIL import Image, ImageColor

from .mask_io import load_image_array, load_mask_any


def create_overlay(image: np.ndarray, mask: np.ndarray, *, color: str = "#00b8d4", alpha: float = 0.28) -> Image.Image:
    """Create an RGB overlay for one mask on top of an image."""

    base = Image.fromarray(image).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    rgb = ImageColor.getrgb(color)
    mask_rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    mask_rgba[mask > 0] = (*rgb, int(alpha * 255))
    overlay = Image.fromarray(mask_rgba, mode="RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB")


def save_overlay(image_path: Path, mask_path: Path, destination: Path, *, color: str = "#00b8d4") -> Path:
    """Save a simple image plus mask overlay panel."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    overlay = create_overlay(load_image_array(image_path), load_mask_any(mask_path), color=color)
    overlay.save(destination)
    return destination


def save_annotation_review_panel(
    image_path: Path,
    *,
    medsam2_mask_path: Path | None,
    sam2_mask_path: Path | None,
    refined_mask_path: Path | None,
    destination: Path,
) -> Path:
    """Save a side-by-side review panel for annotation QA."""

    image = load_image_array(image_path)
    panels = [Image.fromarray(image).convert("RGB")]
    if medsam2_mask_path and medsam2_mask_path.exists():
        panels.append(create_overlay(image, load_mask_any(medsam2_mask_path), color="#ffb703"))
    if sam2_mask_path and sam2_mask_path.exists():
        panels.append(create_overlay(image, load_mask_any(sam2_mask_path), color="#00b8d4"))
    if refined_mask_path and refined_mask_path.exists():
        panels.append(create_overlay(image, load_mask_any(refined_mask_path), color="#2a9d8f"))

    width = sum(panel.width for panel in panels)
    height = max(panel.height for panel in panels)
    canvas = Image.new("RGB", (width, height), color=(255, 255, 255))

    offset = 0
    for panel in panels:
        canvas.paste(panel, (offset, 0))
        offset += panel.width

    destination.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(destination)
    return destination
