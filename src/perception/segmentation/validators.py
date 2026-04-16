"""Validation helpers for refined wound segmentation masks."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .mask_io import ensure_matching_image_and_mask, load_mask_any, load_mask_grayscale


@dataclass(slots=True)
class ValidationResult:
    """Structured validation result for one mask or sample."""

    image_id: str
    is_valid: bool
    reasons: list[str]
    area_px: int = 0
    connected_components: int = 0
    image_shape: tuple[int, int] | None = None
    mask_shape: tuple[int, int] | None = None

    def to_dict(self) -> dict[str, object]:
        """Convert the result to a JSON-friendly dictionary."""

        return asdict(self)


def validate_binary_mask(mask: np.ndarray) -> ValidationResult:
    """Check that the mask contains only binary values."""

    unique_values = set(np.unique(mask).tolist())
    if unique_values.issubset({0, 1, 255}):
        return ValidationResult(image_id="", is_valid=True, reasons=[])
    return ValidationResult(
        image_id="",
        is_valid=False,
        reasons=[f"Mask contains non-binary values: {sorted(unique_values)}"],
    )


def validate_non_empty_mask(mask: np.ndarray) -> ValidationResult:
    """Check that a mask contains at least one positive pixel."""

    if int(mask.sum()) > 0:
        return ValidationResult(image_id="", is_valid=True, reasons=[])
    return ValidationResult(image_id="", is_valid=False, reasons=["Mask is empty."])


def count_connected_components(mask: np.ndarray) -> int:
    """Count connected foreground components using 4-connectivity."""

    binary = (mask > 0).astype(np.uint8)
    visited = np.zeros_like(binary, dtype=bool)
    components = 0
    height, width = binary.shape

    for y in range(height):
        for x in range(width):
            if binary[y, x] == 0 or visited[y, x]:
                continue
            components += 1
            stack = [(y, x)]
            visited[y, x] = True
            while stack:
                cy, cx = stack.pop()
                for ny, nx in ((cy - 1, cx), (cy + 1, cx), (cy, cx - 1), (cy, cx + 1)):
                    if 0 <= ny < height and 0 <= nx < width and binary[ny, nx] == 1 and not visited[ny, nx]:
                        visited[ny, nx] = True
                        stack.append((ny, nx))
    return components


def validate_mask_file(image_path: Path, mask_path: Path, *, image_id: str = "") -> ValidationResult:
    """Run refined-mask validation checks and compute simple statistics."""

    reasons: list[str] = []
    if not image_path.exists():
        reasons.append(f"Image file does not exist: {image_path}")
    if not mask_path.exists():
        reasons.append(f"Mask file does not exist: {mask_path}")
    if reasons:
        return ValidationResult(image_id=image_id, is_valid=False, reasons=reasons)

    raw_mask = load_mask_grayscale(mask_path)
    mask = load_mask_any(mask_path)
    checks = [
        validate_binary_mask(raw_mask),
        validate_non_empty_mask(mask),
    ]
    same_size, image_shape, mask_shape = ensure_matching_image_and_mask(image_path, mask_path)
    if not same_size:
        reasons.append(f"Image size {image_shape} does not match mask size {mask_shape}.")
    reasons.extend(reason for check in checks for reason in check.reasons)
    return ValidationResult(
        image_id=image_id,
        is_valid=not reasons,
        reasons=reasons,
        area_px=int(mask.sum()),
        connected_components=count_connected_components(mask),
        image_shape=image_shape,
        mask_shape=mask_shape,
    )
