"""Visualization helpers for annotation review and pre-annotation comparison."""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from .mask_io import load_image_array, load_mask_any
from .prompts import PromptBundle


@dataclass(slots=True)
class PromptGuide:
    """Drawable prompt information for review panels."""

    label: str
    bounding_box: list[int] | None = None
    positive_points: list[tuple[int, int]] = field(default_factory=list)
    negative_points: list[tuple[int, int]] = field(default_factory=list)
    color: str = "#00c853"


def create_overlay(image: np.ndarray, mask: np.ndarray, *, color: str = "#00b8d4", alpha: float = 0.28) -> Image.Image:
    """Create an RGB overlay for one mask on top of an image."""

    base = Image.fromarray(image).convert("RGBA")
    overlay = Image.new("RGBA", base.size, (0, 0, 0, 0))
    rgb = ImageColor.getrgb(color)
    mask_rgba = np.zeros((mask.shape[0], mask.shape[1], 4), dtype=np.uint8)
    mask_rgba[mask > 0] = (*rgb, int(alpha * 255))
    overlay = Image.fromarray(mask_rgba, mode="RGBA")
    return Image.alpha_composite(base, overlay).convert("RGB")


def draw_prompt_guides(image: Image.Image, guides: list[PromptGuide]) -> Image.Image:
    """Draw boxes and positive/negative point prompts on a review image."""

    canvas = image.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas, "RGBA")
    width, height = canvas.size
    line_width = max(2, round(min(width, height) / 450))
    point_radius = max(5, round(min(width, height) / 160))

    for guide in guides:
        rgb = ImageColor.getrgb(guide.color)
        if guide.bounding_box:
            x1, y1, x2, y2 = _clip_box(guide.bounding_box, width, height)
            draw.rectangle((x1, y1, x2, y2), outline=(*rgb, 230), width=line_width)
            _draw_label(draw, (x1, max(0, y1 - 16)), guide.label, rgb)

        for x, y in guide.positive_points:
            _draw_point(draw, x, y, radius=point_radius, color=(0, 200, 83), positive=True)

        for x, y in guide.negative_points:
            _draw_point(draw, x, y, radius=point_radius, color=(41, 98, 255), positive=False)

    return canvas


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
    medsam2_metadata_path: Path | None = None,
    sam2_metadata_path: Path | None = None,
    prompt: PromptBundle | None = None,
    draw_prompts: bool = True,
) -> Path:
    """Save a side-by-side review panel for annotation QA."""

    image = load_image_array(image_path)
    input_guides = _guides_from_prompt(prompt, label="input prompt", color="#00c853") if draw_prompts else []
    panels = [draw_prompt_guides(Image.fromarray(image).convert("RGB"), input_guides) if input_guides else Image.fromarray(image).convert("RGB")]
    if medsam2_mask_path and medsam2_mask_path.exists():
        panel = create_overlay(image, load_mask_any(medsam2_mask_path), color="#ffb703")
        if draw_prompts:
            panel = draw_prompt_guides(panel, _load_prompt_guides(medsam2_metadata_path, prompt))
        panels.append(panel)
    if sam2_mask_path and sam2_mask_path.exists():
        panel = create_overlay(image, load_mask_any(sam2_mask_path), color="#00b8d4")
        if draw_prompts:
            panel = draw_prompt_guides(panel, _load_prompt_guides(sam2_metadata_path, prompt))
        panels.append(panel)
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


def _load_prompt_guides(metadata_path: Path | None, fallback_prompt: PromptBundle | None) -> list[PromptGuide]:
    """Load drawable prompt guides from prediction metadata and optional prompt JSON."""

    guides = _guides_from_prompt(fallback_prompt, label="input prompt", color="#00c853")
    if metadata_path is None or not metadata_path.exists():
        return guides

    with metadata_path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)

    prompt_payload = payload.get("prompt")
    guides.extend(_guides_from_payload(prompt_payload, label="saved prompt", color="#00c853"))

    metadata = payload.get("metadata", {})
    if not isinstance(metadata, dict):
        return guides

    crop_box = _as_box(metadata.get("crop_box"))
    if crop_box:
        guides.append(PromptGuide(label="crop", bounding_box=crop_box, color="#8d99ae"))

    effective_prompt = metadata.get("effective_prompt")
    crop_offset = (crop_box[0], crop_box[1]) if crop_box else (0, 0)
    guides.extend(
        _guides_from_payload(
            effective_prompt,
            label="effective prompt",
            color="#ffd166",
            offset=crop_offset,
        )
    )

    auto_roi = metadata.get("auto_roi")
    if isinstance(auto_roi, dict):
        roi_box = _as_box(auto_roi.get("roi_box"))
        positive_point = auto_roi.get("positive_point")
        points: list[tuple[int, int]] = []
        if isinstance(positive_point, dict) and "x" in positive_point and "y" in positive_point:
            points.append((int(positive_point["x"]), int(positive_point["y"])))
        if roi_box or points:
            guides.append(
                PromptGuide(
                    label="auto ROI",
                    bounding_box=roi_box,
                    positive_points=points,
                    color="#fb8500",
                )
            )

    return _deduplicate_guides(guides)


def _guides_from_prompt(prompt: PromptBundle | None, *, label: str, color: str) -> list[PromptGuide]:
    """Convert a prompt dataclass into drawable guides."""

    if prompt is None or not prompt.has_prompts():
        return []
    positive_points = [(point.x, point.y) for point in prompt.points if point.is_positive]
    negative_points = [(point.x, point.y) for point in prompt.points if not point.is_positive]
    return [
        PromptGuide(
            label=label,
            bounding_box=prompt.bounding_box,
            positive_points=positive_points,
            negative_points=negative_points,
            color=color,
        )
    ]


def _guides_from_payload(
    payload: object,
    *,
    label: str,
    color: str,
    offset: tuple[int, int] = (0, 0),
) -> list[PromptGuide]:
    """Convert a serialized prompt payload into drawable guides."""

    if not isinstance(payload, dict):
        return []
    box = _as_box(payload.get("bounding_box"), offset=offset)
    positive_points: list[tuple[int, int]] = []
    negative_points: list[tuple[int, int]] = []
    for point in payload.get("points", []):
        if not isinstance(point, dict) or "x" not in point or "y" not in point:
            continue
        x = int(point["x"]) + offset[0]
        y = int(point["y"]) + offset[1]
        if bool(point.get("is_positive", True)):
            positive_points.append((x, y))
        else:
            negative_points.append((x, y))
    if not box and not positive_points and not negative_points:
        return []
    return [PromptGuide(label=label, bounding_box=box, positive_points=positive_points, negative_points=negative_points, color=color)]


def _as_box(value: object, offset: tuple[int, int] = (0, 0)) -> list[int] | None:
    """Normalize a serialized box into integer full-image coordinates."""

    if not isinstance(value, (list, tuple)) or len(value) != 4:
        return None
    return [int(value[0]) + offset[0], int(value[1]) + offset[1], int(value[2]) + offset[0], int(value[3]) + offset[1]]


def _clip_box(box: list[int], width: int, height: int) -> tuple[int, int, int, int]:
    """Clip a box to image bounds for safe drawing."""

    x1, y1, x2, y2 = box
    x1 = min(max(0, x1), width - 1)
    y1 = min(max(0, y1), height - 1)
    x2 = min(max(0, x2), width - 1)
    y2 = min(max(0, y2), height - 1)
    return min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)


def _draw_point(
    draw: ImageDraw.ImageDraw,
    x: int,
    y: int,
    *,
    radius: int,
    color: tuple[int, int, int],
    positive: bool,
) -> None:
    """Draw one positive or negative point marker."""

    fill = (*color, 235)
    outline = (255, 255, 255, 240)
    draw.ellipse((x - radius, y - radius, x + radius, y + radius), fill=fill, outline=outline, width=2)
    if positive:
        draw.line((x - radius // 2, y, x + radius // 2, y), fill=outline, width=2)
        draw.line((x, y - radius // 2, x, y + radius // 2), fill=outline, width=2)
    else:
        draw.line((x - radius // 2, y - radius // 2, x + radius // 2, y + radius // 2), fill=outline, width=2)
        draw.line((x - radius // 2, y + radius // 2, x + radius // 2, y - radius // 2), fill=outline, width=2)


def _draw_label(draw: ImageDraw.ImageDraw, xy: tuple[int, int], label: str, rgb: tuple[int, int, int]) -> None:
    """Draw a compact label for a prompt guide."""

    x, y = xy
    text_bbox = draw.textbbox((x, y), label)
    pad = 3
    draw.rectangle(
        (text_bbox[0] - pad, text_bbox[1] - pad, text_bbox[2] + pad, text_bbox[3] + pad),
        fill=(*rgb, 190),
    )
    draw.text((x, y), label, fill=(255, 255, 255, 255))


def _deduplicate_guides(guides: list[PromptGuide]) -> list[PromptGuide]:
    """Remove exact duplicate guides that can arise from saved and explicit prompts."""

    seen: set[tuple[object, ...]] = set()
    unique: list[PromptGuide] = []
    for guide in guides:
        key = (
            tuple(guide.bounding_box or []),
            tuple(guide.positive_points),
            tuple(guide.negative_points),
        )
        if key in seen:
            continue
        seen.add(key)
        unique.append(guide)
    return unique
