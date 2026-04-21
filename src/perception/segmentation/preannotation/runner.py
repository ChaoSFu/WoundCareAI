"""Batch runner for MedSAM2 and SAM2 pre-annotation workflows."""

from __future__ import annotations

import json
import logging
from dataclasses import asdict, replace
from pathlib import Path

import numpy as np

from ..manifest import SegmentationManifestRecord
from ..mask_io import compute_bbox, save_mask
from ..polygons import polygon_payload, save_polygon_json
from ..prompts import PromptBundle
from .base import PreannotationResult, PreannotationRunner

LOGGER = logging.getLogger(__name__)


def build_prompt_seed_mask(image_shape: tuple[int, int], prompt: PromptBundle) -> np.ndarray:
    """Build a simple prompt-seeded mask for placeholder workflows."""

    height, width = image_shape
    mask = np.zeros((height, width), dtype=np.uint8)
    if not prompt.has_prompts():
        x1 = width // 5
        x2 = width - x1 - 1
        y1 = height // 5
        y2 = height - y1 - 1
        mask[y1 : y2 + 1, x1 : x2 + 1] = 1
        return mask
    if prompt.bounding_box:
        x1, y1, x2, y2 = prompt.bounding_box
        mask[max(y1, 0) : min(y2 + 1, height), max(x1, 0) : min(x2 + 1, width)] = 1
    for point in prompt.points:
        radius = 10 if point.is_positive else 6
        y_grid, x_grid = np.ogrid[:height, :width]
        circle = (x_grid - point.x) ** 2 + (y_grid - point.y) ** 2 <= radius ** 2
        if point.is_positive:
            mask[circle] = 1
        else:
            mask[circle] = 0
    return mask


def infer_prompt_for_record(record: SegmentationManifestRecord) -> PromptBundle:
    """Build a default prompt bundle from notes or fall back to the full image."""

    return PromptBundle()


def run_preannotation_batch(
    records: list[SegmentationManifestRecord],
    *,
    runner: PreannotationRunner,
    prompts_by_image_id: dict[str, PromptBundle] | None = None,
) -> tuple[list[SegmentationManifestRecord], list[PreannotationResult]]:
    """Run one pre-annotation model across all manifest rows."""

    runner.output_dir.mkdir(parents=True, exist_ok=True)
    runner.metadata_dir.mkdir(parents=True, exist_ok=True)
    updated: list[SegmentationManifestRecord] = []
    results: list[PreannotationResult] = []
    target_field = runner.target_mask_field()

    for record in records:
        destination_mask = runner.output_dir / f"{record.image_id}.png"
        destination_metadata = runner.metadata_dir / f"{record.image_id}.json"
        existing_path = getattr(record, target_field)
        if destination_mask.exists() and not runner.overwrite:
            updated.append(replace(record, **{target_field: str(destination_mask)}))
            results.append(
                PreannotationResult(
                    image_id=record.image_id,
                    model_name=runner.wrapper.model_name,
                    status="skipped",
                    output_mask_path=str(destination_mask),
                    output_metadata_path=str(destination_metadata) if destination_metadata.exists() else "",
                    reason="existing_mask",
                )
            )
            continue

        prompt = (prompts_by_image_id or {}).get(record.image_id, infer_prompt_for_record(record))
        prediction = runner.wrapper.predict(Path(record.image_path), prompt)
        if prediction is None:
            LOGGER.warning("No prediction returned for %s using %s", record.image_id, runner.wrapper.model_name)
            updated.append(record if existing_path else replace(record, **{target_field: ""}))
            results.append(
                PreannotationResult(
                    image_id=record.image_id,
                    model_name=runner.wrapper.model_name,
                    status="failed",
                    reason="no_prediction",
                )
            )
            continue

        save_mask(prediction.mask, destination_mask)
        destination_polygon = runner.output_dir / f"{record.image_id}.polygon.json"
        polygon_data = polygon_payload(
            image_id=record.image_id,
            mask=prediction.mask,
            mask_path=str(destination_mask),
            source="preannotation_mask",
            model_name=runner.wrapper.model_name,
        )
        save_polygon_json(polygon_data, destination_polygon)
        with destination_metadata.open("w", encoding="utf-8") as handle:
            json.dump(
                {
                    "image_id": record.image_id,
                    "model_name": runner.wrapper.model_name,
                    "confidence": prediction.confidence,
                    "bbox": compute_bbox(prediction.mask),
                    "polygon_path": str(destination_polygon),
                    "polygon_vertex_count": len(polygon_data.get("polygons", [{}])[0].get("points", []))
                    if polygon_data.get("polygons")
                    else 0,
                    "prompt": {
                        "bounding_box": prompt.bounding_box,
                        "points": [asdict(point) for point in prompt.points],
                    },
                    "metadata": prediction.metadata,
                },
                handle,
                indent=2,
            )
        updated.append(replace(record, **{target_field: str(destination_mask)}))
        results.append(
            PreannotationResult(
                image_id=record.image_id,
                model_name=runner.wrapper.model_name,
                status="completed",
                output_mask_path=str(destination_mask),
                output_metadata_path=str(destination_metadata),
            )
        )
    return updated, results
