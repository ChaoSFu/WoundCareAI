"""Comparison utilities for pre-annotation usefulness against refined masks."""

from __future__ import annotations

import csv
import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

from .manifest import SegmentationManifestRecord
from .mask_io import load_mask_any


@dataclass(slots=True)
class ComparisonMetrics:
    """Metrics comparing one pre-annotation mask against the refined mask."""

    image_id: str
    model_name: str
    dice: float
    iou: float
    foreground_area_difference: int
    boundary_placeholder: float = 0.0

    def to_dict(self) -> dict[str, object]:
        """Return a JSON-friendly record."""

        return asdict(self)


def compare_masks(prediction: np.ndarray, refined: np.ndarray, *, image_id: str, model_name: str) -> ComparisonMetrics:
    """Compute simple overlap metrics for annotation comparison."""

    pred = prediction.astype(bool)
    truth = refined.astype(bool)
    intersection = float(np.logical_and(pred, truth).sum())
    union = float(np.logical_or(pred, truth).sum())
    pred_area = int(pred.sum())
    truth_area = int(truth.sum())
    dice = float((2.0 * intersection) / (pred_area + truth_area)) if pred_area + truth_area else 0.0
    iou = float(intersection / union) if union else 0.0
    return ComparisonMetrics(
        image_id=image_id,
        model_name=model_name,
        dice=dice,
        iou=iou,
        foreground_area_difference=abs(pred_area - truth_area),
    )


def compare_preannotations_to_refined(records: list[SegmentationManifestRecord]) -> list[ComparisonMetrics]:
    """Compare available MedSAM2 and SAM2 masks against refined masks."""

    results: list[ComparisonMetrics] = []
    for record in records:
        if not record.refined_mask_path:
            continue
        refined = load_mask_any(Path(record.refined_mask_path))
        for model_name, mask_path in (
            ("medsam2", record.medsam2_mask_path),
            ("sam2", record.sam2_mask_path),
        ):
            if not mask_path:
                continue
            results.append(
                compare_masks(load_mask_any(Path(mask_path)), refined, image_id=record.image_id, model_name=model_name)
            )
    return results


def save_comparison_report(
    metrics: list[ComparisonMetrics],
    *,
    csv_path: Path,
    json_path: Path,
) -> dict[str, float]:
    """Save per-image comparison rows and aggregate averages."""

    rows = [item.to_dict() for item in metrics]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["image_id", "model_name", "dice", "iou", "foreground_area_difference", "boundary_placeholder"],
        )
        writer.writeheader()
        writer.writerows(rows)

    grouped: dict[str, list[ComparisonMetrics]] = {}
    for item in metrics:
        grouped.setdefault(item.model_name, []).append(item)
    summary = {
        f"{model}_avg_dice": float(np.mean([entry.dice for entry in entries])) if entries else 0.0
        for model, entries in grouped.items()
    }
    summary.update(
        {
            f"{model}_avg_iou": float(np.mean([entry.iou for entry in entries])) if entries else 0.0
            for model, entries in grouped.items()
        }
    )
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump({"summary": summary, "per_image": rows}, handle, indent=2)
    return summary
