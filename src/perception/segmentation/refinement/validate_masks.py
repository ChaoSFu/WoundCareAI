"""Validation and report generation for refined masks."""

from __future__ import annotations

import csv
import json
from pathlib import Path

from ..manifest import SegmentationManifestRecord
from ..validators import ValidationResult, validate_mask_file


def validate_refined_masks(records: list[SegmentationManifestRecord]) -> list[ValidationResult]:
    """Validate all refined masks referenced in the manifest."""

    results: list[ValidationResult] = []
    for record in records:
        if not record.refined_mask_path:
            results.append(
                ValidationResult(
                    image_id=record.image_id,
                    is_valid=False,
                    reasons=["Refined mask path is empty."],
                )
            )
            continue
        results.append(
            validate_mask_file(
                Path(record.image_path),
                Path(record.refined_mask_path),
                image_id=record.image_id,
            )
        )
    return results


def save_validation_reports(
    results: list[ValidationResult],
    *,
    csv_path: Path,
    json_path: Path,
) -> dict[str, int]:
    """Save validation results and return a compact summary."""

    rows = [result.to_dict() for result in results]
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    json_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "image_id",
                "is_valid",
                "reasons",
                "area_px",
                "connected_components",
                "image_shape",
                "mask_shape",
            ],
        )
        writer.writeheader()
        for row in rows:
            row = dict(row)
            row["reasons"] = " | ".join(row["reasons"])
            writer.writerow(row)
    with json_path.open("w", encoding="utf-8") as handle:
        json.dump(rows, handle, indent=2)
    return {
        "total": len(results),
        "valid": sum(result.is_valid for result in results),
        "invalid": sum(not result.is_valid for result in results),
    }
