"""Manifest utilities for Stage 1 and Stage 2 wound segmentation workflows."""

from __future__ import annotations

import csv
import json
import logging
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Iterable

LOGGER = logging.getLogger(__name__)

REQUIRED_COLUMNS = [
    "patient_id",
    "visit_id",
    "image_id",
    "image_path",
    "medsam2_mask_path",
    "sam2_mask_path",
    "refined_mask_path",
    "split",
    "notes",
]

IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp"}


@dataclass(slots=True)
class SegmentationManifestRecord:
    """Manifest row describing one wound image and its Stage 1 and Stage 2 bookkeeping."""

    patient_id: str
    visit_id: str
    image_id: str
    image_path: str
    medsam2_mask_path: str = ""
    sam2_mask_path: str = ""
    refined_mask_path: str = ""
    split: str = ""
    notes: str = ""

    def to_record(self) -> dict[str, str]:
        """Return a manifest-ready dictionary representation."""

        return {key: str(value) for key, value in asdict(self).items()}

    @classmethod
    def from_record(cls, record: dict[str, str]) -> "SegmentationManifestRecord":
        """Create a sample from CSV or JSON manifest content."""

        normalized = {key: record.get(key, "") for key in REQUIRED_COLUMNS}
        return cls(**normalized)


def infer_ids_from_path(image_path: Path, root: Path) -> tuple[str, str, str]:
    """Infer patient, visit, and image identifiers from a relative image path."""

    relative = image_path.relative_to(root)
    parts = relative.parts
    patient_id = parts[0] if len(parts) >= 2 else image_path.parent.name
    visit_id = parts[1] if len(parts) >= 3 else image_path.parent.name
    image_id = image_path.stem
    return patient_id, visit_id, image_id


def build_manifest_from_image_root(
    image_root: Path,
    *,
    default_split: str = "",
) -> list[SegmentationManifestRecord]:
    """Scan an image root and build a basic manifest using folder-derived IDs."""

    samples: list[SegmentationManifestRecord] = []
    for image_path in sorted(image_root.rglob("*")):
        if image_path.suffix.lower() not in IMAGE_SUFFIXES or not image_path.is_file():
            continue
        patient_id, visit_id, image_id = infer_ids_from_path(image_path, image_root)
        samples.append(
            SegmentationManifestRecord(
                patient_id=patient_id,
                visit_id=visit_id,
                image_id=image_id,
                image_path=str(image_path),
                split=default_split,
            )
        )
    LOGGER.info("Discovered %s image samples under %s", len(samples), image_root)
    return samples


def save_manifest(samples: Iterable[SegmentationManifestRecord], destination: Path) -> Path:
    """Save segmentation manifest as CSV or JSON based on file suffix."""

    destination.parent.mkdir(parents=True, exist_ok=True)
    materialized = [sample.to_record() for sample in samples]
    suffix = destination.suffix.lower()
    if suffix == ".csv":
        with destination.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=REQUIRED_COLUMNS)
            writer.writeheader()
            writer.writerows(materialized)
    elif suffix == ".json":
        with destination.open("w", encoding="utf-8") as handle:
            json.dump(materialized, handle, indent=2)
    else:
        raise ValueError(f"Unsupported manifest format: {destination}")
    LOGGER.info("Saved %s manifest rows to %s", len(materialized), destination)
    return destination


def load_manifest(path: Path) -> list[SegmentationManifestRecord]:
    """Load a segmentation manifest from CSV or JSON."""

    suffix = path.suffix.lower()
    if suffix == ".csv":
        with path.open("r", newline="", encoding="utf-8") as handle:
            rows = list(csv.DictReader(handle))
    elif suffix == ".json":
        with path.open("r", encoding="utf-8") as handle:
            rows = json.load(handle)
    else:
        raise ValueError(f"Unsupported manifest format: {path}")
    samples = [SegmentationManifestRecord.from_record(row) for row in rows]
    LOGGER.info("Loaded %s manifest rows from %s", len(samples), path)
    return samples


# Backward-compatible alias for earlier starter code.
SegmentationSample = SegmentationManifestRecord
build_samples_from_image_root = build_manifest_from_image_root
