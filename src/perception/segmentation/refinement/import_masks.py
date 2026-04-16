"""Import refined masks from external annotation tools."""

from __future__ import annotations

import logging
import shutil
from dataclasses import asdict, dataclass, replace
from pathlib import Path

from ..manifest import SegmentationManifestRecord

LOGGER = logging.getLogger(__name__)


@dataclass(slots=True)
class RefinedMaskImportResult:
    """Status for one imported refined mask."""

    image_id: str
    status: str
    refined_mask_path: str = ""
    reason: str = ""

    def to_dict(self) -> dict[str, str]:
        """Convert to a JSON-friendly dictionary."""

        return asdict(self)


def import_refined_masks(
    records: list[SegmentationManifestRecord],
    *,
    external_mask_dir: Path,
    destination_dir: Path,
    overwrite: bool = False,
) -> tuple[list[SegmentationManifestRecord], list[RefinedMaskImportResult]]:
    """Import externally corrected masks by matching on image identifier."""

    destination_dir.mkdir(parents=True, exist_ok=True)
    updated: list[SegmentationManifestRecord] = []
    results: list[RefinedMaskImportResult] = []

    for record in records:
        source_path = find_external_mask(external_mask_dir, record.image_id)
        if source_path is None:
            updated.append(record)
            results.append(RefinedMaskImportResult(image_id=record.image_id, status="missing", reason="not_found"))
            continue
        destination_path = destination_dir / f"{record.image_id}{source_path.suffix.lower()}"
        if not destination_path.exists() or overwrite:
            shutil.copy2(source_path, destination_path)
        updated.append(replace(record, refined_mask_path=str(destination_path)))
        results.append(
            RefinedMaskImportResult(
                image_id=record.image_id,
                status="imported",
                refined_mask_path=str(destination_path),
            )
        )

    LOGGER.info("Imported %s refined masks from %s", sum(result.status == "imported" for result in results), external_mask_dir)
    return updated, results


def find_external_mask(mask_dir: Path, image_id: str) -> Path | None:
    """Find a refined mask by common image or NumPy suffix."""

    for suffix in (".png", ".jpg", ".jpeg", ".tif", ".tiff", ".bmp", ".npy"):
        candidate = mask_dir / f"{image_id}{suffix}"
        if candidate.exists():
            return candidate
    return None
