"""Tests for segmentation manifest creation and patient-level splitting."""

from __future__ import annotations

from pathlib import Path

from src.perception.segmentation.manifest import build_manifest_from_image_root, load_manifest, save_manifest
from src.perception.segmentation.split import assign_patient_splits


def test_build_manifest_from_image_root(tmp_path: Path) -> None:
    """Manifest creation should infer patient and visit IDs from folders."""

    image_dir = tmp_path / "patient_a" / "visit_1"
    image_dir.mkdir(parents=True)
    (image_dir / "img_001.png").write_bytes(b"placeholder")

    records = build_manifest_from_image_root(tmp_path)
    assert len(records) == 1
    assert records[0].patient_id == "patient_a"
    assert records[0].visit_id == "visit_1"
    assert records[0].medsam2_mask_path == ""
    assert records[0].sam2_mask_path == ""


def test_save_and_reload_manifest_json(tmp_path: Path) -> None:
    """Manifest export should support JSON and round-trip the new fields."""

    image_dir = tmp_path / "patient_a" / "visit_1"
    image_dir.mkdir(parents=True)
    (image_dir / "img_001.png").write_bytes(b"placeholder")
    manifest_path = tmp_path / "manifest.json"

    save_manifest(build_manifest_from_image_root(tmp_path), manifest_path)
    loaded = load_manifest(manifest_path)
    assert loaded[0].image_id == "img_001"


def test_assign_patient_splits_keeps_patient_together() -> None:
    """Patient-level split assignment should not leak visits across splits."""

    from src.perception.segmentation.manifest import SegmentationManifestRecord

    records = [
        SegmentationManifestRecord("patient_a", "visit_1", "img_001", "a.png"),
        SegmentationManifestRecord("patient_a", "visit_2", "img_002", "b.png"),
        SegmentationManifestRecord("patient_b", "visit_1", "img_003", "c.png"),
    ]
    assigned = assign_patient_splits(records, seed=42)
    by_patient: dict[str, str] = {}
    for record in assigned:
        by_patient.setdefault(record.patient_id, record.split)
        assert by_patient[record.patient_id] == record.split
