"""Summary utilities for the Stage 1 and Stage 2 annotation workflow."""

from __future__ import annotations

from typing import Iterable

from ..compare import ComparisonMetrics
from ..manifest import SegmentationManifestRecord
from ..outputs import AnnotationWorkflowOutput, PreannotationPaths, ValidationSummary
from ..validators import ValidationResult


def build_annotation_workflow_outputs(
    records: list[SegmentationManifestRecord],
    validations: Iterable[ValidationResult],
) -> list[AnnotationWorkflowOutput]:
    """Build standard output payloads for downstream consumers."""

    validation_by_image = {item.image_id: item for item in validations}
    outputs: list[AnnotationWorkflowOutput] = []
    for record in records:
        validation = validation_by_image.get(
            record.image_id,
            ValidationResult(image_id=record.image_id, is_valid=False, reasons=["Validation not run."]),
        )
        outputs.append(
            AnnotationWorkflowOutput(
                image_id=record.image_id,
                patient_id=record.patient_id,
                visit_id=record.visit_id,
                image_path=record.image_path,
                preannotations=PreannotationPaths(
                    medsam2_mask_path=record.medsam2_mask_path,
                    sam2_mask_path=record.sam2_mask_path,
                ),
                refined_mask_path=record.refined_mask_path,
                validation=ValidationSummary(
                    is_valid=validation.is_valid,
                    area_px=validation.area_px,
                    reasons=validation.reasons,
                ),
            )
        )
    return outputs


def build_stage12_summary(
    records: list[SegmentationManifestRecord],
    validations: list[ValidationResult],
    comparisons: list[ComparisonMetrics],
) -> dict[str, float | int]:
    """Build a compact summary report for the annotation workflow."""

    medsam2_scores = [item.dice for item in comparisons if item.model_name == "medsam2"]
    sam2_scores = [item.dice for item in comparisons if item.model_name == "sam2"]
    return {
        "images_in_manifest": len(records),
        "medsam2_preannotated": sum(bool(record.medsam2_mask_path) for record in records),
        "sam2_preannotated": sum(bool(record.sam2_mask_path) for record in records),
        "refined_masks_imported": sum(bool(record.refined_mask_path) for record in records),
        "valid_refined_masks": sum(result.is_valid for result in validations),
        "medsam2_avg_dice_vs_refined": (sum(medsam2_scores) / len(medsam2_scores)) if medsam2_scores else 0.0,
        "sam2_avg_dice_vs_refined": (sum(sam2_scores) / len(sam2_scores)) if sam2_scores else 0.0,
    }
