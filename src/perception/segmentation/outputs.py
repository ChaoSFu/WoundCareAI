"""Structured Stage 1 and Stage 2 outputs for downstream segmentation consumers."""

from __future__ import annotations

from dataclasses import asdict, dataclass


@dataclass(slots=True)
class PreannotationPaths:
    """Saved pre-annotation paths for supported comparison models."""

    medsam2_mask_path: str = ""
    sam2_mask_path: str = ""


@dataclass(slots=True)
class ValidationSummary:
    """Minimal validation summary for future data conversion steps."""

    is_valid: bool
    area_px: int
    reasons: list[str]


@dataclass(slots=True)
class AnnotationWorkflowOutput:
    """Serializable output payload for annotation-stage segmentation workflows."""

    image_id: str
    patient_id: str
    visit_id: str
    image_path: str
    preannotations: PreannotationPaths
    refined_mask_path: str
    validation: ValidationSummary

    def to_dict(self) -> dict[str, object]:
        """Convert to a JSON-friendly dictionary."""

        return asdict(self)
