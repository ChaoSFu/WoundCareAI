"""Stage 1 and Stage 2 wound segmentation annotation workflow."""

from .compare import ComparisonMetrics, compare_masks, compare_preannotations_to_refined
from .dataset import SegmentationDataset
from .manifest import SegmentationManifestRecord, build_manifest_from_image_root, load_manifest, save_manifest
from .outputs import AnnotationWorkflowOutput
from .prompts import PointPrompt, PromptBundle
from .split import assign_patient_splits

__all__ = [
    "AnnotationWorkflowOutput",
    "ComparisonMetrics",
    "PointPrompt",
    "PromptBundle",
    "SegmentationDataset",
    "SegmentationManifestRecord",
    "assign_patient_splits",
    "build_manifest_from_image_root",
    "compare_masks",
    "compare_preannotations_to_refined",
    "load_manifest",
    "save_manifest",
]
