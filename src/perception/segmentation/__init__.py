"""Stage 1 and Stage 2 wound segmentation annotation workflow.

The package initializer intentionally avoids importing heavy scientific
optional dependencies such as NumPy/Pillow at package import time. Many CLI
scripts only need one small module, and eager imports make a missing model or
image-processing dependency fail before the script can show a helpful message.
"""

from __future__ import annotations

from importlib import import_module
from typing import Any

_LAZY_EXPORTS = {
    "AnnotationWorkflowOutput": (".outputs", "AnnotationWorkflowOutput"),
    "ComparisonMetrics": (".compare", "ComparisonMetrics"),
    "PointPrompt": (".prompts", "PointPrompt"),
    "PromptBundle": (".prompts", "PromptBundle"),
    "SegmentationDataset": (".dataset", "SegmentationDataset"),
    "SegmentationManifestRecord": (".manifest", "SegmentationManifestRecord"),
    "assign_patient_splits": (".split", "assign_patient_splits"),
    "build_manifest_from_image_root": (".manifest", "build_manifest_from_image_root"),
    "compare_masks": (".compare", "compare_masks"),
    "compare_preannotations_to_refined": (".compare", "compare_preannotations_to_refined"),
    "load_manifest": (".manifest", "load_manifest"),
    "save_manifest": (".manifest", "save_manifest"),
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    """Lazily load public exports only when callers request them."""

    if name not in _LAZY_EXPORTS:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    module_name, attribute_name = _LAZY_EXPORTS[name]
    module = import_module(module_name, __name__)
    value = getattr(module, attribute_name)
    globals()[name] = value
    return value
