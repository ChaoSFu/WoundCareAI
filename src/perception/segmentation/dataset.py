"""Dataset access helpers for wound segmentation manifests."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

from .manifest import SegmentationManifestRecord, load_manifest


@dataclass(slots=True)
class SegmentationDataset:
    """Container for manifest-backed segmentation samples."""

    samples: list[SegmentationManifestRecord]

    @classmethod
    def from_manifest(cls, manifest_path: Path) -> "SegmentationDataset":
        """Create a dataset from a saved manifest file."""

        return cls(samples=load_manifest(manifest_path))

    def filter_by_split(self, split: str) -> "SegmentationDataset":
        """Return only rows matching the requested split."""

        return SegmentationDataset(
            samples=[sample for sample in self.samples if sample.split == split]
        )

    def filter_with_refined_masks(self) -> "SegmentationDataset":
        """Return only rows that have imported refined masks."""

        return SegmentationDataset(
            samples=[sample for sample in self.samples if sample.refined_mask_path]
        )

    def filter_with_model_masks(self, model_name: str) -> "SegmentationDataset":
        """Return only rows with a saved pre-annotation for the requested model."""

        field_name = f"{model_name}_mask_path"
        return SegmentationDataset(
            samples=[sample for sample in self.samples if getattr(sample, field_name, "")]
        )

    def patient_ids(self) -> set[str]:
        """Return all patient identifiers in the dataset."""

        return {sample.patient_id for sample in self.samples}

    def image_paths(self) -> list[Path]:
        """Return image paths as pathlib objects."""

        return [Path(sample.image_path) for sample in self.samples]

    def update_samples(self, samples: Iterable[SegmentationManifestRecord]) -> "SegmentationDataset":
        """Return a new dataset with supplied sample rows."""

        return SegmentationDataset(samples=list(samples))

    def __iter__(self) -> Iterator[SegmentationSample]:
        """Iterate over dataset rows."""

        return iter(self.samples)

    def __len__(self) -> int:
        """Return dataset length."""

        return len(self.samples)
