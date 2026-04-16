"""Patient-level dataset splitting utilities for segmentation experiments."""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import replace
from typing import Iterable

from .manifest import SegmentationManifestRecord


def assign_patient_splits(
    samples: Iterable[SegmentationManifestRecord],
    *,
    train_ratio: float = 0.7,
    val_ratio: float = 0.15,
    test_ratio: float = 0.15,
    seed: int = 42,
) -> list[SegmentationManifestRecord]:
    """Assign train, val, and test splits at patient granularity."""

    total = train_ratio + val_ratio + test_ratio
    if abs(total - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0.")

    grouped: dict[str, list[SegmentationManifestRecord]] = defaultdict(list)
    for sample in samples:
        grouped[sample.patient_id].append(sample)

    patient_ids = sorted(grouped)
    random.Random(seed).shuffle(patient_ids)
    total_patients = len(patient_ids)
    train_cutoff = round(total_patients * train_ratio)
    val_cutoff = train_cutoff + round(total_patients * val_ratio)

    assignments: dict[str, str] = {}
    for index, patient_id in enumerate(patient_ids):
        if index < train_cutoff:
            assignments[patient_id] = "train"
        elif index < val_cutoff:
            assignments[patient_id] = "val"
        else:
            assignments[patient_id] = "test"

    return [replace(sample, split=assignments[sample.patient_id]) for sample in samples]
