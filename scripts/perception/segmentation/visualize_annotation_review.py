"""Generate annotation review panels for MedSAM2, SAM2, and refined masks."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.segmentation.manifest import load_manifest
from src.perception.segmentation.visualize import save_annotation_review_panel


def parse_args() -> argparse.Namespace:
    """Parse review-panel generation arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Generate review panels for each manifest record."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for record in load_manifest(args.manifest):
        save_annotation_review_panel(
            Path(record.image_path),
            medsam2_mask_path=Path(record.medsam2_mask_path) if record.medsam2_mask_path else None,
            sam2_mask_path=Path(record.sam2_mask_path) if record.sam2_mask_path else None,
            refined_mask_path=Path(record.refined_mask_path) if record.refined_mask_path else None,
            destination=args.output_dir / f"{record.image_id}_review.png",
        )


if __name__ == "__main__":
    main()
