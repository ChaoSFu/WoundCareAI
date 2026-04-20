"""Generate annotation review panels for MedSAM2, SAM2, and refined masks."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.segmentation.manifest import load_manifest
from src.perception.segmentation.prompts import PromptBundle
from src.perception.segmentation.visualize import save_annotation_review_panel


def parse_args() -> argparse.Namespace:
    """Parse review-panel generation arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prompts-json", type=Path, help="Optional per-image box/point prompt JSON to draw on panels.")
    parser.add_argument("--sam2-metadata-dir", type=Path, help="Optional SAM2 metadata directory containing <image_id>.json files.")
    parser.add_argument("--medsam2-metadata-dir", type=Path, help="Optional MedSAM2 metadata directory containing <image_id>.json files.")
    parser.add_argument("--hide-prompts", action="store_true", help="Disable drawing prompt boxes and positive/negative points.")
    return parser.parse_args()


def load_prompts(path: Path | None) -> dict[str, PromptBundle]:
    """Load optional per-image prompt boxes and points."""

    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {image_id: PromptBundle.from_dict(prompt) for image_id, prompt in payload.items()}


def infer_metadata_path(mask_path: str, image_id: str) -> Path | None:
    """Infer metadata path from a standard preannotation mask path."""

    if not mask_path:
        return None
    path = Path(mask_path)
    if not path.exists():
        return None
    metadata_dir = path.parent.parent / f"{path.parent.name}_metadata"
    metadata_path = metadata_dir / f"{image_id}.json"
    return metadata_path if metadata_path.exists() else None


def main() -> None:
    """Generate review panels for each manifest record."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    prompts = load_prompts(args.prompts_json)
    for record in load_manifest(args.manifest):
        sam2_metadata_path = (
            args.sam2_metadata_dir / f"{record.image_id}.json"
            if args.sam2_metadata_dir
            else infer_metadata_path(record.sam2_mask_path, record.image_id)
        )
        medsam2_metadata_path = (
            args.medsam2_metadata_dir / f"{record.image_id}.json"
            if args.medsam2_metadata_dir
            else infer_metadata_path(record.medsam2_mask_path, record.image_id)
        )
        save_annotation_review_panel(
            Path(record.image_path),
            medsam2_mask_path=Path(record.medsam2_mask_path) if record.medsam2_mask_path else None,
            sam2_mask_path=Path(record.sam2_mask_path) if record.sam2_mask_path else None,
            refined_mask_path=Path(record.refined_mask_path) if record.refined_mask_path else None,
            destination=args.output_dir / f"{record.image_id}_review.png",
            medsam2_metadata_path=medsam2_metadata_path,
            sam2_metadata_path=sam2_metadata_path,
            prompt=prompts.get(record.image_id),
            draw_prompts=not args.hide_prompts,
        )


if __name__ == "__main__":
    main()
