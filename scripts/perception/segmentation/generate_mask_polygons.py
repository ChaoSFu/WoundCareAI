"""Generate editable polygon JSON files from existing segmentation masks."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from src.perception.segmentation.manifest import load_manifest
    from src.perception.segmentation.mask_io import load_mask_any
    from src.perception.segmentation.polygons import polygon_payload, save_polygon_json
except ModuleNotFoundError as exc:
    missing = exc.name or str(exc)
    if missing in {"numpy", "PIL", "Pillow"}:
        raise SystemExit(
            "Missing image-processing dependency: "
            f"{missing}. Please run this through scripts/perception/segmentation/generate_mask_polygons.sh "
            "or activate the base workflow conda environment, for example: conda activate wound-base."
        ) from exc
    raise

LOGGER = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Segmentation manifest with mask paths.")
    parser.add_argument(
        "--mask-kind",
        choices=["sam2", "medsam2", "refined"],
        default="sam2",
        help="Mask field to convert into polygon JSON.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="Optional polygon output directory. Defaults to each mask directory.",
    )
    parser.add_argument("--summary-json", type=Path, help="Optional summary JSON path.")
    parser.add_argument("--overwrite", action="store_true", help="Regenerate existing polygon JSON files.")
    return parser.parse_args()


def mask_path_for_record(record: object, mask_kind: str) -> str:
    """Return the manifest mask path string for one mask kind."""

    return str(getattr(record, f"{mask_kind}_mask_path", ""))


def main() -> None:
    """Generate polygon JSON sidecars for all available masks."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    records = load_manifest(args.manifest)
    summary: list[dict[str, object]] = []

    for record in records:
        mask_path_text = mask_path_for_record(record, args.mask_kind)
        if not mask_path_text:
            summary.append({"image_id": record.image_id, "status": "skipped", "reason": "missing_mask_path"})
            continue
        mask_path = Path(mask_path_text)
        if not mask_path.exists():
            summary.append({"image_id": record.image_id, "status": "failed", "reason": "mask_not_found"})
            continue
        polygon_path = (args.output_dir / f"{record.image_id}.polygon.json") if args.output_dir else mask_path.with_suffix(".polygon.json")
        if polygon_path.exists() and not args.overwrite:
            summary.append(
                {
                    "image_id": record.image_id,
                    "status": "skipped",
                    "reason": "existing_polygon",
                    "polygon_path": str(polygon_path),
                }
            )
            continue
        mask = load_mask_any(mask_path)
        payload = polygon_payload(
            image_id=record.image_id,
            mask=mask,
            mask_path=str(mask_path),
            source=f"{args.mask_kind}_mask",
            model_name=args.mask_kind,
        )
        save_polygon_json(payload, polygon_path)
        vertex_count = len(payload.get("polygons", [{}])[0].get("points", [])) if payload.get("polygons") else 0
        summary.append(
            {
                "image_id": record.image_id,
                "status": "completed",
                "mask_path": str(mask_path),
                "polygon_path": str(polygon_path),
                "polygon_vertex_count": vertex_count,
            }
        )

    completed = sum(1 for item in summary if item["status"] == "completed")
    LOGGER.info("Generated %s polygon JSON files from %s records", completed, len(records))
    if args.summary_json:
        args.summary_json.parent.mkdir(parents=True, exist_ok=True)
        with args.summary_json.open("w", encoding="utf-8") as handle:
            json.dump(summary, handle, ensure_ascii=False, indent=2)
            handle.write("\n")


if __name__ == "__main__":
    main()
