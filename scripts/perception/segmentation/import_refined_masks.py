"""Import human-refined masks from external annotation tools."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.segmentation.manifest import load_manifest, save_manifest
from src.perception.segmentation.refinement import import_refined_masks


def parse_args() -> argparse.Namespace:
    """Parse refined-mask import arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--external-mask-dir", type=Path, required=True)
    parser.add_argument("--destination-dir", type=Path, required=True)
    parser.add_argument("--report-json", type=Path, required=True)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def main() -> None:
    """Import refined masks and update the manifest."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    records, results = import_refined_masks(
        load_manifest(args.manifest),
        external_mask_dir=args.external_mask_dir,
        destination_dir=args.destination_dir,
        overwrite=args.overwrite,
    )
    save_manifest(records, args.output_manifest)
    args.report_json.parent.mkdir(parents=True, exist_ok=True)
    with args.report_json.open("w", encoding="utf-8") as handle:
        json.dump([result.to_dict() for result in results], handle, indent=2)


if __name__ == "__main__":
    main()
