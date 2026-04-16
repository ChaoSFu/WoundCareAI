"""Validate refined masks referenced by the segmentation manifest."""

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
from src.perception.segmentation.refinement import save_validation_reports, validate_refined_masks


def parse_args() -> argparse.Namespace:
    """Parse refined-mask validation arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Validate masks and print a compact summary."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    results = validate_refined_masks(load_manifest(args.manifest))
    summary = save_validation_reports(results, csv_path=args.output_csv, json_path=args.output_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
