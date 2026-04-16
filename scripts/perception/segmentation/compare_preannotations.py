"""Compare MedSAM2 and SAM2 pre-annotations against refined masks."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.segmentation.compare import compare_preannotations_to_refined, save_comparison_report
from src.perception.segmentation.manifest import load_manifest


def parse_args() -> argparse.Namespace:
    """Parse comparison-report arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-csv", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    return parser.parse_args()


def main() -> None:
    """Compute and save pre-annotation comparison metrics."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    metrics = compare_preannotations_to_refined(load_manifest(args.manifest))
    summary = save_comparison_report(metrics, csv_path=args.output_csv, json_path=args.output_json)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
