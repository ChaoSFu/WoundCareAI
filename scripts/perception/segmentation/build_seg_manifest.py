"""Build a Stage 1 and Stage 2 segmentation manifest from raw images."""

from __future__ import annotations

import argparse
import logging
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.segmentation.manifest import build_manifest_from_image_root, save_manifest


def parse_args() -> argparse.Namespace:
    """Parse manifest builder arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--default-split", type=str, default="")
    return parser.parse_args()


def main() -> None:
    """Build and save a segmentation manifest."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    save_manifest(
        build_manifest_from_image_root(args.image_root, default_split=args.default_split),
        args.output,
    )


if __name__ == "__main__":
    main()
