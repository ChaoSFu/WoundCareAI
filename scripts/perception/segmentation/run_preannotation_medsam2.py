"""Run MedSAM2 pre-annotation over a segmentation manifest."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.segmentation.manifest import load_manifest, save_manifest
from src.perception.segmentation.preannotation import MedSAM2Wrapper, PreannotationRunner, run_preannotation_batch
from src.perception.segmentation.prompts import PromptBundle


def parse_args() -> argparse.Namespace:
    """Parse MedSAM2 pre-annotation arguments."""

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--metadata-dir", type=Path, required=True)
    parser.add_argument("--results-json", type=Path, required=True)
    parser.add_argument("--prompts-json", type=Path)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--model-config", type=Path)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--use-half-precision", action="store_true")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def load_prompts(path: Path | None) -> dict[str, PromptBundle]:
    """Load per-image prompts from a JSON file."""

    if path is None:
        return {}
    with path.open("r", encoding="utf-8") as handle:
        payload = json.load(handle)
    return {image_id: PromptBundle.from_dict(prompt) for image_id, prompt in payload.items()}


def main() -> None:
    """Run the MedSAM2 pre-annotation workflow."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    wrapper = MedSAM2Wrapper(
        checkpoint_path=args.checkpoint,
        model_config_path=args.model_config,
        device=args.device,
        use_half_precision=args.use_half_precision,
    )
    runner = PreannotationRunner(
        wrapper=wrapper,
        output_dir=args.output_dir,
        metadata_dir=args.metadata_dir,
        overwrite=args.overwrite,
    )
    records, results = run_preannotation_batch(
        load_manifest(args.manifest),
        runner=runner,
        prompts_by_image_id=load_prompts(args.prompts_json),
    )
    save_manifest(records, args.output_manifest)
    args.results_json.parent.mkdir(parents=True, exist_ok=True)
    with args.results_json.open("w", encoding="utf-8") as handle:
        json.dump([asdict(result) for result in results], handle, indent=2)


if __name__ == "__main__":
    main()
