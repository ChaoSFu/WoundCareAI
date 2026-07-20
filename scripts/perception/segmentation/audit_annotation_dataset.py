"""Audit annotation completeness and training readiness for WoundCareAI data."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.perception.segmentation.manifest import SegmentationManifestRecord, load_manifest


MANAGED_IMAGE_NAME_RE = re.compile(
    r"^(?P<patient_id>P[A-Za-z0-9-]+)_"
    r"(?P<wound_id>W[A-Za-z0-9-]+)_"
    r"(?P<visit_id>V(?P<visit_date>\d{8})(?P<visit_sequence>\d{2}))_"
    r"(?P<image_local_id>I[A-Za-z0-9-]+)$"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/processed/segmentation/manifest_web.csv"),
        help="Segmentation manifest to audit.",
    )
    parser.add_argument(
        "--prompts-json",
        type=Path,
        default=Path("data/processed/segmentation/prompts_web.json"),
        help="Prompt JSON produced by the annotation UI.",
    )
    parser.add_argument(
        "--refined-dir",
        type=Path,
        default=Path("data/processed/segmentation/refined_masks_web"),
        help="Fallback directory for human-refined masks.",
    )
    parser.add_argument(
        "--quant-dir",
        type=Path,
        default=Path("data/processed/quantification"),
        help="Directory containing calibrations, measurements, and LLM reviews.",
    )
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=Path("."),
        help="Root used to resolve relative storage_uri/path values.",
    )
    parser.add_argument("--output-json", type=Path, help="Optional detailed JSON report path.")
    parser.add_argument("--output-csv", type=Path, help="Optional row-level CSV report path.")
    return parser.parse_args()


def resolve_path(path_text: str | None, storage_root: Path) -> Path | None:
    if not path_text:
        return None
    path = Path(path_text)
    if path.is_absolute():
        return path
    return storage_root / path


def path_exists(path_text: str | None, storage_root: Path) -> bool:
    path = resolve_path(path_text, storage_root)
    return bool(path and path.exists())


def load_json(path: Path) -> Any:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def load_prompts(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    payload = load_json(path)
    return payload if isinstance(payload, dict) else {}


def parse_notes(notes: str) -> dict[str, str]:
    metadata: dict[str, str] = {}
    for chunk in notes.split(";"):
        if "=" not in chunk:
            continue
        key, value = chunk.split("=", 1)
        metadata[key.strip()] = value.strip()
    return metadata


def parse_managed_identity(record: SegmentationManifestRecord) -> dict[str, str]:
    notes = parse_notes(record.notes or "")
    stem = Path(record.image_path).stem
    match = MANAGED_IMAGE_NAME_RE.match(stem) or MANAGED_IMAGE_NAME_RE.match(record.image_id)
    parsed = match.groupdict() if match else {}
    visit_date = notes.get("visit_date") or parsed.get("visit_date", "")
    if visit_date and len(visit_date) == 8:
        visit_date = f"{visit_date[:4]}-{visit_date[4:6]}-{visit_date[6:]}"
    return {
        "patient_id": record.patient_id or parsed.get("patient_id", ""),
        "wound_id": notes.get("wound_id") or parsed.get("wound_id", "default"),
        "visit_id": record.visit_id or parsed.get("visit_id", ""),
        "visit_date": visit_date,
        "visit_sequence": notes.get("visit_sequence") or parsed.get("visit_sequence", ""),
        "image_local_id": notes.get("image_local_id") or parsed.get("image_local_id", ""),
        "is_managed_filename": bool(match),
    }


def prompt_has_content(prompt: Any) -> bool:
    if not isinstance(prompt, dict):
        return False
    return bool(prompt.get("bounding_box") or prompt.get("points"))


def review_index(review_dir: Path) -> dict[tuple[str, str], list[Path]]:
    indexed: dict[tuple[str, str], list[Path]] = defaultdict(list)
    if not review_dir.exists():
        return indexed
    for path in sorted(review_dir.glob("*.json")):
        try:
            payload = load_json(path)
        except (OSError, json.JSONDecodeError):
            continue
        patient_id = str(payload.get("patient_id") or "")
        wound_id = str(payload.get("wound_id") or "")
        if patient_id and wound_id:
            indexed[(patient_id, wound_id)].append(path)
    return indexed


def expected_refined_mask(record: SegmentationManifestRecord, refined_dir: Path) -> Path:
    if record.refined_mask_path:
        return Path(record.refined_mask_path)
    return refined_dir / f"{record.image_id}.png"


def audit_record(
    record: SegmentationManifestRecord,
    *,
    storage_root: Path,
    prompts: dict[str, Any],
    refined_dir: Path,
    quant_dir: Path,
    reviews: dict[tuple[str, str], list[Path]],
) -> dict[str, Any]:
    identity = parse_managed_identity(record)
    image_exists = path_exists(record.image_path, storage_root)
    prompt_exists = prompt_has_content(prompts.get(record.image_id))

    refined_path = expected_refined_mask(record, refined_dir)
    refined_exists = path_exists(str(refined_path), storage_root)
    sam2_exists = path_exists(record.sam2_mask_path, storage_root)
    medsam2_exists = path_exists(record.medsam2_mask_path, storage_root)

    calibration_path = quant_dir / "calibrations" / f"{record.image_id}.json"
    measurement_path = quant_dir / "measurements" / f"{record.image_id}.json"
    tissue_color_path = quant_dir / "tissue_color_analysis" / f"{record.image_id}.json"
    calibration_exists = path_exists(str(calibration_path), storage_root)
    measurement_exists = path_exists(str(measurement_path), storage_root)
    tissue_color_exists = path_exists(str(tissue_color_path), storage_root)
    review_paths = reviews.get((identity["patient_id"], identity["wound_id"]), [])

    issues: list[str] = []
    if not image_exists:
        issues.append("missing_image")
    if not identity["is_managed_filename"]:
        issues.append("non_managed_filename")
    if not prompt_exists:
        issues.append("missing_prompt")
    if not refined_exists:
        issues.append("missing_human_refined_mask")
    if not record.split:
        issues.append("missing_split")
    if refined_exists and not calibration_exists:
        issues.append("missing_calibration")
    if calibration_exists and not measurement_exists:
        issues.append("missing_measurement")
    if measurement_exists and not tissue_color_exists:
        issues.append("missing_tissue_color_analysis")

    return {
        **identity,
        "image_id": record.image_id,
        "image_path": record.image_path,
        "split": record.split,
        "image_exists": image_exists,
        "has_prompt": prompt_exists,
        "has_sam2_mask": sam2_exists,
        "has_medsam2_mask": medsam2_exists,
        "has_refined_mask": refined_exists,
        "refined_mask_path": str(refined_path),
        "has_calibration": calibration_exists,
        "has_measurement": measurement_exists,
        "has_tissue_color_analysis": tissue_color_exists,
        "llm_review_count": len(review_paths),
        "segmentation_train_ready": image_exists and refined_exists and bool(record.split),
        "quantification_ready": image_exists and refined_exists and calibration_exists and measurement_exists,
        "tissue_color_ready": image_exists and refined_exists and calibration_exists and measurement_exists and tissue_color_exists,
        "llm_review_ready": bool(review_paths),
        "issues": issues,
    }


def summarize(rows: list[dict[str, Any]], prompts_path: Path, manifest_path: Path) -> dict[str, Any]:
    issue_counts = Counter(issue for row in rows for issue in row["issues"])
    patients = {row["patient_id"] for row in rows if row["patient_id"]}
    wounds = {(row["patient_id"], row["wound_id"]) for row in rows if row["patient_id"] and row["wound_id"]}
    visits = {
        (row["patient_id"], row["wound_id"], row["visit_id"])
        for row in rows
        if row["patient_id"] and row["wound_id"] and row["visit_id"]
    }
    splits = Counter(str(row["split"] or "unassigned") for row in rows)
    return {
        "manifest": str(manifest_path),
        "prompts_json": str(prompts_path),
        "record_count": len(rows),
        "patient_count": len(patients),
        "wound_count": len(wounds),
        "visit_count": len(visits),
        "split_counts": dict(sorted(splits.items())),
        "segmentation_train_ready_count": sum(bool(row["segmentation_train_ready"]) for row in rows),
        "quantification_ready_count": sum(bool(row["quantification_ready"]) for row in rows),
        "tissue_color_ready_count": sum(bool(row["tissue_color_ready"]) for row in rows),
        "llm_review_ready_count": sum(bool(row["llm_review_ready"]) for row in rows),
        "issue_counts": dict(sorted(issue_counts.items())),
    }


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, ensure_ascii=False, indent=2)
        handle.write("\n")


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "image_id",
        "patient_id",
        "wound_id",
        "visit_id",
        "visit_date",
        "visit_sequence",
        "image_local_id",
        "split",
        "image_exists",
        "has_prompt",
        "has_sam2_mask",
        "has_refined_mask",
        "has_calibration",
        "has_measurement",
        "has_tissue_color_analysis",
        "llm_review_count",
        "segmentation_train_ready",
        "quantification_ready",
        "tissue_color_ready",
        "llm_review_ready",
        "issues",
    ]
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            record = {key: row.get(key, "") for key in fieldnames}
            record["issues"] = "|".join(row.get("issues") or [])
            writer.writerow(record)


def main() -> None:
    args = parse_args()
    storage_root = args.storage_root.resolve()
    records = load_manifest(args.manifest)
    prompts = load_prompts(args.prompts_json)
    reviews = review_index(storage_root / args.quant_dir / "llm_report_reviews")

    rows = [
        audit_record(
            record,
            storage_root=storage_root,
            prompts=prompts,
            refined_dir=args.refined_dir,
            quant_dir=args.quant_dir,
            reviews=reviews,
        )
        for record in records
    ]
    summary = summarize(rows, args.prompts_json, args.manifest)
    report = {"summary": summary, "rows": rows}

    if args.output_json:
        write_json(args.output_json, report)
    if args.output_csv:
        write_csv(args.output_csv, rows)

    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
