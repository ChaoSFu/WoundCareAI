"""PostgreSQL-backed clinical storage sync for the annotation web app."""

from __future__ import annotations

import json
import hashlib
import logging
import os
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from src.perception.segmentation.manifest import SegmentationManifestRecord
from src.perception.segmentation.prompts import PromptBundle

LOGGER = logging.getLogger(__name__)


SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS patients (
    id TEXT PRIMARY KEY,
    patient_code TEXT NOT NULL UNIQUE,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS wounds (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    anatomical_site TEXT,
    laterality TEXT,
    wound_type TEXT,
    first_seen_at TIMESTAMPTZ,
    status TEXT NOT NULL DEFAULT 'active',
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS visits (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    visit_date TIMESTAMPTZ,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS wound_images (
    id TEXT PRIMARY KEY,
    patient_id TEXT NOT NULL REFERENCES patients(id) ON DELETE CASCADE,
    wound_id TEXT NOT NULL REFERENCES wounds(id) ON DELETE CASCADE,
    visit_id TEXT NOT NULL REFERENCES visits(id) ON DELETE CASCADE,
    captured_at TIMESTAMPTZ,
    storage_uri TEXT NOT NULL,
    original_filename TEXT,
    width INTEGER,
    height INTEGER,
    checksum TEXT,
    notes TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS segmentation_prompts (
    id BIGSERIAL PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES wound_images(id) ON DELETE CASCADE,
    bounding_box JSONB,
    points JSONB NOT NULL DEFAULT '[]'::jsonb,
    created_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS masks (
    id BIGSERIAL PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES wound_images(id) ON DELETE CASCADE,
    mask_type TEXT NOT NULL,
    storage_uri TEXT NOT NULL,
    polygon_uri TEXT,
    model_name TEXT,
    model_checkpoint TEXT,
    created_by TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    UNIQUE (image_id, mask_type)
);

CREATE TABLE IF NOT EXISTS calibrations (
    id BIGSERIAL PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES wound_images(id) ON DELETE CASCADE,
    method TEXT,
    auto_candidate_id TEXT,
    origin JSONB NOT NULL,
    x_point JSONB NOT NULL,
    y_point JSONB NOT NULL,
    real_x_mm DOUBLE PRECISION NOT NULL,
    real_y_mm DOUBLE PRECISION NOT NULL,
    scale_x_mm_per_pixel DOUBLE PRECISION NOT NULL,
    scale_y_mm_per_pixel DOUBLE PRECISION NOT NULL,
    quality_score DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS calibration_candidates (
    id TEXT PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES wound_images(id) ON DELETE CASCADE,
    detector_name TEXT NOT NULL,
    detector_version TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'proposed',
    origin JSONB NOT NULL,
    x_point JSONB NOT NULL,
    y_point JSONB NOT NULL,
    real_x_mm DOUBLE PRECISION NOT NULL,
    real_y_mm DOUBLE PRECISION NOT NULL,
    scale_x_mm_per_pixel DOUBLE PRECISION NOT NULL,
    scale_y_mm_per_pixel DOUBLE PRECISION NOT NULL,
    quality_score DOUBLE PRECISION,
    detection_metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    candidate_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    reviewed_calibration_id BIGINT REFERENCES calibrations(id) ON DELETE SET NULL,
    point_error_px DOUBLE PRECISION,
    scale_error_ratio DOUBLE PRECISION,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    reviewed_at TIMESTAMPTZ
);

CREATE TABLE IF NOT EXISTS measurements (
    id BIGSERIAL PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES wound_images(id) ON DELETE CASCADE,
    mask_id BIGINT REFERENCES masks(id) ON DELETE SET NULL,
    calibration_id BIGINT REFERENCES calibrations(id) ON DELETE SET NULL,
    area_cm2 DOUBLE PRECISION NOT NULL,
    perimeter_cm DOUBLE PRECISION NOT NULL,
    max_length_cm DOUBLE PRECISION NOT NULL,
    max_width_cm DOUBLE PRECISION NOT NULL,
    measured_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS tissue_color_analyses (
    id BIGSERIAL PRIMARY KEY,
    image_id TEXT NOT NULL REFERENCES wound_images(id) ON DELETE CASCADE,
    mask_id BIGINT REFERENCES masks(id) ON DELETE SET NULL,
    calibration_id BIGINT REFERENCES calibrations(id) ON DELETE SET NULL,
    method TEXT NOT NULL,
    source_key TEXT,
    wound_area_cm2 DOUBLE PRECISION NOT NULL,
    black_area_cm2 DOUBLE PRECISION NOT NULL,
    red_area_cm2 DOUBLE PRECISION NOT NULL,
    yellow_area_cm2 DOUBLE PRECISION NOT NULL,
    other_area_cm2 DOUBLE PRECISION NOT NULL,
    black_ratio DOUBLE PRECISION NOT NULL,
    red_ratio DOUBLE PRECISION NOT NULL,
    yellow_ratio DOUBLE PRECISION NOT NULL,
    other_ratio DOUBLE PRECISION NOT NULL,
    overlay_uri TEXT,
    analysis_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    analyzed_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS llm_report_reviews (
    id TEXT PRIMARY KEY,
    patient_id TEXT REFERENCES patients(id) ON DELETE SET NULL,
    wound_id TEXT,
    provider TEXT,
    model_name TEXT,
    status TEXT,
    generated_at TIMESTAMPTZ,
    original_analysis JSONB NOT NULL DEFAULT '{}'::jsonb,
    corrected_analysis JSONB NOT NULL DEFAULT '{}'::jsonb,
    context_snapshot JSONB NOT NULL DEFAULT '{}'::jsonb,
    prompt_messages JSONB NOT NULL DEFAULT '[]'::jsonb,
    raw_model_text TEXT,
    edited_by TEXT,
    source_payload JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_wound_images_patient_visit ON wound_images(patient_id, visit_id);
CREATE INDEX IF NOT EXISTS idx_wound_images_wound_visit ON wound_images(wound_id, visit_id);
CREATE INDEX IF NOT EXISTS idx_measurements_image_time ON measurements(image_id, measured_at);
CREATE INDEX IF NOT EXISTS idx_tissue_color_analyses_image_time ON tissue_color_analyses(image_id, analyzed_at);
CREATE INDEX IF NOT EXISTS idx_visits_patient_date ON visits(patient_id, visit_date);
CREATE INDEX IF NOT EXISTS idx_llm_report_reviews_patient_wound_time ON llm_report_reviews(patient_id, wound_id, created_at);

ALTER TABLE calibrations ADD COLUMN IF NOT EXISTS source_key TEXT;
ALTER TABLE calibrations ADD COLUMN IF NOT EXISTS method TEXT;
ALTER TABLE calibrations ADD COLUMN IF NOT EXISTS auto_candidate_id TEXT;
ALTER TABLE calibrations ADD COLUMN IF NOT EXISTS detection_metadata JSONB;
ALTER TABLE measurements ADD COLUMN IF NOT EXISTS source_key TEXT;
ALTER TABLE tissue_color_analyses ADD COLUMN IF NOT EXISTS source_key TEXT;
CREATE UNIQUE INDEX IF NOT EXISTS idx_calibrations_source_key ON calibrations(source_key) WHERE source_key IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_measurements_source_key ON measurements(source_key) WHERE source_key IS NOT NULL;
CREATE UNIQUE INDEX IF NOT EXISTS idx_tissue_color_analyses_source_key ON tissue_color_analyses(source_key) WHERE source_key IS NOT NULL;
CREATE INDEX IF NOT EXISTS idx_calibration_candidates_image_time ON calibration_candidates(image_id, created_at);
"""


@dataclass(slots=True)
class ClinicalDatabaseConfig:
    """Runtime database sync configuration."""

    database_url: str
    storage_root: Path
    enabled: bool = True


class ClinicalDatabase:
    """Small repository layer for syncing file-backed app events into PostgreSQL."""

    def __init__(self, config: ClinicalDatabaseConfig) -> None:
        self.config = config

    @classmethod
    def from_optional_config(
        cls,
        database_url: str | None,
        storage_root: Path | None,
    ) -> "ClinicalDatabase | None":
        if not database_url:
            return None
        root = storage_root or Path(os.environ.get("WOUNDCARE_STORAGE_ROOT", "."))
        return cls(ClinicalDatabaseConfig(database_url=database_url, storage_root=root.resolve()))

    def initialize(self) -> None:
        """Create schema if needed."""

        with self._connect() as conn:
            for statement in [item.strip() for item in SCHEMA_SQL.split(";") if item.strip()]:
                conn.execute(statement)
            conn.commit()

    def sync_manifest_records(self, records: list[SegmentationManifestRecord]) -> None:
        """Upsert all manifest rows and known mask paths."""

        with self._connect() as conn:
            for record in records:
                self._upsert_record(conn, record)
                self._upsert_known_masks(conn, record)
            conn.commit()

    def upsert_imported_record(self, record: SegmentationManifestRecord) -> None:
        with self._connect() as conn:
            self._upsert_record(conn, record)
            conn.commit()

    def delete_image(self, image_id: str) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM wound_images WHERE id = %s", (image_id,))
            conn.commit()

    def save_prompt(self, image_id: str, prompt: PromptBundle) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO segmentation_prompts (image_id, bounding_box, points)
                VALUES (%s, %s::jsonb, %s::jsonb)
                """,
                (
                    image_id,
                    self._json(prompt.bounding_box),
                    self._json([asdict(point) for point in prompt.points]),
                ),
            )
            conn.commit()

    def save_mask(
        self,
        image_id: str,
        mask_type: str,
        mask_path: Path,
        *,
        polygon_path: Path | None = None,
        model_name: str | None = None,
        model_checkpoint: Path | None = None,
        created_by: str | None = None,
    ) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO masks (
                    image_id, mask_type, storage_uri, polygon_uri,
                    model_name, model_checkpoint, created_by
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (image_id, mask_type)
                DO UPDATE SET
                    storage_uri = EXCLUDED.storage_uri,
                    polygon_uri = EXCLUDED.polygon_uri,
                    model_name = EXCLUDED.model_name,
                    model_checkpoint = EXCLUDED.model_checkpoint,
                    created_by = EXCLUDED.created_by,
                    created_at = now()
                """,
                (
                    image_id,
                    mask_type,
                    self.storage_uri(mask_path),
                    self.storage_uri(polygon_path) if polygon_path else None,
                    model_name,
                    self.storage_uri(model_checkpoint) if model_checkpoint else None,
                    created_by,
                ),
            )
            conn.commit()

    def save_calibration(self, image_id: str, calibration: dict[str, Any]) -> None:
        with self._connect() as conn:
            calibration_id = conn.execute(
                """
                INSERT INTO calibrations (
                    image_id, method, auto_candidate_id, origin, x_point, y_point,
                    real_x_mm, real_y_mm,
                    scale_x_mm_per_pixel, scale_y_mm_per_pixel,
                    quality_score, detection_metadata, source_key
                )
                VALUES (%s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (source_key) WHERE source_key IS NOT NULL DO NOTHING
                RETURNING id
                """,
                (
                    image_id,
                    str(calibration.get("method") or ""),
                    calibration.get("auto_candidate_id"),
                    self._json(calibration["origin"]),
                    self._json(calibration["x_point"]),
                    self._json(calibration["y_point"]),
                    float(calibration["real_x_mm"]),
                    float(calibration["real_y_mm"]),
                    float(calibration["scale_x_mm_per_pixel"]),
                    float(calibration["scale_y_mm_per_pixel"]),
                    self._optional_float(calibration.get("quality_score")),
                    self._json(calibration.get("detection") or {}),
                    self._source_key("calibration", image_id, calibration),
                ),
            ).fetchone()
            if calibration_id is None:
                calibration_id = conn.execute(
                    "SELECT id FROM calibrations WHERE source_key = %s",
                    (self._source_key("calibration", image_id, calibration),),
                ).fetchone()
            if calibration.get("auto_candidate_id") and calibration_id is not None:
                self._mark_candidate_reviewed(conn, str(calibration["auto_candidate_id"]), calibration_id[0], calibration)
            conn.commit()

    def save_calibration_candidate(self, image_id: str, candidate: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO calibration_candidates (
                    id, image_id, detector_name, detector_version, status,
                    origin, x_point, y_point,
                    real_x_mm, real_y_mm,
                    scale_x_mm_per_pixel, scale_y_mm_per_pixel,
                    quality_score, detection_metadata, candidate_payload
                )
                VALUES (%s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb)
                ON CONFLICT (id) DO UPDATE SET
                    status = EXCLUDED.status,
                    origin = EXCLUDED.origin,
                    x_point = EXCLUDED.x_point,
                    y_point = EXCLUDED.y_point,
                    real_x_mm = EXCLUDED.real_x_mm,
                    real_y_mm = EXCLUDED.real_y_mm,
                    scale_x_mm_per_pixel = EXCLUDED.scale_x_mm_per_pixel,
                    scale_y_mm_per_pixel = EXCLUDED.scale_y_mm_per_pixel,
                    quality_score = EXCLUDED.quality_score,
                    detection_metadata = EXCLUDED.detection_metadata,
                    candidate_payload = EXCLUDED.candidate_payload
                """,
                (
                    str(candidate["candidate_id"]),
                    image_id,
                    str(candidate.get("detector_name") or candidate.get("method") or "auto_l_ruler"),
                    str(candidate.get("detector_version") or "heuristic-v1"),
                    str(candidate.get("status") or "proposed"),
                    self._json(candidate["origin"]),
                    self._json(candidate["x_point"]),
                    self._json(candidate["y_point"]),
                    float(candidate["real_x_mm"]),
                    float(candidate["real_y_mm"]),
                    float(candidate["scale_x_mm_per_pixel"]),
                    float(candidate["scale_y_mm_per_pixel"]),
                    self._optional_float(candidate.get("quality_score")),
                    self._json(candidate.get("detection") or {}),
                    self._json(candidate),
                ),
            )
            conn.commit()

    def save_measurement(self, result: dict[str, Any]) -> None:
        measurement = result["measurement"]
        image_id = str(result["image_id"])
        mask_kind = str(result.get("mask_kind", ""))
        with self._connect() as conn:
            mask_id = conn.execute(
                "SELECT id FROM masks WHERE image_id = %s AND mask_type = %s",
                (image_id, mask_kind),
            ).fetchone()
            calibration_id = conn.execute(
                "SELECT id FROM calibrations WHERE image_id = %s ORDER BY created_at DESC LIMIT 1",
                (image_id,),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO measurements (
                    image_id, mask_id, calibration_id,
                    area_cm2, perimeter_cm, max_length_cm, max_width_cm,
                    measured_at, source_key
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (source_key) WHERE source_key IS NOT NULL DO NOTHING
                """,
                (
                    image_id,
                    mask_id[0] if mask_id else None,
                    calibration_id[0] if calibration_id else None,
                    float(measurement["area_cm2"]),
                    float(measurement["perimeter_cm"]),
                    float(measurement["max_length_cm"]),
                    float(measurement["max_width_cm"]),
                    result.get("timestamp") or datetime.now().isoformat(timespec="seconds"),
                    self._source_key("measurement", image_id, result),
                ),
            )
            conn.commit()

    def save_tissue_color_analysis(self, result: dict[str, Any]) -> None:
        analysis = result["analysis"]
        regions = analysis["regions"]
        image_id = str(result["image_id"])
        mask_kind = str(result.get("mask_kind", ""))
        with self._connect() as conn:
            mask_id = conn.execute(
                "SELECT id FROM masks WHERE image_id = %s AND mask_type = %s",
                (image_id, mask_kind),
            ).fetchone()
            calibration_id = conn.execute(
                "SELECT id FROM calibrations WHERE image_id = %s ORDER BY created_at DESC LIMIT 1",
                (image_id,),
            ).fetchone()
            conn.execute(
                """
                INSERT INTO tissue_color_analyses (
                    image_id, mask_id, calibration_id, method, source_key,
                    wound_area_cm2,
                    black_area_cm2, red_area_cm2, yellow_area_cm2, other_area_cm2,
                    black_ratio, red_ratio, yellow_ratio, other_ratio,
                    overlay_uri, analysis_payload, analyzed_at
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s)
                ON CONFLICT (source_key) WHERE source_key IS NOT NULL DO NOTHING
                """,
                (
                    image_id,
                    mask_id[0] if mask_id else None,
                    calibration_id[0] if calibration_id else None,
                    str(analysis.get("method") or "hsv_anchor_wound_mask_v1"),
                    self._source_key("tissue_color_analysis", image_id, result),
                    float(analysis["wound_area_cm2"]),
                    float(regions["black"]["area_cm2"]),
                    float(regions["red"]["area_cm2"]),
                    float(regions["yellow"]["area_cm2"]),
                    float(regions["other"]["area_cm2"]),
                    float(regions["black"]["ratio"]),
                    float(regions["red"]["ratio"]),
                    float(regions["yellow"]["ratio"]),
                    float(regions["other"]["ratio"]),
                    self.storage_uri(result.get("overlay_path")),
                    self._json(result),
                    result.get("timestamp") or datetime.now().isoformat(timespec="seconds"),
                ),
            )
            conn.commit()

    def save_llm_report_review(self, review: dict[str, Any]) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO llm_report_reviews (
                    id, patient_id, wound_id, provider, model_name, status, generated_at,
                    original_analysis, corrected_analysis, context_snapshot,
                    prompt_messages, raw_model_text, edited_by, source_payload
                )
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s::jsonb, %s::jsonb, %s::jsonb, %s::jsonb, %s, %s, %s::jsonb)
                ON CONFLICT (id)
                DO UPDATE SET
                    corrected_analysis = EXCLUDED.corrected_analysis,
                    edited_by = EXCLUDED.edited_by,
                    source_payload = EXCLUDED.source_payload,
                    created_at = now()
                """,
                (
                    str(review["review_id"]),
                    str(review.get("patient_id") or "") or None,
                    str(review.get("wound_id") or "") or None,
                    str(review.get("provider") or "") or None,
                    str(review.get("model") or "") or None,
                    str(review.get("status") or "") or None,
                    review.get("generated_at"),
                    self._json(review.get("original_analysis") or {}),
                    self._json(review.get("corrected_analysis") or {}),
                    self._json(review.get("context") or {}),
                    self._json(review.get("prompt_messages") or []),
                    str(review.get("raw_text") or "") or None,
                    str(review.get("edited_by") or "") or None,
                    self._json(review),
                ),
            )
            conn.commit()

    def storage_uri(self, path: Path | str | None) -> str:
        """Return a storage-root-relative URI for database persistence."""

        if path is None:
            return ""
        raw_path = Path(path)
        if not raw_path.is_absolute():
            return raw_path.as_posix()
        resolved = raw_path.resolve()
        try:
            return resolved.relative_to(self.config.storage_root).as_posix()
        except ValueError:
            LOGGER.warning(
                "Path %s is outside storage root %s; storing filename-relative URI.",
                resolved,
                self.config.storage_root,
            )
            return resolved.name

    def _connect(self):
        try:
            import psycopg
        except ImportError as exc:
            raise RuntimeError(
                "PostgreSQL sync requires psycopg. Install requirements/base.txt or disable --database-url."
            ) from exc
        return psycopg.connect(self.config.database_url)

    def _upsert_record(self, conn: Any, record: SegmentationManifestRecord) -> None:
        patient_id = record.patient_id or "unknown"
        source_visit_id = record.visit_id or "unknown_visit"
        visit_id = self._visit_id(patient_id, source_visit_id)
        wound_id = self._wound_id(record)
        image_path = Path(record.image_path)
        visit_date = self._infer_visit_date(record, image_path)
        conn.execute(
            """
            INSERT INTO patients (id, patient_code, notes)
            VALUES (%s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET notes = COALESCE(EXCLUDED.notes, patients.notes)
            """,
            (patient_id, patient_id, ""),
        )
        conn.execute(
            """
            INSERT INTO wounds (id, patient_id, anatomical_site, wound_type, first_seen_at)
            VALUES (%s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE SET patient_id = EXCLUDED.patient_id
            """,
            (wound_id, patient_id, "", "", visit_date),
        )
        conn.execute(
            """
            INSERT INTO visits (id, patient_id, visit_date, notes)
            VALUES (%s, %s, %s, %s)
            ON CONFLICT (id)
            DO UPDATE SET patient_id = EXCLUDED.patient_id, visit_date = EXCLUDED.visit_date
            """,
            (visit_id, patient_id, visit_date, record.notes),
        )
        conn.execute(
            """
            INSERT INTO wound_images (
                id, patient_id, wound_id, visit_id, captured_at,
                storage_uri, original_filename, notes, updated_at
            )
            VALUES (%s, %s, %s, %s, %s, %s, %s, %s, now())
            ON CONFLICT (id)
            DO UPDATE SET
                patient_id = EXCLUDED.patient_id,
                wound_id = EXCLUDED.wound_id,
                visit_id = EXCLUDED.visit_id,
                captured_at = EXCLUDED.captured_at,
                storage_uri = EXCLUDED.storage_uri,
                original_filename = EXCLUDED.original_filename,
                notes = EXCLUDED.notes,
                updated_at = now()
            """,
            (
                record.image_id,
                patient_id,
                wound_id,
                visit_id,
                visit_date,
                self.storage_uri(image_path),
                image_path.name,
                record.notes,
            ),
        )

    def _upsert_known_masks(self, conn: Any, record: SegmentationManifestRecord) -> None:
        mask_fields = [
            ("medsam2", record.medsam2_mask_path, "MedSAM2"),
            ("sam2", record.sam2_mask_path, "SAM2"),
            ("refined", record.refined_mask_path, None),
        ]
        for mask_type, mask_path, model_name in mask_fields:
            if not mask_path:
                continue
            path = Path(mask_path)
            if not path.exists():
                continue
            conn.execute(
                """
                INSERT INTO masks (image_id, mask_type, storage_uri, model_name)
                VALUES (%s, %s, %s, %s)
                ON CONFLICT (image_id, mask_type)
                DO UPDATE SET storage_uri = EXCLUDED.storage_uri, model_name = EXCLUDED.model_name
                """,
                (record.image_id, mask_type, self.storage_uri(path), model_name),
            )

    def _wound_id(self, record: SegmentationManifestRecord) -> str:
        match = None
        if record.notes:
            import re

            match = re.search(r"wound_id=([A-Za-z0-9_.-]+)", record.notes)
        patient_id = record.patient_id or "unknown"
        if match:
            wound_key = match.group(1)
            return wound_key if wound_key.startswith(f"{patient_id}:") else f"{patient_id}:{wound_key}"
        return f"{patient_id}:default"

    def _visit_id(self, patient_id: str, visit_id: str) -> str:
        if visit_id.startswith(f"{patient_id}:"):
            return visit_id
        return f"{patient_id}:{visit_id}"

    def _infer_visit_date(self, record: SegmentationManifestRecord, image_path: Path) -> str | None:
        for value in (record.visit_id, record.notes):
            if not value:
                continue
            import re

            match = re.search(r"(20\d{2}[-_/]?\d{2}[-_/]?\d{2})", value)
            if match:
                raw = match.group(1).replace("_", "-").replace("/", "-")
                if len(raw) == 8:
                    return f"{raw[:4]}-{raw[4:6]}-{raw[6:]}"
                return raw
        if image_path.exists():
            return datetime.fromtimestamp(image_path.stat().st_mtime).isoformat(timespec="seconds")
        return None

    def _json(self, value: Any) -> str:
        return json.dumps(value, ensure_ascii=False)

    def _source_key(self, kind: str, image_id: str, payload: dict[str, Any]) -> str:
        timestamp = payload.get("server_saved_at") or payload.get("timestamp")
        if timestamp:
            return f"{kind}:{image_id}:{timestamp}"
        encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
        digest = hashlib.sha256(encoded).hexdigest()[:16]
        return f"{kind}:{image_id}:{digest}"

    def _mark_candidate_reviewed(
        self,
        conn: Any,
        candidate_id: str,
        calibration_id: int,
        calibration: dict[str, Any],
    ) -> None:
        row = conn.execute(
            "SELECT origin, x_point, y_point, scale_x_mm_per_pixel, scale_y_mm_per_pixel FROM calibration_candidates WHERE id = %s",
            (candidate_id,),
        ).fetchone()
        if row is None:
            return
        candidate_points = {
            "origin": row[0],
            "x_point": row[1],
            "y_point": row[2],
        }
        final_points = {
            "origin": calibration.get("origin") or {},
            "x_point": calibration.get("x_point") or {},
            "y_point": calibration.get("y_point") or {},
        }
        errors = []
        for key, candidate_point in candidate_points.items():
            final_point = final_points.get(key) or {}
            try:
                dx = float(candidate_point["x"]) - float(final_point["x"])
                dy = float(candidate_point["y"]) - float(final_point["y"])
            except (KeyError, TypeError, ValueError):
                continue
            errors.append((dx * dx + dy * dy) ** 0.5)
        point_error_px = sum(errors) / len(errors) if errors else None

        scale_errors = []
        for idx, key in enumerate(("scale_x_mm_per_pixel", "scale_y_mm_per_pixel"), start=3):
            try:
                candidate_scale = float(row[idx])
                final_scale = float(calibration[key])
            except (KeyError, TypeError, ValueError):
                continue
            if final_scale > 0:
                scale_errors.append(abs(candidate_scale - final_scale) / final_scale)
        scale_error_ratio = sum(scale_errors) / len(scale_errors) if scale_errors else None

        conn.execute(
            """
            UPDATE calibration_candidates
            SET status = 'accepted',
                reviewed_calibration_id = %s,
                point_error_px = %s,
                scale_error_ratio = %s,
                reviewed_at = now()
            WHERE id = %s
            """,
            (calibration_id, point_error_px, scale_error_ratio, candidate_id),
        )

    def _optional_float(self, value: Any) -> float | None:
        if value is None or value == "":
            return None
        return float(value)
