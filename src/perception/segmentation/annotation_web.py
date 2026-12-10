"""FastAPI-based wound prompt annotation web service."""

from __future__ import annotations

import argparse
import base64
import csv
import hashlib
import hmac
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import tempfile
import time
import uuid
from datetime import datetime
from dataclasses import asdict, replace
from pathlib import Path
from urllib.parse import urlencode

from fastapi import FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from starlette.concurrency import run_in_threadpool
import uvicorn

from .manifest import IMAGE_SUFFIXES, SegmentationManifestRecord, load_manifest, save_manifest
from .polygons import save_polygon_json
from .prompts import PromptBundle
from src.llm.report_generator import build_wound_analysis_request_preview, generate_wound_analysis
from src.storage.clinical_db import ClinicalDatabase
from .interview_workflow import (
    MAX_AUDIO_BYTES,
    MAX_AUDIO_FILES,
    MAX_SINGLE_AUDIO_BYTES,
    InterviewWorkflowService,
)
from .interview_simulation_state import SimulationConflict
from scripts.interviews.offline_sop_pipeline import SUPPORTED_AUDIO

LOGGER = logging.getLogger(__name__)
WEBAPP_DIR = Path(__file__).resolve().parent / "webapp"
DEFAULT_STORAGE_CONFIG = Path("configs/storage.yaml")
DEFAULT_MODEL_CONFIG = Path("configs/model.yaml")
AUTH_COOKIE_NAME = "woundcare_session"
AUTH_SESSION_SECONDS = 12 * 60 * 60
AUTH_USERNAME = os.environ.get("WOUNDCARE_AUTH_USERNAME", "admin")
AUTH_PASSWORD = os.environ.get("WOUNDCARE_AUTH_PASSWORD", "xinhua@2026")
AUTH_SECRET = os.environ.get("WOUNDCARE_AUTH_SECRET") or hashlib.sha256(
    f"WoundCareAI:{AUTH_USERNAME}:{AUTH_PASSWORD}".encode("utf-8")
).hexdigest()
AUTH_PUBLIC_PATHS = {"/login", "/api/login", "/api/logout", "/favicon.ico"}
OFFLINE_CONTENT_SECURITY_POLICY = "; ".join([
    "default-src 'self'",
    "script-src 'self' 'unsafe-inline'",
    "style-src 'self' 'unsafe-inline'",
    "img-src 'self' data: blob:",
    "font-src 'self' data:",
    "connect-src 'self'",
    "object-src 'none'",
    "base-uri 'self'",
    "frame-ancestors 'self'",
])
MANAGED_IMAGE_NAME_RE = re.compile(
    r"^(?P<patient_id>P[A-Za-z0-9-]+)_"
    r"(?P<wound_id>W[A-Za-z0-9-]+)_"
    r"(?P<visit_id>V(?P<visit_date>\d{8})(?P<visit_sequence>\d{2}))_"
    r"(?P<image_local_id>I[A-Za-z0-9-]+)$"
)


def _auth_signature(username: str, expires: str, nonce: str) -> str:
    payload = f"{username}:{expires}:{nonce}".encode("utf-8")
    return hmac.new(AUTH_SECRET.encode("utf-8"), payload, hashlib.sha256).hexdigest()


def _make_auth_cookie(username: str) -> str:
    expires = str(int(time.time()) + AUTH_SESSION_SECONDS)
    nonce = secrets.token_urlsafe(16)
    signature = _auth_signature(username, expires, nonce)
    return f"{username}:{expires}:{nonce}:{signature}"


def _is_authenticated(request: Request) -> bool:
    cookie = request.cookies.get(AUTH_COOKIE_NAME, "")
    parts = cookie.split(":", 3)
    if len(parts) != 4:
        return False
    username, expires, nonce, signature = parts
    if username != AUTH_USERNAME:
        return False
    try:
        if int(expires) < int(time.time()):
            return False
    except ValueError:
        return False
    expected = _auth_signature(username, expires, nonce)
    return hmac.compare_digest(signature, expected)


def _is_public_path(path: str) -> bool:
    return path in AUTH_PUBLIC_PATHS or path.startswith("/static/")


def _wants_json(request: Request) -> bool:
    accept = request.headers.get("accept", "")
    return request.url.path.startswith("/api/") or "application/json" in accept


def configure_auth(auth_config: dict[str, object]) -> None:
    """Apply auth config after YAML/local/env resolution."""

    global AUTH_USERNAME, AUTH_PASSWORD, AUTH_SECRET

    username_env = str(auth_config.get("username_env") or "WOUNDCARE_AUTH_USERNAME")
    password_env = str(auth_config.get("password_env") or "WOUNDCARE_AUTH_PASSWORD")
    secret_env = str(auth_config.get("secret_env") or "WOUNDCARE_AUTH_SECRET")
    AUTH_USERNAME = os.environ.get(username_env) or str(auth_config.get("username") or AUTH_USERNAME)
    AUTH_PASSWORD = os.environ.get(password_env) or str(auth_config.get("password") or AUTH_PASSWORD)
    AUTH_SECRET = os.environ.get(secret_env) or str(auth_config.get("secret") or "") or hashlib.sha256(
        f"WoundCareAI:{AUTH_USERNAME}:{AUTH_PASSWORD}".encode("utf-8")
    ).hexdigest()


def _deep_merge(left: dict[str, object], right: dict[str, object]) -> dict[str, object]:
    """Return a shallow-recursive merge where right-side values win."""

    merged = dict(left)
    for key, value in right.items():
        if isinstance(merged.get(key), dict) and isinstance(value, dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def load_storage_config(config_path: Path) -> dict[str, object]:
    """Load storage config plus optional sibling `*.local.yaml` overrides."""

    try:
        import yaml
    except ImportError as exc:
        raise RuntimeError("PyYAML is required to read storage config.") from exc

    def read_yaml(path: Path) -> dict[str, object]:
        if not path.exists():
            return {}
        with path.open("r", encoding="utf-8") as handle:
            payload = yaml.safe_load(handle) or {}
        if not isinstance(payload, dict):
            raise ValueError(f"Storage config must be a mapping: {path}")
        return payload

    config = read_yaml(config_path)
    local_path = config_path.with_name(f"{config_path.stem}.local{config_path.suffix}")
    return _deep_merge(config, read_yaml(local_path))


def resolve_storage_runtime_config(args: argparse.Namespace) -> tuple[str, Path]:
    """Resolve DB URL and storage root from CLI, env, and YAML config."""

    config = load_storage_config(args.storage_config)
    database_config = config.get("database", {})
    storage_config = config.get("storage", {})
    if not isinstance(database_config, dict):
        database_config = {}
    if not isinstance(storage_config, dict):
        storage_config = {}

    database_env = str(database_config.get("url_env") or "WOUNDCARE_DATABASE_URL")
    storage_env = str(storage_config.get("root_env") or "WOUNDCARE_STORAGE_ROOT")
    database_url = (
        args.database_url
        or os.environ.get(database_env)
        or str(database_config.get("url") or "")
    )
    storage_root_value = (
        str(args.storage_root) if args.storage_root is not None else ""
    ) or os.environ.get(storage_env) or str(storage_config.get("root") or ".")
    return database_url, Path(storage_root_value)


def resolve_model_runtime_config(config_path: Path) -> dict[str, object]:
    """Resolve model runtime config from YAML plus optional local overrides."""

    config = load_storage_config(config_path)
    llm_config = config.get("llm", {})
    return llm_config if isinstance(llm_config, dict) else {}


def resolve_auth_runtime_config(config_path: Path) -> dict[str, object]:
    """Resolve login settings from storage YAML plus optional local overrides."""

    config = load_storage_config(config_path)
    auth_config = config.get("auth", {})
    return auth_config if isinstance(auth_config, dict) else {}


class PromptStore:
    """File-backed prompt store keyed by image_id."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.prompts: dict[str, PromptBundle] = self._load()

    def _load(self) -> dict[str, PromptBundle]:
        if not self.path.exists():
            return {}
        with self.path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return {image_id: PromptBundle.from_dict(prompt) for image_id, prompt in payload.items()}

    def to_json_payload(self) -> dict[str, dict[str, object]]:
        return {
            image_id: {
                "bounding_box": prompt.bounding_box,
                "points": [asdict(point) for point in prompt.points],
            }
            for image_id, prompt in sorted(self.prompts.items())
        }

    def delete_prompt(self, image_id: str) -> None:
        self.prompts.pop(image_id, None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_json_payload()
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent, delete=False) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            temp_path = Path(handle.name)
        temp_path.replace(self.path)

    def save_prompt(self, image_id: str, prompt: PromptBundle) -> None:
        if prompt.has_prompts():
            self.prompts[image_id] = prompt
        else:
            self.prompts.pop(image_id, None)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = self.to_json_payload()
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=self.path.parent, delete=False) as handle:
            json.dump(payload, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
            temp_path = Path(handle.name)
        temp_path.replace(self.path)


class AnnotationServerState:
    """Shared server state for manifest images and prompt data."""

    def __init__(
        self,
        manifest_path: Path,
        prompts_path: Path,
        refined_output_dir: Path,
        sam2_output_dir: Path,
        sam2_metadata_dir: Path,
        sam2_results_json: Path,
        sam2_conda_env: str,
        sam2_checkpoint: Path | None,
        sam2_model_config: Path | None,
        sam2_device: str,
        import_output_dir: Path,
        quant_dir: Path | None = None,
        clinical_db: ClinicalDatabase | None = None,
        llm_config: dict[str, object] | None = None,
    ) -> None:
        self.manifest_path = manifest_path
        self.refined_output_dir = refined_output_dir
        self.sam2_output_dir = sam2_output_dir
        self.sam2_metadata_dir = sam2_metadata_dir
        self.sam2_results_json = sam2_results_json
        self.sam2_conda_env = sam2_conda_env
        self.sam2_checkpoint = sam2_checkpoint
        self.sam2_model_config = sam2_model_config
        self.sam2_device = sam2_device
        self.import_output_dir = import_output_dir
        self.quant_dir = quant_dir or (refined_output_dir.parent.parent / "quantification")
        self.clinical_db = clinical_db
        self.llm_config = llm_config or {}
        self.records = load_manifest(manifest_path)
        self.record_by_image_id = {record.image_id: record for record in self.records}
        self.prompt_store = PromptStore(prompts_path)
        self._initialize_clinical_db()

    def _initialize_clinical_db(self) -> None:
        if self.clinical_db is None:
            return
        try:
            self.clinical_db.initialize()
            self.clinical_db.sync_manifest_records(self.records)
            self._sync_existing_artifacts_to_db()
            LOGGER.info("Clinical database sync enabled.")
        except Exception as exc:
            LOGGER.warning("Clinical database sync disabled after initialization failure: %s", exc)
            self.clinical_db = None

    def _sync_clinical_db(self, description: str, callback) -> None:
        """Best-effort database sync that never blocks the file-backed workflow."""

        if self.clinical_db is None:
            return
        try:
            callback(self.clinical_db)
        except Exception as exc:
            LOGGER.warning("Clinical database sync failed for %s: %s", description, exc)

    def _sync_existing_artifacts_to_db(self) -> None:
        """Sync file-backed artifacts that are not fully represented in the manifest."""

        if self.clinical_db is None:
            return
        for image_id, prompt in self.prompt_store.prompts.items():
            self.clinical_db.save_prompt(image_id, prompt)
        for record in self.records:
            image_id = record.image_id
            web_mask = self.web_refined_mask_path(image_id)
            if web_mask.exists():
                polygon_path = self.web_refined_polygon_path(image_id)
                self.clinical_db.save_mask(
                    image_id,
                    "web_refined",
                    web_mask,
                    polygon_path=polygon_path if polygon_path.exists() else None,
                    created_by="web",
                )
            calibration = self.load_calibration(image_id)
            if calibration is not None:
                self.clinical_db.save_calibration(image_id, calibration)
            measurement = self.load_measurement(image_id)
            if measurement is not None:
                self.clinical_db.save_measurement(measurement)
            tissue_color = self.load_tissue_color_analysis(image_id)
            if tissue_color is not None:
                self.clinical_db.save_tissue_color_analysis(tissue_color)
        review_dir = self.quant_dir / "llm_report_reviews"
        if review_dir.exists():
            for review_path in sorted(review_dir.glob("*.json")):
                try:
                    with review_path.open("r", encoding="utf-8") as handle:
                        review = json.load(handle)
                    if isinstance(review, dict):
                        self.clinical_db.save_llm_report_review(review)
                except Exception as exc:  # noqa: BLE001 - one bad review should not disable DB sync.
                    LOGGER.warning("Skipping LLM review DB sync for %s: %s", review_path, exc)

    def _llm_review_status_by_wound(self) -> dict[tuple[str, str], dict[str, object]]:
        """Return latest saved AI report review status keyed by patient and wound."""

        review_dir = self.quant_dir / "llm_report_reviews"
        if not review_dir.exists():
            return {}

        latest: dict[tuple[str, str], tuple[tuple[str, float], dict[str, object]]] = {}
        for path in review_dir.glob("*.json"):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    review = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                LOGGER.warning("Skipping unreadable LLM report review %s: %s", path, exc)
                continue
            if not isinstance(review, dict):
                continue
            patient_id = str(review.get("patient_id") or "")
            wound_id = str(review.get("wound_id") or "")
            if not patient_id or not wound_id:
                continue
            sort_key = (str(review.get("created_at") or ""), path.stat().st_mtime)
            current = latest.get((patient_id, wound_id))
            if current is None or sort_key > current[0]:
                latest[(patient_id, wound_id)] = (sort_key, review)

        return {
            key: {
                "review_id": str(review.get("review_id") or ""),
                "created_at": str(review.get("created_at") or ""),
                "provider": str(review.get("provider") or ""),
                "model": str(review.get("model") or review.get("model_name") or ""),
                "status": str(review.get("status") or ""),
            }
            for key, (_, review) in latest.items()
        }

    def records_payload(self) -> list[dict[str, object]]:
        payloads = []
        llm_review_by_wound = self._llm_review_status_by_wound()
        for record in self.records:
            image_path = Path(record.image_path)
            is_imported = record.notes.startswith("imported_via") or self.import_output_dir in image_path.parents
            imported_at = ""
            imported_date = ""
            if is_imported and image_path.exists():
                timestamp = datetime.fromtimestamp(image_path.stat().st_mtime)
                imported_at = timestamp.isoformat(timespec="seconds")
                imported_date = timestamp.strftime("%Y-%m-%d")
            wound_match = re.search(r"wound_id=([^;]+)", record.notes or "")
            local_image_match = re.search(r"image_local_id=([^;]+)", record.notes or "")
            visit_date_match = re.search(r"visit_date=([^;]+)", record.notes or "")
            visit_seq_match = re.search(r"visit_sequence=([^;]+)", record.notes or "")
            wound_id = wound_match.group(1) if wound_match else ""
            llm_review = llm_review_by_wound.get((record.patient_id, wound_id))
            payloads.append({
                "image_id": record.image_id,
                "patient_id": record.patient_id,
                "visit_id": record.visit_id,
                "wound_id": wound_id,
                "image_local_id": local_image_match.group(1) if local_image_match else "",
                "visit_date": visit_date_match.group(1) if visit_date_match else "",
                "visit_sequence": visit_seq_match.group(1) if visit_seq_match else "",
                "image_path": record.image_path,
                "medsam2_mask_path": record.medsam2_mask_path,
                "sam2_mask_path": record.sam2_mask_path,
                "refined_mask_path": record.refined_mask_path,
                "web_refined_mask_path": str(self.web_refined_mask_path(record.image_id)),
                "web_refined_polygon_path": str(self.web_refined_polygon_path(record.image_id)),
                "sam2_polygon_path": str(self.polygon_path_for(record.image_id, "sam2", require_exists=False)),
                "has_medsam2_mask": bool(record.medsam2_mask_path and Path(record.medsam2_mask_path).exists()),
                "has_sam2_mask": bool(record.sam2_mask_path and Path(record.sam2_mask_path).exists()),
                "has_refined_mask": bool(record.refined_mask_path and Path(record.refined_mask_path).exists()),
                "has_web_refined_mask": self.web_refined_mask_path(record.image_id).exists(),
                "has_web_refined_polygon": self.web_refined_polygon_path(record.image_id).exists(),
                "has_sam2_polygon": self.polygon_path_for(record.image_id, "sam2", require_exists=False).exists(),
                "has_calibration": self._calibration_path(record.image_id).exists(),
                "has_measurement": self._measurement_path(record.image_id).exists(),
                "has_tissue_color_analysis": self._tissue_color_analysis_path(record.image_id).exists(),
                "has_llm_report_review": bool(llm_review),
                "llm_report_review": llm_review or {},
                "is_imported": is_imported,
                "can_delete": is_imported,
                "source_filename": image_path.name,
                "imported_at": imported_at,
                "imported_date": imported_date,
                "prompt": self.prompt_store.to_json_payload().get(record.image_id, {}),
            })
        return payloads

    def analysis_options(self) -> dict[str, object]:
        """Return patient and wound filters available for LLM analysis."""

        records = self.records_payload()
        patients = sorted({str(item.get("patient_id") or "") for item in records if item.get("patient_id")})
        wounds_by_patient: dict[str, list[str]] = {}
        for item in records:
            patient_id = str(item.get("patient_id") or "")
            wound_id = str(item.get("wound_id") or "")
            if not patient_id or not wound_id:
                continue
            wounds_by_patient.setdefault(patient_id, [])
            if wound_id not in wounds_by_patient[patient_id]:
                wounds_by_patient[patient_id].append(wound_id)
        for wound_ids in wounds_by_patient.values():
            wound_ids.sort()
        return {"patients": patients, "wounds_by_patient": wounds_by_patient}

    def wound_analysis_context(self, patient_id: str = "", wound_id: str = "") -> dict[str, object]:
        """Build a structured longitudinal context for a patient/wound pair."""

        records = self.records_payload()
        if not records:
            raise ValueError("No image records are available for analysis.")
        if not patient_id:
            patient_id = str(records[0].get("patient_id") or "")
        filtered = [item for item in records if str(item.get("patient_id") or "") == patient_id]
        if not filtered:
            raise ValueError(f"No records found for patient_id={patient_id}")
        if not wound_id:
            wound_id = str(filtered[0].get("wound_id") or "")
        if wound_id:
            filtered = [item for item in filtered if str(item.get("wound_id") or "") == wound_id]
        if not filtered:
            raise ValueError(f"No records found for patient_id={patient_id}, wound_id={wound_id}")

        timeline = []
        for item in sorted(filtered, key=self._analysis_sort_key):
            image_id = str(item["image_id"])
            measurement_payload = self.load_measurement(image_id)
            measurement = (measurement_payload or {}).get("measurement") if measurement_payload else None
            tissue_color_payload = self.load_tissue_color_analysis(image_id)
            tissue_color_analysis = (
                (tissue_color_payload or {}).get("analysis") if tissue_color_payload else None
            )
            has_web_refined_mask = bool(item.get("has_web_refined_mask"))
            has_refined_mask = bool(item.get("has_refined_mask"))
            image_query = urlencode({"image_id": image_id})
            refined_query = urlencode({"kind": "web_refined", "image_id": image_id})
            legacy_refined_query = urlencode({"kind": "refined", "image_id": image_id})
            refined_asset = {
                "kind": "web_refined",
                "label": "精修 mask",
                "url": f"/mask?{refined_query}",
                "available": has_web_refined_mask,
            }
            if not has_web_refined_mask and has_refined_mask:
                refined_asset = {
                    "kind": "refined",
                    "label": "历史精修",
                    "url": f"/mask?{legacy_refined_query}",
                    "available": True,
                }
            media = [
                {
                    "kind": "image",
                    "label": "原图",
                    "url": f"/image?{image_query}",
                    "available": True,
                },
                refined_asset,
            ]
            timeline.append({
                "image_id": image_id,
                "patient_id": item.get("patient_id"),
                "wound_id": item.get("wound_id"),
                "visit_id": item.get("visit_id"),
                "visit_date": item.get("visit_date"),
                "visit_sequence": item.get("visit_sequence"),
                "image_local_id": item.get("image_local_id"),
                "has_prompt": bool(item.get("prompt")),
                "has_sam2_mask": bool(item.get("has_sam2_mask")),
                "has_refined_mask": has_web_refined_mask or has_refined_mask,
                "has_calibration": bool(item.get("has_calibration")),
                "has_measurement": bool(item.get("has_measurement")),
                "has_tissue_color_analysis": bool(item.get("has_tissue_color_analysis")),
                "measurement": measurement,
                "tissue_color_analysis": tissue_color_analysis,
                "media": media,
            })
        measured = [item for item in timeline if item.get("measurement")]
        return {
            "patient_id": patient_id,
            "wound_id": wound_id,
            "image_count": len(timeline),
            "measurement_count": len(measured),
            "timeline": timeline,
            "latest": timeline[-1] if timeline else None,
        }

    def generate_wound_analysis(self, patient_id: str = "", wound_id: str = "") -> dict[str, object]:
        context = self.wound_analysis_context(patient_id, wound_id)
        result = generate_wound_analysis(context, self.llm_config)
        return {
            "context": context,
            **result,
        }

    def wound_analysis_prompt_preview(self, patient_id: str = "", wound_id: str = "") -> dict[str, object]:
        context = self.wound_analysis_context(patient_id, wound_id)
        return build_wound_analysis_request_preview(context, self.llm_config)

    def save_wound_analysis_review(self, payload: dict[str, object]) -> dict[str, object]:
        patient_id = str(payload.get("patient_id") or "")
        wound_id = str(payload.get("wound_id") or "")
        context = self.wound_analysis_context(patient_id, wound_id)
        prompt_preview = build_wound_analysis_request_preview(context, self.llm_config)
        original_result = payload.get("original_result")
        if not isinstance(original_result, dict):
            original_result = {}
        corrected_analysis = self._normalize_analysis_payload(payload.get("corrected_analysis"))
        review_id = str(payload.get("review_id") or f"llm-review-{uuid.uuid4().hex}")
        review = {
            "review_id": review_id,
            "created_at": datetime.now().isoformat(timespec="seconds"),
            "patient_id": context.get("patient_id"),
            "wound_id": context.get("wound_id"),
            "provider": original_result.get("provider") or prompt_preview.get("provider"),
            "model": original_result.get("model") or prompt_preview.get("model"),
            "status": original_result.get("status") or "manual_review",
            "generated_at": original_result.get("generated_at"),
            "original_analysis": self._normalize_analysis_payload(original_result.get("analysis")),
            "corrected_analysis": corrected_analysis,
            "context": context,
            "prompt_messages": prompt_preview.get("messages") or [],
            "output_schema": prompt_preview.get("output_schema") or {},
            "raw_text": original_result.get("raw_text") or "",
            "disclaimer": original_result.get("disclaimer") or "",
            "edited_by": str(payload.get("edited_by") or "clinical_reviewer"),
        }
        review_dir = self.quant_dir / "llm_report_reviews"
        review_dir.mkdir(parents=True, exist_ok=True)
        review_path = review_dir / f"{review_id}.json"
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=review_dir, delete=False) as fh:
            json.dump(review, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            temp_path = Path(fh.name)
        temp_path.replace(review_path)
        jsonl_path = self.quant_dir / "llm_report_reviews.jsonl"
        jsonl_path.parent.mkdir(parents=True, exist_ok=True)
        with jsonl_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(review, ensure_ascii=False))
            fh.write("\n")
        self._sync_clinical_db(
            f"llm report review {review_id}",
            lambda db: db.save_llm_report_review(review),
        )
        return {
            "status": "saved",
            "review_id": review_id,
            "path": str(review_path),
            "jsonl_path": str(jsonl_path),
            "saved_at": review["created_at"],
        }

    def latest_wound_analysis_review(self, patient_id: str = "", wound_id: str = "") -> dict[str, object]:
        context = self.wound_analysis_context(patient_id, wound_id)
        review_dir = self.quant_dir / "llm_report_reviews"
        if not review_dir.exists():
            return {"found": False, "context": context}

        patient = str(context.get("patient_id") or "")
        wound = str(context.get("wound_id") or "")
        matches: list[tuple[str, float, Path, dict[str, object]]] = []
        for path in review_dir.glob("*.json"):
            try:
                with path.open("r", encoding="utf-8") as handle:
                    review = json.load(handle)
            except (OSError, json.JSONDecodeError) as exc:
                LOGGER.warning("Skipping unreadable LLM report review %s: %s", path, exc)
                continue
            if str(review.get("patient_id") or "") != patient:
                continue
            if str(review.get("wound_id") or "") != wound:
                continue
            matches.append((str(review.get("created_at") or ""), path.stat().st_mtime, path, review))

        if not matches:
            return {"found": False, "context": context}

        _, _, path, review = max(matches, key=lambda item: (item[0], item[1]))
        original_analysis = self._normalize_analysis_payload(review.get("original_analysis"))
        corrected_analysis = self._normalize_analysis_payload(review.get("corrected_analysis"))
        return {
            "found": True,
            "review": {
                "context": context,
                "provider": review.get("provider") or "",
                "model": review.get("model") or "",
                "status": review.get("status") or "manual_review",
                "generated_at": review.get("generated_at"),
                "analysis": original_analysis,
                "original_analysis": original_analysis,
                "corrected_analysis": corrected_analysis,
                "raw_text": review.get("raw_text") or "",
                "disclaimer": review.get("disclaimer") or "本结果为 AI 辅助整理，不构成诊断或治疗医嘱，需由临床人员结合现场情况复核。",
                "review_id": review.get("review_id") or path.stem,
                "review_saved_at": review.get("created_at") or "",
                "review_path": str(path),
                "is_saved_review": True,
            },
        }

    @staticmethod
    def _normalize_analysis_payload(value: object) -> dict[str, object]:
        payload = value if isinstance(value, dict) else {}

        def list_value(key: str) -> list[str]:
            raw = payload.get(key)
            if isinstance(raw, list):
                return [str(item).strip() for item in raw if str(item).strip()]
            if isinstance(raw, str):
                return [line.strip() for line in raw.splitlines() if line.strip()]
            return []

        return {
            "summary": str(payload.get("summary") or "").strip(),
            "trend": str(payload.get("trend") or "").strip(),
            "risk_flags": list_value("risk_flags"),
            "care_suggestions": list_value("care_suggestions"),
            "follow_up_focus": list_value("follow_up_focus"),
        }

    @staticmethod
    def _analysis_sort_key(item: dict[str, object]) -> tuple[str, str, str]:
        visit_date = str(item.get("visit_date") or "")
        visit_id = str(item.get("visit_id") or "")
        visit_sequence = str(item.get("visit_sequence") or "")
        image_local_id = str(item.get("image_local_id") or item.get("image_id") or "")
        if not visit_date and re.match(r"^V\d{10}$", visit_id):
            visit_date = f"{visit_id[1:5]}-{visit_id[5:7]}-{visit_id[7:9]}"
            visit_sequence = visit_sequence or visit_id[9:11]
        return (visit_date or visit_id, visit_sequence, image_local_id)

    def image_path_for(self, image_id: str) -> Path:
        record = self.record_by_image_id.get(image_id)
        if record is None:
            raise KeyError(image_id)
        return Path(record.image_path)

    def mask_path_for(self, image_id: str, kind: str) -> Path:
        record = self.record_by_image_id.get(image_id)
        if record is None:
            raise KeyError(image_id)
        field_by_kind = {
            "sam2": record.sam2_mask_path,
            "medsam2": record.medsam2_mask_path,
            "refined": record.refined_mask_path,
            "web_refined": str(self.web_refined_mask_path(image_id)),
        }
        mask_path = field_by_kind.get(kind, "")
        if not mask_path:
            raise FileNotFoundError(f"No {kind} mask for {image_id}")
        path = Path(mask_path)
        if not path.exists():
            raise FileNotFoundError(f"No {kind} mask for {image_id}")
        return path

    def web_refined_mask_path(self, image_id: str) -> Path:
        return self.refined_output_dir / f"{image_id}.png"

    def web_refined_polygon_path(self, image_id: str) -> Path:
        return self.refined_output_dir / f"{image_id}.polygon.json"

    def _calibration_path(self, image_id: str) -> Path:
        return self.quant_dir / "calibrations" / f"{image_id}.json"

    def _measurement_path(self, image_id: str) -> Path:
        return self.quant_dir / "measurements" / f"{image_id}.json"

    def _tissue_color_analysis_path(self, image_id: str) -> Path:
        return self.quant_dir / "tissue_color_analysis" / f"{image_id}.json"

    def _tissue_color_overlay_path(self, image_id: str) -> Path:
        return self.quant_dir / "tissue_color_overlays" / f"{image_id}.png"

    def _tissue_color_label_path(self, image_id: str) -> Path:
        return self.quant_dir / "tissue_color_labels" / f"{image_id}.png"

    def _calibration_candidate_path(self, candidate_id: str) -> Path:
        safe_id = re.sub(r"[^A-Za-z0-9_.-]+", "_", candidate_id)
        return self.quant_dir / "calibration_candidates" / f"{safe_id}.json"

    def load_calibration(self, image_id: str) -> dict[str, object] | None:
        path = self._calibration_path(image_id)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def save_calibration(self, image_id: str, calibration: dict[str, object]) -> Path:
        if image_id not in self.record_by_image_id:
            raise KeyError(image_id)
        calibration = dict(calibration)
        if calibration.get("auto_candidate_id") and not calibration.get("method"):
            calibration["method"] = "semi_auto_dual_axis_l_ruler_from_auto_candidate"
        calibration["server_saved_at"] = datetime.now().isoformat(timespec="seconds")
        path = self._calibration_path(image_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as fh:
            json.dump(calibration, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            tmp = Path(fh.name)
        tmp.replace(path)
        self._sync_clinical_db(
            f"calibration {image_id}",
            lambda db: db.save_calibration(image_id, calibration),
        )
        return path

    def save_calibration_candidate(self, image_id: str, candidate: dict[str, object]) -> Path:
        if image_id not in self.record_by_image_id:
            raise KeyError(image_id)
        candidate = dict(candidate)
        candidate_id = str(candidate.get("candidate_id") or f"{image_id}-{uuid.uuid4().hex}")
        candidate["candidate_id"] = candidate_id
        candidate["image_id"] = image_id
        candidate["status"] = candidate.get("status") or "proposed"
        candidate["created_at"] = candidate.get("created_at") or datetime.now().isoformat(timespec="seconds")
        candidate["storage_image_uri"] = self.record_by_image_id[image_id].image_path
        path = self._calibration_candidate_path(candidate_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as fh:
            json.dump(candidate, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            tmp = Path(fh.name)
        tmp.replace(path)
        self._sync_clinical_db(
            f"calibration candidate {image_id}",
            lambda db: db.save_calibration_candidate(image_id, candidate),
        )
        return path

    def auto_detect_calibration(
        self,
        image_id: str,
        real_x_mm: float = 50.0,
        real_y_mm: float = 50.0,
    ) -> dict[str, object]:
        if image_id not in self.record_by_image_id:
            raise KeyError(image_id)
        from ..ruler_detection import detect_l_ruler_calibration

        calibration = detect_l_ruler_calibration(
            self.image_path_for(image_id),
            real_x_mm=real_x_mm,
            real_y_mm=real_y_mm,
        )
        calibration["candidate_id"] = f"{image_id}-{uuid.uuid4().hex}"
        calibration["auto_candidate_id"] = calibration["candidate_id"]
        calibration["detector_name"] = "l_ruler_projection"
        calibration["detector_version"] = "heuristic-v1"
        calibration["image_id"] = image_id
        self.save_calibration_candidate(image_id, calibration)
        return calibration

    def load_measurement(self, image_id: str) -> dict[str, object] | None:
        path = self._measurement_path(image_id)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def load_tissue_color_analysis(self, image_id: str) -> dict[str, object] | None:
        path = self._tissue_color_analysis_path(image_id)
        if not path.exists():
            return None
        with path.open("r", encoding="utf-8") as fh:
            return json.load(fh)

    def compute_and_save_measurement(self, image_id: str, mask_kind: str) -> dict[str, object]:
        try:
            import numpy as np
            from PIL import Image as PILImage
        except ImportError as exc:
            raise RuntimeError("numpy and Pillow are required for measurement.") from exc
        from ..quantification import compute_measurements

        calibration = self.load_calibration(image_id)
        if calibration is None:
            raise ValueError(f"No calibration for {image_id}. Please calibrate first.")

        mask_path = self.mask_path_for(image_id, mask_kind)
        mask_img = PILImage.open(mask_path).convert("L")
        mask_array = np.array(mask_img) > 127

        measurements = compute_measurements(
            mask_array,
            float(calibration["scale_x_mm_per_pixel"]),
            float(calibration["scale_y_mm_per_pixel"]),
        )
        result: dict[str, object] = {
            "image_id": image_id,
            "mask_kind": mask_kind,
            "mask_path": str(mask_path),
            "measurement": measurements,
            "calibration": calibration,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        path = self._measurement_path(image_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            tmp = Path(fh.name)
        tmp.replace(path)
        self._append_measurement_csv(result)
        self._sync_clinical_db(
            f"measurement {image_id}",
            lambda db: db.save_measurement(result),
        )
        return result

    def compute_and_save_tissue_color_analysis(self, image_id: str, mask_kind: str) -> dict[str, object]:
        try:
            import numpy as np
            from PIL import Image as PILImage
        except ImportError as exc:
            raise RuntimeError("numpy and Pillow are required for tissue color analysis.") from exc
        from ..color_analysis import (
            analyze_wound_color_regions,
            build_color_overlay,
            classify_wound_color_masks,
            region_masks_to_label_array,
        )

        if image_id not in self.record_by_image_id:
            raise KeyError(image_id)
        calibration = self.load_calibration(image_id)
        if calibration is None:
            raise ValueError(f"No calibration for {image_id}. Please calibrate first.")

        image_path = self.image_path_for(image_id)
        mask_path = self.mask_path_for(image_id, mask_kind)
        image_img = PILImage.open(image_path).convert("RGB")
        mask_img = PILImage.open(mask_path).convert("L")
        if mask_img.size != image_img.size:
            mask_img = mask_img.resize(image_img.size, resample=PILImage.Resampling.NEAREST)

        image_array = np.array(image_img)
        mask_array = np.array(mask_img) > 127
        analysis = analyze_wound_color_regions(
            image_array,
            mask_array,
            float(calibration["scale_x_mm_per_pixel"]),
            float(calibration["scale_y_mm_per_pixel"]),
        )
        region_masks = classify_wound_color_masks(image_array, mask_array)
        label_array = region_masks_to_label_array(region_masks, mask_array)
        label_path = self._tissue_color_label_path(image_id)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        PILImage.fromarray(label_array, mode="L").save(label_path)

        overlay_array = build_color_overlay(mask_array.shape, region_masks)
        overlay_path = self._tissue_color_overlay_path(image_id)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        PILImage.fromarray(overlay_array, mode="RGBA").save(overlay_path)

        result: dict[str, object] = {
            "image_id": image_id,
            "mask_kind": mask_kind,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "label_path": str(label_path),
            "overlay_path": str(overlay_path),
            "source": "auto",
            "analysis": analysis,
            "calibration": calibration,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "note": (
                "RYB color labels are image-derived auxiliary regions inside the wound mask. "
                "They support wound-bed documentation and longitudinal comparison, but are not clinical diagnoses."
            ),
        }
        path = self._tissue_color_analysis_path(image_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            tmp = Path(fh.name)
        tmp.replace(path)
        self._sync_clinical_db(
            f"tissue color analysis {image_id}",
            lambda db: db.save_tissue_color_analysis(result),
        )
        return result

    def save_tissue_color_refinement(
        self,
        image_id: str,
        mask_kind: str,
        label_png: str,
    ) -> dict[str, object]:
        try:
            import numpy as np
            from PIL import Image as PILImage
        except ImportError as exc:
            raise RuntimeError("numpy and Pillow are required for tissue color refinement.") from exc
        from ..color_analysis import (
            analyze_wound_color_label_mask,
            build_color_overlay,
            label_array_to_region_masks,
        )

        if image_id not in self.record_by_image_id:
            raise KeyError(image_id)
        if "," not in label_png:
            raise ValueError("Expected a data URL containing base64 PNG content.")
        calibration = self.load_calibration(image_id)
        if calibration is None:
            raise ValueError(f"No calibration for {image_id}. Please calibrate first.")

        previous = self.load_tissue_color_analysis(image_id)
        image_path = self.image_path_for(image_id)
        mask_path = self.mask_path_for(image_id, mask_kind)
        image_img = PILImage.open(image_path).convert("RGB")
        mask_img = PILImage.open(mask_path).convert("L")
        if mask_img.size != image_img.size:
            mask_img = mask_img.resize(image_img.size, resample=PILImage.Resampling.NEAREST)

        _, encoded = label_png.split(",", 1)
        label_bytes = base64.b64decode(encoded)
        with tempfile.NamedTemporaryFile("wb", delete=False) as handle:
            handle.write(label_bytes)
            temp_label_input = Path(handle.name)
        try:
            label_img = PILImage.open(temp_label_input).convert("L")
            if label_img.size != image_img.size:
                label_img = label_img.resize(image_img.size, resample=PILImage.Resampling.NEAREST)
            mask_array = np.array(mask_img) > 127
            label_array = np.array(label_img, dtype=np.uint8)
            label_array[~mask_array] = 0
            label_array[mask_array & ~np.isin(label_array, [1, 2, 3, 4])] = 4
        finally:
            temp_label_input.unlink(missing_ok=True)

        analysis = analyze_wound_color_label_mask(
            label_array,
            mask_array,
            float(calibration["scale_x_mm_per_pixel"]),
            float(calibration["scale_y_mm_per_pixel"]),
        )
        region_masks = label_array_to_region_masks(label_array, mask_array)

        label_path = self._tissue_color_label_path(image_id)
        label_path.parent.mkdir(parents=True, exist_ok=True)
        PILImage.fromarray(label_array, mode="L").save(label_path)

        overlay_array = build_color_overlay(mask_array.shape, region_masks)
        overlay_path = self._tissue_color_overlay_path(image_id)
        overlay_path.parent.mkdir(parents=True, exist_ok=True)
        PILImage.fromarray(overlay_array, mode="RGBA").save(overlay_path)

        result: dict[str, object] = {
            "image_id": image_id,
            "mask_kind": mask_kind,
            "image_path": str(image_path),
            "mask_path": str(mask_path),
            "label_path": str(label_path),
            "overlay_path": str(overlay_path),
            "source": "manual_refined",
            "analysis": analysis,
            "calibration": calibration,
            "previous_analysis": previous.get("analysis") if isinstance(previous, dict) else None,
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "note": (
                "RYB color labels were manually refined by a human reviewer inside the wound mask. "
                "They are auxiliary documentation/training data and are not clinical diagnoses."
            ),
        }
        path = self._tissue_color_analysis_path(image_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False) as fh:
            json.dump(result, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
            tmp = Path(fh.name)
        tmp.replace(path)
        self._sync_clinical_db(
            f"tissue color refinement {image_id}",
            lambda db: db.save_tissue_color_analysis(result),
        )
        return result

    def _append_measurement_csv(self, result: dict[str, object]) -> None:
        csv_path = self.quant_dir / "measurements_summary.csv"
        csv_path.parent.mkdir(parents=True, exist_ok=True)
        write_header = not csv_path.exists()
        m = result["measurement"]
        c = result["calibration"]
        with csv_path.open("a", encoding="utf-8", newline="") as fh:
            writer = csv.DictWriter(fh, fieldnames=[
                "image_id", "timestamp", "mask_kind",
                "area_cm2", "perimeter_cm", "max_length_cm", "max_width_cm",
                "scale_x_mm_per_pixel", "scale_y_mm_per_pixel",
            ])
            if write_header:
                writer.writeheader()
            writer.writerow({
                "image_id": result["image_id"],
                "timestamp": result["timestamp"],
                "mask_kind": result["mask_kind"],
                "area_cm2": m["area_cm2"],
                "perimeter_cm": m["perimeter_cm"],
                "max_length_cm": m["max_length_cm"],
                "max_width_cm": m["max_width_cm"],
                "scale_x_mm_per_pixel": c["scale_x_mm_per_pixel"],
                "scale_y_mm_per_pixel": c["scale_y_mm_per_pixel"],
            })

    def polygon_path_for(self, image_id: str, kind: str, *, require_exists: bool = True) -> Path:
        if kind == "web_refined":
            path = self.web_refined_polygon_path(image_id)
        else:
            try:
                mask_path = self.mask_path_for(image_id, kind)
            except FileNotFoundError:
                path = self.refined_output_dir / f".missing_{image_id}_{kind}.polygon.json"
                if require_exists:
                    raise
                return path
            path = mask_path.with_suffix(".polygon.json")
        if require_exists and not path.exists():
            raise FileNotFoundError(f"No {kind} polygon for {image_id}")
        return path

    def save_web_refined_mask(
        self,
        image_id: str,
        data_url: str,
        polygon_payload: dict[str, object] | None = None,
    ) -> tuple[Path, Path | None]:
        if image_id not in self.record_by_image_id:
            raise KeyError(image_id)
        if "," not in data_url:
            raise ValueError("Expected a data URL containing base64 PNG content.")
        _, encoded = data_url.split(",", 1)
        mask_bytes = base64.b64decode(encoded)
        destination = self.web_refined_mask_path(image_id)
        destination.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile("wb", dir=destination.parent, delete=False) as handle:
            handle.write(mask_bytes)
            temp_path = Path(handle.name)
        temp_path.replace(destination)
        polygon_path = None
        if polygon_payload is not None:
            polygon_path = self.web_refined_polygon_path(image_id)
            save_polygon_json(polygon_payload, polygon_path)
        self._sync_clinical_db(
            f"web refined mask {image_id}",
            lambda db: db.save_mask(
                image_id,
                "web_refined",
                destination,
                polygon_path=polygon_path,
                created_by="web",
            ),
        )
        return destination, polygon_path

    def sam2_runtime_payload(self) -> dict[str, object]:
        checkpoint_ready = bool(self.sam2_checkpoint and self.sam2_checkpoint.exists())
        return {
            "enabled": checkpoint_ready,
            "conda_env": self.sam2_conda_env,
            "checkpoint_path": str(self.sam2_checkpoint) if self.sam2_checkpoint else "",
            "checkpoint_exists": checkpoint_ready,
            "model_config_path": str(self.sam2_model_config) if self.sam2_model_config else "",
            "device": self.sam2_device,
            "output_dir": str(self.sam2_output_dir),
            "metadata_dir": str(self.sam2_metadata_dir),
            "results_json": str(self.sam2_results_json),
        }

    def run_sam2_for_image(self, image_id: str) -> dict[str, object]:
        record = self.record_by_image_id.get(image_id)
        if record is None:
            raise KeyError(image_id)
        if self.sam2_checkpoint is None or not self.sam2_checkpoint.exists():
            raise FileNotFoundError(
                "SAM2 checkpoint is not configured. Start the web server with --sam2-checkpoint or set SAM2_CHECKPOINT."
            )

        root = Path(__file__).resolve().parents[3]
        runner_script = root / "scripts" / "perception" / "segmentation" / "run_sam2.sh"
        self.sam2_output_dir.mkdir(parents=True, exist_ok=True)
        self.sam2_metadata_dir.mkdir(parents=True, exist_ok=True)
        self.sam2_results_json.parent.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="wound_sam2_one_") as temp_dir_text:
            temp_dir = Path(temp_dir_text)
            input_manifest = temp_dir / "input_manifest.csv"
            output_manifest = temp_dir / "output_manifest.csv"
            save_manifest([record], input_manifest)
            command = [
                str(runner_script),
                "--manifest",
                str(input_manifest),
                "--output-manifest",
                str(output_manifest),
                "--output-dir",
                str(self.sam2_output_dir),
                "--metadata-dir",
                str(self.sam2_metadata_dir),
                "--results-json",
                str(self.sam2_results_json),
                "--prompts-json",
                str(self.prompt_store.path),
                "--device",
                self.sam2_device,
                "--checkpoint",
                str(self.sam2_checkpoint),
                "--overwrite",
            ]
            if self.sam2_model_config is not None:
                command.extend(["--model-config", str(self.sam2_model_config)])
            env = os.environ.copy()
            if self.sam2_conda_env:
                env["SAM2_CONDA_ENV"] = self.sam2_conda_env
            LOGGER.info("Running SAM2 for %s with command: %s", image_id, " ".join(command))
            completed = subprocess.run(
                command,
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if completed.returncode != 0:
                raise RuntimeError(
                    "SAM2 preannotation failed.\n"
                    f"stdout:\n{completed.stdout[-4000:]}\n"
                    f"stderr:\n{completed.stderr[-4000:]}"
                )
            updated_records = load_manifest(output_manifest)

        if not updated_records:
            raise RuntimeError("SAM2 did not write an output manifest row.")
        updated_record = updated_records[0]
        for index, existing in enumerate(self.records):
            if existing.image_id == image_id:
                self.records[index] = replace(existing, sam2_mask_path=updated_record.sam2_mask_path)
                break
        self.record_by_image_id = {item.image_id: item for item in self.records}
        save_manifest(self.records, self.manifest_path)
        if updated_record.sam2_mask_path:
            self._sync_clinical_db(
                f"sam2 mask {image_id}",
                lambda db: db.save_mask(
                    image_id,
                    "sam2",
                    Path(updated_record.sam2_mask_path),
                    polygon_path=Path(updated_record.sam2_mask_path).with_suffix(".polygon.json"),
                    model_name="SAM2",
                    model_checkpoint=self.sam2_checkpoint,
                    created_by="sam2",
                ),
            )
        return {
            "status": "completed",
            "image_id": image_id,
            "sam2_mask_path": updated_record.sam2_mask_path,
            "sam2_polygon_path": str(Path(updated_record.sam2_mask_path).with_suffix(".polygon.json")) if updated_record.sam2_mask_path else "",
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
            "record": self.records_payload()[[item.image_id for item in self.records].index(image_id)],
        }

    def _sanitize_image_id(self, value: str) -> str:
        normalized = re.sub(r"[^A-Za-z0-9._-]+", "-", value.strip())
        normalized = normalized.strip(".-_")
        return normalized or "imported-image"

    def _unique_image_id(self, base: str) -> str:
        candidate = base
        counter = 2
        while candidate in self.record_by_image_id:
            candidate = f"{base}-{counter}"
            counter += 1
        return candidate

    def _parse_managed_image_filename(self, filename: str) -> dict[str, str]:
        path = Path(filename)
        suffix = path.suffix.lower()
        if suffix not in IMAGE_SUFFIXES:
            raise ValueError(f"不支持的图片格式：{filename}")
        match = MANAGED_IMAGE_NAME_RE.match(path.stem)
        if not match:
            raise ValueError(
                "图片命名不符合规范："
                f"{filename}。应为 patient_id_wound_id_visit_id_image_id，例如 "
                "P0001_W01_V2026040201_I01.jpg"
            )
        parsed = match.groupdict()
        parsed["filename"] = path.name
        parsed["suffix"] = suffix
        parsed["record_image_id"] = path.stem
        raw_date = parsed["visit_date"]
        parsed["visit_date_iso"] = f"{raw_date[:4]}-{raw_date[4:6]}-{raw_date[6:]}"
        return parsed

    async def import_images(self, files: list[UploadFile]) -> dict[str, object]:
        if not files:
            raise ValueError("没有收到任何图片文件。")
        self.import_output_dir.mkdir(parents=True, exist_ok=True)
        existing_filenames = {Path(record.image_path).name.lower() for record in self.records}
        batch_filenames: set[str] = set()
        imported: list[SegmentationManifestRecord] = []
        for upload in files:
            incoming_name = Path(upload.filename or "image").name
            parsed = self._parse_managed_image_filename(incoming_name)
            lower_name = incoming_name.lower()
            if lower_name in existing_filenames or lower_name in batch_filenames:
                raise ValueError(f"检测到重复文件名，已禁止导入：{incoming_name}")
            batch_filenames.add(lower_name)
            image_id = parsed["record_image_id"]
            if image_id in self.record_by_image_id:
                raise ValueError(f"检测到重复 image_id，已禁止导入：{image_id}")
            destination = self.import_output_dir / incoming_name
            with tempfile.NamedTemporaryFile("wb", dir=destination.parent, delete=False) as handle:
                while True:
                    chunk = await upload.read(1024 * 1024)
                    if not chunk:
                        break
                    handle.write(chunk)
                temp_path = Path(handle.name)
            temp_path.replace(destination)
            await upload.close()
            notes = (
                "imported_via_data_manager;"
                f"wound_id={parsed['wound_id']};"
                f"image_local_id={parsed['image_local_id']};"
                f"visit_date={parsed['visit_date_iso']};"
                f"visit_sequence={parsed['visit_sequence']};"
                f"source_filename={incoming_name}"
            )
            record = SegmentationManifestRecord(
                patient_id=parsed["patient_id"],
                visit_id=parsed["visit_id"],
                image_id=image_id,
                image_path=str(destination),
                notes=notes,
            )
            self.records.append(record)
            self.record_by_image_id[image_id] = record
            imported.append(record)
            self._sync_clinical_db(
                f"imported image {image_id}",
                lambda db, imported_record=record: db.upsert_imported_record(imported_record),
            )
        save_manifest(self.records, self.manifest_path)
        return {
            "status": "imported",
            "count": len(imported),
            "records": self.records_payload()[-len(imported):],
            "import_output_dir": str(self.import_output_dir),
        }


    def delete_imported_image(self, image_id: str) -> dict[str, object]:
        record = self.record_by_image_id.get(image_id)
        if record is None:
            raise KeyError(image_id)
        if not record.notes.startswith("imported_via"):
            raise ValueError("当前图片不是通过 Web 导入的，禁止删除。")

        cleanup_paths = {
            Path(record.image_path),
            self.web_refined_mask_path(image_id),
            self.web_refined_polygon_path(image_id),
        }
        if record.sam2_mask_path:
            cleanup_paths.add(Path(record.sam2_mask_path))
            cleanup_paths.add(Path(record.sam2_mask_path).with_suffix('.polygon.json'))
        if record.medsam2_mask_path:
            cleanup_paths.add(Path(record.medsam2_mask_path))
            cleanup_paths.add(Path(record.medsam2_mask_path).with_suffix('.polygon.json'))
        if record.refined_mask_path:
            cleanup_paths.add(Path(record.refined_mask_path))
            cleanup_paths.add(Path(record.refined_mask_path).with_suffix('.polygon.json'))

        self.records = [item for item in self.records if item.image_id != image_id]
        self.record_by_image_id = {item.image_id: item for item in self.records}
        self.prompt_store.delete_prompt(image_id)
        self._sync_clinical_db(f"delete image {image_id}", lambda db: db.delete_image(image_id))
        save_manifest(self.records, self.manifest_path)

        for path in cleanup_paths:
            try:
                if path.exists() and path.is_file():
                    path.unlink()
            except OSError:
                LOGGER.warning("Failed to remove %s while deleting imported image %s", path, image_id)

        return {"status": "deleted", "image_id": image_id}


def _raise_bad_request(exc: Exception) -> None:
    if isinstance(exc, SimulationConflict):
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    if isinstance(exc, ValueError):
        LOGGER.warning("Annotation web request rejected: %s", exc)
    else:
        LOGGER.exception("Annotation web request failed")
    raise HTTPException(status_code=400, detail=str(exc)) from exc


def create_app(state: AnnotationServerState) -> FastAPI:
    app = FastAPI(title="Wound Prompt Annotator", version="2.0.0")
    app.state.annotation_state = state
    interview_project_root = Path(
        os.environ.get("WOUNDCARE_INTERVIEW_PROJECT_ROOT") or Path(__file__).resolve().parents[3]
    ).expanduser().resolve()
    app.state.interview_workflow = InterviewWorkflowService(
        project_root=interview_project_root,
        llm_config=state.llm_config,
        reviewer=AUTH_USERNAME,
    )
    app.mount("/static", StaticFiles(directory=WEBAPP_DIR), name="static")

    @app.middleware("http")
    async def require_login(request: Request, call_next):
        path = request.url.path
        if _is_public_path(path) or _is_authenticated(request):
            response = await call_next(request)
            response.headers.setdefault("Content-Security-Policy", OFFLINE_CONTENT_SECURITY_POLICY)
            if path.startswith("/api/interviews/"):
                response.headers.setdefault("Cache-Control", "no-store, max-age=0")
                response.headers.setdefault("Pragma", "no-cache")
                response.headers.setdefault("X-Robots-Tag", "noindex, nofollow")
            return response
        if _wants_json(request):
            response = JSONResponse({"detail": "Authentication required."}, status_code=401)
            response.headers.setdefault("Content-Security-Policy", OFFLINE_CONTENT_SECURITY_POLICY)
            return response
        next_url = str(request.url.path)
        if request.url.query:
            next_url = f"{next_url}?{request.url.query}"
        response = RedirectResponse(url=f"/login?{urlencode({'next': next_url})}", status_code=303)
        response.headers.setdefault("Content-Security-Policy", OFFLINE_CONTENT_SECURITY_POLICY)
        return response

    @app.get("/login")
    def login_page() -> FileResponse:
        return FileResponse(WEBAPP_DIR / "login.html")

    @app.post("/api/login")
    async def login(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
        except json.JSONDecodeError:
            payload = {}
        username = str(payload.get("username") or "")
        password = str(payload.get("password") or "")
        if not (
            secrets.compare_digest(username, AUTH_USERNAME)
            and secrets.compare_digest(password, AUTH_PASSWORD)
        ):
            return JSONResponse({"detail": "账号或密码错误。"}, status_code=401)
        response = JSONResponse({"status": "ok", "username": AUTH_USERNAME})
        response.set_cookie(
            AUTH_COOKIE_NAME,
            _make_auth_cookie(AUTH_USERNAME),
            max_age=AUTH_SESSION_SECONDS,
            httponly=True,
            samesite="lax",
        )
        return response

    @app.post("/api/logout")
    def logout() -> JSONResponse:
        response = JSONResponse({"status": "logged_out"})
        response.delete_cookie(AUTH_COOKIE_NAME)
        return response

    @app.get("/")
    def home() -> FileResponse:
        return FileResponse(WEBAPP_DIR / "index.html")

    @app.get("/segmentation")
    def segmentation_page() -> FileResponse:
        return FileResponse(WEBAPP_DIR / "segmentation.html")

    @app.get("/data")
    def data_page() -> FileResponse:
        return FileResponse(WEBAPP_DIR / "data.html")

    @app.get("/quantification")
    def quantification_page() -> FileResponse:
        return FileResponse(WEBAPP_DIR / "quantification.html")

    @app.get("/analysis")
    def analysis_page() -> FileResponse:
        return FileResponse(WEBAPP_DIR / "analysis.html")

    @app.get("/interviews")
    def interviews_page() -> FileResponse:
        return FileResponse(WEBAPP_DIR / "interviews.html")

    @app.get("/interviews/sop-preview")
    def interview_sop_preview_page() -> FileResponse:
        return FileResponse(WEBAPP_DIR / "interview-sop-preview.html")

    @app.get("/api/interviews/batches")
    def list_interview_batches() -> JSONResponse:
        return JSONResponse({"batches": app.state.interview_workflow.list_batches()})

    @app.post("/api/interviews/upload")
    async def upload_interview_audio(
        files: list[UploadFile] = File(...),
        batch_id: str = Form(""),
        mode: str = Form("create"),
    ) -> JSONResponse:
        service: InterviewWorkflowService = app.state.interview_workflow
        if not files or len(files) > MAX_AUDIO_FILES:
            raise HTTPException(status_code=400, detail=f"每次需上传 1 至 {MAX_AUDIO_FILES} 个音频文件。")
        selected_batch = batch_id.strip()
        if mode == "create":
            selected_batch = selected_batch or service.generate_batch_id()
        elif mode != "append" or not selected_batch:
            raise HTTPException(status_code=400, detail="请选择上传方式及目标批次。")
        configured_temp_root = os.environ.get("WOUNDCARE_INTERVIEW_UPLOAD_TMP")
        temp_root = Path(configured_temp_root or tempfile.gettempdir())
        try:
            temp_root.mkdir(parents=True, exist_ok=True, mode=0o700)
            if configured_temp_root:
                os.chmod(temp_root, 0o700)
            staging = Path(tempfile.mkdtemp(prefix="woundcare-interview-upload-", dir=temp_root))
            os.chmod(staging, 0o700)
            total = 0
            try:
                for index, upload in enumerate(files, 1):
                    suffix = Path(upload.filename or "").suffix.lower()
                    if suffix not in SUPPORTED_AUDIO:
                        raise HTTPException(status_code=400, detail="音频格式仅支持 WAV、MP3、M4A、FLAC、AAC、OGG、OPUS。")
                    destination = staging / f"upload_{index:03d}{suffix}"
                    size = 0
                    with destination.open("wb") as handle:
                        os.chmod(destination, 0o600)
                        while True:
                            chunk = await upload.read(1024 * 1024)
                            if not chunk:
                                break
                            size += len(chunk)
                            total += len(chunk)
                            if size > MAX_SINGLE_AUDIO_BYTES or total > MAX_AUDIO_BYTES:
                                raise HTTPException(status_code=413, detail="音频文件超过当前上传容量限制。")
                            handle.write(chunk)
                    if size == 0:
                        raise HTTPException(status_code=400, detail="不能上传空音频文件。")
                register = service.append_batch if mode == "append" else service.create_batch
                result = await run_in_threadpool(register, selected_batch, staging, len(files))
                return JSONResponse(result, status_code=201)
            finally:
                shutil.rmtree(staging, ignore_errors=True)
        except HTTPException:
            raise
        except Exception as exc:
            _raise_bad_request(exc)
        finally:
            for upload in files:
                await upload.close()

    @app.get("/api/interviews/batches/{batch_id}")
    def get_interview_batch(batch_id: str) -> JSONResponse:
        try:
            return JSONResponse(app.state.interview_workflow.get_batch(batch_id))
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/transcribe")
    async def transcribe_interview_batch(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            job = await run_in_threadpool(
                app.state.interview_workflow.start_transcription,
                batch_id, bool(payload.get("authorization_confirmed")),
                expected_file_count=payload.get("expected_file_count"),
            )
            return JSONResponse({"job": job}, status_code=202)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/api/interviews/jobs/{job_id}")
    def get_interview_job(job_id: str) -> JSONResponse:
        if not re.fullmatch(r"[a-f0-9]{32}", job_id):
            raise HTTPException(status_code=404, detail="任务不存在。")
        for batch in app.state.interview_workflow.list_batches():
            job = batch.get("job")
            if job and job.get("job_id") == job_id:
                return JSONResponse({"job": job})
        raise HTTPException(status_code=404, detail="任务不存在。")

    @app.get("/api/interviews/batches/{batch_id}/transcripts/{demo_id}")
    def get_interview_transcript(batch_id: str, demo_id: str) -> JSONResponse:
        try:
            return JSONResponse(app.state.interview_workflow.get_transcript(batch_id, demo_id))
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/api/interviews/batches/{batch_id}/audio/{demo_id}")
    def get_interview_audio(batch_id: str, demo_id: str) -> FileResponse:
        try:
            path = app.state.interview_workflow.audio_path(batch_id, demo_id)
            return FileResponse(path, headers={"Cache-Control": "no-store, max-age=0", "X-Robots-Tag": "noindex, nofollow"})
        except Exception as exc:
            _raise_bad_request(exc)

    @app.put("/api/interviews/batches/{batch_id}/transcripts/{demo_id}")
    async def save_interview_transcript(batch_id: str, demo_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            revision = payload.get("expected_revision")
            if not isinstance(revision, str) or not revision:
                raise SimulationConflict("缺少转写稿版本，请重新加载当前样本后保存。")
            result = await run_in_threadpool(
                app.state.interview_workflow.save_transcript,
                batch_id, demo_id, payload.get("segments"), payload.get("approve") is True,
                expected_revision=revision,
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/transcripts/{demo_id}/encounter-suggestions")
    async def suggest_interview_encounters(batch_id: str, demo_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            revision = payload.get("expected_revision") if isinstance(payload, dict) else None
            if not isinstance(revision, str) or not revision:
                raise SimulationConflict("缺少校对稿版本，请重新加载当前样本。")
            result = await run_in_threadpool(
                app.state.interview_workflow.suggest_transcript_encounters, batch_id, demo_id, revision,
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/redact")
    def redact_interview_batch(batch_id: str) -> JSONResponse:
        try:
            return JSONResponse({"job": app.state.interview_workflow.start_redaction(batch_id)}, status_code=202)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/api/interviews/batches/{batch_id}/redaction/{demo_id}")
    def get_interview_redaction(batch_id: str, demo_id: str) -> JSONResponse:
        try:
            return JSONResponse(app.state.interview_workflow.get_redaction_comparison(batch_id, demo_id))
        except Exception as exc:
            _raise_bad_request(exc)

    @app.put("/api/interviews/batches/{batch_id}/redaction/{demo_id}")
    async def save_interview_redaction(batch_id: str, demo_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = await run_in_threadpool(
                app.state.interview_workflow.save_redaction_review,
                batch_id, demo_id, payload.get("segments"), payload.get("approve") is True,
                expected_revision=payload.get("expected_revision"),
                revise_approved=payload.get("revise_approved") is True,
                revision_reason=payload.get("revision_reason", ""),
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/build-sop")
    async def build_interview_sop(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json() if await request.body() else {}
            job = await run_in_threadpool(
                app.state.interview_workflow.start_sop_build, batch_id, rebuild=payload.get("rebuild") is True,
                include_pending_observations=payload.get("include_pending_observations") is True,
            )
            return JSONResponse({"job": job}, status_code=202)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/api/interviews/batches/{batch_id}/observations")
    def get_interview_observations(batch_id: str) -> JSONResponse:
        try:
            return JSONResponse(app.state.interview_workflow.get_observations(batch_id))
        except Exception as exc:
            _raise_bad_request(exc)

    @app.put("/api/interviews/batches/{batch_id}/observations")
    async def save_interview_observations(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = await run_in_threadpool(
                app.state.interview_workflow.save_observation_reviews,
                batch_id, payload.get("items"), payload.get("expected_revision"), payload.get("source_revision"),
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/extract-observations")
    def extract_interview_observations(batch_id: str) -> JSONResponse:
        try:
            job = app.state.interview_workflow.start_observation_extract(batch_id)
            return JSONResponse({"job": job}, status_code=202)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/api/interviews/batches/{batch_id}/sop/preview")
    def get_interview_sop_preview(batch_id: str) -> JSONResponse:
        try:
            preview = app.state.interview_workflow.get_sop_preview(batch_id)
        except Exception as exc:
            _raise_bad_request(exc)
        if preview is None:
            raise HTTPException(status_code=404, detail="当前批次暂无已上传的 SOP 预览。")
        return JSONResponse(preview)

    @app.get("/api/interviews/batches/{batch_id}/sop")
    def get_interview_sop(batch_id: str, archive_id: str | None = None) -> JSONResponse:
        try:
            return JSONResponse(app.state.interview_workflow.get_sop(batch_id, archive_id=archive_id))
        except Exception as exc:
            _raise_bad_request(exc)

    @app.put("/api/interviews/batches/{batch_id}/sop/reviews")
    async def save_interview_sop_reviews(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            revision = payload.get("expected_revision")
            if not isinstance(revision, str) or not revision:
                raise SimulationConflict("缺少 SOP 评审版本，请重新加载评审后保存。")
            result = await run_in_threadpool(
                app.state.interview_workflow.save_sop_reviews,
                batch_id, payload.get("nodes"), expected_revision=revision,
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/api/interviews/batches/{batch_id}/simulations")
    def list_interview_simulations(batch_id: str) -> JSONResponse:
        try:
            return JSONResponse(app.state.interview_workflow.list_simulations(batch_id))
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/api/interviews/batches/{batch_id}/sop/topology")
    def get_interview_topology(batch_id: str) -> JSONResponse:
        try:
            return JSONResponse(app.state.interview_workflow.get_topology(batch_id))
        except Exception as exc:
            _raise_bad_request(exc)

    @app.put("/api/interviews/batches/{batch_id}/sop/topology")
    async def save_interview_topology(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = await run_in_threadpool(
                app.state.interview_workflow.save_topology,
                batch_id, payload.get("topology"), payload.get("expected_revision"), payload.get("action"),
                suggestion_id=payload.get("suggestion_id"),
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/sop/topology/suggest")
    async def suggest_interview_topology(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = await run_in_threadpool(
                app.state.interview_workflow.suggest_topology, batch_id, payload.get("expected_revision"),
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/sop/topology/build")
    async def build_interview_topology(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = await run_in_threadpool(
                app.state.interview_workflow.build_topology, batch_id, payload.get("expected_revision"),
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/sop/topology/preview-baseline")
    async def preview_interview_topology_baseline(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = await run_in_threadpool(
                app.state.interview_workflow.preview_topology_baseline, batch_id, payload.get("expected_revision"),
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/simulations")
    async def start_interview_simulation(batch_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json() if await request.body() else {}
            session = await run_in_threadpool(
                app.state.interview_workflow.start_simulation, batch_id, payload.get("routing_mode", "sequential"),
            )
            return JSONResponse(session, status_code=201)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/api/interviews/batches/{batch_id}/simulations/{session_id}")
    def get_interview_simulation(batch_id: str, session_id: str) -> JSONResponse:
        try:
            return JSONResponse(app.state.interview_workflow.get_simulation(batch_id, session_id))
        except Exception as exc:
            _raise_bad_request(exc)

    @app.post("/api/interviews/batches/{batch_id}/simulations/{session_id}/turn")
    async def submit_interview_simulation_turn(batch_id: str, session_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = await run_in_threadpool(app.state.interview_workflow.submit_simulation_turn,
                batch_id,
                session_id,
                payload.get("message", ""),
                payload.get("response_mode", "answer"),
                payload.get("request_id"),
                payload.get("expected_revision"),
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.put("/api/interviews/batches/{batch_id}/simulations/{session_id}/facts/{fact_id}/review")
    async def review_interview_simulation_fact(batch_id: str, session_id: str, fact_id: str, request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = await run_in_threadpool(
                app.state.interview_workflow.review_simulation_fact,
                batch_id, session_id, fact_id, payload.get("decision"), payload.get("value"),
                payload.get("assertion_status"), payload.get("reason", ""),
                payload.get("expected_revision"), payload.get("request_id"),
            )
            return JSONResponse(result)
        except Exception as exc:
            _raise_bad_request(exc)

    @app.get("/refine")
    def refine_redirect() -> RedirectResponse:
        return RedirectResponse(url="/segmentation", status_code=307)

    @app.get("/api/records")
    def get_records() -> JSONResponse:
        return JSONResponse({"records": state.records_payload()})

    @app.get("/api/prompts")
    def get_prompts() -> JSONResponse:
        return JSONResponse(state.prompt_store.to_json_payload())

    @app.get("/api/runtime")
    def get_runtime() -> JSONResponse:
        return JSONResponse({"sam2": state.sam2_runtime_payload()})

    @app.get("/api/analysis/context")
    def get_analysis_context(patient_id: str = "", wound_id: str = "") -> JSONResponse:
        try:
            context = state.wound_analysis_context(patient_id, wound_id)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse({
            "options": state.analysis_options(),
            "context": context,
        })

    async def _run_wound_analysis(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            patient_id = str(payload.get("patient_id") or "")
            wound_id = str(payload.get("wound_id") or "")
            result = state.generate_wound_analysis(patient_id, wound_id)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.post("/api/analysis/wound")
    async def run_wound_analysis(request: Request) -> JSONResponse:
        return await _run_wound_analysis(request)

    @app.post("/api/analysis/generate")
    async def run_wound_analysis_alias(request: Request) -> JSONResponse:
        return await _run_wound_analysis(request)

    @app.get("/api/analysis/prompt")
    def get_analysis_prompt(patient_id: str = "", wound_id: str = "") -> JSONResponse:
        try:
            preview = state.wound_analysis_prompt_preview(patient_id, wound_id)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(preview)

    @app.get("/api/analysis/review/latest")
    def get_latest_analysis_review(patient_id: str = "", wound_id: str = "") -> JSONResponse:
        try:
            result = state.latest_wound_analysis_review(patient_id, wound_id)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.post("/api/analysis/review")
    async def save_analysis_review(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            result = state.save_wound_analysis_review(payload)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.post("/api/prompts")
    async def save_prompt(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            image_id = str(payload["image_id"])
            if image_id not in state.record_by_image_id:
                raise ValueError(f"Unknown image_id: {image_id}")
            prompt = PromptBundle.from_dict({
                "bounding_box": payload.get("bounding_box"),
                "points": payload.get("points", []),
            })
            state.prompt_store.save_prompt(image_id, prompt)
            state._sync_clinical_db(
                f"prompt {image_id}",
                lambda db: db.save_prompt(image_id, prompt),
            )
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse({"status": "saved", "image_id": image_id})

    @app.post("/api/refined-mask")
    async def save_refined_mask(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            image_id = str(payload["image_id"])
            mask_data_url = str(payload["mask_png"])
            destination, polygon_path = state.save_web_refined_mask(image_id, mask_data_url, payload.get("polygon"))
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse({
            "status": "saved",
            "image_id": image_id,
            "mask_path": str(destination),
            "polygon_path": str(polygon_path) if polygon_path else "",
        })

    @app.post("/api/run-sam2")
    async def run_sam2(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            image_id = str(payload["image_id"])
            result = state.run_sam2_for_image(image_id)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.post("/api/import-images")
    async def import_images(files: list[UploadFile] = File(...)) -> JSONResponse:
        try:
            result = await state.import_images(files)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.delete("/api/records/{image_id}")
    def delete_record(image_id: str) -> JSONResponse:
        try:
            result = state.delete_imported_image(image_id)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.get("/image")
    def get_image(image_id: str) -> FileResponse:
        try:
            image_path = state.image_path_for(image_id)
        except Exception as exc:
            _raise_bad_request(exc)
        return FileResponse(image_path)

    @app.get("/mask")
    def get_mask(image_id: str, kind: str = "sam2") -> FileResponse:
        try:
            mask_path = state.mask_path_for(image_id, kind)
        except Exception as exc:
            _raise_bad_request(exc)
        return FileResponse(mask_path)

    @app.get("/api/calibration")
    def get_calibration(image_id: str) -> JSONResponse:
        calibration = state.load_calibration(image_id)
        return JSONResponse({"image_id": image_id, "calibration": calibration})

    @app.post("/api/calibration")
    async def save_calibration(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            image_id = str(payload["image_id"])
            calibration = payload["calibration"]
            if image_id not in state.record_by_image_id:
                raise ValueError(f"Unknown image_id: {image_id}")
            calibration_path = state.save_calibration(image_id, calibration)
            calibration = state.load_calibration(image_id) or calibration
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse({
            "status": "saved",
            "image_id": image_id,
            "calibration": calibration,
            "calibration_path": str(calibration_path),
        })

    @app.post("/api/calibration/auto")
    async def auto_detect_calibration(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            image_id = str(payload["image_id"])
            real_x_mm = float(payload.get("real_x_mm", 50))
            real_y_mm = float(payload.get("real_y_mm", 50))
            calibration = state.auto_detect_calibration(image_id, real_x_mm, real_y_mm)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse({
            "status": "candidate",
            "image_id": image_id,
            "calibration": calibration,
        })

    @app.get("/api/measurement")
    def get_measurement(image_id: str) -> JSONResponse:
        measurement = state.load_measurement(image_id)
        return JSONResponse({"image_id": image_id, "measurement": measurement})

    @app.post("/api/measurement")
    async def run_measurement(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            image_id = str(payload["image_id"])
            mask_kind = str(payload.get("mask_kind", "web_refined"))
            result = state.compute_and_save_measurement(image_id, mask_kind)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.get("/api/tissue-color-analysis")
    def get_tissue_color_analysis(image_id: str) -> JSONResponse:
        analysis = state.load_tissue_color_analysis(image_id)
        return JSONResponse({"image_id": image_id, "tissue_color_analysis": analysis})

    @app.post("/api/tissue-color-analysis")
    async def run_tissue_color_analysis(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            image_id = str(payload["image_id"])
            mask_kind = str(payload.get("mask_kind", "web_refined"))
            result = state.compute_and_save_tissue_color_analysis(image_id, mask_kind)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.post("/api/tissue-color-analysis/refine")
    async def refine_tissue_color_analysis(request: Request) -> JSONResponse:
        try:
            payload = await request.json()
            image_id = str(payload["image_id"])
            mask_kind = str(payload.get("mask_kind", "web_refined"))
            label_png = str(payload["label_png"])
            result = state.save_tissue_color_refinement(image_id, mask_kind, label_png)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(result)

    @app.get("/tissue-color-overlay")
    def get_tissue_color_overlay(image_id: str) -> FileResponse:
        overlay_path = state._tissue_color_overlay_path(image_id)
        if not overlay_path.exists():
            raise HTTPException(status_code=404, detail=f"No tissue color overlay for {image_id}")
        return FileResponse(overlay_path)

    @app.get("/tissue-color-label")
    def get_tissue_color_label(image_id: str) -> FileResponse:
        label_path = state._tissue_color_label_path(image_id)
        if not label_path.exists():
            raise HTTPException(status_code=404, detail=f"No tissue color label mask for {image_id}")
        return FileResponse(label_path)

    @app.get("/polygon")
    def get_polygon(image_id: str, kind: str = "sam2") -> JSONResponse:
        try:
            polygon_path = state.polygon_path_for(image_id, kind)
            with polygon_path.open("r", encoding="utf-8") as handle:
                payload = json.load(handle)
        except Exception as exc:
            _raise_bad_request(exc)
        return JSONResponse(payload)

    return app


def build_app(
    manifest_path: Path,
    prompts_path: Path,
    refined_output_dir: Path,
    sam2_output_dir: Path,
    sam2_metadata_dir: Path,
    sam2_results_json: Path,
    sam2_conda_env: str,
    sam2_checkpoint: Path | None,
    sam2_model_config: Path | None,
    sam2_device: str,
    import_output_dir: Path,
    quant_dir: Path | None = None,
    clinical_db: ClinicalDatabase | None = None,
    llm_config: dict[str, object] | None = None,
) -> FastAPI:
    state = AnnotationServerState(
        manifest_path,
        prompts_path,
        refined_output_dir,
        sam2_output_dir,
        sam2_metadata_dir,
        sam2_results_json,
        sam2_conda_env,
        sam2_checkpoint,
        sam2_model_config,
        sam2_device,
        import_output_dir,
        quant_dir,
        clinical_db,
        llm_config,
    )
    LOGGER.info("Loaded %s manifest records", len(state.records))
    LOGGER.info("Prompt JSON: %s", prompts_path)
    LOGGER.info("Web refined mask output dir: %s", refined_output_dir)
    LOGGER.info("SAM2 runner config: %s", state.sam2_runtime_payload())
    LOGGER.info("LLM analysis config: provider=%s model=%s base_url=%s", state.llm_config.get("provider"), state.llm_config.get("model_name"), state.llm_config.get("base_url"))
    return create_app(state)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True, help="Segmentation manifest CSV/JSON.")
    parser.add_argument("--prompts-json", type=Path, required=True, help="Prompt JSON to read and update.")
    parser.add_argument(
        "--refined-output-dir",
        type=Path,
        default=Path("data/processed/segmentation/refined_masks_web"),
        help="Directory for masks corrected in the web refinement page.",
    )
    parser.add_argument(
        "--sam2-output-dir",
        type=Path,
        default=Path("data/processed/segmentation/preannotations/sam2_prompted"),
        help="Directory where browser-triggered SAM2 masks are written.",
    )
    parser.add_argument(
        "--sam2-metadata-dir",
        type=Path,
        default=Path("data/processed/segmentation/preannotations/sam2_prompted_metadata"),
        help="Directory where browser-triggered SAM2 metadata is written.",
    )
    parser.add_argument(
        "--sam2-results-json",
        type=Path,
        default=Path("data/processed/segmentation/preannotations/sam2_prompted_web_results.json"),
        help="Results JSON for the latest browser-triggered SAM2 run.",
    )
    parser.add_argument("--sam2-conda-env", default=os.environ.get("SAM2_CONDA_ENV", "wound-sam2-official"))
    parser.add_argument(
        "--sam2-checkpoint",
        type=Path,
        default=Path(os.environ["SAM2_CHECKPOINT"]) if os.environ.get("SAM2_CHECKPOINT") else None,
    )
    parser.add_argument(
        "--sam2-model-config",
        type=Path,
        default=Path(os.environ["SAM2_MODEL_CONFIG"]) if os.environ.get("SAM2_MODEL_CONFIG") else None,
    )
    parser.add_argument("--sam2-device", default=os.environ.get("SAM2_DEVICE", "cuda"))
    parser.add_argument(
        "--import-output-dir",
        type=Path,
        default=Path("data/processed/segmentation/imported_images"),
        help="Directory where images imported from the web UI are stored.",
    )
    parser.add_argument(
        "--quant-dir",
        type=Path,
        default=None,
        help="Directory for quantification calibration and measurement files (default: data/processed/quantification).",
    )
    parser.add_argument(
        "--storage-config",
        type=Path,
        default=Path(os.environ.get("WOUNDCARE_STORAGE_CONFIG", DEFAULT_STORAGE_CONFIG)),
        help="YAML config for database URL and storage root. A sibling *.local.yaml file is loaded if present.",
    )
    parser.add_argument(
        "--model-config",
        type=Path,
        default=Path(os.environ.get("WOUNDCARE_MODEL_CONFIG", DEFAULT_MODEL_CONFIG)),
        help="YAML config for LLM/Qwen runtime. A sibling *.local.yaml file is loaded if present.",
    )
    parser.add_argument(
        "--database-url",
        default="",
        help="Optional PostgreSQL DSN override. If omitted, configs/storage*.yaml and env vars are used.",
    )
    parser.add_argument(
        "--storage-root",
        type=Path,
        default=None,
        help="Storage root override used to convert absolute file paths into relative storage_uri values.",
    )
    parser.add_argument("--host", default="127.0.0.1", help="Bind host. Use 0.0.0.0 for remote SSH access.")
    parser.add_argument("--port", type=int, default=7861, help="Bind port.")
    return parser.parse_args()


def main() -> None:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    database_url, storage_root = resolve_storage_runtime_config(args)
    configure_auth(resolve_auth_runtime_config(args.storage_config))
    llm_config = resolve_model_runtime_config(args.model_config)
    clinical_db = ClinicalDatabase.from_optional_config(database_url, storage_root)
    app = build_app(
        args.manifest,
        args.prompts_json,
        args.refined_output_dir,
        args.sam2_output_dir,
        args.sam2_metadata_dir,
        args.sam2_results_json,
        args.sam2_conda_env,
        args.sam2_checkpoint,
        args.sam2_model_config,
        args.sam2_device,
        args.import_output_dir,
        args.quant_dir,
        clinical_db,
        llm_config,
    )
    LOGGER.info("Open http://%s:%s", args.host, args.port)
    uvicorn.run(app, host=args.host, port=args.port, log_level="info")
