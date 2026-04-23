"""Lightweight web prompt annotator for wound segmentation pre-annotation."""

from __future__ import annotations

import argparse
import base64
import json
import logging
import mimetypes
import os
import subprocess
import tempfile
from dataclasses import asdict, replace
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .manifest import SegmentationManifestRecord, load_manifest, save_manifest
from .polygons import save_polygon_json
from .prompts import PromptBundle

LOGGER = logging.getLogger(__name__)


class PromptStore:
    """File-backed prompt store keyed by image_id."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.prompts: dict[str, PromptBundle] = self._load()

    def _load(self) -> dict[str, PromptBundle]:
        """Load prompt JSON if it exists."""

        if not self.path.exists():
            return {}
        with self.path.open("r", encoding="utf-8") as handle:
            payload = json.load(handle)
        return {image_id: PromptBundle.from_dict(prompt) for image_id, prompt in payload.items()}

    def to_json_payload(self) -> dict[str, dict[str, object]]:
        """Return the prompt file payload shape used by SAM2 scripts."""

        return {
            image_id: {
                "bounding_box": prompt.bounding_box,
                "points": [asdict(point) for point in prompt.points],
            }
            for image_id, prompt in sorted(self.prompts.items())
        }

    def save_prompt(self, image_id: str, prompt: PromptBundle) -> None:
        """Update one prompt and persist the JSON file atomically."""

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
        self.records = load_manifest(manifest_path)
        self.record_by_image_id = {record.image_id: record for record in self.records}
        self.prompt_store = PromptStore(prompts_path)

    def records_payload(self) -> list[dict[str, object]]:
        """Return records in a browser-friendly shape."""

        return [
            {
                "image_id": record.image_id,
                "patient_id": record.patient_id,
                "visit_id": record.visit_id,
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
                "prompt": self.prompt_store.to_json_payload().get(record.image_id, {}),
            }
            for record in self.records
        ]

    def image_path_for(self, image_id: str) -> Path:
        """Resolve a known image_id to its image path."""

        record = self.record_by_image_id.get(image_id)
        if record is None:
            raise KeyError(image_id)
        return Path(record.image_path)

    def mask_path_for(self, image_id: str, kind: str) -> Path:
        """Resolve a known image_id and mask kind to its mask path."""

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
        """Return the web-corrected refined mask destination path."""

        return self.refined_output_dir / f"{image_id}.png"

    def web_refined_polygon_path(self, image_id: str) -> Path:
        """Return the web-corrected polygon destination path."""

        return self.refined_output_dir / f"{image_id}.polygon.json"

    def polygon_path_for(self, image_id: str, kind: str, *, require_exists: bool = True) -> Path:
        """Resolve a polygon JSON path for a known image and mask kind."""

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
        """Save one browser-corrected binary mask and optional polygon JSON."""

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
        return destination, polygon_path

    def sam2_runtime_payload(self) -> dict[str, object]:
        """Return browser-visible SAM2 runner settings."""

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
        """Run SAM2 pre-annotation for one image using the current prompt JSON."""

        record = self.record_by_image_id.get(image_id)
        if record is None:
            raise KeyError(image_id)
        if self.sam2_checkpoint is None or not self.sam2_checkpoint.exists():
            raise FileNotFoundError(
                "SAM2 checkpoint is not configured. Start the web server with --sam2-checkpoint "
                "or set SAM2_CHECKPOINT."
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
        return {
            "status": "completed",
            "image_id": image_id,
            "sam2_mask_path": updated_record.sam2_mask_path,
            "sam2_polygon_path": str(Path(updated_record.sam2_mask_path).with_suffix(".polygon.json"))
            if updated_record.sam2_mask_path
            else "",
            "stdout_tail": completed.stdout[-2000:],
            "stderr_tail": completed.stderr[-2000:],
            "record": self.records_payload()[[item.image_id for item in self.records].index(image_id)],
        }


class PromptAnnotationHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the prompt annotation tool."""

    server: "PromptAnnotationHTTPServer"

    def do_GET(self) -> None:  # noqa: N802 - stdlib callback name
        """Serve the annotation UI, manifest API, and image bytes."""

        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_text(HTML_PAGE, content_type="text/html; charset=utf-8")
            return
        if parsed.path == "/refine":
            self._send_text(REFINE_PAGE, content_type="text/html; charset=utf-8")
            return
        if parsed.path == "/api/records":
            self._send_json({"records": self.server.state.records_payload()})
            return
        if parsed.path == "/api/prompts":
            self._send_json(self.server.state.prompt_store.to_json_payload())
            return
        if parsed.path == "/api/runtime":
            self._send_json({"sam2": self.server.state.sam2_runtime_payload()})
            return
        if parsed.path == "/image":
            image_id = parse_qs(parsed.query).get("image_id", [""])[0]
            self._send_image(image_id)
            return
        if parsed.path == "/mask":
            query = parse_qs(parsed.query)
            image_id = query.get("image_id", [""])[0]
            kind = query.get("kind", ["sam2"])[0]
            self._send_mask(image_id, kind)
            return
        if parsed.path == "/polygon":
            query = parse_qs(parsed.query)
            image_id = query.get("image_id", [""])[0]
            kind = query.get("kind", ["sam2"])[0]
            self._send_polygon(image_id, kind)
            return
        self._send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
        """Persist one image prompt from the browser."""

        parsed = urlparse(self.path)
        if parsed.path == "/api/prompts":
            self._save_prompt()
            return
        if parsed.path == "/api/refined-mask":
            self._save_refined_mask()
            return
        if parsed.path == "/api/run-sam2":
            self._run_sam2()
            return
        self._send_error(HTTPStatus.NOT_FOUND, "Not found")

    def _save_prompt(self) -> None:
        """Persist one image prompt from the browser."""

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            image_id = str(payload["image_id"])
            if image_id not in self.server.state.record_by_image_id:
                raise ValueError(f"Unknown image_id: {image_id}")
            prompt = PromptBundle.from_dict(
                {
                    "bounding_box": payload.get("bounding_box"),
                    "points": payload.get("points", []),
                }
            )
            self.server.state.prompt_store.save_prompt(image_id, prompt)
        except Exception as exc:  # pragma: no cover - exercised by manual tool usage.
            LOGGER.exception("Failed to save prompt")
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
            return

        self._send_json({"status": "saved", "image_id": image_id})

    def _run_sam2(self) -> None:
        """Run SAM2 for one image from the browser workflow."""

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            image_id = str(payload["image_id"])
            result = self.server.state.run_sam2_for_image(image_id)
        except Exception as exc:  # pragma: no cover - exercised by manual tool usage.
            LOGGER.exception("Failed to run SAM2")
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
            return

        self._send_json(result)

    def _save_refined_mask(self) -> None:
        """Persist one manually corrected mask from the refinement page."""

        try:
            content_length = int(self.headers.get("Content-Length", "0"))
            payload = json.loads(self.rfile.read(content_length).decode("utf-8"))
            image_id = str(payload["image_id"])
            mask_data_url = str(payload["mask_png"])
            destination, polygon_path = self.server.state.save_web_refined_mask(
                image_id,
                mask_data_url,
                payload.get("polygon"),
            )
        except Exception as exc:  # pragma: no cover - exercised by manual tool usage.
            LOGGER.exception("Failed to save refined mask")
            self._send_error(HTTPStatus.BAD_REQUEST, str(exc))
            return

        self._send_json(
            {
                "status": "saved",
                "image_id": image_id,
                "refined_mask_path": str(destination),
                "refined_polygon_path": str(polygon_path) if polygon_path else "",
            }
        )

    def log_message(self, format: str, *args: object) -> None:
        """Route stdlib HTTP logs through project logging."""

        LOGGER.info(format, *args)

    def _send_image(self, image_id: str) -> None:
        """Send a manifest image by image_id."""

        try:
            image_path = self.server.state.image_path_for(image_id)
            content_type = mimetypes.guess_type(image_path.name)[0] or "application/octet-stream"
            data = image_path.read_bytes()
        except Exception:
            self._send_error(HTTPStatus.NOT_FOUND, f"Image not found: {image_id}")
            return

        self._send_bytes(data, content_type=content_type)

    def _send_mask(self, image_id: str, kind: str) -> None:
        """Send a manifest mask by image_id and mask kind."""

        try:
            mask_path = self.server.state.mask_path_for(image_id, kind)
            content_type = mimetypes.guess_type(mask_path.name)[0] or "application/octet-stream"
            data = mask_path.read_bytes()
        except Exception:
            self._send_error(HTTPStatus.NOT_FOUND, f"{kind} mask not found: {image_id}")
            return

        self._send_bytes(data, content_type=content_type)

    def _send_polygon(self, image_id: str, kind: str) -> None:
        """Send a polygon JSON by image_id and mask kind."""

        try:
            polygon_path = self.server.state.polygon_path_for(image_id, kind)
            data = polygon_path.read_bytes()
        except Exception:
            self._send_error(HTTPStatus.NOT_FOUND, f"{kind} polygon not found: {image_id}")
            return

        self._send_bytes(data, content_type="application/json; charset=utf-8")

    def _send_json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send JSON response."""

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self._send_bytes(data, content_type="application/json; charset=utf-8", status=status)

    def _send_text(self, content: str, *, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send text response."""

        data = content.encode("utf-8")
        self._send_bytes(data, content_type=content_type, status=status)

    def _send_bytes(self, data: bytes, *, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send bytes while ignoring benign browser-side disconnects."""

        try:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            LOGGER.debug("Client disconnected before response finished: %s", self.path)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        """Send a small JSON error response."""

        self._send_json({"error": message}, status=status)


class PromptAnnotationHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server carrying annotation state."""

    def __init__(self, address: tuple[str, int], state: AnnotationServerState) -> None:
        super().__init__(address, PromptAnnotationHandler)
        self.state = state


def run_server(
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
    host: str,
    port: int,
) -> None:
    """Run the prompt annotation web server."""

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
    )
    server = PromptAnnotationHTTPServer((host, port), state)
    LOGGER.info("Loaded %s manifest records", len(state.records))
    LOGGER.info("Prompt JSON: %s", prompts_path)
    LOGGER.info("Web refined mask output dir: %s", refined_output_dir)
    LOGGER.info("SAM2 runner config: %s", state.sam2_runtime_payload())
    LOGGER.info("Open http://%s:%s", host, port)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping prompt annotation server")
    finally:
        server.server_close()


def parse_args() -> argparse.Namespace:
    """Parse CLI arguments for the prompt annotator."""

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
    parser.add_argument("--sam2-checkpoint", type=Path, default=Path(os.environ["SAM2_CHECKPOINT"]) if os.environ.get("SAM2_CHECKPOINT") else None)
    parser.add_argument("--sam2-model-config", type=Path, default=Path(os.environ["SAM2_MODEL_CONFIG"]) if os.environ.get("SAM2_MODEL_CONFIG") else None)
    parser.add_argument("--sam2-device", default=os.environ.get("SAM2_DEVICE", "cuda"))
    parser.add_argument("--host", default="127.0.0.1", help="Bind host. Use 0.0.0.0 for remote SSH access.")
    parser.add_argument("--port", type=int, default=7861, help="Bind port.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    run_server(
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
        args.host,
        args.port,
    )


HTML_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Wound Prompt Annotator</title>
  <style>
    :root {
      --bg: #f4efe6;
      --ink: #202124;
      --muted: #667085;
      --panel: #fffaf0;
      --line: #d4c7b0;
      --green: #00a152;
      --blue: #2962ff;
      --amber: #f59f00;
      --dark: #1f2937;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      display: grid;
      grid-template-rows: auto minmax(0, 1fr);
      font-family: "Avenir Next", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: radial-gradient(circle at top left, #fff7df 0, var(--bg) 40%, #e9f0ec 100%);
      color: var(--ink);
      font-size: 14px;
      overflow: hidden;
    }
    header {
      display: grid;
      grid-template-columns: minmax(0, 1fr) auto;
      gap: 8px 12px;
      align-items: start;
      padding: 10px 18px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 250, 240, 0.88);
      backdrop-filter: blur(8px);
      position: sticky;
      top: 0;
      z-index: 10;
    }
    h1 { margin: 0 0 3px; font-size: 18px; }
    h2 { margin: 0 0 10px; font-size: 16px; }
    h3 { margin: 0 0 4px; font-size: 14px; }
    .header-copy { min-width: 0; }
    .flow-details {
      grid-column: 1 / -1;
      display: none;
      border-top: 1px solid var(--line);
      padding-top: 8px;
    }
    .flow-details.open { display: block; }
    .flow-details ol {
      margin: 0;
      padding-left: 22px;
      columns: 2;
      column-gap: 28px;
    }
    .layout {
      display: grid;
      grid-template-columns: 280px minmax(0, 1fr);
      height: auto;
      min-height: 0;
    }
    aside {
      padding: 10px;
      border-right: 1px solid var(--line);
      background: rgba(255, 250, 240, 0.74);
      overflow: auto;
    }
    main {
      display: grid;
      grid-template-rows: minmax(0, 1fr) auto;
      gap: 10px;
      min-height: 0;
      padding: 10px;
      overflow: hidden;
    }
    .card {
      background: rgba(255, 250, 240, 0.9);
      border: 1px solid var(--line);
      border-radius: 14px;
      box-shadow: 0 10px 28px rgba(32, 33, 36, 0.08);
      padding: 10px;
      margin-bottom: 10px;
    }
    .workspace-card {
      display: grid;
      grid-template-rows: auto auto auto auto minmax(0, 1fr);
      min-height: 0;
      margin-bottom: 0;
      overflow: hidden;
    }
    .json-card {
      margin-bottom: 0;
      padding-top: 8px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 6px;
      align-items: center;
      margin-bottom: 8px;
      min-height: 0;
    }
    .toolbar-label {
      color: var(--muted);
      font-size: 12px;
      font-weight: 800;
      letter-spacing: 0.02em;
      margin-right: 2px;
    }
    .workflow {
      display: grid;
      grid-template-columns: repeat(3, minmax(0, 1fr));
      gap: 8px;
      margin-bottom: 8px;
    }
    .step-card {
      border: 1px solid rgba(212, 199, 176, 0.9);
      border-radius: 12px;
      background: rgba(255, 253, 246, 0.74);
      padding: 9px;
      min-width: 0;
    }
    .step-card p {
      margin: 0 0 8px;
      color: var(--muted);
      font-size: 12px;
      line-height: 1.35;
    }
    .step-actions { display: flex; flex-wrap: wrap; gap: 6px; }
    .step-actions + .step-actions { margin-top: 6px; }
    .step-kicker { color: var(--green); font-size: 12px; font-weight: 800; letter-spacing: 0.02em; }
    button:disabled { opacity: 0.48; cursor: wait; }
    button, select, a.action-link {
      border: 1px solid var(--line);
      background: #fffdf6;
      color: var(--ink);
      border-radius: 999px;
      padding: 6px 10px;
      cursor: pointer;
      font-weight: 650;
      font-size: 13px;
      text-decoration: none;
      display: inline-block;
    }
    button.active { background: var(--dark); color: white; border-color: var(--dark); }
    button.primary { background: var(--green); color: white; border-color: var(--green); }
    button.warn { background: #fff3cd; border-color: #f3c76b; }
    button.danger { background: #ffe8e8; border-color: #ffb4b4; }
    a.action-link.disabled {
      opacity: 0.46;
      pointer-events: none;
      cursor: not-allowed;
    }
    a.primary-entry {
      background: var(--green);
      border-color: var(--green);
      color: white;
    }
    .record-list {
      display: grid;
      gap: 6px;
      max-height: calc(100vh - 120px);
      overflow: auto;
    }
    .record {
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: 10px;
      cursor: pointer;
      background: #fffdf6;
    }
    .record.active { outline: 3px solid rgba(0, 161, 82, 0.22); border-color: var(--green); }
    .record small { display: block; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .record .badge { color: var(--green); font-weight: 800; }
    .mode-toolbar {
      display: none;
      padding: 6px 8px;
      border: 1px solid rgba(212, 199, 176, 0.72);
      border-radius: 12px;
      background: rgba(255, 253, 246, 0.68);
    }
    .mode-toolbar.open { display: flex; }
    .prompt-tool-group {
      padding: 4px;
      border: 1px solid rgba(212, 199, 176, 0.8);
      border-radius: 999px;
      background: rgba(255, 250, 240, 0.68);
    }
    .tool-group {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px;
      border: 1px solid rgba(212, 199, 176, 0.8);
      border-radius: 999px;
      background: rgba(255, 250, 240, 0.68);
    }
    .field {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
      font-size: 13px;
      font-weight: 650;
    }
    .canvas-wrap {
      position: relative;
      display: block;
      width: 100%;
      height: 100%;
      min-height: 0;
      background: #111;
      border-radius: 14px;
      overflow: auto;
      border: 1px solid #303030;
    }
    canvas {
      display: block;
      max-width: none;
      height: auto;
      cursor: crosshair;
      transform-origin: top left;
    }
    .hint, .status, li { color: var(--muted); line-height: 1.42; }
    .status {
      min-height: 22px;
      font-weight: 650;
      font-size: 13px;
      padding: 0 2px 6px;
      overflow: hidden;
      text-overflow: ellipsis;
      white-space: nowrap;
    }
    .json-box {
      width: 100%;
      height: 86px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 11px;
      border: 1px solid var(--line);
      border-radius: 10px;
      padding: 8px;
      background: #fffdf6;
    }
    .json-card h2, .json-card p { display: none; }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      margin-top: 6px;
      color: var(--muted);
      font-size: 12px;
    }
    .dot {
      display: inline-block;
      width: 12px;
      height: 12px;
      border-radius: 50%;
      margin-right: 4px;
      vertical-align: -1px;
    }
    @media (max-width: 900px) {
      body { overflow: auto; }
      .layout { grid-template-columns: 1fr; height: auto; }
      main { display: block; overflow: visible; }
      .workflow { grid-template-columns: 1fr; }
      .flow-details ol { columns: 1; }
      aside { border-right: 0; border-bottom: 1px solid var(--line); }
      .canvas-wrap { height: 68vh; }
    }
  </style>
</head>
<body>
  <header>
    <div class="header-copy">
      <h1>伤口分割标注流水线</h1>
      <div class="hint">按顺序完成：原图 Prompt 标注 → SAM2 预标注 → 人工精修 mask；效果不理想时可反复回到第 1 步调整。</div>
    </div>
    <button id="flowToggleBtn" type="button" aria-expanded="false" aria-controls="flowDetails">展开流程说明</button>
    <div id="flowDetails" class="flow-details" aria-hidden="true">
      <ol>
        <li>Step 1 先选 <b>Box</b>，在图上拖出一个尽量贴近完整伤口的矩形。</li>
        <li>Step 1 再选 <b>正点</b>，点在确定属于伤口的位置，例如红色肉芽、黄色腐肉、黑色坏死或创面内部。</li>
        <li>Step 1 最后选 <b>负点</b>，点在模型容易扩出去的地方，例如正常皮肤、尺子、手套、背景布、敷料。</li>
        <li>每张图建议：1 个 box + 1 到 3 个正点 + 2 到 5 个负点。</li>
        <li>Step 2 点 <b>运行 SAM2 预标注</b>，页面会更新当前图片 mask 并切到结果视图。</li>
        <li>若效果不理想，继续调整 Box / 正点 / 负点，再重复运行 SAM2。</li>
        <li>Step 3 结果基本可用后，进入 <b>人工精修</b> 页面修边界并保存 refined mask。</li>
      </ol>
      <div class="legend">
        <span><span class="dot" style="background: var(--amber);"></span>Box</span>
        <span><span class="dot" style="background: var(--green);"></span>正点</span>
        <span><span class="dot" style="background: var(--blue);"></span>负点</span>
      </div>
    </div>
  </header>
  <div class="layout">
    <aside>
      <section class="card">
        <h2>图像列表</h2>
        <div id="recordList" class="record-list"></div>
      </section>
    </aside>
    <main>
      <section class="card workspace-card">
        <div class="workflow">
          <div class="step-card">
            <div class="step-kicker">Step 1 · 原图定位</div>
            <h3>Box / 正点 / 负点</h3>
            <p>在原图上给 SAM2 一个明确、较小的伤口范围约束。</p>
            <div class="step-actions">
              <button id="stepAnnotBtn" class="active">进入标注</button>
            </div>
          </div>
          <div class="step-card">
            <div class="step-kicker">Step 2 · 模型预标注</div>
            <h3>SAM2 当前图推理</h3>
            <p>用当前 Prompt 触发 SAM2。效果不理想时回到 Step 1 调整后重跑。</p>
            <div class="step-actions">
              <button id="runSam2Btn" class="primary">运行 SAM2 预标注</button>
              <button id="stepResultBtn">查看结果</button>
              <a id="openSam2MaskLink" class="action-link disabled" href="#" target="_blank" rel="noreferrer">打开 SAM2 mask</a>
            </div>
          </div>
          <div class="step-card">
            <div class="step-kicker">Step 3 · 人工精修</div>
            <h3>修正预标注 Mask</h3>
            <p>对已有 mask 做多边形和画笔修正，保存为 refined mask。</p>
            <div class="step-actions">
              <button id="stepRefineBtn" class="primary">进入精修</button>
              <button id="stepRefinedResultBtn">查看修正结果</button>
              <button id="stepRefinedCompareBtn">SAM2 对比</button>
              <button id="stepMergedBtn">合并对比</button>
            </div>
          </div>
        </div>
        <div id="promptToolbar" class="toolbar mode-toolbar open" aria-hidden="false">
          <span class="toolbar-label">标注工具</span>
          <span class="tool-group prompt-tool-group">
            <button id="boxBtn" class="active">Box：拖拽矩形</button>
            <button id="posBtn">正点：伤口内</button>
            <button id="negBtn">负点：非伤口</button>
          </span>
          <button id="undoBtn" class="warn">撤销点</button>
          <button id="clearBtn" class="danger">清空本图</button>
          <button id="stepSavePromptBtn" class="primary">保存 Prompt</button>
          <a id="openImageLink" class="action-link" href="#" target="_blank" rel="noreferrer">打开原图</a>
        </div>
        <div id="refineToolbar" class="toolbar mode-toolbar" aria-hidden="true">
          <span class="toolbar-label">精修工具</span>
          <button id="refinePaintBtn" class="active">添加区域</button>
          <button id="refineEraseBtn">擦除区域</button>
          <span class="tool-group">
            <button id="refinePolygonBtn">多边形</button>
            <button id="refinePolyAddBtn">多边形覆盖 Mask</button>
            <button id="refinePolyEraseBtn">多边形擦除 Mask</button>
            <button id="refineUndoPolyBtn">撤销顶点</button>
            <button id="refineRebuildPolyBtn">从 Mask 重建多边形</button>
          </span>
          <label class="field">修正区域大小 <input id="refineBrushSize" type="range" min="4" max="120" value="28" /> <span id="refineBrushLabel">28px</span></label>
          <label class="field">透明度 <input id="refineOpacity" type="range" min="10" max="85" value="42" /> <span id="refineOpacityLabel">42%</span></label>
          <button id="refineResetBtn" class="danger">重载预标注</button>
          <button id="refineSaveBtn" class="primary">保存修正 Mask</button>
        </div>
        <div class="toolbar">
          <span class="toolbar-label">公共工具</span>
          <button id="fitBtn">适配窗口</button>
          <button id="zoomOutBtn">缩小</button>
          <button id="zoomInBtn">放大</button>
          <button id="actualBtn">100%</button>
          <button id="prevBtn">上一张</button>
          <button id="nextBtn">下一张</button>
        </div>
        <div id="status" class="status"></div>
        <div class="canvas-wrap">
          <canvas id="canvas"></canvas>
        </div>
      </section>
      <section class="card json-card">
        <h2>当前 JSON</h2>
        <p class="hint">保存后会写入启动服务时指定的 <code>--prompts-json</code>，可直接用于 <code>run_sam2.sh --prompts-json</code>。</p>
        <textarea id="jsonBox" class="json-box" readonly></textarea>
      </section>
    </main>
  </div>
  <script>
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const jsonBox = document.getElementById("jsonBox");
    const recordList = document.getElementById("recordList");
    const flowToggleBtn = document.getElementById("flowToggleBtn");
    const flowDetails = document.getElementById("flowDetails");
    const openImageLink = document.getElementById("openImageLink");
    const openSam2MaskLink = document.getElementById("openSam2MaskLink");
    const promptToolbar = document.getElementById("promptToolbar");
    const refineToolbar = document.getElementById("refineToolbar");
    const stepSavePromptBtn = document.getElementById("stepSavePromptBtn");
    const runSam2Btn = document.getElementById("runSam2Btn");
    const refineBrushSizeEl = document.getElementById("refineBrushSize");
    const refineBrushLabel = document.getElementById("refineBrushLabel");
    const refineOpacityEl = document.getElementById("refineOpacity");
    const refineOpacityLabel = document.getElementById("refineOpacityLabel");
    const refineButtons = {
      paint: document.getElementById("refinePaintBtn"),
      erase: document.getElementById("refineEraseBtn"),
      polygon: document.getElementById("refinePolygonBtn"),
    };
    const buttons = {
      box: document.getElementById("boxBtn"),
      pos: document.getElementById("posBtn"),
      neg: document.getElementById("negBtn"),
    };
    const viewButtons = {
      annotate: document.getElementById("stepAnnotBtn"),
      result: document.getElementById("stepResultBtn"),
      refine: document.getElementById("stepRefineBtn"),
      refined_result: document.getElementById("stepRefinedResultBtn"),
      refined_compare: document.getElementById("stepRefinedCompareBtn"),
      merged: document.getElementById("stepMergedBtn"),
    };

    let records = [];
    let currentIndex = 0;
    let mode = "box";
    let viewMode = "annotate";
    let image = new Image();
    let sam2Mask = null;
    let refinedMask = null;
    let naturalWidth = 0;
    let naturalHeight = 0;
    let prompt = { bounding_box: null, points: [] };
    let boxStart = null;
    let draftBox = null;
    let dragMode = null;
    let activeHandle = null;
    let zoomScale = 1;
    let fitScale = 1;
    let runtime = { sam2: { enabled: false } };
    let refineMode = "paint";
    let refineMaskReady = false;
    let refineMaskSource = { kind: "", label: "未加载" };
    let refineCursorPoint = null;
    let refineIsDrawing = false;
    let refineLastPoint = null;
    let refinePolygonPoints = [];
    let refineDraggingPolygonIndex = null;
    let refineLoadToken = 0;
    const refineMaskCanvas = document.createElement("canvas");
    const refineMaskCtx = refineMaskCanvas.getContext("2d", { willReadFrequently: true });
    const refineOverlayCanvas = document.createElement("canvas");
    const refineOverlayCtx = refineOverlayCanvas.getContext("2d", { willReadFrequently: true });

    function setMode(nextMode) {
      mode = nextMode;
      Object.entries(buttons).forEach(([key, button]) => button.classList.toggle("active", key === mode));
      status(`当前模式：${mode === "box" ? "拖拽 box" : mode === "pos" ? "点击正点" : "点击负点"}`);
    }

    function setViewMode(nextViewMode, { force = false } = {}) {
      if (viewMode === nextViewMode && !force) return;
      const viewport = captureViewport();
      viewMode = nextViewMode;
      Object.entries(viewButtons).forEach(([key, button]) => button.classList.toggle("active", key === viewMode));
      promptToolbar.classList.toggle("open", viewMode === "annotate");
      promptToolbar.setAttribute("aria-hidden", String(viewMode !== "annotate"));
      refineToolbar.classList.toggle("open", viewMode === "refine");
      refineToolbar.setAttribute("aria-hidden", String(viewMode !== "refine"));
      resetCanvasSize();
      applyCanvasDisplaySize();
      draw();
      if (viewMode === "refine") ensureRefineMaskLoaded(false);
      requestAnimationFrame(() => restoreViewport(viewport));
    }

    function viewSam2Result() {
      const record = currentRecord();
      setViewMode("result", { force: true });
      status(`正在加载 SAM2 预标注结果：${record.image_id}`);
      loadSam2MaskForRecord(record, () => {
        draw();
        if (record.has_sam2_mask && sam2Mask?.complete && sam2Mask.naturalWidth > 0) {
          status(`预标注结果：${record.image_id} · 缩放 ${Math.round(zoomScale * 100)}%`);
        } else {
          status(`当前图片没有可显示的 SAM2 mask：${record.image_id}。请先运行 SAM2 预标注。`);
        }
      });
    }

    function updateDisplayEntrances(record) {
      if (!record) return;
      openImageLink.href = `/image?image_id=${encodeURIComponent(record.image_id)}`;
      if (record.has_sam2_mask) {
        openSam2MaskLink.href = `/mask?kind=sam2&image_id=${encodeURIComponent(record.image_id)}`;
        openSam2MaskLink.classList.remove("disabled");
        openSam2MaskLink.title = `打开 ${record.image_id} 的 SAM2 二值 mask`;
      } else {
        openSam2MaskLink.href = "#";
        openSam2MaskLink.classList.add("disabled");
        openSam2MaskLink.title = "当前图片还没有 SAM2 mask，请先运行预标注。";
      }
    }

    function status(message) {
      statusEl.textContent = message;
    }

    function setFlowDetailsOpen(isOpen) {
      flowDetails.classList.toggle("open", isOpen);
      flowDetails.setAttribute("aria-hidden", String(!isOpen));
      flowToggleBtn.setAttribute("aria-expanded", String(isOpen));
      flowToggleBtn.textContent = isOpen ? "收起流程说明" : "展开流程说明";
      requestAnimationFrame(() => {
        applyCanvasDisplaySize();
        draw();
      });
    }

    function currentRecord() {
      return records[currentIndex];
    }

    function clonePrompt(value) {
      return {
        bounding_box: value?.bounding_box || null,
        points: Array.isArray(value?.points) ? value.points.map((point) => ({...point})) : [],
      };
    }

    function canvasPoint(event) {
      const rect = canvas.getBoundingClientRect();
      const activeWidth = viewMode === "merged" || viewMode === "refined_compare" ? naturalWidth * 2 : naturalWidth;
      const scaleX = activeWidth / rect.width;
      const scaleY = naturalHeight / rect.height;
      return {
        x: Math.round(((event.clientX - rect.left) * scaleX) % naturalWidth),
        y: Math.round((event.clientY - rect.top) * scaleY),
      };
    }

    function normalizeBox(box) {
      if (!box) return null;
      const [x1, y1, x2, y2] = box;
      return [
        Math.max(0, Math.min(x1, x2)),
        Math.max(0, Math.min(y1, y2)),
        Math.min(naturalWidth, Math.max(x1, x2)),
        Math.min(naturalHeight, Math.max(y1, y2)),
      ];
    }

    function boxHitTarget(point) {
      const box = normalizeBox(prompt.bounding_box);
      if (!box) return null;
      const [x1, y1, x2, y2] = box;
      const tolerance = Math.max(8, Math.round(10 / Math.max(zoomScale, 0.2)));
      const nearLeft = Math.abs(point.x - x1) <= tolerance && point.y >= y1 - tolerance && point.y <= y2 + tolerance;
      const nearRight = Math.abs(point.x - x2) <= tolerance && point.y >= y1 - tolerance && point.y <= y2 + tolerance;
      const nearTop = Math.abs(point.y - y1) <= tolerance && point.x >= x1 - tolerance && point.x <= x2 + tolerance;
      const nearBottom = Math.abs(point.y - y2) <= tolerance && point.x >= x1 - tolerance && point.x <= x2 + tolerance;
      if (nearLeft && nearTop) return "nw";
      if (nearRight && nearTop) return "ne";
      if (nearLeft && nearBottom) return "sw";
      if (nearRight && nearBottom) return "se";
      if (nearLeft) return "w";
      if (nearRight) return "e";
      if (nearTop) return "n";
      if (nearBottom) return "s";
      return null;
    }

    function updateBoxByHandle(handle, point) {
      const box = normalizeBox(prompt.bounding_box);
      if (!box) return;
      let [x1, y1, x2, y2] = box;
      const minSize = 6;
      if (handle.includes("w")) x1 = Math.min(point.x, x2 - minSize);
      if (handle.includes("e")) x2 = Math.max(point.x, x1 + minSize);
      if (handle.includes("n")) y1 = Math.min(point.y, y2 - minSize);
      if (handle.includes("s")) y2 = Math.max(point.y, y1 + minSize);
      prompt.bounding_box = normalizeBox([x1, y1, x2, y2]);
    }

    function cursorForHandle(handle) {
      const cursors = {
        n: "ns-resize",
        s: "ns-resize",
        e: "ew-resize",
        w: "ew-resize",
        ne: "nesw-resize",
        sw: "nesw-resize",
        nw: "nwse-resize",
        se: "nwse-resize",
      };
      return cursors[handle] || "crosshair";
    }

    function setZoom(scale, { keepCenter = true } = {}) {
      if (!naturalWidth || !naturalHeight) return;
      const wrap = canvas.parentElement;
      const oldWidth = canvas.getBoundingClientRect().width;
      const oldHeight = canvas.getBoundingClientRect().height;
      const centerX = wrap.scrollLeft + wrap.clientWidth / 2;
      const centerY = wrap.scrollTop + wrap.clientHeight / 2;
      const ratioX = oldWidth ? centerX / oldWidth : 0.5;
      const ratioY = oldHeight ? centerY / oldHeight : 0.5;
      zoomScale = Math.max(0.08, Math.min(4, scale));
      applyCanvasDisplaySize();
      if (keepCenter) {
        wrap.scrollLeft = Math.max(0, canvas.width * zoomScale * ratioX - wrap.clientWidth / 2);
        wrap.scrollTop = Math.max(0, canvas.height * zoomScale * ratioY - wrap.clientHeight / 2);
      }
      status(`${viewLabel()}：${currentRecord()?.image_id || ""} · 缩放 ${Math.round(zoomScale * 100)}%`);
    }

    function applyCanvasDisplaySize() {
      canvas.style.width = `${Math.round(canvas.width * zoomScale)}px`;
      canvas.style.height = `${Math.round(canvas.height * zoomScale)}px`;
    }

    function captureViewport() {
      const wrap = canvas.parentElement;
      const centerCanvasX = (wrap.scrollLeft + wrap.clientWidth / 2) / Math.max(zoomScale, 0.01);
      const centerCanvasY = (wrap.scrollTop + wrap.clientHeight / 2) / Math.max(zoomScale, 0.01);
      return {
        imageX: Math.max(0, Math.min(naturalWidth, centerCanvasX % naturalWidth)),
        imageY: Math.max(0, Math.min(naturalHeight, centerCanvasY)),
        zoom: zoomScale,
      };
    }

    function restoreViewport(viewport) {
      const wrap = canvas.parentElement;
      zoomScale = viewport.zoom;
      applyCanvasDisplaySize();
      wrap.scrollLeft = Math.max(0, viewport.imageX * zoomScale - wrap.clientWidth / 2);
      wrap.scrollTop = Math.max(0, viewport.imageY * zoomScale - wrap.clientHeight / 2);
      status(`${viewLabel()}：${currentRecord()?.image_id || ""} · 缩放 ${Math.round(zoomScale * 100)}%`);
    }

    function fitToWindow() {
      if (!naturalWidth || !naturalHeight) return;
      const wrap = canvas.parentElement;
      const padding = 8;
      const availableWidth = Math.max(160, wrap.clientWidth - padding);
      const availableHeight = Math.max(160, wrap.clientHeight - padding);
      fitScale = Math.min(availableWidth / canvas.width, availableHeight / canvas.height, 1);
      setZoom(fitScale, { keepCenter: false });
      wrap.scrollLeft = 0;
      wrap.scrollTop = 0;
    }

    function viewLabel() {
      if (viewMode === "result") return "预标注结果";
      if (viewMode === "refine") return "人工精修";
      if (viewMode === "refined_result") return "修正结果";
      if (viewMode === "refined_compare") return "SAM2 对比";
      if (viewMode === "merged") return "合并展示";
      return "正在标注";
    }

    function resetCanvasSize() {
      if (!naturalWidth || !naturalHeight) return;
      canvas.width = viewMode === "merged" || viewMode === "refined_compare" ? naturalWidth * 2 : naturalWidth;
      canvas.height = naturalHeight;
    }

    function draw() {
      if (!image.complete || !naturalWidth || !naturalHeight) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (viewMode === "merged") {
        drawAnnotationScene(0);
        drawResultScene(naturalWidth);
        drawPanelTitle("标注信息", 0);
        drawPanelTitle("SAM2 预标注 + 标注", naturalWidth);
      } else if (viewMode === "refine") {
        drawRefineScene(0);
      } else if (viewMode === "refined_result") {
        drawRefinedResultScene(0);
      } else if (viewMode === "refined_compare") {
        drawResultScene(0, { showPrompt: false });
        drawRefinedResultScene(naturalWidth);
        drawPanelTitle("SAM2 预标注", 0);
        drawPanelTitle("人工修正 refined mask", naturalWidth);
      } else if (viewMode === "result") {
        drawResultScene(0);
      } else {
        drawAnnotationScene(0);
      }
      jsonBox.value = JSON.stringify(prompt, null, 2);
    }

    function drawAnnotationScene(offsetX) {
      ctx.drawImage(image, offsetX, 0);
      drawBox(prompt.bounding_box, "#f59f00", "Box", offsetX);
      if (draftBox) drawBox(draftBox, "#ffdd57", "Draft", offsetX);
      prompt.points.forEach((point) => drawPoint(point.x, point.y, point.is_positive, offsetX));
    }

    function drawResultScene(offsetX, { showPrompt = true } = {}) {
      ctx.drawImage(image, offsetX, 0);
      if (sam2Mask?.complete && sam2Mask.naturalWidth > 0) {
        drawMaskOverlay(sam2Mask, offsetX, "#00b8d4", 0.36);
      } else {
        drawNoMaskNotice(offsetX, "当前 manifest 未找到 SAM2 mask");
      }
      if (showPrompt) {
        drawBox(prompt.bounding_box, "#f59f00", "Box", offsetX);
        prompt.points.forEach((point) => drawPoint(point.x, point.y, point.is_positive, offsetX));
      }
    }

    function drawRefinedResultScene(offsetX) {
      ctx.drawImage(image, offsetX, 0);
      if (refinedMask?.complete && refinedMask.naturalWidth > 0) {
        drawMaskOverlay(refinedMask, offsetX, "#00b8d4", 0.42);
      } else {
        drawNoMaskNotice(offsetX, "当前图片还没有人工修正 mask");
      }
    }

    function drawRefineScene(offsetX) {
      ctx.drawImage(image, offsetX, 0);
      if (!refineMaskReady) {
        drawNoMaskNotice(offsetX, "当前 mask 尚未加载");
        return;
      }
      drawRefineMaskOverlay(offsetX);
      drawRefinePolygonEditor(offsetX);
      drawRefineCursor(offsetX);
    }

    function drawRefineMaskOverlay(offsetX) {
      if (!naturalWidth || !naturalHeight) return;
      const alpha = Number(refineOpacityEl.value) / 100;
      const maskData = refineMaskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
      const overlay = refineOverlayCtx.createImageData(naturalWidth, naturalHeight);
      for (let i = 0; i < maskData.data.length; i += 4) {
        if (maskData.data[i] > 127 || maskData.data[i + 1] > 127 || maskData.data[i + 2] > 127) {
          overlay.data[i] = 0;
          overlay.data[i + 1] = 184;
          overlay.data[i + 2] = 212;
          overlay.data[i + 3] = Math.round(255 * alpha);
        }
      }
      refineOverlayCtx.putImageData(overlay, 0, 0);
      ctx.drawImage(refineOverlayCanvas, offsetX, 0);
    }

    function drawMaskOverlay(maskImage, offsetX, color, alpha) {
      const temp = document.createElement("canvas");
      temp.width = naturalWidth;
      temp.height = naturalHeight;
      const tempCtx = temp.getContext("2d");
      tempCtx.drawImage(maskImage, 0, 0, naturalWidth, naturalHeight);
      const imageData = tempCtx.getImageData(0, 0, naturalWidth, naturalHeight);
      const [r, g, b] = hexToRgb(color);
      for (let i = 0; i < imageData.data.length; i += 4) {
        const value = imageData.data[i];
        if (value > 0) {
          imageData.data[i] = r;
          imageData.data[i + 1] = g;
          imageData.data[i + 2] = b;
          imageData.data[i + 3] = Math.round(alpha * 255);
        } else {
          imageData.data[i + 3] = 0;
        }
      }
      tempCtx.putImageData(imageData, 0, 0);
      ctx.drawImage(temp, offsetX, 0);
    }

    function hexToRgb(hex) {
      const value = hex.replace("#", "");
      return [
        parseInt(value.slice(0, 2), 16),
        parseInt(value.slice(2, 4), 16),
        parseInt(value.slice(4, 6), 16),
      ];
    }

    function drawNoMaskNotice(offsetX, message = "当前 manifest 未找到 SAM2 mask") {
      ctx.save();
      ctx.fillStyle = "rgba(31, 41, 55, 0.72)";
      ctx.fillRect(offsetX + 18, 18, Math.max(260, ctx.measureText(message).width + 38), 42);
      ctx.fillStyle = "#fff";
      ctx.font = "20px sans-serif";
      ctx.fillText(message, offsetX + 30, 46);
      ctx.restore();
    }

    function drawPanelTitle(label, offsetX) {
      ctx.save();
      ctx.fillStyle = "rgba(31, 41, 55, 0.76)";
      ctx.fillRect(offsetX + 12, 12, ctx.measureText(label).width + 28, 36);
      ctx.fillStyle = "#fff";
      ctx.font = "22px sans-serif";
      ctx.fillText(label, offsetX + 26, 38);
      ctx.restore();
    }

    function drawBox(box, color, label, offsetX = 0) {
      if (!box) return;
      const [x1, y1, x2, y2] = box;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(3, Math.round(Math.min(naturalWidth, naturalHeight) / 250));
      ctx.setLineDash([]);
      ctx.strokeRect(offsetX + x1, y1, x2 - x1, y2 - y1);
      if (viewMode === "annotate") drawBoxHandles(offsetX + x1, y1, offsetX + x2, y2, color);
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.86;
      ctx.fillRect(offsetX + x1, Math.max(0, y1 - 24), ctx.measureText(label).width + 18, 22);
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#fff";
      ctx.font = "18px sans-serif";
      ctx.fillText(label, offsetX + x1 + 8, Math.max(18, y1 - 7));
      ctx.restore();
    }

    function drawBoxHandles(x1, y1, x2, y2, color) {
      const size = Math.max(8, Math.round(Math.min(naturalWidth, naturalHeight) / 130));
      const points = [
        [x1, y1], [(x1 + x2) / 2, y1], [x2, y1],
        [x1, (y1 + y2) / 2], [x2, (y1 + y2) / 2],
        [x1, y2], [(x1 + x2) / 2, y2], [x2, y2],
      ];
      ctx.save();
      ctx.fillStyle = "#fffaf0";
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      points.forEach(([x, y]) => {
        ctx.fillRect(x - size / 2, y - size / 2, size, size);
        ctx.strokeRect(x - size / 2, y - size / 2, size, size);
      });
      ctx.restore();
    }

    function drawPoint(x, y, isPositive, offsetX = 0) {
      const radius = Math.max(8, Math.round(Math.min(naturalWidth, naturalHeight) / 90));
      x = x + offsetX;
      ctx.save();
      ctx.beginPath();
      ctx.fillStyle = isPositive ? "#00a152" : "#2962ff";
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 3;
      ctx.arc(x, y, radius, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.strokeStyle = "#ffffff";
      ctx.lineWidth = 3;
      ctx.beginPath();
      if (isPositive) {
        ctx.moveTo(x - radius / 2, y);
        ctx.lineTo(x + radius / 2, y);
        ctx.moveTo(x, y - radius / 2);
        ctx.lineTo(x, y + radius / 2);
      } else {
        ctx.moveTo(x - radius / 2, y - radius / 2);
        ctx.lineTo(x + radius / 2, y + radius / 2);
        ctx.moveTo(x - radius / 2, y + radius / 2);
        ctx.lineTo(x + radius / 2, y - radius / 2);
      }
      ctx.stroke();
      ctx.restore();
    }

    function setSam2ButtonsRunning(isRunning) {
      runSam2Btn.disabled = isRunning || !runtime.sam2?.enabled;
      runSam2Btn.textContent = isRunning ? "SAM2 运行中..." : "运行 SAM2 预标注";
    }

    function updateSam2ButtonState() {
      const enabled = Boolean(runtime.sam2?.enabled);
      runSam2Btn.disabled = !enabled;
      if (!enabled) {
        runSam2Btn.title = "启动服务时需要设置 --sam2-checkpoint 或 SAM2_CHECKPOINT";
      } else {
        runSam2Btn.title = "使用当前 Prompt 对当前图片运行 SAM2 预标注";
      }
    }

    function renderRecordList() {
      recordList.innerHTML = "";
      records.forEach((record, index) => {
        const item = document.createElement("div");
        item.className = `record ${index === currentIndex ? "active" : ""}`;
        const marked = record.prompt && (record.prompt.bounding_box || record.prompt.points?.length) ? "已标" : "未标";
        const result = record.has_sam2_mask ? "有结果" : "无结果";
        const refined = record.has_web_refined_mask ? " · <span class=\"badge\">已修正</span>" : "";
        item.innerHTML = `<b>${record.image_id}</b> · ${marked} · ${result}${refined}<small>${record.image_path}</small>`;
        item.onclick = () => loadRecord(index);
        recordList.appendChild(item);
      });
    }

    function loadSam2MaskForRecord(record, callback = draw) {
      sam2Mask = new Image();
      if (record.has_sam2_mask) {
        sam2Mask.onload = () => callback();
        sam2Mask.onerror = () => {
          sam2Mask = null;
          callback();
        };
        sam2Mask.src = `/mask?kind=sam2&image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`;
      } else {
        sam2Mask = null;
        callback();
      }
    }

    function loadRefinedMaskForRecord(record, callback = draw) {
      refinedMask = new Image();
      if (record.has_web_refined_mask) {
        refinedMask.onload = () => callback();
        refinedMask.onerror = () => {
          refinedMask = null;
          callback();
        };
        refinedMask.src = `/mask?kind=web_refined&image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`;
      } else {
        refinedMask = null;
        callback();
      }
    }

    function viewRefinedResult() {
      const record = currentRecord();
      setViewMode("refined_result", { force: true });
      status(`正在加载人工修正结果：${record.image_id}`);
      loadRefinedMaskForRecord(record, () => {
        draw();
        if (record.has_web_refined_mask && refinedMask?.complete && refinedMask.naturalWidth > 0) {
          status(`修正结果：${record.image_id} · 缩放 ${Math.round(zoomScale * 100)}%`);
        } else {
          status(`当前图片还没有保存的人工修正 mask：${record.image_id}`);
        }
      });
    }

    function viewSam2RefinedCompare() {
      const record = currentRecord();
      setViewMode("refined_compare", { force: true });
      status(`正在加载 SAM2 / refined 对比：${record.image_id}`);
      let pending = 2;
      const done = () => {
        pending -= 1;
        if (pending > 0) return;
        draw();
        if (!record.has_web_refined_mask) {
          status(`当前图片还没有保存的人工修正 mask，无法完整对比：${record.image_id}`);
        } else if (!record.has_sam2_mask) {
          status(`当前图片还没有 SAM2 mask，无法完整对比：${record.image_id}`);
        } else {
          status(`SAM2 对比：${record.image_id} · 左 SAM2，右 refined`);
        }
      };
      loadSam2MaskForRecord(record, done);
      loadRefinedMaskForRecord(record, done);
    }

    function loadImageResource(src) {
      return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = src;
      });
    }

    function resizeRefineCanvases() {
      refineMaskCanvas.width = naturalWidth;
      refineMaskCanvas.height = naturalHeight;
      refineOverlayCanvas.width = naturalWidth;
      refineOverlayCanvas.height = naturalHeight;
      refineMaskCtx.clearRect(0, 0, naturalWidth, naturalHeight);
      refineOverlayCtx.clearRect(0, 0, naturalWidth, naturalHeight);
    }

    function setRefineMode(nextMode) {
      refineMode = nextMode;
      Object.entries(refineButtons).forEach(([key, button]) => button.classList.toggle("active", key === refineMode));
      draw();
    }

    function refineBrushImageSize() {
      return Math.max(1, Number(refineBrushSizeEl.value) / Math.max(zoomScale, 0.01));
    }

    function polygonPointsFromPayload(payload) {
      const polygons = payload?.polygons || [];
      const polygon = polygons.find((item) => item.is_primary) || polygons[0];
      const points = polygon?.points || [];
      return points
        .filter((point) => Array.isArray(point) && point.length >= 2)
        .map((point) => ({ x: Number(point[0]), y: Number(point[1]) }))
        .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
    }

    async function loadRefinePolygonForKind(record, kind) {
      try {
        const response = await fetch(`/polygon?kind=${kind}&image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`);
        if (!response.ok) return 0;
        const payload = await response.json();
        const points = polygonPointsFromPayload(payload);
        if (points.length < 3) return 0;
        refinePolygonPoints = points;
        refineDraggingPolygonIndex = null;
        // Loading a polygon should not rewrite the SAM2 mask. The polygon is
        // only an editable contour overlay until the user drags it or applies it.
        return refinePolygonPoints.length;
      } catch (error) {
        return 0;
      }
    }

    async function loadRefineMaskIntoCanvas(record, preferSaved = true) {
      refineMaskCtx.clearRect(0, 0, refineMaskCanvas.width, refineMaskCanvas.height);
      const candidates = [];
      if (preferSaved && record.has_web_refined_mask) candidates.push(["web_refined", "已保存人工修正"]);
      if (record.has_sam2_mask) candidates.push(["sam2", "SAM2 预标注"]);
      if (record.has_medsam2_mask) candidates.push(["medsam2", "MedSAM2 预标注"]);
      if (record.has_refined_mask) candidates.push(["refined", "manifest refined mask"]);
      for (const [kind, label] of candidates) {
        try {
          const mask = await loadImageResource(`/mask?kind=${kind}&image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`);
          refineMaskCtx.drawImage(mask, 0, 0, naturalWidth, naturalHeight);
          const imageData = refineMaskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
          for (let i = 0; i < imageData.data.length; i += 4) {
            const value = imageData.data[i] > 127 || imageData.data[i + 1] > 127 || imageData.data[i + 2] > 127 ? 255 : 0;
            imageData.data[i] = value;
            imageData.data[i + 1] = value;
            imageData.data[i + 2] = value;
            imageData.data[i + 3] = 255;
          }
          refineMaskCtx.putImageData(imageData, 0, 0);
          return { kind, label };
        } catch (error) {
          // Try the next available mask source.
        }
      }
      return { kind: "", label: "空白 mask" };
    }

    async function ensureRefineMaskLoaded(preferSaved = false) {
      if (!naturalWidth || !naturalHeight) return;
      const token = refineLoadToken + 1;
      refineLoadToken = token;
      refineMaskReady = false;
      refineCursorPoint = null;
      refinePolygonPoints = [];
      refineDraggingPolygonIndex = null;
      resizeRefineCanvases();
      draw();
      const record = currentRecord();
      const source = await loadRefineMaskIntoCanvas(record, preferSaved);
      if (token !== refineLoadToken) return;
      refineMaskSource = source;
      const polygonCount = source.kind ? await loadRefinePolygonForKind(record, source.kind) : syncRefinePolygonFromMask();
      if (token !== refineLoadToken) return;
      const finalPolygonCount = polygonCount || syncRefinePolygonFromMask();
      refineMaskReady = true;
      draw();
      status(`人工精修：${record.image_id}，mask 来源：${source.label}，多边形顶点：${finalPolygonCount || 0}`);
    }

    function drawRefineBrushLine(from, to) {
      const size = refineBrushImageSize();
      refineMaskCtx.save();
      refineMaskCtx.lineCap = "round";
      refineMaskCtx.lineJoin = "round";
      refineMaskCtx.lineWidth = size;
      refineMaskCtx.strokeStyle = refineMode === "paint" ? "#ffffff" : "#000000";
      refineMaskCtx.fillStyle = refineMaskCtx.strokeStyle;
      refineMaskCtx.beginPath();
      if (from) {
        refineMaskCtx.moveTo(from.x, from.y);
        refineMaskCtx.lineTo(to.x, to.y);
        refineMaskCtx.stroke();
      } else {
        refineMaskCtx.arc(to.x, to.y, size / 2, 0, Math.PI * 2);
        refineMaskCtx.fill();
      }
      refineMaskCtx.restore();
      draw();
    }

    function replaceRefineMaskWithPolygon() {
      if (refinePolygonPoints.length < 3) return;
      refineMaskCtx.save();
      refineMaskCtx.clearRect(0, 0, naturalWidth, naturalHeight);
      refineMaskCtx.fillStyle = "#ffffff";
      refineMaskCtx.beginPath();
      refineMaskCtx.moveTo(refinePolygonPoints[0].x, refinePolygonPoints[0].y);
      for (const point of refinePolygonPoints.slice(1)) refineMaskCtx.lineTo(point.x, point.y);
      refineMaskCtx.closePath();
      refineMaskCtx.fill();
      refineMaskCtx.restore();
    }

    function syncRefinePolygonFromMask() {
      if (!naturalWidth || !naturalHeight) return 0;
      const step = Math.max(1, Math.floor(Math.max(naturalWidth, naturalHeight) / 900));
      const gridWidth = Math.ceil(naturalWidth / step);
      const gridHeight = Math.ceil(naturalHeight / step);
      const imageData = refineMaskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
      const foreground = new Uint8Array(gridWidth * gridHeight);
      for (let gy = 0; gy < gridHeight; gy += 1) {
        const y = Math.min(naturalHeight - 1, Math.floor((gy + 0.5) * step));
        for (let gx = 0; gx < gridWidth; gx += 1) {
          const x = Math.min(naturalWidth - 1, Math.floor((gx + 0.5) * step));
          const offset = (y * naturalWidth + x) * 4;
          foreground[gy * gridWidth + gx] =
            imageData.data[offset] > 127 || imageData.data[offset + 1] > 127 || imageData.data[offset + 2] > 127 ? 1 : 0;
        }
      }
      const visited = new Uint8Array(gridWidth * gridHeight);
      let bestComponent = [];
      const queue = [];
      for (let i = 0; i < foreground.length; i += 1) {
        if (!foreground[i] || visited[i]) continue;
        const component = [];
        visited[i] = 1;
        queue.length = 0;
        queue.push(i);
        for (let head = 0; head < queue.length; head += 1) {
          const current = queue[head];
          component.push(current);
          const x = current % gridWidth;
          const y = Math.floor(current / gridWidth);
          const neighbors = [
            x > 0 ? current - 1 : -1,
            x + 1 < gridWidth ? current + 1 : -1,
            y > 0 ? current - gridWidth : -1,
            y + 1 < gridHeight ? current + gridWidth : -1,
          ];
          for (const neighbor of neighbors) {
            if (neighbor >= 0 && foreground[neighbor] && !visited[neighbor]) {
              visited[neighbor] = 1;
              queue.push(neighbor);
            }
          }
        }
        if (component.length > bestComponent.length) bestComponent = component;
      }
      if (!bestComponent.length) {
        refinePolygonPoints = [];
        refineDraggingPolygonIndex = null;
        draw();
        return 0;
      }
      let cx = 0;
      let cy = 0;
      const componentSet = new Set(bestComponent);
      const boundary = [];
      for (const index of bestComponent) {
        const gx = index % gridWidth;
        const gy = Math.floor(index / gridWidth);
        const px = Math.min(naturalWidth - 1, (gx + 0.5) * step);
        const py = Math.min(naturalHeight - 1, (gy + 0.5) * step);
        cx += px;
        cy += py;
        const touchesBackground =
          gx === 0 || gy === 0 || gx + 1 >= gridWidth || gy + 1 >= gridHeight ||
          !componentSet.has(index - 1) || !componentSet.has(index + 1) ||
          !componentSet.has(index - gridWidth) || !componentSet.has(index + gridWidth);
        if (touchesBackground) boundary.push({ x: px, y: py });
      }
      cx /= bestComponent.length;
      cy /= bestComponent.length;
      const binCount = Math.max(16, Math.min(96, Math.round(Math.sqrt(bestComponent.length) * 1.6)));
      const bins = new Array(binCount).fill(null);
      for (const point of boundary) {
        const angle = Math.atan2(point.y - cy, point.x - cx);
        const normalized = (angle + Math.PI) / (Math.PI * 2);
        const bin = Math.min(binCount - 1, Math.floor(normalized * binCount));
        const distance = Math.hypot(point.x - cx, point.y - cy);
        if (!bins[bin] || distance > bins[bin].distance) bins[bin] = { x: point.x, y: point.y, angle, distance };
      }
      let minX = naturalWidth - 1;
      let minY = naturalHeight - 1;
      let maxX = 0;
      let maxY = 0;
      for (const index of bestComponent) {
        const gx = index % gridWidth;
        const gy = Math.floor(index / gridWidth);
        const px = Math.min(naturalWidth - 1, (gx + 0.5) * step);
        const py = Math.min(naturalHeight - 1, (gy + 0.5) * step);
        minX = Math.min(minX, px);
        minY = Math.min(minY, py);
        maxX = Math.max(maxX, px);
        maxY = Math.max(maxY, py);
      }
      const minSpacing = Math.max(step * 2, Math.max(naturalWidth, naturalHeight) / 160);
      let points = bins
        .filter(Boolean)
        .sort((a, b) => a.angle - b.angle)
        .map((point) => ({ x: point.x, y: point.y }))
        .filter((point, index, all) => {
          if (all.length <= 18 || index === 0) return true;
          const previous = all[index - 1];
          return Math.hypot(point.x - previous.x, point.y - previous.y) >= minSpacing;
        });
      if (points.length < 3 && maxX > minX && maxY > minY) {
        points = [
          { x: minX, y: minY },
          { x: maxX, y: minY },
          { x: maxX, y: maxY },
          { x: minX, y: maxY },
        ];
      }
      refinePolygonPoints = points.length >= 3 ? points : [];
      refineDraggingPolygonIndex = null;
      draw();
      return refinePolygonPoints.length;
    }

    function refineNearestPolygonVertex(point) {
      const threshold = Math.max(9 / zoomScale, 5);
      for (let i = refinePolygonPoints.length - 1; i >= 0; i -= 1) {
        const vertex = refinePolygonPoints[i];
        if (Math.hypot(vertex.x - point.x, vertex.y - point.y) <= threshold) return i;
      }
      return null;
    }

    function refineDistanceToSegment(point, start, end) {
      const vx = end.x - start.x;
      const vy = end.y - start.y;
      const wx = point.x - start.x;
      const wy = point.y - start.y;
      const lengthSquared = vx * vx + vy * vy;
      if (lengthSquared === 0) return Math.hypot(point.x - start.x, point.y - start.y);
      const t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / lengthSquared));
      return Math.hypot(point.x - (start.x + t * vx), point.y - (start.y + t * vy));
    }

    function refineNearestPolygonEdge(point) {
      if (refinePolygonPoints.length < 2) return null;
      let best = { index: 0, distance: Infinity };
      for (let i = 0; i < refinePolygonPoints.length; i += 1) {
        const start = refinePolygonPoints[i];
        const end = refinePolygonPoints[(i + 1) % refinePolygonPoints.length];
        const distance = refineDistanceToSegment(point, start, end);
        if (distance < best.distance) best = { index: i, distance };
      }
      return best;
    }

    function refineInsertPolygonPoint(point) {
      if (refinePolygonPoints.length < 3) {
        refinePolygonPoints.push(point);
        refineDraggingPolygonIndex = refinePolygonPoints.length - 1;
        if (refinePolygonPoints.length >= 3) replaceRefineMaskWithPolygon();
        return;
      }
      const edge = refineNearestPolygonEdge(point);
      const insertIndex = edge ? edge.index + 1 : refinePolygonPoints.length;
      refinePolygonPoints.splice(insertIndex, 0, point);
      refineDraggingPolygonIndex = insertIndex;
      replaceRefineMaskWithPolygon();
      status(`已把新顶点插入最近边：${insertIndex} / ${refinePolygonPoints.length}，保持单一闭合多边形。`);
    }

    function refineDeletePolygonVertex(index) {
      if (index === null || index < 0 || index >= refinePolygonPoints.length) return false;
      if (refinePolygonPoints.length <= 3) {
        status("多边形至少需要 3 个顶点，不能继续删除。");
        return false;
      }
      refinePolygonPoints.splice(index, 1);
      refineDraggingPolygonIndex = null;
      replaceRefineMaskWithPolygon();
      draw();
      return true;
    }

    function applyRefinePolygonToMask(operation) {
      if (refinePolygonPoints.length < 3) {
        status("多边形至少需要 3 个点。");
        return;
      }
      refineMaskCtx.save();
      if (operation === "replace") refineMaskCtx.clearRect(0, 0, naturalWidth, naturalHeight);
      refineMaskCtx.fillStyle = operation === "erase" ? "#000000" : "#ffffff";
      refineMaskCtx.beginPath();
      refineMaskCtx.moveTo(refinePolygonPoints[0].x, refinePolygonPoints[0].y);
      for (const point of refinePolygonPoints.slice(1)) refineMaskCtx.lineTo(point.x, point.y);
      refineMaskCtx.closePath();
      refineMaskCtx.fill();
      refineMaskCtx.restore();
      if (operation === "replace") {
        draw();
        status("已用多边形覆盖 mask。");
      } else {
        const count = syncRefinePolygonFromMask();
        status(operation === "erase" ? `已用多边形擦除 mask，多边形顶点：${count}` : `已将多边形加入 mask，多边形顶点：${count}`);
      }
    }

    function drawRefinePolygonEditor(offsetX = 0) {
      if (!refinePolygonPoints.length || refineMode !== "polygon") return;
      ctx.save();
      ctx.lineWidth = 2 / Math.max(zoomScale, 0.01);
      ctx.strokeStyle = "#ffb000";
      ctx.fillStyle = "rgba(255, 176, 0, 0.16)";
      ctx.beginPath();
      ctx.moveTo(offsetX + refinePolygonPoints[0].x, refinePolygonPoints[0].y);
      for (const point of refinePolygonPoints.slice(1)) ctx.lineTo(offsetX + point.x, point.y);
      if (refinePolygonPoints.length >= 3) ctx.closePath();
      ctx.stroke();
      if (refinePolygonPoints.length >= 3) ctx.fill();
      refinePolygonPoints.forEach((point, index) => {
        const vertexRadius = 5 / Math.max(zoomScale, 0.01);
        ctx.beginPath();
        ctx.fillStyle = index === refineDraggingPolygonIndex ? "#ffffff" : "#ffb000";
        ctx.strokeStyle = "#1f2937";
        ctx.arc(offsetX + point.x, point.y, vertexRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });
      ctx.restore();
    }

    function drawRefineCursor(offsetX = 0) {
      if (!refineCursorPoint) return;
      ctx.save();
      if (refineMode === "polygon") {
        const cursorRadius = 5 / Math.max(zoomScale, 0.01);
        const crossSize = 10 / Math.max(zoomScale, 0.01);
        ctx.strokeStyle = "#ffb000";
        ctx.lineWidth = 2 / Math.max(zoomScale, 0.01);
        ctx.beginPath();
        ctx.arc(offsetX + refineCursorPoint.x, refineCursorPoint.y, cursorRadius, 0, Math.PI * 2);
        ctx.moveTo(offsetX + refineCursorPoint.x - crossSize, refineCursorPoint.y);
        ctx.lineTo(offsetX + refineCursorPoint.x + crossSize, refineCursorPoint.y);
        ctx.moveTo(offsetX + refineCursorPoint.x, refineCursorPoint.y - crossSize);
        ctx.lineTo(offsetX + refineCursorPoint.x, refineCursorPoint.y + crossSize);
        ctx.stroke();
      } else {
        const radius = refineBrushImageSize() / 2;
        ctx.strokeStyle = refineMode === "paint" ? "#00b8d4" : "#ffcc00";
        ctx.lineWidth = Math.max(2, 2 / zoomScale);
        ctx.beginPath();
        ctx.arc(offsetX + refineCursorPoint.x, refineCursorPoint.y, radius, 0, Math.PI * 2);
        ctx.stroke();
      }
      ctx.restore();
    }

    function polygonPayloadFromCurrentRefineMask(record) {
      const points = refinePolygonPoints.map((point) => [Math.round(point.x * 100) / 100, Math.round(point.y * 100) / 100]);
      const imageData = refineMaskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
      let area = 0;
      for (let i = 0; i < imageData.data.length; i += 4) {
        if (imageData.data[i] > 127 || imageData.data[i + 1] > 127 || imageData.data[i + 2] > 127) area += 1;
      }
      const xs = points.map((point) => point[0]);
      const ys = points.map((point) => point[1]);
      const bbox = points.length
        ? [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)].map((value) => Math.round(value))
        : [0, 0, 0, 0];
      return {
        image_id: record.image_id,
        source: "web_refined_polygon",
        model_name: "human_refined",
        mask_path: record.web_refined_mask_path || "",
        image_size: { width: naturalWidth, height: naturalHeight },
        polygons: points.length >= 3
          ? [{ label: "wound", is_primary: true, points, bbox, area_px: area }]
          : [],
      };
    }

    async function saveRefinedMask() {
      const record = currentRecord();
      const response = await fetch("/api/refined-mask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_id: record.image_id,
          mask_png: refineMaskCanvas.toDataURL("image/png"),
          polygon: polygonPayloadFromCurrentRefineMask(record),
        }),
      });
      const payload = await response.json();
      if (!response.ok) {
        status(`保存失败：${payload.error || response.statusText}`);
        return;
      }
      record.has_web_refined_mask = true;
      record.has_web_refined_polygon = true;
      record.web_refined_mask_path = payload.refined_mask_path;
      record.web_refined_polygon_path = payload.refined_polygon_path || record.web_refined_polygon_path;
      renderRecordList();
      loadRefinedMaskForRecord(record, () => {
        draw();
        status(`已保存人工修正 mask：${payload.refined_mask_path}。可点击“查看修正结果”或“SAM2 对比”。`);
      });
    }

    function loadRecord(index) {
      currentIndex = Math.max(0, Math.min(records.length - 1, index));
      const record = currentRecord();
      prompt = clonePrompt(record.prompt);
      draftBox = null;
      boxStart = null;
      image = new Image();
      image.onload = () => {
        naturalWidth = image.naturalWidth;
        naturalHeight = image.naturalHeight;
        resizeRefineCanvases();
        refineMaskReady = false;
        resetCanvasSize();
        draw();
        if (viewMode === "refine") ensureRefineMaskLoaded(false);
        requestAnimationFrame(fitToWindow);
      };
      image.src = `/image?image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`;
      loadSam2MaskForRecord(record);
      loadRefinedMaskForRecord(record);
      updateDisplayEntrances(record);
      renderRecordList();
      status(`正在标注：${record.image_id}`);
    }

    canvas.addEventListener("mousedown", (event) => {
      if (viewMode === "refine") {
        event.preventDefault();
        const point = canvasPoint(event);
        refineCursorPoint = point;
        if (refineMode === "polygon") {
          const vertexIndex = refineNearestPolygonVertex(point);
          if (vertexIndex !== null) {
            refineDraggingPolygonIndex = vertexIndex;
            refinePolygonPoints[vertexIndex] = point;
            if (refinePolygonPoints.length >= 3) replaceRefineMaskWithPolygon();
          } else {
            refineInsertPolygonPoint(point);
          }
          draw();
          return;
        }
        refineIsDrawing = true;
        refineLastPoint = point;
        drawRefineBrushLine(null, point);
        return;
      }
      if (viewMode !== "annotate") return;
      const point = canvasPoint(event);
      if (mode === "box") {
        const handle = boxHitTarget(point);
        if (handle) {
          dragMode = "resize";
          activeHandle = handle;
          canvas.style.cursor = cursorForHandle(handle);
        } else {
          dragMode = "draw";
          boxStart = point;
          draftBox = [point.x, point.y, point.x, point.y];
        }
      }
    });

    canvas.addEventListener("mousemove", (event) => {
      if (viewMode === "refine") {
        const point = canvasPoint(event);
        refineCursorPoint = point;
        canvas.style.cursor = "none";
        if (refineMode === "polygon") {
          if (refineDraggingPolygonIndex !== null) {
            refinePolygonPoints[refineDraggingPolygonIndex] = point;
            replaceRefineMaskWithPolygon();
          }
          draw();
          return;
        }
        if (refineIsDrawing) {
          drawRefineBrushLine(refineLastPoint, point);
          refineLastPoint = point;
        } else {
          draw();
        }
        return;
      }
      if (viewMode !== "annotate") {
        canvas.style.cursor = "default";
        return;
      }
      const point = canvasPoint(event);
      if (mode === "box" && !dragMode) {
        const handle = boxHitTarget(point);
        canvas.style.cursor = cursorForHandle(handle);
        return;
      }
      if (mode === "box" && dragMode === "resize" && activeHandle) {
        updateBoxByHandle(activeHandle, point);
        draw();
        return;
      }
      if (!boxStart || mode !== "box" || dragMode !== "draw") return;
      draftBox = normalizeBox([boxStart.x, boxStart.y, point.x, point.y]);
      draw();
    });

    canvas.addEventListener("mouseup", (event) => {
      if (viewMode === "refine") {
        event.preventDefault();
        const shouldSyncPolygon = refineIsDrawing && refineMode !== "polygon";
        refineIsDrawing = false;
        refineLastPoint = null;
        if (refineMode === "polygon" && refineDraggingPolygonIndex !== null && refinePolygonPoints.length >= 3) {
          replaceRefineMaskWithPolygon();
        }
        refineDraggingPolygonIndex = null;
        if (shouldSyncPolygon) {
          syncRefinePolygonFromMask();
        } else {
          draw();
        }
        return;
      }
      if (viewMode !== "annotate") return;
      const point = canvasPoint(event);
      if (mode === "box" && dragMode === "resize") {
        updateBoxByHandle(activeHandle, point);
        dragMode = null;
        activeHandle = null;
      } else if (mode === "box" && boxStart && dragMode === "draw") {
        prompt.bounding_box = normalizeBox([boxStart.x, boxStart.y, point.x, point.y]);
        boxStart = null;
        draftBox = null;
        dragMode = null;
      } else if (mode === "pos" || mode === "neg") {
        prompt.points.push({ x: point.x, y: point.y, is_positive: mode === "pos" });
      }
      draw();
    });

    canvas.addEventListener("mouseleave", () => {
      if (viewMode === "refine") {
        const shouldSyncPolygon = refineIsDrawing && refineMode !== "polygon";
        refineCursorPoint = null;
        refineIsDrawing = false;
        refineLastPoint = null;
        if (refineMode === "polygon" && refineDraggingPolygonIndex !== null && refinePolygonPoints.length >= 3) {
          replaceRefineMaskWithPolygon();
        }
        refineDraggingPolygonIndex = null;
        if (shouldSyncPolygon) syncRefinePolygonFromMask();
        else draw();
        return;
      }
      if (dragMode === "draw") {
        boxStart = null;
        draftBox = null;
        dragMode = null;
        draw();
      }
      if (!dragMode) canvas.style.cursor = "crosshair";
    });

    canvas.addEventListener("dblclick", (event) => {
      if (viewMode !== "refine" || refineMode !== "polygon") return;
      event.preventDefault();
      const point = canvasPoint(event);
      const vertexIndex = refineNearestPolygonVertex(point);
      if (vertexIndex === null) {
        status("双击位置附近没有可删除的多边形顶点。");
        return;
      }
      refineDeletePolygonVertex(vertexIndex);
    });

    document.getElementById("boxBtn").onclick = () => setMode("box");
    document.getElementById("posBtn").onclick = () => setMode("pos");
    document.getElementById("negBtn").onclick = () => setMode("neg");
    document.getElementById("undoBtn").onclick = () => {
      prompt.points.pop();
      draw();
    };
    document.getElementById("clearBtn").onclick = () => {
      prompt = { bounding_box: null, points: [] };
      draw();
    };
    document.getElementById("fitBtn").onclick = () => fitToWindow();
    document.getElementById("actualBtn").onclick = () => setZoom(1);
    document.getElementById("zoomOutBtn").onclick = () => setZoom(zoomScale / 1.25);
    document.getElementById("zoomInBtn").onclick = () => setZoom(zoomScale * 1.25);
    document.getElementById("prevBtn").onclick = () => loadRecord(currentIndex - 1);
    document.getElementById("nextBtn").onclick = () => loadRecord(currentIndex + 1);
    document.getElementById("refinePaintBtn").onclick = () => setRefineMode("paint");
    document.getElementById("refineEraseBtn").onclick = () => setRefineMode("erase");
    document.getElementById("refinePolygonBtn").onclick = () => setRefineMode("polygon");
    document.getElementById("refinePolyAddBtn").onclick = () => applyRefinePolygonToMask("replace");
    document.getElementById("refinePolyEraseBtn").onclick = () => applyRefinePolygonToMask("erase");
    document.getElementById("refineUndoPolyBtn").onclick = () => {
      refinePolygonPoints.pop();
      if (refinePolygonPoints.length >= 3) {
        replaceRefineMaskWithPolygon();
        draw();
      } else {
        syncRefinePolygonFromMask();
      }
    };
    document.getElementById("refineRebuildPolyBtn").onclick = () => {
      const count = syncRefinePolygonFromMask();
      status(`已从当前 mask 重建多边形：${count} 个顶点。`);
    };
    document.getElementById("refineResetBtn").onclick = () => ensureRefineMaskLoaded(false);
    document.getElementById("refineSaveBtn").onclick = () => saveRefinedMask();
    refineBrushSizeEl.oninput = () => {
      refineBrushLabel.textContent = `${refineBrushSizeEl.value}px`;
      draw();
    };
    refineOpacityEl.oninput = () => {
      refineOpacityLabel.textContent = `${refineOpacityEl.value}%`;
      draw();
    };
    async function saveCurrentPrompt() {
      const record = currentRecord();
      const response = await fetch("/api/prompts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: record.image_id, ...prompt }),
      });
      if (!response.ok) {
        const payload = await response.json();
        throw new Error(payload.error || response.statusText);
      }
      record.prompt = clonePrompt(prompt);
      renderRecordList();
      return record;
    }

    async function runSam2ForCurrentImage() {
      const record = currentRecord();
      if (!runtime.sam2?.enabled) {
        status("SAM2 未配置：启动服务时请设置 --sam2-checkpoint 或环境变量 SAM2_CHECKPOINT。");
        return;
      }
      setSam2ButtonsRunning(true);
      try {
        await saveCurrentPrompt();
        status(`正在运行 SAM2：${record.image_id}。这一步会调用 ${runtime.sam2.conda_env || "SAM2"} 环境，请稍候...`);
        const response = await fetch("/api/run-sam2", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ image_id: record.image_id }),
        });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.error || response.statusText);
        records[currentIndex] = payload.record;
        updateDisplayEntrances(records[currentIndex]);
        renderRecordList();
        loadSam2MaskForRecord(records[currentIndex], () => {
          setViewMode("result");
          draw();
        });
        status(`SAM2 完成：${record.image_id}，mask 已写入 ${payload.sam2_mask_path}`);
      } catch (error) {
        status(`SAM2 运行失败：${error.message}`);
      } finally {
        setSam2ButtonsRunning(false);
      }
    }

    stepSavePromptBtn.onclick = async () => {
      try {
        const record = await saveCurrentPrompt();
        status(`已保存 Prompt：${record.image_id}`);
      } catch (error) {
        status(`保存失败：${error.message}`);
      }
    };
    runSam2Btn.onclick = () => runSam2ForCurrentImage();
    document.getElementById("stepAnnotBtn").onclick = () => setViewMode("annotate");
    document.getElementById("stepResultBtn").onclick = () => viewSam2Result();
    document.getElementById("stepRefineBtn").onclick = () => setViewMode("refine");
    document.getElementById("stepRefinedResultBtn").onclick = () => viewRefinedResult();
    document.getElementById("stepRefinedCompareBtn").onclick = () => viewSam2RefinedCompare();
    document.getElementById("stepMergedBtn").onclick = () => setViewMode("merged");
    flowToggleBtn.onclick = () => setFlowDetailsOpen(!flowDetails.classList.contains("open"));

    window.addEventListener("keydown", (event) => {
      if (viewMode === "refine") {
        if (event.key === "a") setRefineMode("paint");
        if (event.key === "e") setRefineMode("erase");
        if (event.key === "g") setRefineMode("polygon");
        if (event.key === "Enter" && refineMode === "polygon") {
          event.preventDefault();
          applyRefinePolygonToMask("replace");
        }
        if (event.key === "Backspace" && refineMode === "polygon") {
          event.preventDefault();
          refinePolygonPoints.pop();
          if (refinePolygonPoints.length >= 3) {
            replaceRefineMaskWithPolygon();
            draw();
          } else {
            syncRefinePolygonFromMask();
          }
        }
      } else {
        if (event.key === "b") setMode("box");
        if (event.key === "p") setMode("pos");
        if (event.key === "n") setMode("neg");
      }
      if (event.key === "s" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        if (viewMode === "refine") saveRefinedMask();
        else stepSavePromptBtn.click();
      }
      if (event.key === "ArrowLeft") loadRecord(currentIndex - 1);
      if (event.key === "ArrowRight") loadRecord(currentIndex + 1);
      if (event.key === "0") setZoom(1);
      if (event.key === "f") fitToWindow();
      if (event.key === "=" || event.key === "+") setZoom(zoomScale * 1.25);
      if (event.key === "-") setZoom(zoomScale / 1.25);
    });

    canvas.parentElement.addEventListener("wheel", (event) => {
      if (!(event.ctrlKey || event.metaKey)) return;
      event.preventDefault();
      setZoom(event.deltaY < 0 ? zoomScale * 1.12 : zoomScale / 1.12);
    }, { passive: false });

    window.addEventListener("resize", () => {
      if (Math.abs(zoomScale - fitScale) < 0.02) requestAnimationFrame(fitToWindow);
    });

    async function init() {
      const runtimeResponse = await fetch("/api/runtime");
      runtime = await runtimeResponse.json();
      updateSam2ButtonState();
      const response = await fetch("/api/records");
      const payload = await response.json();
      records = payload.records || [];
      if (!records.length) {
        status("manifest 中没有图像。");
        return;
      }
      if (!runtime.sam2?.enabled) {
        status("提示：SAM2 触发按钮未启用。启动服务时设置 --sam2-checkpoint 后即可在页面运行预标注。");
      }
      loadRecord(0);
    }

    init();
  </script>
</body>
</html>
"""


REFINE_PAGE = r"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Wound Mask Refiner</title>
  <style>
    :root {
      --bg: #eef4ef;
      --ink: #1f2933;
      --muted: #667085;
      --panel: #fffdf6;
      --line: #d4c7b0;
      --teal: #00b8d4;
      --green: #00875a;
      --red: #d64545;
      --dark: #1f2937;
    }
    * { box-sizing: border-box; }
    html, body { height: 100%; }
    body {
      margin: 0;
      overflow: hidden;
      font-family: "Avenir Next", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: radial-gradient(circle at top left, #fff8df 0, var(--bg) 44%, #dfecef 100%);
      color: var(--ink);
      font-size: 14px;
    }
    header {
      height: 58px;
      padding: 10px 18px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 253, 246, 0.9);
      backdrop-filter: blur(8px);
    }
    h1 { margin: 0 0 3px; font-size: 18px; }
    h2 { margin: 0 0 10px; font-size: 15px; }
    .hint, li, .status { color: var(--muted); line-height: 1.45; }
    .layout {
      display: grid;
      grid-template-columns: 280px minmax(0, 1fr);
      height: calc(100vh - 58px);
      min-height: 0;
    }
    aside {
      overflow: auto;
      padding: 10px;
      border-right: 1px solid var(--line);
      background: rgba(255, 253, 246, 0.76);
    }
    main {
      display: grid;
      grid-template-rows: auto minmax(0, 1fr) auto;
      min-height: 0;
      gap: 8px;
      padding: 10px;
      overflow: hidden;
    }
    .card {
      background: rgba(255, 253, 246, 0.92);
      border: 1px solid var(--line);
      border-radius: 14px;
      box-shadow: 0 10px 28px rgba(31, 41, 51, 0.08);
      padding: 10px;
      margin-bottom: 10px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      align-items: center;
      gap: 7px;
      margin-bottom: 0;
    }
    button, input[type="range"], a.action-link {
      font: inherit;
    }
    button, a.action-link {
      border: 1px solid var(--line);
      background: #fffdf6;
      color: var(--ink);
      border-radius: 999px;
      padding: 6px 11px;
      cursor: pointer;
      font-weight: 700;
      font-size: 13px;
      text-decoration: none;
      display: inline-block;
    }
    button.active { background: var(--dark); color: white; border-color: var(--dark); }
    button.primary { background: var(--green); color: white; border-color: var(--green); }
    button.danger { background: #fff0f0; border-color: #f5aaaa; color: #942323; }
    .record-list {
      display: grid;
      gap: 6px;
      max-height: 54vh;
      overflow: auto;
    }
    .record {
      padding: 8px 10px;
      border: 1px solid var(--line);
      border-radius: 10px;
      cursor: pointer;
      background: #fffdf6;
    }
    .record.active { outline: 3px solid rgba(0, 135, 90, 0.22); border-color: var(--green); }
    .record small { display: block; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .record .badge { color: var(--green); font-weight: 800; }
    .canvas-wrap {
      position: relative;
      display: block;
      width: 100%;
      height: 100%;
      min-height: 0;
      background: #101418;
      border: 1px solid #30363d;
      border-radius: 14px;
      overflow: auto;
    }
    canvas {
      display: block;
      max-width: none;
      height: auto;
      transform-origin: top left;
      cursor: none;
    }
    .status {
      min-height: 20px;
      font-size: 13px;
      font-weight: 700;
    }
    .field {
      display: inline-flex;
      align-items: center;
      gap: 6px;
      color: var(--muted);
      font-size: 13px;
      font-weight: 650;
    }
    .swatch {
      display: inline-block;
      width: 13px;
      height: 13px;
      border-radius: 50%;
      background: var(--teal);
      vertical-align: -2px;
      margin-right: 4px;
    }
    .tool-group {
      display: inline-flex;
      align-items: center;
      gap: 5px;
      padding: 4px;
      border: 1px solid rgba(212, 199, 176, 0.8);
      border-radius: 999px;
      background: rgba(255, 250, 240, 0.68);
    }
    .footer-note {
      margin: 0;
      font-size: 12px;
      color: var(--muted);
    }
    @media (max-width: 900px) {
      body { overflow: auto; }
      .layout { grid-template-columns: 1fr; height: auto; }
      main { display: block; overflow: visible; }
      .canvas-wrap { height: 68vh; }
    }
  </style>
</head>
<body>
  <header>
    <h1>预标注 Mask 人工修正工具</h1>
    <div class="hint">这里只展示原图与预标注 mask，不显示 Box / 正点 / 负点。用画笔添加或擦除区域，保存为后续 refined mask。</div>
  </header>
  <div class="layout">
    <aside>
      <section class="card">
        <h2>修正建议</h2>
        <ol>
          <li>默认载入已保存的人工修正 mask；如果没有，则载入 SAM2 预标注 mask。</li>
          <li>选择 <b>添加区域</b>，补上漏掉的伤口部分。</li>
          <li>选择 <b>擦除区域</b>，去掉正常皮肤、尺子、手套、背景布等误分区域。</li>
          <li><b>多边形</b> 会从当前 mask 自动生成；拖动顶点会同步更新 mask。</li>
          <li>尽量保持伤口为一块完整区域；多个独立伤口建议后续分实例处理。</li>
          <li>保存后会写入 <code>--refined-output-dir</code>，不会覆盖原始 SAM2 mask。</li>
        </ol>
        <p class="hint"><span class="swatch"></span>青绿色为当前可编辑 mask，避免和红色伤口混在一起。</p>
      </section>
      <section class="card">
        <h2>页面入口</h2>
        <a class="action-link" href="/" target="_blank" rel="noreferrer">返回 Prompt 标注页</a>
      </section>
      <section class="card">
        <h2>图像列表</h2>
        <div id="recordList" class="record-list"></div>
      </section>
    </aside>
    <main>
      <section class="card toolbar">
        <button id="paintBtn" class="active">添加区域</button>
        <button id="eraseBtn">擦除区域</button>
        <span class="tool-group">
          <button id="polygonBtn">多边形</button>
          <button id="applyPolyAddBtn">多边形覆盖 Mask</button>
          <button id="applyPolyEraseBtn">多边形擦除 Mask</button>
          <button id="undoPolyBtn">撤销顶点</button>
          <button id="clearPolyBtn">从 Mask 重建多边形</button>
        </span>
        <label class="field">修正区域大小 <input id="brushSize" type="range" min="4" max="120" value="28" /> <span id="brushLabel">28px</span></label>
        <label class="field">透明度 <input id="opacity" type="range" min="10" max="85" value="42" /> <span id="opacityLabel">42%</span></label>
        <button id="fitBtn">适配窗口</button>
        <button id="zoomOutBtn">缩小</button>
        <button id="zoomInBtn">放大</button>
        <button id="actualBtn">100%</button>
        <button id="resetBtn" class="danger">重载预标注</button>
        <button id="saveBtn" class="primary">保存修正 Mask</button>
        <button id="prevBtn">上一张</button>
        <button id="nextBtn">下一张</button>
      </section>
      <section class="canvas-wrap">
        <canvas id="canvas"></canvas>
      </section>
      <section>
        <div id="status" class="status"></div>
        <p class="footer-note">修正区域大小按屏幕像素计算，不会随图片放大而变粗；画笔修改后会自动同步多边形。快捷键：<b>a</b> 添加，<b>e</b> 擦除，<b>g</b> 多边形，新点会插入最近边，双击顶点删除，<b>Enter</b> 多边形覆盖 Mask，<b>Backspace</b> 撤销顶点，<b>f</b> 适配窗口，<b>+</b>/<b>-</b> 缩放，<b>Ctrl/Cmd+S</b> 保存，方向键切换图片。</p>
      </section>
    </main>
  </div>
  <script>
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    const recordList = document.getElementById("recordList");
    const statusEl = document.getElementById("status");
    const brushSizeEl = document.getElementById("brushSize");
    const brushLabel = document.getElementById("brushLabel");
    const opacityEl = document.getElementById("opacity");
    const opacityLabel = document.getElementById("opacityLabel");
    const paintBtn = document.getElementById("paintBtn");
    const eraseBtn = document.getElementById("eraseBtn");
    const polygonBtn = document.getElementById("polygonBtn");

    const maskCanvas = document.createElement("canvas");
    const maskCtx = maskCanvas.getContext("2d", { willReadFrequently: true });
    const overlayCanvas = document.createElement("canvas");
    const overlayCtx = overlayCanvas.getContext("2d", { willReadFrequently: true });

    let records = [];
    let currentIndex = 0;
    let image = new Image();
    let naturalWidth = 0;
    let naturalHeight = 0;
    let mode = "paint";
    let zoomScale = 1;
    let fitScale = 1;
    let isDrawing = false;
    let lastPoint = null;
    let cursorPoint = null;
    let polygonPoints = [];
    let draggingPolygonIndex = null;
    let loadToken = 0;
    let overlayReady = false;

    function nextFrame() {
      return new Promise((resolve) => requestAnimationFrame(resolve));
    }

    function currentRecord() { return records[currentIndex]; }
    function status(message) { statusEl.textContent = message; }

    function setMode(nextMode) {
      mode = nextMode;
      paintBtn.classList.toggle("active", mode === "paint");
      eraseBtn.classList.toggle("active", mode === "erase");
      polygonBtn.classList.toggle("active", mode === "polygon");
      draw();
    }

    function setZoom(nextScale) {
      const wrap = canvas.parentElement;
      const beforeLeft = wrap.scrollLeft;
      const beforeTop = wrap.scrollTop;
      zoomScale = Math.max(0.05, Math.min(8, nextScale));
      canvas.style.width = `${naturalWidth * zoomScale}px`;
      canvas.style.height = `${naturalHeight * zoomScale}px`;
      wrap.scrollLeft = beforeLeft;
      wrap.scrollTop = beforeTop;
    }

    function fitToWindow() {
      const wrap = canvas.parentElement;
      if (!naturalWidth || !naturalHeight) return;
      fitScale = Math.min((wrap.clientWidth - 20) / naturalWidth, (wrap.clientHeight - 20) / naturalHeight, 1);
      setZoom(fitScale);
    }

    function imagePointFromEvent(event) {
      const rect = canvas.getBoundingClientRect();
      return {
        x: Math.max(0, Math.min(naturalWidth - 1, (event.clientX - rect.left) / zoomScale)),
        y: Math.max(0, Math.min(naturalHeight - 1, (event.clientY - rect.top) / zoomScale)),
      };
    }

    function brushImageSize() {
      // The slider is screen-space. Convert it to image pixels so zooming in
      // makes editing more precise instead of making the brush visually larger.
      return Math.max(1, Number(brushSizeEl.value) / Math.max(zoomScale, 0.01));
    }

    function drawBrushLine(from, to) {
      const size = brushImageSize();
      maskCtx.save();
      maskCtx.lineCap = "round";
      maskCtx.lineJoin = "round";
      maskCtx.lineWidth = size;
      maskCtx.strokeStyle = mode === "paint" ? "#ffffff" : "#000000";
      maskCtx.fillStyle = maskCtx.strokeStyle;
      maskCtx.beginPath();
      if (from) {
        maskCtx.moveTo(from.x, from.y);
        maskCtx.lineTo(to.x, to.y);
        maskCtx.stroke();
      } else {
        maskCtx.arc(to.x, to.y, size / 2, 0, Math.PI * 2);
        maskCtx.fill();
      }
      maskCtx.restore();
      draw();
    }

    function replaceMaskWithPolygon() {
      if (polygonPoints.length < 3) return;
      maskCtx.save();
      maskCtx.clearRect(0, 0, naturalWidth, naturalHeight);
      maskCtx.fillStyle = "#ffffff";
      maskCtx.beginPath();
      maskCtx.moveTo(polygonPoints[0].x, polygonPoints[0].y);
      for (const point of polygonPoints.slice(1)) {
        maskCtx.lineTo(point.x, point.y);
      }
      maskCtx.closePath();
      maskCtx.fill();
      maskCtx.restore();
    }

    function syncPolygonFromMask() {
      if (!naturalWidth || !naturalHeight) return;
      const step = Math.max(1, Math.floor(Math.max(naturalWidth, naturalHeight) / 900));
      const gridWidth = Math.ceil(naturalWidth / step);
      const gridHeight = Math.ceil(naturalHeight / step);
      const imageData = maskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
      const foreground = new Uint8Array(gridWidth * gridHeight);
      for (let gy = 0; gy < gridHeight; gy += 1) {
        const y = Math.min(naturalHeight - 1, Math.floor((gy + 0.5) * step));
        for (let gx = 0; gx < gridWidth; gx += 1) {
          const x = Math.min(naturalWidth - 1, Math.floor((gx + 0.5) * step));
          const offset = (y * naturalWidth + x) * 4;
          foreground[gy * gridWidth + gx] =
            imageData.data[offset] > 127 ||
            imageData.data[offset + 1] > 127 ||
            imageData.data[offset + 2] > 127
              ? 1
              : 0;
        }
      }

      const visited = new Uint8Array(gridWidth * gridHeight);
      let bestComponent = [];
      const queue = [];
      for (let i = 0; i < foreground.length; i += 1) {
        if (!foreground[i] || visited[i]) continue;
        const component = [];
        visited[i] = 1;
        queue.length = 0;
        queue.push(i);
        for (let head = 0; head < queue.length; head += 1) {
          const current = queue[head];
          component.push(current);
          const x = current % gridWidth;
          const y = Math.floor(current / gridWidth);
          const neighbors = [
            x > 0 ? current - 1 : -1,
            x + 1 < gridWidth ? current + 1 : -1,
            y > 0 ? current - gridWidth : -1,
            y + 1 < gridHeight ? current + gridWidth : -1,
          ];
          for (const neighbor of neighbors) {
            if (neighbor >= 0 && foreground[neighbor] && !visited[neighbor]) {
              visited[neighbor] = 1;
              queue.push(neighbor);
            }
          }
        }
        if (component.length > bestComponent.length) bestComponent = component;
      }

      if (!bestComponent.length) {
        polygonPoints = [];
        draggingPolygonIndex = null;
        draw();
        return 0;
      }

      let cx = 0;
      let cy = 0;
      const componentSet = new Set(bestComponent);
      const boundary = [];
      for (const index of bestComponent) {
        const gx = index % gridWidth;
        const gy = Math.floor(index / gridWidth);
        const px = Math.min(naturalWidth - 1, (gx + 0.5) * step);
        const py = Math.min(naturalHeight - 1, (gy + 0.5) * step);
        cx += px;
        cy += py;
        const touchesBackground =
          gx === 0 || gy === 0 || gx + 1 >= gridWidth || gy + 1 >= gridHeight ||
          !componentSet.has(index - 1) ||
          !componentSet.has(index + 1) ||
          !componentSet.has(index - gridWidth) ||
          !componentSet.has(index + gridWidth);
        if (touchesBackground) boundary.push({ x: px, y: py });
      }
      cx /= bestComponent.length;
      cy /= bestComponent.length;

      const binCount = Math.max(16, Math.min(96, Math.round(Math.sqrt(bestComponent.length) * 1.6)));
      const bins = new Array(binCount).fill(null);
      for (const point of boundary) {
        const angle = Math.atan2(point.y - cy, point.x - cx);
        const normalized = (angle + Math.PI) / (Math.PI * 2);
        const bin = Math.min(binCount - 1, Math.floor(normalized * binCount));
        const distance = Math.hypot(point.x - cx, point.y - cy);
        if (!bins[bin] || distance > bins[bin].distance) {
          bins[bin] = { x: point.x, y: point.y, angle, distance };
        }
      }

      const minSpacing = Math.max(step * 2, Math.max(naturalWidth, naturalHeight) / 160);
      let minX = naturalWidth - 1;
      let minY = naturalHeight - 1;
      let maxX = 0;
      let maxY = 0;
      for (const index of bestComponent) {
        const gx = index % gridWidth;
        const gy = Math.floor(index / gridWidth);
        const px = Math.min(naturalWidth - 1, (gx + 0.5) * step);
        const py = Math.min(naturalHeight - 1, (gy + 0.5) * step);
        minX = Math.min(minX, px);
        minY = Math.min(minY, py);
        maxX = Math.max(maxX, px);
        maxY = Math.max(maxY, py);
      }

      let points = bins
        .filter(Boolean)
        .sort((a, b) => a.angle - b.angle)
        .map((point) => ({ x: point.x, y: point.y }))
        .filter((point, index, all) => {
          if (all.length <= 18 || index === 0) return true;
          const previous = all[index - 1];
          return Math.hypot(point.x - previous.x, point.y - previous.y) >= minSpacing;
        });
      if (points.length < 3 && maxX > minX && maxY > minY) {
        points = [
          { x: minX, y: minY },
          { x: maxX, y: minY },
          { x: maxX, y: maxY },
          { x: minX, y: maxY },
        ];
      }
      polygonPoints = points.length >= 3 ? points : [];
      draggingPolygonIndex = null;
      draw();
      if (polygonPoints.length) {
        status(`已从当前 mask 同步多边形：${polygonPoints.length} 个顶点。`);
      }
      return polygonPoints.length;
    }

    function nearestPolygonVertex(point) {
      const threshold = Math.max(9 / zoomScale, 5);
      for (let i = polygonPoints.length - 1; i >= 0; i -= 1) {
        const vertex = polygonPoints[i];
        if (Math.hypot(vertex.x - point.x, vertex.y - point.y) <= threshold) {
          return i;
        }
      }
      return null;
    }

    function distanceToSegment(point, start, end) {
      const vx = end.x - start.x;
      const vy = end.y - start.y;
      const wx = point.x - start.x;
      const wy = point.y - start.y;
      const lengthSquared = vx * vx + vy * vy;
      if (lengthSquared === 0) return Math.hypot(point.x - start.x, point.y - start.y);
      const t = Math.max(0, Math.min(1, (wx * vx + wy * vy) / lengthSquared));
      const projectionX = start.x + t * vx;
      const projectionY = start.y + t * vy;
      return Math.hypot(point.x - projectionX, point.y - projectionY);
    }

    function nearestPolygonEdge(point) {
      if (polygonPoints.length < 2) return null;
      let best = { index: 0, distance: Infinity };
      for (let i = 0; i < polygonPoints.length; i += 1) {
        const start = polygonPoints[i];
        const end = polygonPoints[(i + 1) % polygonPoints.length];
        const distance = distanceToSegment(point, start, end);
        if (distance < best.distance) best = { index: i, distance };
      }
      return best;
    }

    function insertPolygonPoint(point) {
      if (polygonPoints.length < 3) {
        polygonPoints.push(point);
        draggingPolygonIndex = polygonPoints.length - 1;
        if (polygonPoints.length >= 3) replaceMaskWithPolygon();
        return;
      }
      const edge = nearestPolygonEdge(point);
      const insertIndex = edge ? edge.index + 1 : polygonPoints.length;
      polygonPoints.splice(insertIndex, 0, point);
      draggingPolygonIndex = insertIndex;
      replaceMaskWithPolygon();
      status(`已把新顶点插入最近边：${insertIndex} / ${polygonPoints.length}，保持单一闭合多边形。`);
    }

    function deletePolygonVertex(index) {
      if (index === null || index < 0 || index >= polygonPoints.length) return false;
      if (polygonPoints.length <= 3) {
        status("多边形至少需要 3 个顶点，不能继续删除。可用擦除区域修正 mask，或从 Mask 重建多边形。");
        return false;
      }
      polygonPoints.splice(index, 1);
      draggingPolygonIndex = null;
      replaceMaskWithPolygon();
      draw();
      status(`已删除顶点：${index + 1}，剩余 ${polygonPoints.length} 个顶点。`);
      return true;
    }

    function applyPolygonToMask(operation) {
      if (polygonPoints.length < 3) {
        status("多边形至少需要 3 个点。");
        return;
      }
      maskCtx.save();
      if (operation === "replace") {
        maskCtx.clearRect(0, 0, naturalWidth, naturalHeight);
      }
      maskCtx.fillStyle = operation === "erase" ? "#000000" : "#ffffff";
      maskCtx.beginPath();
      maskCtx.moveTo(polygonPoints[0].x, polygonPoints[0].y);
      for (const point of polygonPoints.slice(1)) {
        maskCtx.lineTo(point.x, point.y);
      }
      maskCtx.closePath();
      maskCtx.fill();
      maskCtx.restore();
      if (operation === "erase") {
        syncPolygonFromMask();
        status("已用多边形擦除 mask，并同步更新多边形。");
      } else if (operation === "replace") {
        status("已用多边形覆盖 mask。");
        draw();
      } else {
        syncPolygonFromMask();
        status("已将多边形区域加入 mask，并同步更新多边形。");
      }
    }

    function drawPolygonEditor() {
      if (!polygonPoints.length) return;
      ctx.save();
      ctx.lineWidth = 2 / Math.max(zoomScale, 0.01);
      ctx.strokeStyle = "#ffb000";
      ctx.fillStyle = "rgba(255, 176, 0, 0.16)";
      ctx.beginPath();
      ctx.moveTo(polygonPoints[0].x, polygonPoints[0].y);
      for (const point of polygonPoints.slice(1)) {
        ctx.lineTo(point.x, point.y);
      }
      if (polygonPoints.length >= 3) ctx.closePath();
      ctx.stroke();
      if (polygonPoints.length >= 3) ctx.fill();

      polygonPoints.forEach((point, index) => {
        const vertexRadius = 5 / Math.max(zoomScale, 0.01);
        ctx.beginPath();
        ctx.fillStyle = index === draggingPolygonIndex ? "#ffffff" : "#ffb000";
        ctx.strokeStyle = "#1f2937";
        ctx.arc(point.x, point.y, vertexRadius, 0, Math.PI * 2);
        ctx.fill();
        ctx.stroke();
      });
      ctx.restore();
    }

    function draw() {
      if (!naturalWidth || !naturalHeight) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0);
      if (!overlayReady) return;

      const alpha = Number(opacityEl.value) / 100;
      const maskData = maskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
      const overlay = overlayCtx.createImageData(naturalWidth, naturalHeight);
      for (let i = 0; i < maskData.data.length; i += 4) {
        if (maskData.data[i] > 127) {
          overlay.data[i] = 0;
          overlay.data[i + 1] = 184;
          overlay.data[i + 2] = 212;
          overlay.data[i + 3] = Math.round(255 * alpha);
        }
      }
      overlayCtx.putImageData(overlay, 0, 0);
      ctx.drawImage(overlayCanvas, 0, 0);

      drawPolygonEditor();

      if (cursorPoint && mode === "polygon") {
        ctx.save();
        const cursorRadius = 5 / Math.max(zoomScale, 0.01);
        const crossSize = 10 / Math.max(zoomScale, 0.01);
        ctx.strokeStyle = "#ffb000";
        ctx.lineWidth = 2 / Math.max(zoomScale, 0.01);
        ctx.beginPath();
        ctx.arc(cursorPoint.x, cursorPoint.y, cursorRadius, 0, Math.PI * 2);
        ctx.moveTo(cursorPoint.x - crossSize, cursorPoint.y);
        ctx.lineTo(cursorPoint.x + crossSize, cursorPoint.y);
        ctx.moveTo(cursorPoint.x, cursorPoint.y - crossSize);
        ctx.lineTo(cursorPoint.x, cursorPoint.y + crossSize);
        ctx.stroke();
        ctx.restore();
      } else if (cursorPoint) {
        const radius = brushImageSize() / 2;
        ctx.save();
        ctx.strokeStyle = mode === "paint" ? "#00b8d4" : "#ffcc00";
        ctx.lineWidth = Math.max(2, 2 / zoomScale);
        ctx.beginPath();
        ctx.arc(cursorPoint.x, cursorPoint.y, radius, 0, Math.PI * 2);
        ctx.stroke();
        ctx.restore();
      }
    }

    function renderRecordList() {
      recordList.innerHTML = "";
      records.forEach((record, index) => {
        const item = document.createElement("div");
        item.className = `record ${index === currentIndex ? "active" : ""}`;
        const hasMask = record.has_web_refined_mask || record.has_sam2_mask || record.has_medsam2_mask || record.has_refined_mask;
        const mark = record.has_web_refined_mask ? "已修正" : (hasMask ? "可修正" : "无 mask");
        item.innerHTML = `<b>${record.image_id}</b> · <span class="badge">${mark}</span><small>${record.image_path}</small>`;
        item.onclick = () => loadRecord(index);
        recordList.appendChild(item);
      });
    }

    function loadImage(src) {
      return new Promise((resolve, reject) => {
        const img = new Image();
        img.onload = () => resolve(img);
        img.onerror = reject;
        img.src = src;
      });
    }

    function polygonPointsFromPayload(payload) {
      const polygons = payload?.polygons || [];
      const polygon = polygons.find((item) => item.is_primary) || polygons[0];
      const points = polygon?.points || [];
      return points
        .filter((point) => Array.isArray(point) && point.length >= 2)
        .map((point) => ({ x: Number(point[0]), y: Number(point[1]) }))
        .filter((point) => Number.isFinite(point.x) && Number.isFinite(point.y));
    }

    async function loadPolygonForKind(record, kind) {
      try {
        const response = await fetch(`/polygon?kind=${kind}&image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`);
        if (!response.ok) return 0;
        const payload = await response.json();
        const points = polygonPointsFromPayload(payload);
        if (points.length < 3) return 0;
        polygonPoints = points;
        draggingPolygonIndex = null;
        // Keep the original preannotation mask intact on load. Polygon controls
        // should only modify the mask after an explicit edit/apply action.
        return polygonPoints.length;
      } catch (error) {
        return 0;
      }
    }

    async function loadMaskIntoCanvas(record, preferSaved = true) {
      maskCtx.clearRect(0, 0, maskCanvas.width, maskCanvas.height);
      const candidates = [];
      if (preferSaved && record.has_web_refined_mask) candidates.push(["web_refined", "已保存人工修正"]);
      if (record.has_sam2_mask) candidates.push(["sam2", "SAM2 预标注"]);
      if (record.has_medsam2_mask) candidates.push(["medsam2", "MedSAM2 预标注"]);
      if (record.has_refined_mask) candidates.push(["refined", "manifest refined mask"]);
      for (const [kind, label] of candidates) {
        try {
          const mask = await loadImage(`/mask?kind=${kind}&image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`);
          maskCtx.drawImage(mask, 0, 0, naturalWidth, naturalHeight);
          const imageData = maskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
          for (let i = 0; i < imageData.data.length; i += 4) {
            const value = imageData.data[i] > 127 || imageData.data[i + 1] > 127 || imageData.data[i + 2] > 127 ? 255 : 0;
            imageData.data[i] = value;
            imageData.data[i + 1] = value;
            imageData.data[i + 2] = value;
            imageData.data[i + 3] = 255;
          }
          maskCtx.putImageData(imageData, 0, 0);
          return { label, kind };
        } catch (error) {
          // Try the next available mask source.
        }
      }
      return { label: "空白 mask", kind: "" };
    }

    function polygonPayloadFromCurrentMask(record) {
      const points = polygonPoints.map((point) => [Math.round(point.x * 100) / 100, Math.round(point.y * 100) / 100]);
      const imageData = maskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
      let area = 0;
      for (let i = 0; i < imageData.data.length; i += 4) {
        if (imageData.data[i] > 127 || imageData.data[i + 1] > 127 || imageData.data[i + 2] > 127) area += 1;
      }
      const xs = points.map((point) => point[0]);
      const ys = points.map((point) => point[1]);
      const bbox = points.length
        ? [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)].map((value) => Math.round(value))
        : [0, 0, 0, 0];
      return {
        image_id: record.image_id,
        source: "web_refined_polygon",
        model_name: "human_refined",
        mask_path: record.web_refined_mask_path || "",
        image_size: { width: naturalWidth, height: naturalHeight },
        polygons: points.length >= 3
          ? [{ label: "wound", is_primary: true, points, bbox, area_px: area }]
          : [],
      };
    }

    async function loadRecord(index) {
      if (index < 0 || index >= records.length) return;
      const token = loadToken + 1;
      loadToken = token;
      overlayReady = false;
      currentIndex = index;
      const record = currentRecord();
      cursorPoint = null;
      polygonPoints = [];
      draggingPolygonIndex = null;
      status(`正在载入：${record.image_id}`);
      image = await loadImage(`/image?image_id=${encodeURIComponent(record.image_id)}`);
      if (token !== loadToken) return;
      naturalWidth = image.naturalWidth;
      naturalHeight = image.naturalHeight;
      canvas.width = naturalWidth;
      canvas.height = naturalHeight;
      maskCanvas.width = naturalWidth;
      maskCanvas.height = naturalHeight;
      overlayCanvas.width = naturalWidth;
      overlayCanvas.height = naturalHeight;
      maskCtx.clearRect(0, 0, naturalWidth, naturalHeight);
      overlayCtx.clearRect(0, 0, naturalWidth, naturalHeight);
      fitToWindow();
      draw();
      await nextFrame();
      if (token !== loadToken) return;
      const source = await loadMaskIntoCanvas(record, true);
      if (token !== loadToken) return;
      const polygonCount = source.kind ? await loadPolygonForKind(record, source.kind) : syncPolygonFromMask();
      if (token !== loadToken) return;
      const finalPolygonCount = polygonCount || syncPolygonFromMask();
      if (token !== loadToken) return;
      overlayReady = true;
      renderRecordList();
      draw();
      status(`当前：${record.image_id}，mask 来源：${source.label}，多边形顶点：${finalPolygonCount || 0}`);
    }

    async function refreshRecords(keepIndex = true) {
      const response = await fetch("/api/records");
      const payload = await response.json();
      const currentId = currentRecord()?.image_id;
      records = payload.records || [];
      if (keepIndex && currentId) {
        const nextIndex = records.findIndex((record) => record.image_id === currentId);
        currentIndex = nextIndex >= 0 ? nextIndex : currentIndex;
      }
      renderRecordList();
    }

    async function saveMask() {
      const record = currentRecord();
      const response = await fetch("/api/refined-mask", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          image_id: record.image_id,
          mask_png: maskCanvas.toDataURL("image/png"),
          polygon: polygonPayloadFromCurrentMask(record),
        }),
      });
      if (!response.ok) {
        const payload = await response.json();
        status(`保存失败：${payload.error || response.statusText}`);
        return;
      }
      const payload = await response.json();
      status(`已保存人工修正 mask：${payload.refined_mask_path}；polygon：${payload.refined_polygon_path || "未保存"}`);
      await refreshRecords(true);
    }

    canvas.addEventListener("dblclick", (event) => {
      if (mode !== "polygon") return;
      event.preventDefault();
      const point = imagePointFromEvent(event);
      const vertexIndex = nearestPolygonVertex(point);
      if (vertexIndex === null) {
        status("双击位置附近没有可删除的多边形顶点。");
        return;
      }
      deletePolygonVertex(vertexIndex);
    });

    canvas.addEventListener("pointerdown", (event) => {
      event.preventDefault();
      canvas.setPointerCapture(event.pointerId);
      const point = imagePointFromEvent(event);
      cursorPoint = point;
      if (mode === "polygon") {
        const vertexIndex = nearestPolygonVertex(point);
        if (vertexIndex !== null) {
          draggingPolygonIndex = vertexIndex;
          polygonPoints[vertexIndex] = point;
          if (polygonPoints.length >= 3) replaceMaskWithPolygon();
        } else {
          insertPolygonPoint(point);
        }
        draw();
        return;
      }
      isDrawing = true;
      lastPoint = point;
      drawBrushLine(null, point);
    });
    canvas.addEventListener("pointermove", (event) => {
      cursorPoint = imagePointFromEvent(event);
      if (mode === "polygon") {
        if (draggingPolygonIndex !== null) {
          polygonPoints[draggingPolygonIndex] = cursorPoint;
          replaceMaskWithPolygon();
        }
        draw();
        return;
      }
      if (isDrawing) {
        drawBrushLine(lastPoint, cursorPoint);
        lastPoint = cursorPoint;
      } else {
        draw();
      }
    });
    canvas.addEventListener("pointerup", () => {
      const shouldSyncPolygon = isDrawing && mode !== "polygon";
      isDrawing = false;
      lastPoint = null;
      if (mode === "polygon" && draggingPolygonIndex !== null && polygonPoints.length >= 3) {
        replaceMaskWithPolygon();
      }
      draggingPolygonIndex = null;
      if (shouldSyncPolygon) {
        syncPolygonFromMask();
      } else {
        draw();
      }
    });
    canvas.addEventListener("pointerleave", () => {
      cursorPoint = null;
      const shouldSyncPolygon = isDrawing && mode !== "polygon";
      isDrawing = false;
      if (mode === "polygon" && draggingPolygonIndex !== null && polygonPoints.length >= 3) {
        replaceMaskWithPolygon();
      }
      draggingPolygonIndex = null;
      if (shouldSyncPolygon) {
        syncPolygonFromMask();
      } else {
        draw();
      }
    });

    paintBtn.onclick = () => setMode("paint");
    eraseBtn.onclick = () => setMode("erase");
    polygonBtn.onclick = () => setMode("polygon");
    document.getElementById("applyPolyAddBtn").onclick = () => applyPolygonToMask("replace");
    document.getElementById("applyPolyEraseBtn").onclick = () => applyPolygonToMask("erase");
    document.getElementById("undoPolyBtn").onclick = () => {
      polygonPoints.pop();
      if (polygonPoints.length >= 3) {
        replaceMaskWithPolygon();
        draw();
      } else {
        syncPolygonFromMask();
      }
    };
    document.getElementById("clearPolyBtn").onclick = () => {
      syncPolygonFromMask();
      status("已从当前 mask 重建多边形。");
    };
    document.getElementById("fitBtn").onclick = () => fitToWindow();
    document.getElementById("actualBtn").onclick = () => setZoom(1);
    document.getElementById("zoomOutBtn").onclick = () => setZoom(zoomScale / 1.25);
    document.getElementById("zoomInBtn").onclick = () => setZoom(zoomScale * 1.25);
    document.getElementById("prevBtn").onclick = () => loadRecord(currentIndex - 1);
    document.getElementById("nextBtn").onclick = () => loadRecord(currentIndex + 1);
    document.getElementById("saveBtn").onclick = () => saveMask();
    document.getElementById("resetBtn").onclick = async () => {
      overlayReady = false;
      draw();
      const source = await loadMaskIntoCanvas(currentRecord(), false);
      const polygonCount = source.kind ? await loadPolygonForKind(currentRecord(), source.kind) : syncPolygonFromMask();
      overlayReady = true;
      draw();
      status(`已重载：${source.label}，多边形顶点：${polygonCount || 0}`);
    };
    brushSizeEl.oninput = () => { brushLabel.textContent = `${brushSizeEl.value}px`; draw(); };
    opacityEl.oninput = () => { opacityLabel.textContent = `${opacityEl.value}%`; draw(); };

    canvas.parentElement.addEventListener("wheel", (event) => {
      if (!(event.ctrlKey || event.metaKey)) return;
      event.preventDefault();
      setZoom(event.deltaY < 0 ? zoomScale * 1.12 : zoomScale / 1.12);
    }, { passive: false });

    window.addEventListener("keydown", (event) => {
      if (event.key === "a") setMode("paint");
      if (event.key === "e") setMode("erase");
      if (event.key === "g") setMode("polygon");
      if (event.key === "Enter" && mode === "polygon") {
        event.preventDefault();
        applyPolygonToMask("replace");
      }
      if (event.key === "Backspace" && mode === "polygon") {
        event.preventDefault();
        polygonPoints.pop();
        if (polygonPoints.length >= 3) {
          replaceMaskWithPolygon();
          draw();
        } else {
          syncPolygonFromMask();
        }
      }
      if (event.key === "f") fitToWindow();
      if (event.key === "0") setZoom(1);
      if (event.key === "=" || event.key === "+") setZoom(zoomScale * 1.25);
      if (event.key === "-") setZoom(zoomScale / 1.25);
      if (event.key === "ArrowLeft") loadRecord(currentIndex - 1);
      if (event.key === "ArrowRight") loadRecord(currentIndex + 1);
      if (event.key === "s" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        saveMask();
      }
    });

    window.addEventListener("resize", () => {
      if (Math.abs(zoomScale - fitScale) < 0.02) requestAnimationFrame(fitToWindow);
    });

    async function init() {
      await refreshRecords(false);
      if (!records.length) {
        status("manifest 中没有图像。");
        return;
      }
      const requestedImageId = new URLSearchParams(window.location.search).get("image_id");
      const requestedIndex = requestedImageId ? records.findIndex((record) => record.image_id === requestedImageId) : -1;
      await loadRecord(requestedIndex >= 0 ? requestedIndex : 0);
    }

    init();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
