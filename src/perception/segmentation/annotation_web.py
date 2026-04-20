"""Lightweight web prompt annotator for wound segmentation pre-annotation."""

from __future__ import annotations

import argparse
import json
import logging
import mimetypes
import tempfile
from dataclasses import asdict
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from .manifest import SegmentationManifestRecord, load_manifest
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

    def __init__(self, manifest_path: Path, prompts_path: Path) -> None:
        self.manifest_path = manifest_path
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


class PromptAnnotationHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the prompt annotation tool."""

    server: "PromptAnnotationHTTPServer"

    def do_GET(self) -> None:  # noqa: N802 - stdlib callback name
        """Serve the annotation UI, manifest API, and image bytes."""

        parsed = urlparse(self.path)
        if parsed.path == "/":
            self._send_text(HTML_PAGE, content_type="text/html; charset=utf-8")
            return
        if parsed.path == "/api/records":
            self._send_json({"records": self.server.state.records_payload()})
            return
        if parsed.path == "/api/prompts":
            self._send_json(self.server.state.prompt_store.to_json_payload())
            return
        if parsed.path == "/image":
            image_id = parse_qs(parsed.query).get("image_id", [""])[0]
            self._send_image(image_id)
            return
        self._send_error(HTTPStatus.NOT_FOUND, "Not found")

    def do_POST(self) -> None:  # noqa: N802 - stdlib callback name
        """Persist one image prompt from the browser."""

        parsed = urlparse(self.path)
        if parsed.path != "/api/prompts":
            self._send_error(HTTPStatus.NOT_FOUND, "Not found")
            return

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

        self.send_response(HTTPStatus.OK)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_json(self, payload: object, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send JSON response."""

        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_text(self, content: str, *, content_type: str, status: HTTPStatus = HTTPStatus.OK) -> None:
        """Send text response."""

        data = content.encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def _send_error(self, status: HTTPStatus, message: str) -> None:
        """Send a small JSON error response."""

        self._send_json({"error": message}, status=status)


class PromptAnnotationHTTPServer(ThreadingHTTPServer):
    """Threading HTTP server carrying annotation state."""

    def __init__(self, address: tuple[str, int], state: AnnotationServerState) -> None:
        super().__init__(address, PromptAnnotationHandler)
        self.state = state


def run_server(manifest_path: Path, prompts_path: Path, host: str, port: int) -> None:
    """Run the prompt annotation web server."""

    state = AnnotationServerState(manifest_path, prompts_path)
    server = PromptAnnotationHTTPServer((host, port), state)
    LOGGER.info("Loaded %s manifest records", len(state.records))
    LOGGER.info("Prompt JSON: %s", prompts_path)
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
    parser.add_argument("--host", default="127.0.0.1", help="Bind host. Use 0.0.0.0 for remote SSH access.")
    parser.add_argument("--port", type=int, default=7861, help="Bind port.")
    return parser.parse_args()


def main() -> None:
    """CLI entry point."""

    logging.basicConfig(level=logging.INFO, format="%(levelname)s:%(name)s:%(message)s")
    args = parse_args()
    run_server(args.manifest, args.prompts_json, args.host, args.port)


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
    body {
      margin: 0;
      font-family: "Avenir Next", "PingFang SC", "Microsoft YaHei", sans-serif;
      background: radial-gradient(circle at top left, #fff7df 0, var(--bg) 40%, #e9f0ec 100%);
      color: var(--ink);
    }
    header {
      padding: 18px 24px;
      border-bottom: 1px solid var(--line);
      background: rgba(255, 250, 240, 0.88);
      backdrop-filter: blur(8px);
      position: sticky;
      top: 0;
      z-index: 10;
    }
    h1 { margin: 0 0 6px; font-size: 22px; }
    .layout {
      display: grid;
      grid-template-columns: 320px minmax(0, 1fr);
      min-height: calc(100vh - 78px);
    }
    aside {
      padding: 16px;
      border-right: 1px solid var(--line);
      background: rgba(255, 250, 240, 0.74);
      overflow: auto;
    }
    main { padding: 18px; overflow: auto; }
    .card {
      background: rgba(255, 250, 240, 0.9);
      border: 1px solid var(--line);
      border-radius: 16px;
      box-shadow: 0 10px 28px rgba(32, 33, 36, 0.08);
      padding: 14px;
      margin-bottom: 14px;
    }
    .toolbar {
      display: flex;
      flex-wrap: wrap;
      gap: 8px;
      align-items: center;
      margin-bottom: 12px;
    }
    button, select {
      border: 1px solid var(--line);
      background: #fffdf6;
      color: var(--ink);
      border-radius: 999px;
      padding: 8px 12px;
      cursor: pointer;
      font-weight: 650;
    }
    button.active { background: var(--dark); color: white; border-color: var(--dark); }
    button.primary { background: var(--green); color: white; border-color: var(--green); }
    button.warn { background: #fff3cd; border-color: #f3c76b; }
    button.danger { background: #ffe8e8; border-color: #ffb4b4; }
    .record-list {
      display: grid;
      gap: 8px;
      max-height: 40vh;
      overflow: auto;
    }
    .record {
      padding: 10px 12px;
      border: 1px solid var(--line);
      border-radius: 12px;
      cursor: pointer;
      background: #fffdf6;
    }
    .record.active { outline: 3px solid rgba(0, 161, 82, 0.22); border-color: var(--green); }
    .record small { display: block; color: var(--muted); overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
    .canvas-wrap {
      position: relative;
      display: inline-block;
      max-width: 100%;
      background: #111;
      border-radius: 16px;
      overflow: hidden;
      border: 1px solid #303030;
    }
    canvas {
      display: block;
      max-width: 100%;
      height: auto;
      cursor: crosshair;
    }
    .hint, .status, li { color: var(--muted); line-height: 1.55; }
    .status { min-height: 24px; font-weight: 650; }
    .json-box {
      width: 100%;
      min-height: 150px;
      font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
      font-size: 12px;
      border: 1px solid var(--line);
      border-radius: 12px;
      padding: 10px;
      background: #fffdf6;
    }
    .legend {
      display: flex;
      flex-wrap: wrap;
      gap: 10px;
      margin-top: 8px;
      color: var(--muted);
      font-size: 13px;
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
      .layout { grid-template-columns: 1fr; }
      aside { border-right: 0; border-bottom: 1px solid var(--line); }
    }
  </style>
</head>
<body>
  <header>
    <h1>伤口分割 Prompt 标注工具</h1>
    <div class="hint">目标是给 SAM2 一个明确的伤口位置限制：一个紧框、少量正点、少量负点，而不是人工精细画 mask。</div>
  </header>
  <div class="layout">
    <aside>
      <section class="card">
        <h2>操作建议</h2>
        <ol>
          <li>先选 <b>Box</b>，在图上拖出一个尽量贴近完整伤口的矩形。</li>
          <li>再选 <b>正点</b>，点在确定属于伤口的位置，例如红色肉芽、黄色腐肉、黑色坏死或创面内部。</li>
          <li>最后选 <b>负点</b>，点在模型容易扩出去的地方，例如正常皮肤、尺子、手套、背景布、敷料。</li>
          <li>每张图建议：1 个 box + 1 到 3 个正点 + 2 到 5 个负点。</li>
          <li>伤口分割需要形成一块完整区域；如果有多个独立伤口，建议先给主伤口单独标注。</li>
        </ol>
        <div class="legend">
          <span><span class="dot" style="background: var(--amber);"></span>Box</span>
          <span><span class="dot" style="background: var(--green);"></span>正点</span>
          <span><span class="dot" style="background: var(--blue);"></span>负点</span>
        </div>
      </section>
      <section class="card">
        <h2>图像列表</h2>
        <div id="recordList" class="record-list"></div>
      </section>
    </aside>
    <main>
      <section class="card">
        <div class="toolbar">
          <button id="boxBtn" class="active">Box：拖拽矩形</button>
          <button id="posBtn">正点：伤口内</button>
          <button id="negBtn">负点：非伤口</button>
          <button id="undoBtn" class="warn">撤销点</button>
          <button id="clearBtn" class="danger">清空本图</button>
          <button id="saveBtn" class="primary">保存 Prompt</button>
          <button id="prevBtn">上一张</button>
          <button id="nextBtn">下一张</button>
        </div>
        <div id="status" class="status"></div>
        <div class="canvas-wrap">
          <canvas id="canvas"></canvas>
        </div>
      </section>
      <section class="card">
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
    const buttons = {
      box: document.getElementById("boxBtn"),
      pos: document.getElementById("posBtn"),
      neg: document.getElementById("negBtn"),
    };

    let records = [];
    let currentIndex = 0;
    let mode = "box";
    let image = new Image();
    let naturalWidth = 0;
    let naturalHeight = 0;
    let prompt = { bounding_box: null, points: [] };
    let boxStart = null;
    let draftBox = null;

    function setMode(nextMode) {
      mode = nextMode;
      Object.entries(buttons).forEach(([key, button]) => button.classList.toggle("active", key === mode));
      status(`当前模式：${mode === "box" ? "拖拽 box" : mode === "pos" ? "点击正点" : "点击负点"}`);
    }

    function status(message) {
      statusEl.textContent = message;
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
      const scaleX = naturalWidth / rect.width;
      const scaleY = naturalHeight / rect.height;
      return {
        x: Math.round((event.clientX - rect.left) * scaleX),
        y: Math.round((event.clientY - rect.top) * scaleY),
      };
    }

    function draw() {
      if (!image.complete || !naturalWidth || !naturalHeight) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(image, 0, 0);
      drawBox(prompt.bounding_box, "#f59f00", "Box");
      if (draftBox) drawBox(draftBox, "#ffdd57", "Draft");
      prompt.points.forEach((point) => drawPoint(point.x, point.y, point.is_positive));
      jsonBox.value = JSON.stringify(prompt, null, 2);
    }

    function drawBox(box, color, label) {
      if (!box) return;
      const [x1, y1, x2, y2] = box;
      ctx.save();
      ctx.strokeStyle = color;
      ctx.lineWidth = Math.max(3, Math.round(Math.min(naturalWidth, naturalHeight) / 250));
      ctx.setLineDash([]);
      ctx.strokeRect(x1, y1, x2 - x1, y2 - y1);
      ctx.fillStyle = color;
      ctx.globalAlpha = 0.86;
      ctx.fillRect(x1, Math.max(0, y1 - 24), ctx.measureText(label).width + 18, 22);
      ctx.globalAlpha = 1;
      ctx.fillStyle = "#fff";
      ctx.font = "18px sans-serif";
      ctx.fillText(label, x1 + 8, Math.max(18, y1 - 7));
      ctx.restore();
    }

    function drawPoint(x, y, isPositive) {
      const radius = Math.max(8, Math.round(Math.min(naturalWidth, naturalHeight) / 90));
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

    function renderRecordList() {
      recordList.innerHTML = "";
      records.forEach((record, index) => {
        const item = document.createElement("div");
        item.className = `record ${index === currentIndex ? "active" : ""}`;
        const marked = record.prompt && (record.prompt.bounding_box || record.prompt.points?.length) ? "已标" : "未标";
        item.innerHTML = `<b>${record.image_id}</b> · ${marked}<small>${record.image_path}</small>`;
        item.onclick = () => loadRecord(index);
        recordList.appendChild(item);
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
        canvas.width = naturalWidth;
        canvas.height = naturalHeight;
        draw();
      };
      image.src = `/image?image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`;
      renderRecordList();
      status(`正在标注：${record.image_id}`);
    }

    canvas.addEventListener("mousedown", (event) => {
      const point = canvasPoint(event);
      if (mode === "box") {
        boxStart = point;
        draftBox = [point.x, point.y, point.x, point.y];
      }
    });

    canvas.addEventListener("mousemove", (event) => {
      if (!boxStart || mode !== "box") return;
      const point = canvasPoint(event);
      draftBox = [
        Math.min(boxStart.x, point.x),
        Math.min(boxStart.y, point.y),
        Math.max(boxStart.x, point.x),
        Math.max(boxStart.y, point.y),
      ];
      draw();
    });

    canvas.addEventListener("mouseup", (event) => {
      const point = canvasPoint(event);
      if (mode === "box" && boxStart) {
        prompt.bounding_box = [
          Math.min(boxStart.x, point.x),
          Math.min(boxStart.y, point.y),
          Math.max(boxStart.x, point.x),
          Math.max(boxStart.y, point.y),
        ];
        boxStart = null;
        draftBox = null;
      } else if (mode === "pos" || mode === "neg") {
        prompt.points.push({ x: point.x, y: point.y, is_positive: mode === "pos" });
      }
      draw();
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
    document.getElementById("prevBtn").onclick = () => loadRecord(currentIndex - 1);
    document.getElementById("nextBtn").onclick = () => loadRecord(currentIndex + 1);
    document.getElementById("saveBtn").onclick = async () => {
      const record = currentRecord();
      const response = await fetch("/api/prompts", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ image_id: record.image_id, ...prompt }),
      });
      if (!response.ok) {
        const payload = await response.json();
        status(`保存失败：${payload.error || response.statusText}`);
        return;
      }
      record.prompt = clonePrompt(prompt);
      renderRecordList();
      status(`已保存：${record.image_id}`);
    };

    window.addEventListener("keydown", (event) => {
      if (event.key === "b") setMode("box");
      if (event.key === "p") setMode("pos");
      if (event.key === "n") setMode("neg");
      if (event.key === "s" && (event.metaKey || event.ctrlKey)) {
        event.preventDefault();
        document.getElementById("saveBtn").click();
      }
      if (event.key === "ArrowLeft") loadRecord(currentIndex - 1);
      if (event.key === "ArrowRight") loadRecord(currentIndex + 1);
    });

    async function init() {
      const response = await fetch("/api/records");
      const payload = await response.json();
      records = payload.records || [];
      if (!records.length) {
        status("manifest 中没有图像。");
        return;
      }
      loadRecord(0);
    }

    init();
  </script>
</body>
</html>
"""


if __name__ == "__main__":
    main()
