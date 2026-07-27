export function initLegacyAnnotator() {
    const canvas = document.getElementById("canvas");
    const ctx = canvas.getContext("2d");
    const statusEl = document.getElementById("status");
    const jsonBox = document.getElementById("jsonBox");
    const recordList = document.getElementById("recordList");
    const patientFilterInput = document.getElementById("recordPatientFilter");
    const statusFilterSelect = document.getElementById("recordStatusFilter");
    const filterSummary = document.getElementById("recordFilterSummary");
    const flowToggleBtn = document.getElementById("flowToggleBtn");
    const flowDetails = document.getElementById("flowDetails");
    const openImageLink = document.getElementById("openImageLink");
    const openSam2MaskLink = document.getElementById("openSam2MaskLink");
    const importImagesBtn = document.getElementById("importImagesBtn");
    const importImagesInput = document.getElementById("importImagesInput");
    const promptToolbar = document.getElementById("promptToolbar");
    const toastHost = document.getElementById("toastHost");
    const preannotationToolbar = document.getElementById("preannotationToolbar");
    const refineToolbar = document.getElementById("refineToolbar");
    const stepSavePromptBtn = document.getElementById("stepSavePromptBtn");
    const runSam2Btn = document.getElementById("runSam2Btn");
    const sam2UnavailableHint = document.getElementById("sam2UnavailableHint");
    const refineBrushSizeEl = document.getElementById("refineBrushSize");
    const refineBrushLabel = document.getElementById("refineBrushLabel");
    const refineOpacityEl = document.getElementById("refineOpacity");
    const refineOpacityLabel = document.getElementById("refineOpacityLabel");
    const refineBrightnessEl = document.getElementById("refineBrightness");
    const refineBrightnessLabel = document.getElementById("refineBrightnessLabel");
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
    const stepCards = {
      annotate: document.getElementById("stepCardAnnotate"),
      result: document.getElementById("stepCardResult"),
      refine: document.getElementById("stepCardRefine"),
    };

    const stepToolButtons = {
      result: document.getElementById("stepResultBtn"),
      refined_result: document.getElementById("stepRefinedResultBtn"),
      triple_compare: document.getElementById("stepTripleCompareBtn"),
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
    const collapsedImportGroups = new Set();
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

    function stageForView(nextViewMode) {
      if (nextViewMode === "annotate") return "annotate";
      if (nextViewMode === "result") return "result";
      return "refine";
    }

    function setMode(nextMode) {
      mode = nextMode;
      Object.entries(buttons).forEach(([key, button]) => button.classList.toggle("active", key === mode));
      status(`当前模式：${mode === "box" ? "拖拽 box" : mode === "pos" ? "点击正点" : "点击负点"}`);
    }

    function setViewMode(nextViewMode, { force = false } = {}) {
      if (viewMode === nextViewMode && !force) return;
      const viewport = captureViewport();
      viewMode = nextViewMode;
      const activeStage = stageForView(viewMode);
      Object.entries(stepCards).forEach(([key, card]) => card?.classList.toggle("active", key === activeStage));
      Object.entries(stepToolButtons).forEach(([key, button]) => button?.classList.toggle("active", key === viewMode));
      promptToolbar.classList.toggle("open", activeStage === "annotate");
      promptToolbar.setAttribute("aria-hidden", String(activeStage !== "annotate"));
      preannotationToolbar.classList.toggle("open", activeStage === "result");
      preannotationToolbar.setAttribute("aria-hidden", String(activeStage !== "result"));
      refineToolbar.classList.toggle("open", activeStage === "refine");
      refineToolbar.setAttribute("aria-hidden", String(activeStage !== "refine"));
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

    function showToast(message, type = "success") {
      if (!toastHost) return;
      const toast = document.createElement("div");
      toast.className = `toast ${type}`;
      toast.textContent = message;
      toastHost.appendChild(toast);
      requestAnimationFrame(() => toast.classList.add("show"));
      window.setTimeout(() => {
        toast.classList.remove("show");
        window.setTimeout(() => toast.remove(), 180);
      }, 2600);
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
      const activeWidth = viewMode === "triple_compare" ? naturalWidth * 3 : naturalWidth;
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

    function focusPointForCurrentView() {
      const box = normalizeBox(prompt.bounding_box);
      if (box) {
        const [x1, y1, x2, y2] = box;
        return {
          x: (x1 + x2) / 2,
          y: (y1 + y2) / 2,
        };
      }
      return {
        x: naturalWidth / 2,
        y: naturalHeight / 2,
      };
    }

    function scrollViewportToPoint(point) {
      const wrap = canvas.parentElement;
      wrap.scrollLeft = Math.max(0, point.x * zoomScale - wrap.clientWidth / 2);
      wrap.scrollTop = Math.max(0, point.y * zoomScale - wrap.clientHeight / 2);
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
      zoomScale = viewport.zoom;
      applyCanvasDisplaySize();
      scrollViewportToPoint({ x: viewport.imageX, y: viewport.imageY });
      status(`${viewLabel()}：${currentRecord()?.image_id || ""} · 缩放 ${Math.round(zoomScale * 100)}%`);
    }

    function fitToWindow({ focusPrompt = true } = {}) {
      if (!naturalWidth || !naturalHeight) return;
      const wrap = canvas.parentElement;
      const padding = 8;
      const availableWidth = Math.max(160, wrap.clientWidth - padding);
      const availableHeight = Math.max(160, wrap.clientHeight - padding);
      fitScale = Math.min(availableWidth / canvas.width, availableHeight / canvas.height, 1);
      setZoom(fitScale, { keepCenter: false });
      if (focusPrompt) {
        scrollViewportToPoint(focusPointForCurrentView());
      } else {
        wrap.scrollLeft = 0;
        wrap.scrollTop = 0;
      }
    }

    function viewLabel() {
      if (viewMode === "result") return "预标注结果";
      if (viewMode === "refine") return "人工精修";
      if (viewMode === "refined_result") return "修正结果";
      if (viewMode === "triple_compare") return "三图对比";
      return "正在标注";
    }

    function resetCanvasSize() {
      if (!naturalWidth || !naturalHeight) return;
      canvas.width = viewMode === "triple_compare" ? naturalWidth * 3 : naturalWidth;
      canvas.height = naturalHeight;
    }

    function draw() {
      if (!image.complete || !naturalWidth || !naturalHeight) return;
      ctx.clearRect(0, 0, canvas.width, canvas.height);
      if (viewMode === "refine") {
        drawRefineScene(0);
      } else if (viewMode === "refined_result") {
        drawRefinedResultScene(0);
      } else if (viewMode === "triple_compare") {
        drawOriginalScene(0);
        drawResultScene(naturalWidth, { showPrompt: false });
        drawRefinedResultScene(naturalWidth * 2);
        drawPanelTitle("原图", 0);
        drawPanelTitle("SAM2 预标注", naturalWidth);
        drawPanelTitle("人工修正 refined mask", naturalWidth * 2);
      } else if (viewMode === "result") {
        drawResultScene(0, { showPrompt: false });
      } else {
        drawAnnotationScene(0);
      }
      jsonBox.value = JSON.stringify(prompt, null, 2);
    }

    function buildBrightnessLUT(bv) {
      const lut = new Uint8Array(256);
      if (bv === 100) { for (let i = 0; i < 256; i++) lut[i] = i; }
      else {
        const gamma = Math.pow(100 / bv, 0.6);
        for (let i = 0; i < 256; i++)
          lut[i] = Math.min(255, Math.round(255 * Math.pow(i / 255, gamma)));
      }
      return lut;
    }

    function drawBaseImage(offsetX) {
      ctx.drawImage(image, offsetX, 0);
      const bv = Number(refineBrightnessEl?.value || 100);
      if (bv !== 100) {
        const lut = buildBrightnessLUT(bv);
        const imageData = ctx.getImageData(offsetX, 0, naturalWidth, naturalHeight);
        const d = imageData.data;
        for (let i = 0; i < d.length; i += 4) {
          d[i] = lut[d[i]]; d[i + 1] = lut[d[i + 1]]; d[i + 2] = lut[d[i + 2]];
        }
        ctx.putImageData(imageData, offsetX, 0);
      }
    }

    function drawOriginalScene(offsetX) {
      drawBaseImage(offsetX);
    }

    function drawAnnotationScene(offsetX) {
      drawBaseImage(offsetX);
      drawBox(prompt.bounding_box, "#f59f00", "Box", offsetX);
      if (draftBox) drawBox(draftBox, "#ffdd57", "Draft", offsetX);
      prompt.points.forEach((point) => drawPoint(point.x, point.y, point.is_positive, offsetX));
    }

    function drawResultScene(offsetX, { showPrompt = true } = {}) {
      drawBaseImage(offsetX);
      if (sam2Mask?.complete && sam2Mask.naturalWidth > 0) {
        drawMaskOverlay(sam2Mask, offsetX, "#00b8d4", currentMaskOverlayAlpha());
      } else {
        drawNoMaskNotice(offsetX, "当前 manifest 未找到 SAM2 mask");
      }
      if (showPrompt) {
        drawBox(prompt.bounding_box, "#f59f00", "Box", offsetX);
        prompt.points.forEach((point) => drawPoint(point.x, point.y, point.is_positive, offsetX));
      }
    }

    function drawRefinedResultScene(offsetX) {
      drawBaseImage(offsetX);
      if (refinedMask?.complete && refinedMask.naturalWidth > 0) {
        drawMaskOverlay(refinedMask, offsetX, "#00b8d4", currentMaskOverlayAlpha());
      } else {
        drawNoMaskNotice(offsetX, "当前图片还没有人工修正 mask");
      }
    }

    function drawRefineScene(offsetX) {
      drawBaseImage(offsetX);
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
      const alpha = currentMaskOverlayAlpha();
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

    function currentMaskOverlayAlpha() {
      return Number(refineOpacityEl?.value || 85) / 100;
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
      runSam2Btn.classList.toggle("running", isRunning);
      runSam2Btn.textContent = isRunning ? "SAM2 运行中..." : "运行 SAM2 预标注";
    }

    function updateSam2ButtonState() {
      const enabled = Boolean(runtime.sam2?.enabled);
      runSam2Btn.disabled = !enabled;
      runSam2Btn.title = enabled
        ? "使用当前 Prompt 对当前图片运行 SAM2 预标注"
        : "启动服务时需要设置 --sam2-checkpoint 或 SAM2_CHECKPOINT";
      if (sam2UnavailableHint) sam2UnavailableHint.hidden = enabled;
    }

    function recordPatientId(record) {
      return record.patient_id || String(record.image_id || "").split("_")[0] || "";
    }

    function recordHasPrompt(record) {
      return Boolean(record.prompt && (record.prompt.bounding_box || record.prompt.points?.length));
    }

    function recordMatchesStatus(record, statusFilter) {
      if (!statusFilter || statusFilter === "all") return true;
      if (statusFilter === "unmarked") return !recordHasPrompt(record);
      if (statusFilter === "prompted") return recordHasPrompt(record);
      if (statusFilter === "sam2") return Boolean(record.has_sam2_mask);
      if (statusFilter === "refined") return Boolean(record.has_web_refined_mask);
      return true;
    }

    function filteredRecordEntries() {
      const patientFilter = (patientFilterInput?.value || "").trim().toLowerCase();
      const statusFilter = statusFilterSelect?.value || "all";
      return records
        .map((record, index) => ({ record, index }))
        .filter(({ record }) => {
          const patientOk = !patientFilter || recordPatientId(record).toLowerCase().includes(patientFilter);
          return patientOk && recordMatchesStatus(record, statusFilter);
        });
    }

    function updateFilterSummary(shownCount) {
      if (!filterSummary) return;
      const totalCount = records.length;
      const hasFilter = Boolean((patientFilterInput?.value || "").trim()) || (statusFilterSelect?.value || "all") !== "all";
      filterSummary.textContent = hasFilter
        ? `当前显示 ${shownCount} / ${totalCount} 张`
        : `全部 ${totalCount} 张`;
    }

    function applyRecordFilters() {
      const entries = filteredRecordEntries();
      renderRecordList();
      if (entries.length && !entries.some(({ index }) => index === currentIndex)) {
        loadRecord(entries[0].index);
      }
    }

    function renderRecordCard(record, index) {
      const item = document.createElement("div");
      item.className = `record ${index === currentIndex ? "active" : ""}`;
      const meta = document.createElement("div");
      meta.className = "record-main";
      const titleLine = document.createElement("div");
      titleLine.className = "record-title";
      const title = document.createElement("b");
      title.textContent = record.image_id;
      titleLine.appendChild(title);
      const badgeItems = [];
      if (recordHasPrompt(record)) badgeItems.push("已标");
      if (record.has_sam2_mask) badgeItems.push("有结果");
      if (record.has_web_refined_mask) badgeItems.push("已修正");
      if (badgeItems.length) {
        const statusWrap = document.createElement("span");
        statusWrap.className = "record-badges";
        badgeItems.forEach((label) => {
          const badge = document.createElement("span");
          badge.className = "badge";
          badge.textContent = label;
          statusWrap.appendChild(badge);
        });
        titleLine.appendChild(statusWrap);
      }
      const subtitle = document.createElement("small");
      const fullPath = record.image_path || "";
      subtitle.textContent = fullPath ? "悬停查看原图路径" : "暂无原图路径";
      subtitle.title = fullPath;
      item.title = fullPath ? `原图路径：${fullPath}` : record.image_id;
      meta.appendChild(titleLine);
      meta.appendChild(subtitle);
      item.appendChild(meta);
      item.onclick = () => loadRecord(index);
      return item;
    }

    function renderRecordList() {
      recordList.innerHTML = "";
      const entries = filteredRecordEntries();
      updateFilterSummary(entries.length);
      const importedGroups = new Map();
      const regularEntries = [];
      entries.forEach(({ record, index }) => {
        if (record.is_imported && record.imported_date) {
          if (!importedGroups.has(record.imported_date)) importedGroups.set(record.imported_date, []);
          importedGroups.get(record.imported_date).push({ record, index });
        } else {
          regularEntries.push({ record, index });
        }
      });

      Array.from(importedGroups.keys()).sort((a, b) => b.localeCompare(a)).forEach((dateKey) => {
        const entries = importedGroups.get(dateKey) || [];
        const section = document.createElement("section");
        section.className = "record-group";
        const header = document.createElement("button");
        header.type = "button";
        header.className = `record-group-toggle ${collapsedImportGroups.has(dateKey) ? "collapsed" : ""}`;
        header.innerHTML = `<span>导入日期 · ${dateKey}</span><span class="record-group-count">${entries.length} 张</span>`;
        header.onclick = () => {
          if (collapsedImportGroups.has(dateKey)) collapsedImportGroups.delete(dateKey);
          else collapsedImportGroups.add(dateKey);
          renderRecordList();
        };
        section.appendChild(header);
        if (!collapsedImportGroups.has(dateKey)) {
          const body = document.createElement("div");
          body.className = "record-group-body";
          entries.forEach(({ record, index }) => body.appendChild(renderRecordCard(record, index)));
          section.appendChild(body);
        }
        recordList.appendChild(section);
      });

      if (regularEntries.length) {
        const section = document.createElement("section");
        section.className = "record-group record-group-regular";
        const header = document.createElement("div");
        header.className = "record-group-label";
        header.textContent = "已有图片";
        section.appendChild(header);
        const body = document.createElement("div");
        body.className = "record-group-body";
        regularEntries.forEach(({ record, index }) => body.appendChild(renderRecordCard(record, index)));
        section.appendChild(body);
        recordList.appendChild(section);
      }

      if (!recordList.childElementCount) {
        const empty = document.createElement("div");
        empty.className = "record-empty";
        empty.textContent = records.length ? "没有符合筛选条件的图片。" : "暂无图片，请先导入图片。";
        recordList.appendChild(empty);
      }
    }

    function replaceRecords(nextRecords) {
      records = nextRecords || [];
      if (!records.length) {
        currentIndex = 0;
        renderRecordList();
        status("manifest 中没有图像。");
        return;
      }
      currentIndex = Math.max(0, Math.min(currentIndex, records.length - 1));
      renderRecordList();
    }

    async function refreshRecords(selectImageId = "") {
      try {
        const response = await fetch("/api/records");
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || payload.error || response.statusText);
        replaceRecords(payload.records || []);
        if (!records.length) return;
        const nextIndex = selectImageId
          ? Math.max(0, records.findIndex((record) => record.image_id === selectImageId))
          : currentIndex;
        loadRecord(nextIndex >= 0 ? nextIndex : 0);
      } catch (error) {
        records = [];
        renderRecordList();
        status(`加载图像列表失败：${error.message}`);
        showToast(`加载图像列表失败：${error.message}`, "error");
      }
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

    function viewTripleCompare() {
      const record = currentRecord();
      setViewMode("triple_compare", { force: true });
      status(`正在加载原图 / SAM2 / refined 三图对比：${record.image_id}`);
      let pending = 2;
      const done = () => {
        pending -= 1;
        if (pending > 0) return;
        draw();
        if (!record.has_web_refined_mask) {
          status(`当前图片还没有保存的人工修正 mask，无法完整显示三图对比：${record.image_id}`);
        } else if (!record.has_sam2_mask) {
          status(`当前图片还没有 SAM2 mask，无法完整显示三图对比：${record.image_id}`);
        } else {
          status(`三图对比：${record.image_id} · 原图 / SAM2 预标注 / 人工修正`);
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

    function fillRefineMaskHoles() {
      if (!refineMaskReady || !naturalWidth || !naturalHeight) {
        status("当前 mask 尚未加载，无法补全空洞。");
        return;
      }
      const imageData = refineMaskCtx.getImageData(0, 0, naturalWidth, naturalHeight);
      const data = imageData.data;
      let minX = naturalWidth;
      let minY = naturalHeight;
      let maxX = -1;
      let maxY = -1;
      for (let y = 0; y < naturalHeight; y += 1) {
        for (let x = 0; x < naturalWidth; x += 1) {
          const offset = (y * naturalWidth + x) * 4;
          if (data[offset] > 127 || data[offset + 1] > 127 || data[offset + 2] > 127) {
            if (x < minX) minX = x;
            if (y < minY) minY = y;
            if (x > maxX) maxX = x;
            if (y > maxY) maxY = y;
          }
        }
      }
      if (maxX < minX || maxY < minY) {
        status("当前 mask 为空，没有可补全的伤口区域。");
        return;
      }

      const padding = 2;
      const roiMinX = Math.max(0, minX - padding);
      const roiMinY = Math.max(0, minY - padding);
      const roiMaxX = Math.min(naturalWidth - 1, maxX + padding);
      const roiMaxY = Math.min(naturalHeight - 1, maxY + padding);
      const roiWidth = roiMaxX - roiMinX + 1;
      const roiHeight = roiMaxY - roiMinY + 1;
      const roiSize = roiWidth * roiHeight;
      const foreground = new Uint8Array(roiSize);
      const outside = new Uint8Array(roiSize);
      const queue = [];

      for (let y = 0; y < roiHeight; y += 1) {
        for (let x = 0; x < roiWidth; x += 1) {
          const imageX = roiMinX + x;
          const imageY = roiMinY + y;
          const offset = (imageY * naturalWidth + imageX) * 4;
          const index = y * roiWidth + x;
          foreground[index] = data[offset] > 127 || data[offset + 1] > 127 || data[offset + 2] > 127 ? 1 : 0;
        }
      }

      function enqueueIfBackground(x, y) {
        const index = y * roiWidth + x;
        if (foreground[index] || outside[index]) return;
        outside[index] = 1;
        queue.push(index);
      }

      for (let x = 0; x < roiWidth; x += 1) {
        enqueueIfBackground(x, 0);
        enqueueIfBackground(x, roiHeight - 1);
      }
      for (let y = 1; y < roiHeight - 1; y += 1) {
        enqueueIfBackground(0, y);
        enqueueIfBackground(roiWidth - 1, y);
      }

      for (let head = 0; head < queue.length; head += 1) {
        const index = queue[head];
        const x = index % roiWidth;
        const y = Math.floor(index / roiWidth);
        if (x > 0) enqueueIfBackground(x - 1, y);
        if (x + 1 < roiWidth) enqueueIfBackground(x + 1, y);
        if (y > 0) enqueueIfBackground(x, y - 1);
        if (y + 1 < roiHeight) enqueueIfBackground(x, y + 1);
      }

      let filledPixels = 0;
      for (let y = 0; y < roiHeight; y += 1) {
        for (let x = 0; x < roiWidth; x += 1) {
          const index = y * roiWidth + x;
          if (foreground[index] || outside[index]) continue;
          const imageX = roiMinX + x;
          const imageY = roiMinY + y;
          const offset = (imageY * naturalWidth + imageX) * 4;
          data[offset] = 255;
          data[offset + 1] = 255;
          data[offset + 2] = 255;
          data[offset + 3] = 255;
          filledPixels += 1;
        }
      }

      if (!filledPixels) {
        status("当前 mask 内部没有检测到可补全的空洞。");
        return;
      }

      refineMaskCtx.putImageData(imageData, 0, 0);
      const polygonCount = syncRefinePolygonFromMask();
      status(`已补全 mask 内部空洞：填充 ${filledPixels} 像素，多边形顶点：${polygonCount}`);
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
        status(`已保存人工修正 mask：${payload.refined_mask_path}。可点击“查看修正结果”或“三图对比”。`);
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
        requestAnimationFrame(() => fitToWindow({ focusPrompt: true }));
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
    document.getElementById("fitBtn").onclick = () => fitToWindow({ focusPrompt: true });
    document.getElementById("actualBtn").onclick = () => { setZoom(1, { keepCenter: false }); scrollViewportToPoint(focusPointForCurrentView()); };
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
    document.getElementById("refineFillHolesBtn").onclick = () => fillRefineMaskHoles();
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
    refineBrightnessEl.oninput = () => {
      refineBrightnessLabel.textContent = `${refineBrightnessEl.value}%`;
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

    async function importImages(files) {
      if (!files?.length) return;
      const formData = new FormData();
      Array.from(files).forEach((file) => formData.append("files", file));
      importImagesBtn.disabled = true;
      const originalLabel = importImagesBtn.textContent;
      importImagesBtn.textContent = "导入中...";
      try {
        status(`正在导入 ${files.length} 张图片，请稍候...`);
        const response = await fetch("/api/import-images", {
          method: "POST",
          body: formData,
        });
        const payload = await response.json();
        if (!response.ok) throw new Error(payload.detail || payload.error || response.statusText);
        const firstImportedId = payload.records?.[0]?.image_id || "";
        await refreshRecords(firstImportedId);
        const message = `已导入 ${payload.count} 张图片，保存到 ${payload.import_output_dir}`;
        status(message);
        showToast(message, "success");
      } catch (error) {
        const message = `导入图片失败：${error.message}`;
        status(message);
        showToast(message, "error");
      } finally {
        importImagesBtn.disabled = false;
        importImagesBtn.textContent = originalLabel;
        importImagesInput.value = "";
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
    document.getElementById("stepResultBtn").onclick = () => viewSam2Result();
    document.getElementById("stepRefinedResultBtn").onclick = () => viewRefinedResult();
    document.getElementById("stepTripleCompareBtn").onclick = () => viewTripleCompare();
    flowToggleBtn.onclick = () => setFlowDetailsOpen(!flowDetails.classList.contains("open"));
    importImagesInput.onchange = () => importImages(importImagesInput.files);
    patientFilterInput?.addEventListener("input", applyRecordFilters);
    statusFilterSelect?.addEventListener("change", applyRecordFilters);
    stepCards.annotate.onclick = () => setViewMode("annotate");
    stepCards.result.onclick = () => viewSam2Result();
    stepCards.refine.onclick = () => setViewMode("refine");
    document.querySelectorAll(".step-info").forEach((button) => {
      button.addEventListener("click", (event) => event.stopPropagation());
      button.addEventListener("keydown", (event) => event.stopPropagation());
    });
    Object.values(stepCards).forEach((card) => {
      card.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        card.click();
      });
    });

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
      try {
        const runtimeResponse = await fetch("/api/runtime");
        runtime = await runtimeResponse.json();
        updateSam2ButtonState();
        await refreshRecords();
        if (!records.length) {
          status("manifest 中没有图像。");
          return;
        }
        if (!runtime.sam2?.enabled) {
          status("提示：SAM2 触发按钮未启用。启动服务时设置 --sam2-checkpoint 后即可在页面运行预标注。");
        }
      } catch (error) {
        records = [];
        renderRecordList();
        status(`初始化页面失败：${error.message}`);
        showToast(`初始化页面失败：${error.message}`, "error");
      }
    }

    init();
  
}
