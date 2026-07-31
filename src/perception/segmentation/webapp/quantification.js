function initQuantificationPage() {
  const recordList = document.getElementById('quantRecordList');
  const patientFilterInput = document.getElementById('quantPatientFilter');
  const statusFilterSelect = document.getElementById('quantStatusFilter');
  const filterSummary = document.getElementById('quantFilterSummary');
  const canvas = document.getElementById('quantCanvas');
  const ctx = canvas.getContext('2d');
  const overlayCanvas = document.getElementById('quantOverlayCanvas');
  const overlayCtx = overlayCanvas.getContext('2d');
  const statusEl = document.getElementById('quantStatus');
  const toastHost = document.getElementById('toastHost');
  const opacityEl = document.getElementById('quantOpacity');
  const opacityLabel = document.getElementById('quantOpacityLabel');
  const brightnessEl = document.getElementById('quantBrightness');
  const brightnessLabel = document.getElementById('quantBrightnessLabel');
  const calibrationBtn = document.getElementById('quantCalibrationBtn');
  const autoCalibrationBtn = document.getElementById('quantAutoCalibrationBtn');
  const measureBtn = document.getElementById('quantMeasureBtn');
  const colorBtn = document.getElementById('quantColorBtn');
  const fitBtn = document.getElementById('quantFitBtn');
  const zoomOutBtn = document.getElementById('quantZoomOutBtn');
  const zoomInBtn = document.getElementById('quantZoomInBtn');
  const viewSwitcher = document.getElementById('quantViewSwitcher');

  // Calibration toolbar
  const calibToolbar = document.getElementById('calibrationToolbar');
  const calibOriginBtn = document.getElementById('calibOriginBtn');
  const calibXBtn = document.getElementById('calibXBtn');
  const calibYBtn = document.getElementById('calibYBtn');
  const calibRealXInput = document.getElementById('calibRealXInput');
  const calibRealYInput = document.getElementById('calibRealYInput');
  const calibSaveBtn = document.getElementById('calibSaveBtn');
  const calibClearBtn = document.getElementById('calibClearBtn');
  const calibExitBtn = document.getElementById('calibExitBtn');

  // Result panel
  const resultPanel = document.getElementById('quantResultPanel');
  const resultArea = document.getElementById('resultArea');
  const resultPerimeter = document.getElementById('resultPerimeter');
  const resultLength = document.getElementById('resultLength');
  const resultWidth = document.getElementById('resultWidth');
  const resultDownloadBtn = document.getElementById('resultDownloadBtn');
  const tissueColorPanel = document.getElementById('tissueColorPanel');
  const colorBlackArea = document.getElementById('colorBlackArea');
  const colorBlackRatio = document.getElementById('colorBlackRatio');
  const colorRedArea = document.getElementById('colorRedArea');
  const colorRedRatio = document.getElementById('colorRedRatio');
  const colorYellowArea = document.getElementById('colorYellowArea');
  const colorYellowRatio = document.getElementById('colorYellowRatio');
  const colorOtherArea = document.getElementById('colorOtherArea');
  const colorOtherRatio = document.getElementById('colorOtherRatio');
  const colorEditStartBtn = document.getElementById('colorEditStartBtn');
  const colorEditSaveBtn = document.getElementById('colorEditSaveBtn');
  const colorEditExitBtn = document.getElementById('colorEditExitBtn');
  const colorEditTools = document.getElementById('colorEditTools');
  const colorBrushSize = document.getElementById('colorBrushSize');
  const colorBrushSizeLabel = document.getElementById('colorBrushSizeLabel');
  const colorEditUndoBtn = document.getElementById('colorEditUndoBtn');

  let image = new Image();
  let maskImage = null;
  let colorOverlayImage = null;
  let records = [];
  let currentIndex = 0;
  const collapsedImportGroups = new Set();
  let naturalWidth = 0;
  let naturalHeight = 0;
  let zoomScale = 1;
  let fitScale = 1;
  let currentMaskKind = '';
  let viewMode = 'combined';

  // Calibration state
  let calibMode = false;
  let calibSubMode = 'O'; // 'O' | 'X' | 'Y'
  let calibPoints = { O: null, X: null, Y: null };
  let currentCalibration = null;  // loaded from backend
  let pendingCalibration = null;  // computed but not yet saved
  let activeAutoCandidate = null; // auto candidate used as the editable baseline
  let calibrationSaveTimer = null;
  let calibrationSaveSeq = 0;
  let currentMeasurement = null;
  let currentTissueColorAnalysis = null;
  let colorEditMode = false;
  let colorEditLabel = 'red';
  let colorLabelCanvas = null;
  let colorLabelCtx = null;
  let colorEditOverlayCanvas = null;
  let colorEditOverlayCtx = null;
  let colorEditableMask = null;
  let colorEditHistory = [];
  let colorPainting = false;
  const colorLabelIds = { black: 1, red: 2, yellow: 3, other: 4 };
  const colorOverlayRgba = {
    black: [31, 41, 55, 176],
    red: [239, 68, 68, 168],
    yellow: [250, 204, 21, 176],
    other: [20, 184, 166, 0],
  };
  const rybClinicalBasis = {
    black: '黑色通常代表坏死组织或干性焦痂，提示组织缺血、失活程度较重，通常需要评估血供后决定是否清创。',
    red: '红色通常代表血供较好、具有活性的组织，常见为健康肉芽组织或新生上皮，提示创面处于修复、增生阶段。',
    yellow: '黄色多代表失活组织、纤维蛋白性腐肉、较多渗出物或脓性分泌物，可能提示炎症、细菌负荷增加或感染，需要进一步清创和评估。',
    other: '其他/不确定区域仅表示当前图像规则无法稳定归入红、黄、黑三类，需结合原图和临床记录复核。',
  };

  function currentRecord() {
    return records[currentIndex] || null;
  }

  function recordPatientId(record) {
    return record.patient_id || String(record.image_id || '').split('_')[0] || '';
  }

  function recordHasPrompt(record) {
    return Boolean(record.prompt && (record.prompt.bounding_box || record.prompt.points?.length));
  }

  function recordMatchesStatus(record, statusFilter) {
    if (!statusFilter || statusFilter === 'all') return true;
    if (statusFilter === 'unmarked') return !recordHasPrompt(record);
    if (statusFilter === 'prompted') return recordHasPrompt(record);
    if (statusFilter === 'sam2') return Boolean(record.has_sam2_mask);
    if (statusFilter === 'refined') return Boolean(record.has_web_refined_mask);
    return true;
  }

  function filteredRecordEntries() {
    const patientFilter = (patientFilterInput?.value || '').trim().toLowerCase();
    const statusFilter = statusFilterSelect?.value || 'all';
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
    const hasFilter = Boolean((patientFilterInput?.value || '').trim()) || (statusFilterSelect?.value || 'all') !== 'all';
    filterSummary.textContent = hasFilter
      ? `当前显示 ${shownCount} / ${totalCount} 张`
      : `全部 ${totalCount} 张`;
  }

  function status(message) {
    statusEl.textContent = message;
  }

  function showToast(message, type = 'success') {
    if (!toastHost) return;
    const toast = document.createElement('div');
    toast.className = `toast ${type}`;
    toast.textContent = message;
    toastHost.appendChild(toast);
    requestAnimationFrame(() => toast.classList.add('show'));
    window.setTimeout(() => {
      toast.classList.remove('show');
      window.setTimeout(() => toast.remove(), 180);
    }, 2800);
  }

  function activeMaskKind(record) {
    if (!record) return '';
    // Always use web-refined mask — quantification requires human-confirmed mask
    if (record.has_web_refined_mask) return 'web_refined';
    return '';
  }

  function activeQuantMaskKind() {
    return currentMaskKind || activeMaskKind(currentRecord());
  }

  function canRunTissueColorAnalysis() {
    return !!currentCalibration && !!currentMeasurement && !!activeQuantMaskKind() && !calibMode;
  }

  function viewModeLabel(mode = viewMode) {
    return {
      combined: '综合叠加',
      original: '原图',
      mask: '精修 mask',
      color: '颜色分区',
    }[mode] || '主视图';
  }

  function canUseViewMode(mode) {
    if (mode === 'original') return true;
    if (mode === 'mask' || mode === 'combined') return !!activeQuantMaskKind();
    if (mode === 'color') return !!currentTissueColorAnalysis && !!colorOverlayImage;
    return false;
  }

  function updateViewSwitcher() {
    if (!viewSwitcher) return;
    viewSwitcher.querySelectorAll('[data-view-mode]').forEach((btn) => {
      const mode = btn.dataset.viewMode;
      const enabled = canUseViewMode(mode);
      btn.disabled = !enabled;
      btn.classList.toggle('active', mode === viewMode);
      btn.setAttribute('aria-pressed', String(mode === viewMode));
      if (!enabled) {
        btn.title = mode === 'color'
          ? '完成颜色分区后可查看'
          : '需要先加载精修 mask';
      } else {
        btn.title = mode === viewMode ? '再次点击切回原图' : `切换到${viewModeLabel(mode)}`;
      }
    });
  }

  function setViewMode(mode, { announce = true } = {}) {
    if (!canUseViewMode(mode)) return;
    viewMode = mode;
    draw();
    updateViewSwitcher();
    if (announce) {
      status(`${currentRecord()?.image_id || ''} · ${viewModeLabel()} · 缩放 ${Math.round(zoomScale * 100)}%`);
    }
  }

  /** Show/hide toolbar buttons based on current step context. */
  function updateToolbarButtons() {
    const hasCalib = !!currentCalibration;

    // Calibration entry button — hide during calibration (calib toolbar takes over)
    calibrationBtn.classList.toggle('toolbar-hidden', calibMode);
    autoCalibrationBtn.classList.toggle('toolbar-hidden', calibMode);

    // Measure button — only show when calibration exists and not in calibration mode
    measureBtn.classList.toggle('toolbar-hidden', !hasCalib || calibMode);
    measureBtn.disabled = !hasCalib;

    const canRunColor = canRunTissueColorAnalysis();
    colorBtn.classList.toggle('toolbar-hidden', !canRunColor || calibMode);
    colorBtn.disabled = !canRunColor;
    updateViewSwitcher();
  }

  // ── Canvas zoom / fit ─────────────────────────────────────────────────────────

  function applyCanvasDisplaySize() {
    const displayWidth = canvas.width * zoomScale;
    const displayHeight = canvas.height * zoomScale;
    const wrap = canvas.parentElement;
    const marginLeft = Math.max(0, (wrap.clientWidth - displayWidth) / 2);
    const marginTop = Math.max(0, (wrap.clientHeight - displayHeight) / 2);
    canvas.style.width = `${displayWidth}px`;
    canvas.style.height = `${displayHeight}px`;
    canvas.style.marginLeft = `${marginLeft}px`;
    canvas.style.marginTop = `${marginTop}px`;
    syncOverlayDisplay(displayWidth, displayHeight, marginLeft, marginTop);
  }

  function syncOverlayDisplay(displayWidth, displayHeight, marginLeft, marginTop) {
    const rawDpr = window.devicePixelRatio || 1;
    const dpr = displayWidth * displayHeight > 8000000 ? 1 : Math.min(rawDpr, 2);
    overlayCanvas.style.width = `${displayWidth}px`;
    overlayCanvas.style.height = `${displayHeight}px`;
    overlayCanvas.style.left = `${marginLeft}px`;
    overlayCanvas.style.top = `${marginTop}px`;
    overlayCanvas.width = Math.max(1, Math.round(displayWidth * dpr));
    overlayCanvas.height = Math.max(1, Math.round(displayHeight * dpr));
    overlayCtx.setTransform(dpr, 0, 0, dpr, 0, 0);
    overlayCtx.clearRect(0, 0, displayWidth, displayHeight);
  }

  function setZoom(scale, { keepCenter = true } = {}) {
    if (!naturalWidth || !naturalHeight) return;
    const wrap = canvas.parentElement;
    const oldWidth = canvas.getBoundingClientRect().width || 1;
    const oldHeight = canvas.getBoundingClientRect().height || 1;
    const centerX = wrap.scrollLeft + wrap.clientWidth / 2;
    const centerY = wrap.scrollTop + wrap.clientHeight / 2;
    const ratioX = centerX / oldWidth;
    const ratioY = centerY / oldHeight;
    zoomScale = Math.max(0.08, Math.min(4, scale));
    draw();
    if (keepCenter) {
      wrap.scrollLeft = Math.max(0, canvas.width * zoomScale * ratioX - wrap.clientWidth / 2);
      wrap.scrollTop = Math.max(0, canvas.height * zoomScale * ratioY - wrap.clientHeight / 2);
    }
    status(`${currentRecord()?.image_id || ''} · ${viewModeLabel()} · 缩放 ${Math.round(zoomScale * 100)}%`);
  }

  function fitToWindow() {
    if (!naturalWidth || !naturalHeight) return;
    const wrap = canvas.parentElement;
    const padding = 24;
    const scaleX = (wrap.clientWidth - padding) / naturalWidth;
    const scaleY = (wrap.clientHeight - padding) / naturalHeight;
    fitScale = Math.max(0.08, Math.min(scaleX, scaleY, 1));
    setZoom(fitScale, { keepCenter: false });
    wrap.scrollLeft = 0;
    wrap.scrollTop = 0;
  }

  // ── Canvas drawing ─────────────────────────────────────────────────────────────

  /** Build a 256-entry gamma LUT for shadow-lifting brightness adjustment.
   *  gamma < 1 lifts shadows; at bv=100 gamma=1 (no change). */
  function buildBrightnessLUT(bv) {
    const lut = new Uint8Array(256);
    if (bv === 100) {
      for (let i = 0; i < 256; i++) lut[i] = i;
    } else {
      const gamma = Math.pow(100 / bv, 0.6);
      for (let i = 0; i < 256; i++) {
        lut[i] = Math.min(255, Math.round(255 * Math.pow(i / 255, gamma)));
      }
    }
    return lut;
  }

  function draw() {
    if (!naturalWidth || !naturalHeight) return;
    canvas.width = naturalWidth;
    canvas.height = naturalHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    const hasMask = maskImage?.complete && maskImage.naturalWidth > 0;
    const activeColorOverlay = colorEditMode && colorEditOverlayCanvas ? colorEditOverlayCanvas : colorOverlayImage;
    const hasColorOverlay = activeColorOverlay
      && (activeColorOverlay instanceof HTMLCanvasElement
        || (activeColorOverlay.complete && activeColorOverlay.naturalWidth > 0));
    const drawOriginal = viewMode !== 'mask' || !hasMask;

    if (drawOriginal) {
      ctx.drawImage(image, 0, 0, naturalWidth, naturalHeight);

      // Gamma-based brightness (works cross-browser, lifts shadows effectively)
      const bv = Number(brightnessEl.value);
      if (bv !== 100) {
        const lut = buildBrightnessLUT(bv);
        const imageData = ctx.getImageData(0, 0, naturalWidth, naturalHeight);
        const d = imageData.data;
        for (let i = 0; i < d.length; i += 4) {
          d[i] = lut[d[i]]; d[i + 1] = lut[d[i + 1]]; d[i + 2] = lut[d[i + 2]];
        }
        ctx.putImageData(imageData, 0, 0);
      }
    } else {
      ctx.fillStyle = '#0f172a';
      ctx.fillRect(0, 0, naturalWidth, naturalHeight);
    }

    if (hasMask && (viewMode === 'combined' || viewMode === 'mask')) {
      ctx.save();
      ctx.globalAlpha = viewMode === 'mask' ? 1 : Number(opacityEl.value) / 100;
      ctx.drawImage(maskImage, 0, 0, naturalWidth, naturalHeight);
      ctx.restore();
    }
    if (hasColorOverlay && viewMode === 'color') {
      ctx.save();
      ctx.globalAlpha = 0.78;
      ctx.drawImage(activeColorOverlay, 0, 0, naturalWidth, naturalHeight);
      ctx.restore();
    }
    applyCanvasDisplaySize();
    if (calibMode || viewMode === 'combined' || viewMode === 'original') {
      drawCalibOverlay();
    }
    updateViewSwitcher();
  }

  function drawCalibOverlay() {
    const pts = calibMode
      ? calibPoints
      : currentCalibration
        ? { O: currentCalibration.origin, X: currentCalibration.x_point, Y: currentCalibration.y_point }
        : null;

    if (!pts) return;

    const displayWidth = naturalWidth * zoomScale;
    const displayHeight = naturalHeight * zoomScale;
    overlayCtx.clearRect(0, 0, displayWidth, displayHeight);
    const toView = (pt) => ({ x: pt.x * zoomScale, y: pt.y * zoomScale });
    const R = 8;
    const LW = 2;
    const FS = 13;
    const labelGap = 7;

    overlayCtx.save();
    overlayCtx.lineWidth = LW;
    overlayCtx.lineCap = 'round';
    overlayCtx.lineJoin = 'round';

    // Axis lines from O
    const lineColors = { X: 'rgba(0, 160, 255, 0.7)', Y: 'rgba(0, 200, 90, 0.7)' };
    ['X', 'Y'].forEach(key => {
      if (pts[key] && pts.O) {
        const start = toView(pts.O);
        const end = toView(pts[key]);
        overlayCtx.strokeStyle = lineColors[key];
        overlayCtx.setLineDash([6, 5]);
        overlayCtx.beginPath();
        overlayCtx.moveTo(start.x, start.y);
        overlayCtx.lineTo(end.x, end.y);
        overlayCtx.stroke();
        overlayCtx.setLineDash([]);
      }
    });

    // Dot fills & labels
    const dotColors = {
      O: 'rgba(255, 195, 0, 0.92)',
      X: 'rgba(0, 160, 255, 0.92)',
      Y: 'rgba(0, 200, 90, 0.92)',
    };
    ['O', 'X', 'Y'].forEach(key => {
      const pt = pts[key];
      if (!pt) return;
      const viewPt = toView(pt);
      overlayCtx.fillStyle = dotColors[key];
      overlayCtx.strokeStyle = 'rgba(255,255,255,0.95)';
      overlayCtx.lineWidth = 2;
      overlayCtx.beginPath();
      overlayCtx.arc(viewPt.x, viewPt.y, R, 0, Math.PI * 2);
      overlayCtx.fill();
      overlayCtx.stroke();
      drawMarkerLabel(key, viewPt, displayWidth, displayHeight, R + labelGap);
    });

    overlayCtx.restore();
  }

  function drawMarkerLabel(label, point, displayWidth, displayHeight, offset) {
    overlayCtx.font = `800 ${13}px sans-serif`;
    overlayCtx.textBaseline = 'middle';
    const metrics = overlayCtx.measureText(label);
    const padX = 7;
    const boxW = Math.ceil(metrics.width + padX * 2);
    const boxH = 21;
    const labelX = Math.min(Math.max(point.x + offset, 4), Math.max(4, displayWidth - boxW - 4));
    const labelY = Math.min(Math.max(point.y - boxH / 2, 4), Math.max(4, displayHeight - boxH - 4));
    overlayCtx.fillStyle = 'rgba(255,255,255,0.92)';
    overlayCtx.strokeStyle = 'rgba(15, 23, 42, 0.18)';
    overlayCtx.lineWidth = 1;
    roundedRect(overlayCtx, labelX, labelY, boxW, boxH, 7);
    overlayCtx.fill();
    overlayCtx.stroke();
    overlayCtx.fillStyle = 'rgba(10, 18, 28, 0.96)';
    overlayCtx.fillText(label, labelX + padX, labelY + boxH / 2);
  }

  function roundedRect(targetCtx, x, y, width, height, radius) {
    targetCtx.beginPath();
    if (targetCtx.roundRect) {
      targetCtx.roundRect(x, y, width, height, radius);
      return;
    }
    targetCtx.moveTo(x + radius, y);
    targetCtx.lineTo(x + width - radius, y);
    targetCtx.quadraticCurveTo(x + width, y, x + width, y + radius);
    targetCtx.lineTo(x + width, y + height - radius);
    targetCtx.quadraticCurveTo(x + width, y + height, x + width - radius, y + height);
    targetCtx.lineTo(x + radius, y + height);
    targetCtx.quadraticCurveTo(x, y + height, x, y + height - radius);
    targetCtx.lineTo(x, y + radius);
    targetCtx.quadraticCurveTo(x, y, x + radius, y);
    targetCtx.closePath();
  }

  // ── Calibration mode ───────────────────────────────────────────────────────────

  function enterCalibMode() {
    calibMode = true;
    calibToolbar.classList.add('open');
    calibToolbar.setAttribute('aria-hidden', 'false');
    canvas.style.cursor = 'crosshair';
    canvas.addEventListener('click', handleCalibClick);
    calibSaveBtn.textContent = currentCalibration ? '更新标定' : '保存标定';
    setCalibSubMode('O');
    updateToolbarButtons();
    status('标定模式：依次点击图像中的 O 原点 → X 轴点 → Y 轴点');
  }

  function exitCalibMode() {
    calibMode = false;
    calibToolbar.classList.remove('open');
    calibToolbar.setAttribute('aria-hidden', 'true');
    canvas.style.cursor = '';
    canvas.removeEventListener('click', handleCalibClick);
    draw();
    updateToolbarButtons();
  }

  function setCalibSubMode(mode) {
    calibSubMode = mode;
    calibOriginBtn.classList.toggle('active', mode === 'O');
    calibXBtn.classList.toggle('active', mode === 'X');
    calibYBtn.classList.toggle('active', mode === 'Y');
  }

  function handleCalibClick(event) {
    const rect = canvas.getBoundingClientRect();
    const imgX = (event.clientX - rect.left) / zoomScale;
    const imgY = (event.clientY - rect.top) / zoomScale;
    calibPoints[calibSubMode] = { x: imgX, y: imgY };
    draw();
    // Auto-advance
    if (calibSubMode === 'O') setCalibSubMode('X');
    else if (calibSubMode === 'X') setCalibSubMode('Y');
    // Auto-compute when all three points are set
    if (calibPoints.O && calibPoints.X && calibPoints.Y) computeCalibration();
  }

  function computeCalibration({ autoSave = !activeAutoCandidate } = {}) {
    const { O, X, Y } = calibPoints;
    if (!O || !X || !Y) return;

    const dxX = X.x - O.x, dyX = X.y - O.y;
    const pixDistX = Math.sqrt(dxX * dxX + dyX * dyX);
    const dxY = Y.x - O.x, dyY = Y.y - O.y;
    const pixDistY = Math.sqrt(dxY * dxY + dyY * dyY);

    const realXMm = Math.max(1, parseFloat(calibRealXInput.value) || 50);
    const realYMm = Math.max(1, parseFloat(calibRealYInput.value) || 50);

    const scaleX = realXMm / pixDistX;
    const scaleY = realYMm / pixDistY;
    const qualityScore = Math.round(Math.min(1.0, Math.min(pixDistX, pixDistY) / 300) * 100) / 100;

    pendingCalibration = {
      method: activeAutoCandidate ? 'semi_auto_dual_axis_l_ruler_from_auto_candidate' : 'semi_auto_dual_axis_l_ruler',
      origin: O,
      x_point: X,
      y_point: Y,
      real_x_mm: realXMm,
      real_y_mm: realYMm,
      pixel_dist_x: Math.round(pixDistX * 10) / 10,
      pixel_dist_y: Math.round(pixDistY * 10) / 10,
      scale_x_mm_per_pixel: Math.round(scaleX * 10000) / 10000,
      scale_y_mm_per_pixel: Math.round(scaleY * 10000) / 10000,
      quality_score: qualityScore,
    };
    if (activeAutoCandidate) {
      pendingCalibration.auto_candidate_id = activeAutoCandidate.candidate_id || activeAutoCandidate.auto_candidate_id;
      pendingCalibration.auto_candidate = {
        origin: activeAutoCandidate.origin,
        x_point: activeAutoCandidate.x_point,
        y_point: activeAutoCandidate.y_point,
        scale_x_mm_per_pixel: activeAutoCandidate.scale_x_mm_per_pixel,
        scale_y_mm_per_pixel: activeAutoCandidate.scale_y_mm_per_pixel,
        quality_score: activeAutoCandidate.quality_score,
      };
      pendingCalibration.detection = activeAutoCandidate.detection || {};
      pendingCalibration.detector_name = activeAutoCandidate.detector_name || 'l_ruler_projection';
      pendingCalibration.detector_version = activeAutoCandidate.detector_version || 'heuristic-v1';
    }
    calibSaveBtn.disabled = false;
    calibSaveBtn.textContent = '保存标定';
    if (autoSave) {
      status(`标定完成 · 精度评分 ${qualityScore} · 正在自动保存到服务端…`);
      scheduleAutoSaveCalibration();
    } else {
      status(`已生成自动标定候选 · 精度评分 ${qualityScore} · 请目视确认后点击“保存标定”`);
    }
  }

  function markCurrentRecordCalibrated() {
    const record = currentRecord();
    if (!record) return;
    record.has_calibration = true;
    renderRecords();
  }

  function scheduleAutoSaveCalibration() {
    window.clearTimeout(calibrationSaveTimer);
    calibrationSaveTimer = window.setTimeout(() => {
      saveCalibration({ stayInMode: true, silent: true });
    }, 350);
  }

  async function saveCalibration({ stayInMode = false, silent = false } = {}) {
    const record = currentRecord();
    if (!record || !pendingCalibration) return;
    const imageId = record.image_id;
    const calibrationToSave = pendingCalibration;
    const saveSeq = ++calibrationSaveSeq;
    calibSaveBtn.disabled = true;
    calibSaveBtn.textContent = '保存中…';
    try {
      const resp = await fetch('/api/calibration', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_id: imageId, calibration: calibrationToSave }),
      });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || '保存标定失败');
      const result = await resp.json();
      if (saveSeq !== calibrationSaveSeq || currentRecord()?.image_id !== imageId) return;
      currentCalibration = result.calibration || calibrationToSave;
      if (pendingCalibration === calibrationToSave) pendingCalibration = null;
      calibSaveBtn.disabled = true;
      calibSaveBtn.textContent = '已保存';
      measureBtn.disabled = false;
      calibrationBtn.textContent = '重新标定';
      markCurrentRecordCalibrated();
      draw();
      status(`${imageId} · 标定已保存到服务端 · 缩放 ${Math.round(zoomScale * 100)}%`);
      if (!stayInMode) exitCalibMode();
      if (!silent) showToast('标定已保存');
    } catch (err) {
      calibSaveBtn.disabled = false;
      calibSaveBtn.textContent = '重试保存';
      showToast(err.message || '保存标定失败', 'error');
      status(err.message || '保存标定失败');
    }
  }

  async function runAutoCalibration() {
    const record = currentRecord();
    if (!record) return;
    autoCalibrationBtn.disabled = true;
    autoCalibrationBtn.textContent = '识别中…';
    status('正在识别图片中的 L 形标尺…');
    try {
      const realXMm = Math.max(1, parseFloat(calibRealXInput.value) || 50);
      const realYMm = Math.max(1, parseFloat(calibRealYInput.value) || 50);
      const resp = await fetch('/api/calibration/auto', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_id: record.image_id,
          real_x_mm: realXMm,
          real_y_mm: realYMm,
        }),
      });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || '自动识别失败');
      const result = await resp.json();
      const candidate = result.calibration || {};
      if (!candidate.origin || !candidate.x_point || !candidate.y_point) {
        throw new Error('自动识别没有返回完整的 O/X/Y 候选点');
      }
      if (!calibMode) enterCalibMode();
      activeAutoCandidate = candidate;
      calibRealXInput.value = candidate.real_x_mm || realXMm;
      calibRealYInput.value = candidate.real_y_mm || realYMm;
      calibPoints = {
        O: candidate.origin,
        X: candidate.x_point,
        Y: candidate.y_point,
      };
      setCalibSubMode('O');
      computeCalibration({ autoSave: false });
      draw();
      const score = candidate.quality_score != null ? ` · 识别置信 ${candidate.quality_score}` : '';
      const edgeFallback = Boolean(candidate.detection?.used_edge_fallback);
      const confirmHint = edgeFallback
        ? '边缘识别不稳定，已填入低置信候选点，请拖动 O/X/Y 微调后保存'
        : '已自动填入标尺候选点，请目视确认后点击“保存标定”';
      status(`${confirmHint}${score}`);
      showToast(edgeFallback ? '已填入低置信候选点，请微调后保存' : '已填入自动候选点，请确认后保存');
    } catch (err) {
      showToast(err.message || '自动识别标尺失败，请手动标定', 'error');
      status(err.message || '自动识别标尺失败，请手动标定');
    } finally {
      autoCalibrationBtn.disabled = false;
      autoCalibrationBtn.textContent = '自动识别标尺';
    }
  }

  async function loadCalibration(imageId) {
    try {
      const resp = await fetch(`/api/calibration?image_id=${encodeURIComponent(imageId)}`);
      if (resp.ok) {
        const data = await resp.json();
        currentCalibration = data.calibration || null;
      } else {
        currentCalibration = null;
      }
    } catch {
      currentCalibration = null;
    }
    measureBtn.disabled = !currentCalibration;
    calibrationBtn.textContent = currentCalibration ? '重新标定' : '开始标尺标定';
  }

  async function loadMeasurement(imageId) {
    try {
      const resp = await fetch(`/api/measurement?image_id=${encodeURIComponent(imageId)}`);
      if (resp.ok) {
        const data = await resp.json();
        if (data.measurement) {
          currentMeasurement = data.measurement;
          displayMeasurement(data.measurement);
          updateToolbarButtons();
          return;
        }
      }
    } catch { /* ignore */ }
    currentMeasurement = null;
    resultPanel.hidden = true;
    resultDownloadBtn.disabled = true;
    updateToolbarButtons();
  }

  async function loadTissueColorAnalysis(imageId) {
    resetColorEditState();
    colorOverlayImage = null;
    try {
      const resp = await fetch(`/api/tissue-color-analysis?image_id=${encodeURIComponent(imageId)}`);
      if (resp.ok) {
        const data = await resp.json();
        if (data.tissue_color_analysis) {
          currentTissueColorAnalysis = data.tissue_color_analysis;
          await loadColorOverlay(imageId);
          displayTissueColorAnalysis(data.tissue_color_analysis);
          viewMode = 'color';
          updateViewSwitcher();
          return;
        }
      }
    } catch { /* ignore */ }
    currentTissueColorAnalysis = null;
    tissueColorPanel.hidden = true;
    updateViewSwitcher();
  }

  async function runMeasurement() {
    const record = currentRecord();
    if (!record || !currentCalibration) return;
    measureBtn.disabled = true;
    measureBtn.classList.add('running');
    measureBtn.textContent = '计算中…';
    status('正在执行定量计算…');
    try {
      const resp = await fetch('/api/measurement', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_id: record.image_id, mask_kind: currentMaskKind || 'web_refined' }),
      });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || '计算失败');
      const result = await resp.json();
      currentMeasurement = result;
      record.has_measurement = true;
      displayMeasurement(result);
      updateToolbarButtons();
      renderRecords();
      showToast('定量计算完成');
      status(`${record.image_id} · 定量计算已保存，可继续颜色分区 · 缩放 ${Math.round(zoomScale * 100)}%`);
    } catch (err) {
      showToast(err.message || '定量计算失败', 'error');
      status(err.message || '定量计算失败');
    } finally {
      measureBtn.disabled = false;
      measureBtn.classList.remove('running');
      measureBtn.textContent = '执行定量计算';
      updateToolbarButtons();
    }
  }

  async function runTissueColorAnalysis() {
    const record = currentRecord();
    const maskKind = activeQuantMaskKind();
    if (!record || !currentMeasurement || !currentCalibration || !maskKind) return;
    colorBtn.disabled = true;
    colorBtn.classList.add('running');
    colorBtn.textContent = '分析中…';
    status('正在分析伤口 mask 内的黑 / 红 / 黄颜色区域…');
    try {
      const resp = await fetch('/api/tissue-color-analysis', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_id: record.image_id, mask_kind: maskKind }),
      });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || '颜色分区失败');
      const result = await resp.json();
      currentTissueColorAnalysis = result;
      resetColorEditState();
      await loadColorOverlay(record.image_id);
      displayTissueColorAnalysis(result);
      viewMode = 'color';
      draw();
      markCurrentRecordColorAnalyzed();
      showToast('颜色分区完成');
      status(`${record.image_id} · 颜色分区已保存 · 缩放 ${Math.round(zoomScale * 100)}%`);
    } catch (err) {
      showToast(err.message || '颜色分区失败', 'error');
      status(err.message || '颜色分区失败');
    } finally {
      colorBtn.disabled = false;
      colorBtn.classList.remove('running');
      colorBtn.textContent = '颜色分区';
      updateToolbarButtons();
    }
  }

  function displayMeasurement(result) {
    const m = result.measurement || result;
    const c = result.calibration || currentCalibration || {};
    resultArea.textContent = (m.area_cm2 ?? '—').toString();
    resultPerimeter.textContent = (m.perimeter_cm ?? '—').toString();
    resultLength.textContent = (m.max_length_cm ?? '—').toString();
    resultWidth.textContent = (m.max_width_cm ?? '—').toString();
    resultPanel.hidden = false;
    resultDownloadBtn.disabled = false;
    resultDownloadBtn._data = buildDownloadPayload();
  }

  async function loadColorOverlay(imageId) {
    return new Promise((resolve) => {
      const nextOverlay = new Image();
      nextOverlay.onload = () => { colorOverlayImage = nextOverlay; resolve(); };
      nextOverlay.onerror = () => { colorOverlayImage = null; resolve(); };
      nextOverlay.src = `/tissue-color-overlay?image_id=${encodeURIComponent(imageId)}&t=${Date.now()}`;
    });
  }

  function resetColorEditState() {
    colorEditMode = false;
    colorPainting = false;
    colorLabelCanvas = null;
    colorLabelCtx = null;
    colorEditOverlayCanvas = null;
    colorEditOverlayCtx = null;
    colorEditableMask = null;
    colorEditHistory = [];
    canvas.parentElement?.classList.remove('color-editing');
    if (colorEditTools) colorEditTools.hidden = true;
    if (colorEditStartBtn) colorEditStartBtn.hidden = false;
    if (colorEditSaveBtn) colorEditSaveBtn.hidden = true;
    if (colorEditExitBtn) colorEditExitBtn.hidden = true;
    if (colorEditUndoBtn) colorEditUndoBtn.disabled = true;
  }

  function setColorEditUi(active) {
    colorEditMode = active;
    canvas.parentElement?.classList.toggle('color-editing', active);
    if (colorEditTools) colorEditTools.hidden = !active;
    if (colorEditStartBtn) colorEditStartBtn.hidden = active;
    if (colorEditSaveBtn) colorEditSaveBtn.hidden = !active;
    if (colorEditExitBtn) colorEditExitBtn.hidden = !active;
    if (colorEditUndoBtn) colorEditUndoBtn.disabled = colorEditHistory.length === 0;
    colorEditTools?.querySelectorAll('[data-color-edit-label]').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.colorEditLabel === colorEditLabel);
    });
  }

  function ensureColorEditCanvases() {
    if (!naturalWidth || !naturalHeight) throw new Error('原图尚未加载，无法修正颜色分区。');
    colorLabelCanvas = colorLabelCanvas || document.createElement('canvas');
    colorEditOverlayCanvas = colorEditOverlayCanvas || document.createElement('canvas');
    colorLabelCanvas.width = naturalWidth;
    colorLabelCanvas.height = naturalHeight;
    colorEditOverlayCanvas.width = naturalWidth;
    colorEditOverlayCanvas.height = naturalHeight;
    colorLabelCtx = colorLabelCanvas.getContext('2d', { willReadFrequently: true });
    colorEditOverlayCtx = colorEditOverlayCanvas.getContext('2d', { willReadFrequently: true });
    colorLabelCtx.imageSmoothingEnabled = false;
    colorEditOverlayCtx.imageSmoothingEnabled = false;
  }

  async function loadColorLabel(imageId) {
    ensureColorEditCanvases();
    return new Promise((resolve, reject) => {
      const labelImg = new Image();
      labelImg.onload = () => {
        colorLabelCtx.clearRect(0, 0, naturalWidth, naturalHeight);
        colorLabelCtx.drawImage(labelImg, 0, 0, naturalWidth, naturalHeight);
        buildColorEditableMask();
        rebuildColorEditOverlay();
        resolve();
      };
      labelImg.onerror = () => reject(new Error('当前颜色分区缺少可编辑标签图，请重新执行颜色分区。'));
      labelImg.src = `/tissue-color-label?image_id=${encodeURIComponent(imageId)}&t=${Date.now()}`;
    });
  }

  function buildColorEditableMask() {
    const imageData = colorLabelCtx.getImageData(0, 0, naturalWidth, naturalHeight);
    colorEditableMask = new Uint8Array(naturalWidth * naturalHeight);
    for (let i = 0, p = 0; i < imageData.data.length; i += 4, p += 1) {
      colorEditableMask[p] = imageData.data[i] > 0 ? 1 : 0;
    }
  }

  function rebuildColorEditOverlay() {
    if (!colorLabelCtx || !colorEditOverlayCtx) return;
    const labelData = colorLabelCtx.getImageData(0, 0, naturalWidth, naturalHeight);
    const overlayData = colorEditOverlayCtx.createImageData(naturalWidth, naturalHeight);
    const labelToKey = { 1: 'black', 2: 'red', 3: 'yellow', 4: 'other' };
    for (let i = 0; i < labelData.data.length; i += 4) {
      const key = labelToKey[labelData.data[i]];
      if (!key) continue;
      const rgba = colorOverlayRgba[key];
      overlayData.data[i] = rgba[0];
      overlayData.data[i + 1] = rgba[1];
      overlayData.data[i + 2] = rgba[2];
      overlayData.data[i + 3] = rgba[3];
    }
    colorEditOverlayCtx.putImageData(overlayData, 0, 0);
    draw();
  }

  async function startColorEdit() {
    const record = currentRecord();
    if (!record || !currentTissueColorAnalysis) {
      showToast('请先执行颜色分区，再进行人工修正。', 'error');
      return;
    }
    if (calibMode) exitCalibMode();
    try {
      await loadColorLabel(record.image_id);
    } catch (err) {
      showToast(err.message || '标签图加载失败', 'error');
      return;
    }
    colorEditHistory = [];
    setColorEditUi(true);
    viewMode = 'color';
    updateViewSwitcher();
    status(`${record.image_id} · 正在人工修正颜色分区，保存后会重新计算面积比例`);
  }

  function exitColorEdit({ redraw = true } = {}) {
    resetColorEditState();
    if (redraw) draw();
    status(`${currentRecord()?.image_id || ''} · ${viewModeLabel()} · 缩放 ${Math.round(zoomScale * 100)}%`);
  }

  function pushColorEditHistory() {
    if (!colorLabelCtx) return;
    colorEditHistory.push(colorLabelCtx.getImageData(0, 0, naturalWidth, naturalHeight));
    if (colorEditHistory.length > 12) colorEditHistory.shift();
    if (colorEditUndoBtn) colorEditUndoBtn.disabled = false;
  }

  function undoColorEdit() {
    const previous = colorEditHistory.pop();
    if (!previous || !colorLabelCtx) return;
    colorLabelCtx.putImageData(previous, 0, 0);
    rebuildColorEditOverlay();
    if (colorEditUndoBtn) colorEditUndoBtn.disabled = colorEditHistory.length === 0;
  }

  function colorCanvasPoint(event) {
    const rect = canvas.getBoundingClientRect();
    return {
      x: Math.round(((event.clientX - rect.left) / rect.width) * naturalWidth),
      y: Math.round(((event.clientY - rect.top) / rect.height) * naturalHeight),
    };
  }

  function paintColorLabel(event) {
    if (!colorEditMode || viewMode !== 'color' || !colorLabelCtx || !colorEditableMask) return;
    const point = colorCanvasPoint(event);
    const brushDisplayPx = Number(colorBrushSize?.value || 24);
    const radius = Math.max(1, brushDisplayPx / Math.max(zoomScale, 0.01));
    const x0 = Math.max(0, Math.floor(point.x - radius));
    const y0 = Math.max(0, Math.floor(point.y - radius));
    const x1 = Math.min(naturalWidth - 1, Math.ceil(point.x + radius));
    const y1 = Math.min(naturalHeight - 1, Math.ceil(point.y + radius));
    const width = x1 - x0 + 1;
    const height = y1 - y0 + 1;
    if (width <= 0 || height <= 0) return;
    const imageData = colorLabelCtx.getImageData(x0, y0, width, height);
    const labelValue = colorLabelIds[colorEditLabel] || colorLabelIds.red;
    const radius2 = radius * radius;
    for (let y = 0; y < height; y += 1) {
      for (let x = 0; x < width; x += 1) {
        const px = x0 + x;
        const py = y0 + y;
        const dx = px - point.x;
        const dy = py - point.y;
        if ((dx * dx + dy * dy) > radius2) continue;
        if (!colorEditableMask[py * naturalWidth + px]) continue;
        const offset = (y * width + x) * 4;
        imageData.data[offset] = labelValue;
        imageData.data[offset + 1] = labelValue;
        imageData.data[offset + 2] = labelValue;
        imageData.data[offset + 3] = 255;
      }
    }
    colorLabelCtx.putImageData(imageData, x0, y0);
    rebuildColorEditOverlay();
  }

  async function saveColorEditRefinement() {
    const record = currentRecord();
    const maskKind = activeQuantMaskKind();
    if (!record || !maskKind || !colorLabelCanvas) return;
    colorEditSaveBtn.disabled = true;
    colorEditSaveBtn.classList.add('running');
    colorEditSaveBtn.textContent = '保存中…';
    try {
      const resp = await fetch('/api/tissue-color-analysis/refine', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          image_id: record.image_id,
          mask_kind: maskKind,
          label_png: colorLabelCanvas.toDataURL('image/png'),
        }),
      });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || '保存颜色修正失败');
      const result = await resp.json();
      currentTissueColorAnalysis = result;
      await loadColorOverlay(record.image_id);
      displayTissueColorAnalysis(result);
      markCurrentRecordColorAnalyzed();
      exitColorEdit({ redraw: false });
      viewMode = 'color';
      draw();
      renderRecords();
      showToast('颜色分区修正已保存');
      status(`${record.image_id} · 颜色分区人工修正已保存 · 缩放 ${Math.round(zoomScale * 100)}%`);
    } catch (err) {
      showToast(err.message || '保存颜色修正失败', 'error');
      status(err.message || '保存颜色修正失败');
    } finally {
      colorEditSaveBtn.disabled = false;
      colorEditSaveBtn.classList.remove('running');
      colorEditSaveBtn.textContent = '保存修正';
    }
  }

  function displayTissueColorAnalysis(result) {
    const analysis = result.analysis || result;
    const regions = analysis.regions || {};
    setColorMetric(colorBlackArea, colorBlackRatio, regions.black);
    setColorMetric(colorRedArea, colorRedRatio, regions.red);
    setColorMetric(colorYellowArea, colorYellowRatio, regions.yellow);
    setColorMetric(colorOtherArea, colorOtherRatio, regions.other);
    tissueColorPanel.hidden = false;
    resultDownloadBtn.disabled = false;
    resultDownloadBtn._data = buildDownloadPayload();
    updateViewSwitcher();
  }

  function setColorMetric(areaEl, ratioEl, region) {
    areaEl.textContent = region?.area_cm2 != null ? String(region.area_cm2) : '—';
    ratioEl.textContent = region?.ratio != null ? `${Math.round(Number(region.ratio) * 1000) / 10}%` : '—';
    const card = areaEl.closest('.color-metric');
    if (card) {
      const basis = region?.clinical_basis || rybClinicalBasis[[...card.classList].find((name) => rybClinicalBasis[name])];
      if (basis) card.title = basis;
    }
  }

  function buildDownloadPayload() {
    return {
      measurement: currentMeasurement,
      tissue_color_analysis: currentTissueColorAnalysis,
    };
  }

  function markCurrentRecordColorAnalyzed() {
    const record = currentRecord();
    if (!record) return;
    record.has_tissue_color_analysis = true;
    renderRecords();
  }

  // ── Image / mask loading ───────────────────────────────────────────────────────

  function renderRecordCard(record, index) {
    const item = document.createElement('button');
    item.type = 'button';
    item.className = `record ${index === currentIndex ? 'active' : ''}`;

    const titleLine = document.createElement('div');
    titleLine.className = 'record-title';
    const idEl = document.createElement('b');
    idEl.textContent = record.image_id;
    titleLine.appendChild(idEl);
    const badgeItems = [];
    if (record.has_web_refined_mask) badgeItems.push('精修');
    if (record.has_calibration) badgeItems.push('已标定');
    if (record.has_measurement) badgeItems.push('已测量');
    if (record.has_tissue_color_analysis) badgeItems.push('已分区');
    if (badgeItems.length) {
      const statusWrap = document.createElement('span');
      statusWrap.className = 'record-badges';
      badgeItems.forEach((label) => {
        const badge = document.createElement('span');
        badge.className = 'badge';
        badge.textContent = label;
        statusWrap.appendChild(badge);
      });
      titleLine.appendChild(statusWrap);
    }

    const subtitle = document.createElement('small');
    const fullPath = record.image_path || '';
    subtitle.textContent = fullPath ? '悬停查看原图路径' : '暂无原图路径';
    subtitle.title = fullPath;
    item.title = fullPath ? `原图路径：${fullPath}` : record.image_id;

    const meta = document.createElement('div');
    meta.className = 'record-main';
    meta.appendChild(titleLine);
    meta.appendChild(subtitle);

    item.appendChild(meta);
    item.addEventListener('click', () => selectRecord(index));
    return item;
  }

  function renderRecords() {
    recordList.innerHTML = '';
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
      const groupEntries = importedGroups.get(dateKey) || [];
      const section = document.createElement('section');
      section.className = 'record-group';
      const header = document.createElement('button');
      header.type = 'button';
      header.className = `record-group-toggle ${collapsedImportGroups.has(dateKey) ? 'collapsed' : ''}`;
      header.innerHTML = `<span>导入日期 · ${dateKey}</span><span class="record-group-count">${groupEntries.length} 张</span>`;
      header.addEventListener('click', () => {
        if (collapsedImportGroups.has(dateKey)) collapsedImportGroups.delete(dateKey);
        else collapsedImportGroups.add(dateKey);
        renderRecords();
      });
      section.appendChild(header);
      if (!collapsedImportGroups.has(dateKey)) {
        const body = document.createElement('div');
        body.className = 'record-group-body';
        groupEntries.forEach(({ record, index }) => body.appendChild(renderRecordCard(record, index)));
        section.appendChild(body);
      }
      recordList.appendChild(section);
    });

    if (regularEntries.length) {
      const section = document.createElement('section');
      section.className = 'record-group record-group-regular';
      const header = document.createElement('div');
      header.className = 'record-group-label';
      header.textContent = '已有图片';
      section.appendChild(header);
      const body = document.createElement('div');
      body.className = 'record-group-body';
      regularEntries.forEach(({ record, index }) => body.appendChild(renderRecordCard(record, index)));
      section.appendChild(body);
      recordList.appendChild(section);
    }

    if (!recordList.childElementCount) {
      const empty = document.createElement('div');
      empty.className = 'record-empty';
      empty.textContent = records.length ? '没有符合筛选条件的图片。' : '暂无图片，请先在数据管理页面导入记录。';
      recordList.appendChild(empty);
    }
  }

  function applyRecordFilters() {
    const entries = filteredRecordEntries();
    renderRecords();
    if (entries.length && !entries.some(({ index }) => index === currentIndex)) {
      selectRecord(entries[0].index);
    }
  }

  function loadMask(record) {
    return new Promise((resolve) => {
      const kind = activeMaskKind(record);
      currentMaskKind = kind;
      if (!kind) { maskImage = null; resolve(); return; }
      const nextMask = new Image();
      nextMask.onload = () => { maskImage = nextMask; resolve(); };
      nextMask.onerror = () => { maskImage = null; resolve(); };
      nextMask.src = `/mask?kind=${encodeURIComponent(kind)}&image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`;
    });
  }

  async function selectRecord(index) {
    currentIndex = index;
    renderRecords();
    const record = currentRecord();
    if (!record) return;

    // Reset state for new record
    if (calibMode) exitCalibMode();
    window.clearTimeout(calibrationSaveTimer);
    calibPoints = { O: null, X: null, Y: null };
    pendingCalibration = null;
    activeAutoCandidate = null;
    calibSaveBtn.textContent = '保存标定';
    calibSaveBtn.disabled = true;
    currentMeasurement = null;
    currentTissueColorAnalysis = null;
    colorOverlayImage = null;
    resetColorEditState();
    viewMode = 'combined';
    resultPanel.hidden = true;
    tissueColorPanel.hidden = true;
    resultDownloadBtn.disabled = true;

    await loadCalibration(record.image_id);
    await loadMeasurement(record.image_id);
    await loadTissueColorAnalysis(record.image_id);

    image = new Image();
    image.onload = async () => {
      naturalWidth = image.naturalWidth;
      naturalHeight = image.naturalHeight;
      await loadMask(record);
      if (!currentMaskKind && viewMode === 'combined') viewMode = 'original';
      draw();
      fitToWindow();
      updateToolbarButtons();
      updateViewSwitcher();
      if (!currentMaskKind) {
        status(`${record.image_id} · 暂无精修 mask，请先在分割页完成人工精修后再量化`);
      } else {
        status(`${record.image_id} · ${viewModeLabel()} · 缩放 ${Math.round(zoomScale * 100)}%`);
      }
    };
    image.onerror = () => showToast(`原图加载失败：${record.image_id}`, 'error');
    image.src = `/image?image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`;
  }

  async function fetchRecords() {
    const resp = await fetch('/api/records');
    if (!resp.ok) throw new Error('无法读取图像列表。');
    const payload = await resp.json();
    records = payload.records || [];
    renderRecords();
    const entries = filteredRecordEntries();
    if (entries.length) {
      const nextIndex = entries.some(({ index }) => index === currentIndex)
        ? currentIndex
        : entries[0].index;
      selectRecord(nextIndex);
    }
  }

  // ── Event wiring ───────────────────────────────────────────────────────────────

  calibrationBtn.addEventListener('click', () => {
    if (calibMode) exitCalibMode();
    else enterCalibMode();
  });
  patientFilterInput?.addEventListener('input', applyRecordFilters);
  statusFilterSelect?.addEventListener('change', applyRecordFilters);
  autoCalibrationBtn.addEventListener('click', runAutoCalibration);
  measureBtn.addEventListener('click', runMeasurement);
  colorBtn.addEventListener('click', runTissueColorAnalysis);
  colorEditStartBtn?.addEventListener('click', startColorEdit);
  colorEditSaveBtn?.addEventListener('click', saveColorEditRefinement);
  colorEditExitBtn?.addEventListener('click', () => exitColorEdit());
  colorEditUndoBtn?.addEventListener('click', undoColorEdit);
  colorBrushSize?.addEventListener('input', () => {
    if (colorBrushSizeLabel) colorBrushSizeLabel.textContent = `${colorBrushSize.value}px`;
  });
  colorEditTools?.addEventListener('click', (event) => {
    const target = event.target;
    const btn = target instanceof Element ? target.closest('[data-color-edit-label]') : null;
    if (!btn) return;
    colorEditLabel = btn.dataset.colorEditLabel || 'red';
    setColorEditUi(colorEditMode);
  });

  calibOriginBtn.addEventListener('click', () => setCalibSubMode('O'));
  calibXBtn.addEventListener('click', () => setCalibSubMode('X'));
  calibYBtn.addEventListener('click', () => setCalibSubMode('Y'));
  calibRealXInput.addEventListener('input', () => {
    if (calibPoints.O && calibPoints.X && calibPoints.Y) computeCalibration();
  });
  calibRealYInput.addEventListener('input', () => {
    if (calibPoints.O && calibPoints.X && calibPoints.Y) computeCalibration();
  });
  calibSaveBtn.addEventListener('click', saveCalibration);
  calibClearBtn.addEventListener('click', () => {
    calibPoints = { O: null, X: null, Y: null };
    pendingCalibration = null;
    activeAutoCandidate = null;
    calibSaveBtn.disabled = true;
    setCalibSubMode('O');
    draw();
    status('已清除标定点');
  });
  calibExitBtn.addEventListener('click', exitCalibMode);

  fitBtn.addEventListener('click', fitToWindow);
  zoomOutBtn.addEventListener('click', () => setZoom(zoomScale * 0.85));
  zoomInBtn.addEventListener('click', () => setZoom(zoomScale * 1.15));
  viewSwitcher?.addEventListener('click', (event) => {
    const btn = event.target.closest('[data-view-mode]');
    if (!btn || btn.disabled) return;
    setViewMode(viewMode === btn.dataset.viewMode ? 'original' : btn.dataset.viewMode);
  });

  // ── Pinch / Ctrl+wheel zoom (cursor-centred) ─────────────────────────────────
  const wrap = canvas.parentElement;
  canvas.addEventListener('mousedown', (e) => {
    if (!colorEditMode || viewMode !== 'color' || e.button !== 0) return;
    e.preventDefault();
    e.stopPropagation();
    pushColorEditHistory();
    colorPainting = true;
    paintColorLabel(e);
  });
  canvas.addEventListener('mousemove', (e) => {
    if (!colorPainting) return;
    e.preventDefault();
    paintColorLabel(e);
  });
  wrap.addEventListener('wheel', (e) => {
    if (!(e.ctrlKey || e.metaKey)) return;
    e.preventDefault();
    const rect = wrap.getBoundingClientRect();
    // Cursor in canvas logical coordinates before zoom
    const cursorCX = (e.clientX - rect.left + wrap.scrollLeft) / zoomScale;
    const cursorCY = (e.clientY - rect.top  + wrap.scrollTop)  / zoomScale;
    setZoom(zoomScale * (e.deltaY < 0 ? 1.12 : 1 / 1.12), { keepCenter: false });
    // Re-anchor scroll so the point under the cursor stays fixed
    wrap.scrollLeft = cursorCX * zoomScale - (e.clientX - rect.left);
    wrap.scrollTop  = cursorCY * zoomScale - (e.clientY - rect.top);
  }, { passive: false });

  // ── Drag-to-pan ───────────────────────────────────────────────────────────────
  // Works in all modes. In calibration mode a plain click still places a point
  // because the browser suppresses the click event when the pointer has moved.
  let panState = null;
  wrap.addEventListener('mousedown', (e) => {
    if (colorEditMode) return;
    if (e.button !== 0) return;
    panState = { x: e.clientX, y: e.clientY, sl: wrap.scrollLeft, st: wrap.scrollTop, dragging: false };
  });
  document.addEventListener('mousemove', (e) => {
    if (!panState) return;
    const dx = e.clientX - panState.x;
    const dy = e.clientY - panState.y;
    if (!panState.dragging && Math.hypot(dx, dy) < 5) return;
    panState.dragging = true;
    wrap.scrollLeft = panState.sl - dx;
    wrap.scrollTop  = panState.st - dy;
    wrap.style.cursor = 'grabbing';
    canvas.style.cursor = 'grabbing';
  });
  document.addEventListener('mouseup', () => {
    colorPainting = false;
    if (panState?.dragging) {
      wrap.style.cursor = '';
      canvas.style.cursor = calibMode ? 'crosshair' : '';
    }
    panState = null;
  });

  // ── Window resize → re-fit ────────────────────────────────────────────────────
  window.addEventListener('resize', () => {
    if (Math.abs(zoomScale - fitScale) < 0.02) requestAnimationFrame(fitToWindow);
  });
  opacityEl.addEventListener('input', () => {
    opacityLabel.textContent = `${opacityEl.value}%`;
    draw();
  });

  brightnessEl.addEventListener('input', () => {
    brightnessLabel.textContent = `${brightnessEl.value}%`;
    draw();
  });

  resultDownloadBtn.addEventListener('click', () => {
    const data = resultDownloadBtn._data || currentMeasurement;
    if (!data) return;
    const blob = new Blob([JSON.stringify(data, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const a = document.createElement('a');
    a.href = url;
    a.download = `${currentRecord()?.image_id || 'measurement'}_quantification.json`;
    a.click();
    URL.revokeObjectURL(url);
    showToast('JSON 已下载');
  });

  fetchRecords().catch((err) => {
    showToast(err.message || '量化页面初始化失败。', 'error');
    status(err.message || '量化页面初始化失败。');
  });
}

initQuantificationPage();
