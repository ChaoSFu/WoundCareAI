function initQuantificationPage() {
  const recordList = document.getElementById('quantRecordList');
  const canvas = document.getElementById('quantCanvas');
  const ctx = canvas.getContext('2d');
  const statusEl = document.getElementById('quantStatus');
  const toastHost = document.getElementById('toastHost');
  const opacityEl = document.getElementById('quantOpacity');
  const opacityLabel = document.getElementById('quantOpacityLabel');
  const brightnessEl = document.getElementById('quantBrightness');
  const brightnessLabel = document.getElementById('quantBrightnessLabel');
  const refinedBtn = document.getElementById('quantMaskRefinedBtn');
  const sam2Btn = document.getElementById('quantMaskSam2Btn');
  const openImageBtn = document.getElementById('quantOpenImageBtn');
  const openMaskBtn = document.getElementById('quantOpenMaskBtn');
  const calibrationBtn = document.getElementById('quantCalibrationBtn');
  const measureBtn = document.getElementById('quantMeasureBtn');
  const fitBtn = document.getElementById('quantFitBtn');
  const zoomOutBtn = document.getElementById('quantZoomOutBtn');
  const zoomInBtn = document.getElementById('quantZoomInBtn');
  const actualBtn = document.getElementById('quantActualBtn');
  const prevBtn = document.getElementById('quantPrevBtn');
  const nextBtn = document.getElementById('quantNextBtn');

  // Calibration toolbar
  const calibToolbar = document.getElementById('calibrationToolbar');
  const calibOriginBtn = document.getElementById('calibOriginBtn');
  const calibXBtn = document.getElementById('calibXBtn');
  const calibYBtn = document.getElementById('calibYBtn');
  const calibRealXInput = document.getElementById('calibRealXInput');
  const calibRealYInput = document.getElementById('calibRealYInput');
  const calibComputeBtn = document.getElementById('calibComputeBtn');
  const calibSaveBtn = document.getElementById('calibSaveBtn');
  const calibClearBtn = document.getElementById('calibClearBtn');
  const calibExitBtn = document.getElementById('calibExitBtn');

  // Step cards
  const stepInput = document.getElementById('quantStepInput');
  const stepCalib = document.getElementById('quantStepCalib');
  const stepMeasure = document.getElementById('quantStepMeasure');

  // Result panel
  const resultPanel = document.getElementById('quantResultPanel');
  const resultArea = document.getElementById('resultArea');
  const resultPerimeter = document.getElementById('resultPerimeter');
  const resultLength = document.getElementById('resultLength');
  const resultWidth = document.getElementById('resultWidth');
  const resultCalibNote = document.getElementById('resultCalibNote');
  const resultDownloadBtn = document.getElementById('resultDownloadBtn');

  let image = new Image();
  let maskImage = null;
  let records = [];
  let currentIndex = 0;
  let naturalWidth = 0;
  let naturalHeight = 0;
  let zoomScale = 1;
  let fitScale = 1;
  let preferredMaskKind = 'web_refined';
  let currentMaskKind = '';

  // Calibration state
  let calibMode = false;
  let calibSubMode = 'O'; // 'O' | 'X' | 'Y'
  let calibPoints = { O: null, X: null, Y: null };
  let currentCalibration = null;  // loaded from backend
  let pendingCalibration = null;  // computed but not yet saved
  let currentMeasurement = null;

  function currentRecord() {
    return records[currentIndex] || null;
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
    if (preferredMaskKind === 'web_refined' && record.has_web_refined_mask) return 'web_refined';
    if (record.has_sam2_mask) return 'sam2';
    if (record.has_web_refined_mask) return 'web_refined';
    return '';
  }

  function updateMaskButtons(record) {
    const hasRefined = !!record?.has_web_refined_mask;
    const hasSam2 = !!record?.has_sam2_mask;
    refinedBtn.disabled = !hasRefined;
    sam2Btn.disabled = !hasSam2;
    refinedBtn.classList.toggle('active', preferredMaskKind === 'web_refined');
    sam2Btn.classList.toggle('active', preferredMaskKind === 'sam2');
  }

  function updateStepCards() {
    const hasRecord = !!currentRecord();
    const hasCalib = !!currentCalibration;
    const hasMeasure = !!currentMeasurement;

    stepInput.classList.toggle('active', hasRecord);
    stepInput.classList.toggle('step-done', false);

    stepCalib.classList.toggle('active', calibMode || hasCalib);
    stepCalib.classList.toggle('step-done', hasCalib && !calibMode);

    stepMeasure.classList.toggle('active', hasMeasure);
    stepMeasure.classList.toggle('step-done', hasMeasure);

    updateToolbarButtons();
  }

  /** Show/hide toolbar buttons based on current step context. */
  function updateToolbarButtons() {
    const hasCalib = !!currentCalibration;

    // Step 1 buttons: mask source + mask viewer — hide during calibration
    const step1Btns = [refinedBtn, sam2Btn, openMaskBtn];
    step1Btns.forEach(b => b.classList.toggle('toolbar-hidden', calibMode));

    // Calibration entry button — hide during calibration (calib toolbar takes over)
    calibrationBtn.classList.toggle('toolbar-hidden', calibMode);

    // Measure button — only show when calibration exists and not in calibration mode
    measureBtn.classList.toggle('toolbar-hidden', !hasCalib || calibMode);
    // (keep disabled state for the button logic, just also hide when irrelevant)
    measureBtn.disabled = !hasCalib;
  }

  // Step card click: Step 2 → re-calibrate, Step 3 → re-measure
  function bindStepCardClick(el, action) {
    el.addEventListener('click', (e) => {
      if (e.target.closest('.step-info')) return; // let tooltip button handle itself
      action();
    });
    el.addEventListener('keydown', (e) => {
      if (e.key === 'Enter' || e.key === ' ') { e.preventDefault(); action(); }
    });
  }

  // Step 1: exit calibration mode (if active) and return to normal view
  bindStepCardClick(stepInput, () => {
    if (calibMode) exitCalibMode();
  });

  // Step 2: enter calibration; if already in calibration mode, reset points to restart
  bindStepCardClick(stepCalib, () => {
    if (!currentRecord()) return;
    if (!calibMode) {
      enterCalibMode();
    } else {
      calibPoints = { O: null, X: null, Y: null };
      pendingCalibration = null;
      calibSaveBtn.disabled = true;
      calibComputeBtn.disabled = true;
      setCalibSubMode('O');
      draw();
      status('已重置标定点，请重新点击 O → X → Y');
    }
  });

  // Step 3: re-run measurement; prompt if calibration is missing
  bindStepCardClick(stepMeasure, () => {
    if (calibMode) exitCalibMode();
    if (currentCalibration) runMeasurement();
    else showToast('请先完成标尺标定', 'error');
  });

  // ── Canvas zoom / fit ─────────────────────────────────────────────────────────

  function applyCanvasDisplaySize() {
    canvas.style.width = `${canvas.width * zoomScale}px`;
    canvas.style.height = `${canvas.height * zoomScale}px`;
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
    applyCanvasDisplaySize();
    if (keepCenter) {
      wrap.scrollLeft = Math.max(0, canvas.width * zoomScale * ratioX - wrap.clientWidth / 2);
      wrap.scrollTop = Math.max(0, canvas.height * zoomScale * ratioY - wrap.clientHeight / 2);
    }
    status(`${currentRecord()?.image_id || ''} · mask=${currentMaskKind || 'none'} · 缩放 ${Math.round(zoomScale * 100)}%`);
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

    if (maskImage?.complete && maskImage.naturalWidth > 0) {
      ctx.save();
      ctx.globalAlpha = Number(opacityEl.value) / 100;
      ctx.drawImage(maskImage, 0, 0, naturalWidth, naturalHeight);
      ctx.restore();
    }
    drawCalibOverlay();
    applyCanvasDisplaySize();
  }

  function drawCalibOverlay() {
    const pts = calibMode
      ? calibPoints
      : currentCalibration
        ? { O: currentCalibration.origin, X: currentCalibration.x_point, Y: currentCalibration.y_point }
        : null;

    if (!pts) return;

    // Markers are drawn in canvas (image) coords. Use 1/zoomScale to keep a fixed screen size.
    const R = 9 / zoomScale;
    const LW = 1.8 / zoomScale;
    const FS = Math.max(11, 14 / zoomScale);

    ctx.save();
    ctx.lineWidth = LW;

    // Axis lines from O
    const lineColors = { X: 'rgba(0, 160, 255, 0.7)', Y: 'rgba(0, 200, 90, 0.7)' };
    ['X', 'Y'].forEach(key => {
      if (pts[key] && pts.O) {
        ctx.strokeStyle = lineColors[key];
        ctx.setLineDash([5 / zoomScale, 4 / zoomScale]);
        ctx.beginPath();
        ctx.moveTo(pts.O.x, pts.O.y);
        ctx.lineTo(pts[key].x, pts[key].y);
        ctx.stroke();
        ctx.setLineDash([]);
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
      ctx.fillStyle = dotColors[key];
      ctx.strokeStyle = 'rgba(255,255,255,0.92)';
      ctx.lineWidth = 1.5 / zoomScale;
      ctx.beginPath();
      ctx.arc(pt.x, pt.y, R, 0, Math.PI * 2);
      ctx.fill();
      ctx.stroke();
      ctx.fillStyle = '#000';
      ctx.font = `bold ${FS}px sans-serif`;
      ctx.textBaseline = 'middle';
      ctx.fillText(key, pt.x + R + 3 / zoomScale, pt.y);
    });

    ctx.restore();
  }

  // ── Calibration mode ───────────────────────────────────────────────────────────

  function enterCalibMode() {
    calibMode = true;
    calibToolbar.classList.add('open');
    calibToolbar.setAttribute('aria-hidden', 'false');
    canvas.style.cursor = 'crosshair';
    canvas.addEventListener('click', handleCalibClick);
    setCalibSubMode('O');
    updateStepCards();
    status('标定模式：依次点击图像中的 O 原点 → X 轴点 → Y 轴点');
  }

  function exitCalibMode() {
    calibMode = false;
    calibToolbar.classList.remove('open');
    calibToolbar.setAttribute('aria-hidden', 'true');
    canvas.style.cursor = '';
    canvas.removeEventListener('click', handleCalibClick);
    draw();
    updateStepCards();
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
    updateCalibComputeBtn();
    // Auto-advance
    if (calibSubMode === 'O') setCalibSubMode('X');
    else if (calibSubMode === 'X') setCalibSubMode('Y');
  }

  function updateCalibComputeBtn() {
    calibComputeBtn.disabled = !(calibPoints.O && calibPoints.X && calibPoints.Y);
  }

  function computeCalibration() {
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
      method: 'semi_auto_dual_axis_l_ruler',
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
    calibSaveBtn.disabled = false;
    status(`标定计算完成：scale_x=${pendingCalibration.scale_x_mm_per_pixel} mm/px · scale_y=${pendingCalibration.scale_y_mm_per_pixel} mm/px · 质量评分=${qualityScore}`);
    showToast('标定已计算，请点击"保存标定"。');
  }

  async function saveCalibration() {
    const record = currentRecord();
    if (!record || !pendingCalibration) return;
    try {
      const resp = await fetch('/api/calibration', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ image_id: record.image_id, calibration: pendingCalibration }),
      });
      if (!resp.ok) throw new Error((await resp.json().catch(() => ({}))).detail || '保存标定失败');
      currentCalibration = pendingCalibration;
      pendingCalibration = null;
      calibSaveBtn.disabled = true;
      measureBtn.disabled = false;
      calibrationBtn.textContent = '重新标定';
      exitCalibMode();
      showToast('标定已保存');
    } catch (err) {
      showToast(err.message || '保存标定失败', 'error');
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
          return;
        }
      }
    } catch { /* ignore */ }
    currentMeasurement = null;
    resultPanel.hidden = true;
    resultDownloadBtn.disabled = true;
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
      displayMeasurement(result);
      updateStepCards();
      showToast('定量计算完成');
    } catch (err) {
      showToast(err.message || '定量计算失败', 'error');
      status(err.message || '定量计算失败');
    } finally {
      measureBtn.disabled = false;
      measureBtn.classList.remove('running');
      measureBtn.textContent = '执行定量计算';
    }
  }

  function displayMeasurement(result) {
    const m = result.measurement || result;
    const c = result.calibration || currentCalibration || {};
    resultArea.textContent = (m.area_cm2 ?? '—').toString();
    resultPerimeter.textContent = (m.perimeter_cm ?? '—').toString();
    resultLength.textContent = (m.max_length_cm ?? '—').toString();
    resultWidth.textContent = (m.max_width_cm ?? '—').toString();
    resultCalibNote.textContent = c.scale_x_mm_per_pixel
      ? `标定：scale_x=${c.scale_x_mm_per_pixel} mm/px · scale_y=${c.scale_y_mm_per_pixel} mm/px · 质量评分=${c.quality_score ?? '—'}`
      : '';
    resultPanel.hidden = false;
    resultDownloadBtn.disabled = false;
    resultDownloadBtn._data = result;
  }

  // ── Image / mask loading ───────────────────────────────────────────────────────

  function openCurrentImage() {
    const record = currentRecord();
    if (!record) return;
    window.open(`/image?image_id=${encodeURIComponent(record.image_id)}`, '_blank', 'noopener');
  }

  function openCurrentMask() {
    const record = currentRecord();
    if (!record || !currentMaskKind) return;
    window.open(`/mask?kind=${encodeURIComponent(currentMaskKind)}&image_id=${encodeURIComponent(record.image_id)}`, '_blank', 'noopener');
  }

  function renderRecords() {
    recordList.innerHTML = '';
    if (!records.length) {
      const empty = document.createElement('div');
      empty.className = 'record-empty';
      empty.textContent = '暂无图片，请先在分割页面导入或生成记录。';
      recordList.appendChild(empty);
      return;
    }
    records.forEach((record, index) => {
      const item = document.createElement('button');
      item.type = 'button';
      item.className = `record ${index === currentIndex ? 'active' : ''}`;
      const badges = [
        record.has_web_refined_mask ? '精修' : '',
        record.has_sam2_mask ? 'SAM2' : '',
        record.has_calibration ? '已标定' : '',
        record.has_measurement ? '已测量' : '',
      ].filter(Boolean).join(' · ');
      item.innerHTML = `<div class="record-main"><strong class="record-title">${record.image_id}${badges ? ` <span class="badge">${badges}</span>` : ''}</strong><small>${record.image_path}</small></div>`;
      item.addEventListener('click', () => selectRecord(index));
      recordList.appendChild(item);
    });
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
    calibPoints = { O: null, X: null, Y: null };
    pendingCalibration = null;
    calibSaveBtn.disabled = true;
    calibComputeBtn.disabled = true;
    currentMeasurement = null;
    resultPanel.hidden = true;
    resultDownloadBtn.disabled = true;

    updateMaskButtons(record);
    await loadCalibration(record.image_id);
    await loadMeasurement(record.image_id);

    image = new Image();
    image.onload = async () => {
      naturalWidth = image.naturalWidth;
      naturalHeight = image.naturalHeight;
      await loadMask(record);
      draw();
      fitToWindow();
      updateStepCards();
      status(`${record.image_id} · mask=${currentMaskKind || 'none'} · 缩放 ${Math.round(zoomScale * 100)}%`);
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
    if (records.length) selectRecord(Math.min(currentIndex, records.length - 1));
  }

  // ── Event wiring ───────────────────────────────────────────────────────────────

  refinedBtn.addEventListener('click', async () => {
    preferredMaskKind = 'web_refined';
    updateMaskButtons(currentRecord());
    await loadMask(currentRecord());
    draw();
    status('已切换：优先 Web 精修 mask');
  });
  sam2Btn.addEventListener('click', async () => {
    preferredMaskKind = 'sam2';
    updateMaskButtons(currentRecord());
    await loadMask(currentRecord());
    draw();
    status('已切换：仅使用 SAM2 mask');
  });
  openImageBtn.addEventListener('click', openCurrentImage);
  openMaskBtn.addEventListener('click', openCurrentMask);

  calibrationBtn.addEventListener('click', () => {
    if (calibMode) exitCalibMode();
    else enterCalibMode();
  });
  measureBtn.addEventListener('click', runMeasurement);

  calibOriginBtn.addEventListener('click', () => setCalibSubMode('O'));
  calibXBtn.addEventListener('click', () => setCalibSubMode('X'));
  calibYBtn.addEventListener('click', () => setCalibSubMode('Y'));
  calibComputeBtn.addEventListener('click', computeCalibration);
  calibSaveBtn.addEventListener('click', saveCalibration);
  calibClearBtn.addEventListener('click', () => {
    calibPoints = { O: null, X: null, Y: null };
    pendingCalibration = null;
    calibSaveBtn.disabled = true;
    calibComputeBtn.disabled = true;
    setCalibSubMode('O');
    draw();
    status('已清除标定点');
  });
  calibExitBtn.addEventListener('click', exitCalibMode);

  fitBtn.addEventListener('click', fitToWindow);
  zoomOutBtn.addEventListener('click', () => setZoom(zoomScale * 0.85));
  zoomInBtn.addEventListener('click', () => setZoom(zoomScale * 1.15));
  actualBtn.addEventListener('click', () => setZoom(1));
  prevBtn.addEventListener('click', () => { if (currentIndex > 0) selectRecord(currentIndex - 1); });
  nextBtn.addEventListener('click', () => { if (currentIndex < records.length - 1) selectRecord(currentIndex + 1); });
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
    a.download = `${currentRecord()?.image_id || 'measurement'}_measurement.json`;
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
