function initQuantificationPage() {
  const recordList = document.getElementById('quantRecordList');
  const canvas = document.getElementById('quantCanvas');
  const ctx = canvas.getContext('2d');
  const statusEl = document.getElementById('quantStatus');
  const toastHost = document.getElementById('toastHost');
  const opacityEl = document.getElementById('quantOpacity');
  const opacityLabel = document.getElementById('quantOpacityLabel');
  const refinedBtn = document.getElementById('quantMaskRefinedBtn');
  const sam2Btn = document.getElementById('quantMaskSam2Btn');
  const openImageBtn = document.getElementById('quantOpenImageBtn');
  const openMaskBtn = document.getElementById('quantOpenMaskBtn');
  const fitBtn = document.getElementById('quantFitBtn');
  const zoomOutBtn = document.getElementById('quantZoomOutBtn');
  const zoomInBtn = document.getElementById('quantZoomInBtn');
  const actualBtn = document.getElementById('quantActualBtn');
  const prevBtn = document.getElementById('quantPrevBtn');
  const nextBtn = document.getElementById('quantNextBtn');

  const image = new Image();
  let maskImage = null;
  let records = [];
  let currentIndex = 0;
  let naturalWidth = 0;
  let naturalHeight = 0;
  let zoomScale = 1;
  let fitScale = 1;
  let preferredMaskKind = 'web_refined';
  let currentMaskKind = '';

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
    status(`量化预览：${currentRecord()?.image_id || ''} · mask=${currentMaskKind || 'none'} · 缩放 ${Math.round(zoomScale * 100)}%`);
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

  function draw() {
    if (!naturalWidth || !naturalHeight) return;
    canvas.width = naturalWidth;
    canvas.height = naturalHeight;
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.drawImage(image, 0, 0, naturalWidth, naturalHeight);
    if (maskImage?.complete && maskImage.naturalWidth > 0) {
      ctx.save();
      ctx.globalAlpha = Number(opacityEl.value) / 100;
      ctx.drawImage(maskImage, 0, 0, naturalWidth, naturalHeight);
      ctx.restore();
    }
    applyCanvasDisplaySize();
  }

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
      const badges = [record.has_web_refined_mask ? '有精修' : '', record.has_sam2_mask ? '有 SAM2' : ''].filter(Boolean).join(' · ');
      item.innerHTML = `<div class="record-main"><strong class="record-title">${record.image_id}${badges ? ` · <span class="badge">${badges}</span>` : ''}</strong><small>${record.image_path}</small></div>`;
      item.addEventListener('click', () => selectRecord(index));
      recordList.appendChild(item);
    });
  }

  function loadMask(record) {
    return new Promise((resolve) => {
      const kind = activeMaskKind(record);
      currentMaskKind = kind;
      if (!kind) {
        maskImage = null;
        resolve();
        return;
      }
      const nextMask = new Image();
      nextMask.onload = () => { maskImage = nextMask; resolve(); };
      nextMask.onerror = () => { maskImage = null; resolve(); };
      nextMask.src = `/mask?kind=${encodeURIComponent(kind)}&image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`;
    });
  }

  function selectRecord(index) {
    currentIndex = index;
    renderRecords();
    const record = currentRecord();
    if (!record) return;
    updateMaskButtons(record);
    image = new Image();
    image.onload = async () => {
      naturalWidth = image.naturalWidth;
      naturalHeight = image.naturalHeight;
      await loadMask(record);
      draw();
      fitToWindow();
      status(`量化预览：${record.image_id} · mask=${currentMaskKind || 'none'} · 缩放 ${Math.round(zoomScale * 100)}%`);
    };
    image.onerror = () => showToast(`原图加载失败：${record.image_id}`, 'error');
    image.src = `/image?image_id=${encodeURIComponent(record.image_id)}&t=${Date.now()}`;
  }

  async function fetchRecords() {
    const response = await fetch('/api/records');
    if (!response.ok) throw new Error('无法读取图像列表。');
    const payload = await response.json();
    records = payload.records || [];
    renderRecords();
    if (records.length) selectRecord(Math.min(currentIndex, records.length - 1));
  }

  refinedBtn.addEventListener('click', async () => {
    preferredMaskKind = 'web_refined';
    updateMaskButtons(currentRecord());
    await loadMask(currentRecord());
    draw();
    status(`量化预览已切换：优先 Web 精修 mask`);
  });
  sam2Btn.addEventListener('click', async () => {
    preferredMaskKind = 'sam2';
    updateMaskButtons(currentRecord());
    await loadMask(currentRecord());
    draw();
    status(`量化预览已切换：仅使用 SAM2 mask`);
  });
  openImageBtn.addEventListener('click', openCurrentImage);
  openMaskBtn.addEventListener('click', openCurrentMask);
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

  fetchRecords().catch((error) => {
    showToast(error.message || '量化页面初始化失败。', 'error');
    status(error.message || '量化页面初始化失败。');
  });
}

initQuantificationPage();
