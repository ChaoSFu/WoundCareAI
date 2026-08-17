const filePattern = /^(P[A-Za-z0-9-]+)_(W[A-Za-z0-9-]+)_(V(\d{8})(\d{2}))_(I[A-Za-z0-9-]+)\.(png|jpe?g|tiff?|bmp)$/i;

function initDataPage() {
  const input = document.getElementById('dataUploadInput');
  const drop = document.getElementById('dataUploadDrop');
  const preview = document.getElementById('dataUploadPreview');
  const uploadBtn = document.getElementById('dataUploadBtn');
  const refreshBtn = document.getElementById('dataRefreshBtn');
  const tableBody = document.getElementById('dataTableBody');
  const statusEl = document.getElementById('dataStatus');
  const toastHost = document.getElementById('toastHost');
  const filterPatient = document.getElementById('filterPatient');
  const filterWound = document.getElementById('filterWound');
  const filterKeyword = document.getElementById('filterKeyword');
  const statsEl = document.getElementById('dataStats');
  const sortHeaders = Array.from(document.querySelectorAll('.data-sort-header'));
  const previewModal = document.getElementById('dataPreviewModal');
  const previewClose = document.getElementById('dataPreviewClose');
  const previewTitle = document.getElementById('dataPreviewTitle');
  const previewHeading = document.getElementById('dataPreviewHeading');
  const previewImage = document.getElementById('dataPreviewImage');
  const previewMask = document.getElementById('dataPreviewMask');
  const previewMaskCaption = document.getElementById('dataPreviewMaskCaption');
  let selectedFiles = [];
  let allRecords = [];
  let measurementByImage = new Map();
  let sortState = { field: 'visit_id', direction: 'asc' };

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

  function parseName(name) {
    const match = filePattern.exec(name);
    if (!match) return null;
    const rawDate = match[4];
    return {
      patient_id: match[1],
      wound_id: match[2],
      visit_id: match[3],
      visit_date: `${rawDate.slice(0, 4)}-${rawDate.slice(4, 6)}-${rawDate.slice(6)}`,
      visit_sequence: match[5],
      image_local_id: match[6],
    };
  }

  function setFiles(files) {
    selectedFiles = Array.from(files || []);
    preview.innerHTML = '';
    const seen = new Set();
    let hasError = false;
    selectedFiles.forEach((file) => {
      const parsed = parseName(file.name);
      const item = document.createElement('div');
      item.className = `data-file ${parsed ? 'valid' : 'invalid'}`;
      const title = document.createElement('b');
      title.textContent = file.name;
      const meta = document.createElement('span');
      if (seen.has(file.name.toLowerCase())) {
        hasError = true;
        item.classList.remove('valid');
        item.classList.add('invalid');
        meta.textContent = '重复文件名';
      } else if (!parsed) {
        hasError = true;
        meta.textContent = '命名不符合规范';
      } else {
        meta.textContent = `${parsed.patient_id} · ${parsed.wound_id} · ${parsed.visit_id} · ${parsed.image_local_id}`;
      }
      seen.add(file.name.toLowerCase());
      item.appendChild(title);
      item.appendChild(meta);
      preview.appendChild(item);
    });
    uploadBtn.disabled = !selectedFiles.length || hasError;
    status(selectedFiles.length ? `已选择 ${selectedFiles.length} 张图片` : '请选择要上传的图片。');
  }

  async function uploadFiles() {
    if (!selectedFiles.length) return;
    uploadBtn.disabled = true;
    uploadBtn.textContent = '上传中...';
    const formData = new FormData();
    selectedFiles.forEach((file) => formData.append('files', file));
    try {
      const resp = await fetch('/api/import-images', { method: 'POST', body: formData });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload.detail || payload.error || '上传失败');
      showToast(`已上传 ${payload.count} 张图片`);
      status(`已上传 ${payload.count} 张图片，并写入数据记录。`);
      selectedFiles = [];
      input.value = '';
      preview.innerHTML = '';
      await loadRecords();
    } catch (err) {
      showToast(err.message || '上传失败', 'error');
      status(err.message || '上传失败');
    } finally {
      uploadBtn.textContent = '上传并入库';
      uploadBtn.disabled = !selectedFiles.length;
    }
  }

  function statusBadges(record) {
    const badges = [];
    if (record.has_sam2_mask) badges.push('SAM2');
    if (record.has_web_refined_mask) badges.push('精修');
    if (record.has_calibration) badges.push('标定');
    if (record.has_measurement) badges.push('测量');
    if (record.has_llm_report_review) badges.push('AI报告');
    return badges.length ? badges : ['原图'];
  }

  function recordHasPrompt(record) {
    return Boolean(record.prompt && (record.prompt.bounding_box || record.prompt.points?.length));
  }

  function recordStatusStats(records) {
    return records.reduce((counts, record) => {
      counts.total += 1;
      if (!recordHasPrompt(record)) counts.unmarked += 1;
      if (recordHasPrompt(record)) counts.prompted += 1;
      if (record.has_sam2_mask) counts.sam2 += 1;
      if (record.has_web_refined_mask) counts.refined += 1;
      if (record.has_measurement) counts.measured += 1;
      if (record.has_llm_report_review) counts.aiReport += 1;
      return counts;
    }, {
      total: 0,
      unmarked: 0,
      prompted: 0,
      sam2: 0,
      refined: 0,
      measured: 0,
      aiReport: 0,
    });
  }

  function renderStats(filteredRecords) {
    if (!statsEl) return;
    const allCounts = recordStatusStats(allRecords);
    const filteredCounts = recordStatusStats(filteredRecords);
    const hasFilter = filteredRecords.length !== allRecords.length
      || Boolean(filterPatient.value || filterWound.value || filterKeyword.value);
    const scopeLabel = hasFilter ? '当前筛选' : '全部数据';
    const items = [
      { label: '未标记', value: filteredCounts.unmarked, note: '未做 Prompt 标注', accent: 'neutral' },
      { label: '已标', value: filteredCounts.prompted, note: '已有 Prompt', accent: 'prompted' },
      { label: '有结果', value: filteredCounts.sam2, note: '已有 SAM2 结果', accent: 'sam2' },
      { label: '已修正', value: filteredCounts.refined, note: '人工精修 mask', accent: 'refined' },
      { label: '已测量', value: filteredCounts.measured, note: '已有定量结果', accent: 'measured' },
      { label: 'AI 报告', value: filteredCounts.aiReport, note: '已有 AI 分析', accent: 'ai-report' },
    ];
    statsEl.innerHTML = `
      <div class="data-stats-summary">
        <span>${scopeLabel}</span>
        <strong>${filteredCounts.total}</strong>
        <small>/ ${allCounts.total} 张</small>
      </div>
      ${items.map((item) => `
        <div class="data-stat-card ${item.accent}">
          <span>${item.label}</span>
          <strong>${item.value}</strong>
          <small>${item.note}</small>
        </div>
      `).join('')}
    `;
  }

  function bestMaskKind(record) {
    if (record.has_web_refined_mask) return 'web_refined';
    if (record.has_sam2_mask) return 'sam2';
    if (record.has_refined_mask) return 'refined';
    if (record.has_medsam2_mask) return 'medsam2';
    return '';
  }

  function measurementSummary(record) {
    const result = measurementByImage.get(record.image_id);
    const measurement = result?.measurement || result;
    if (!measurement) return '未计算';
    return [
      `面积 ${measurement.area_cm2 ?? '-'} cm²`,
      `长 ${measurement.max_length_cm ?? '-'} cm`,
      `宽 ${measurement.max_width_cm ?? '-'} cm`,
    ].join(' · ');
  }

  function recordStatus(record) {
    if (record.has_measurement) return '已测量';
    if (record.has_calibration) return '已标定';
    if (record.has_web_refined_mask) return '已精修';
    if (record.has_sam2_mask) return '已预标注';
    return '未标注';
  }

  function normalized(value) {
    return String(value || '').toLowerCase();
  }

  function currentFilteredRecords() {
    const patient = normalized(filterPatient.value);
    const wound = normalized(filterWound.value);
    const keyword = normalized(filterKeyword.value);
    const field = sortState.field;
    const direction = sortState.direction === 'desc' ? -1 : 1;
    return allRecords
      .filter((record) => {
        const haystack = normalized([
          record.patient_id,
          record.wound_id,
          record.visit_id,
          record.visit_date,
          record.image_id,
          record.image_local_id,
          record.image_path,
          recordStatus(record),
          record.has_llm_report_review ? 'AI报告 AI分析 已分析' : '',
          measurementSummary(record),
        ].join(' '));
        return (!patient || normalized(record.patient_id).includes(patient))
          && (!wound || normalized(record.wound_id).includes(wound))
          && (!keyword || haystack.includes(keyword));
      })
      .sort((a, b) => {
        const measurementA = measurementByImage.get(a.image_id)?.measurement || {};
        const measurementB = measurementByImage.get(b.image_id)?.measurement || {};
        const valueA = field in measurementA ? measurementA[field] : field === 'status' ? recordStatus(a) : a[field];
        const valueB = field in measurementB ? measurementB[field] : field === 'status' ? recordStatus(b) : b[field];
        const numA = Number(valueA);
        const numB = Number(valueB);
        if (Number.isFinite(numA) && Number.isFinite(numB)) return (numA - numB) * direction;
        return String(valueA || '').localeCompare(String(valueB || '')) * direction;
      });
  }

  function renderCurrentRecords() {
    const filteredRecords = currentFilteredRecords();
    renderRecords(filteredRecords);
    renderStats(filteredRecords);
    updateSortHeaders();
    status(`当前显示 ${filteredRecords.length} / ${allRecords.length} 张图片。`);
  }

  function updateSortHeaders() {
    sortHeaders.forEach((button) => {
      const active = button.dataset.sort === sortState.field;
      button.classList.toggle('sorted', active);
      button.dataset.direction = active ? sortState.direction : '';
      const baseLabel = button.dataset.label || button.textContent.replace(/[↑↓]/g, '').trim();
      button.dataset.label = baseLabel;
      button.textContent = baseLabel;
      const directionLabel = sortState.direction === 'asc' ? '升序' : '降序';
      button.setAttribute('aria-label', active ? `${baseLabel}，当前${directionLabel}，点击切换排序` : `${baseLabel}，点击排序`);
    });
  }

  async function deleteRecord(record) {
    if (!window.confirm(`确认删除 ${record.image_id}？\n这会移除上传图片、manifest 记录及关联结果。`)) return;
    const resp = await fetch(`/api/records/${encodeURIComponent(record.image_id)}`, { method: 'DELETE' });
    const payload = await resp.json().catch(() => ({}));
    if (!resp.ok) throw new Error(payload.detail || '删除失败');
    showToast(`已删除 ${record.image_id}`);
    await loadRecords();
  }

  function renderRecords(records) {
    tableBody.innerHTML = '';
    if (!records.length) {
      const row = document.createElement('tr');
      row.innerHTML = '<td colspan="8" class="data-empty">暂无数据，请先上传图片，或调整筛选条件。</td>';
      tableBody.appendChild(row);
      return;
    }
    records.forEach((record) => {
      const row = document.createElement('tr');
      const woundId = record.wound_id || 'default';
      const visitText = record.visit_date ? `${record.visit_date} · ${record.visit_sequence || ''}` : record.visit_id;
      const badgeHtml = statusBadges(record).map((badge) => `<span class="badge">${badge}</span>`).join('');
      const maskKind = bestMaskKind(record);
      const thumbUrl = `/image?image_id=${encodeURIComponent(record.image_id)}`;
      row.innerHTML = `
        <td>
          <button class="data-thumb" type="button" title="查看原图和标注图">
            <img src="${thumbUrl}" alt="${record.image_id}" loading="lazy" />
          </button>
        </td>
        <td><b>${record.patient_id || '-'}</b></td>
        <td>${woundId}</td>
        <td>${visitText || '-'}</td>
        <td><span title="${record.image_path || ''}">${record.image_local_id || record.image_id}</span><small>${record.image_id}</small></td>
        <td><span class="data-measurement">${measurementSummary(record)}</span></td>
        <td><span class="record-badges">${badgeHtml}</span></td>
        <td></td>
      `;
      row.querySelector('.data-thumb').addEventListener('click', () => openPreview(record, maskKind));
      const actionCell = row.lastElementChild;
      if (record.can_delete) {
        const button = document.createElement('button');
        button.className = 'warn compact';
        button.textContent = '删除';
        button.addEventListener('click', () => deleteRecord(record).catch((err) => {
          showToast(err.message || '删除失败', 'error');
          status(err.message || '删除失败');
        }));
        actionCell.appendChild(button);
      } else {
        actionCell.textContent = '只读';
      }
      tableBody.appendChild(row);
    });
  }

  async function loadRecords() {
    const resp = await fetch('/api/records');
    const payload = await resp.json();
    if (!resp.ok) throw new Error(payload.detail || '读取数据失败');
    allRecords = payload.records || [];
    await loadMeasurements(allRecords);
    renderCurrentRecords();
  }

  async function loadMeasurements(records) {
    const measured = records.filter((record) => record.has_measurement);
    const pairs = await Promise.all(measured.map(async (record) => {
      try {
        const resp = await fetch(`/api/measurement?image_id=${encodeURIComponent(record.image_id)}`);
        if (!resp.ok) return [record.image_id, null];
        const payload = await resp.json();
        return [record.image_id, payload.measurement || null];
      } catch {
        return [record.image_id, null];
      }
    }));
    measurementByImage = new Map(pairs.filter(([, value]) => value));
  }

  function openPreview(record, maskKind) {
    previewTitle.textContent = `${record.patient_id || '-'} · ${record.wound_id || 'default'} · ${record.visit_id || '-'}`;
    previewHeading.textContent = record.image_id;
    previewImage.src = `/image?image_id=${encodeURIComponent(record.image_id)}`;
    if (maskKind) {
      previewMask.src = `/mask?kind=${encodeURIComponent(maskKind)}&image_id=${encodeURIComponent(record.image_id)}`;
      previewMask.alt = `${record.image_id} 标注图`;
      previewMaskCaption.textContent = `标注图：${maskKind}`;
      previewMask.hidden = false;
    } else {
      previewMask.removeAttribute('src');
      previewMask.alt = '未标注';
      previewMaskCaption.textContent = '未标注';
      previewMask.hidden = true;
    }
    previewModal.hidden = false;
  }

  input.addEventListener('change', () => setFiles(input.files));
  uploadBtn.addEventListener('click', uploadFiles);
  [filterPatient, filterWound, filterKeyword].forEach((control) => {
    control.addEventListener('input', renderCurrentRecords);
    control.addEventListener('change', renderCurrentRecords);
  });
  sortHeaders.forEach((button) => {
    button.dataset.label = button.textContent.trim();
    button.addEventListener('click', () => {
      const field = button.dataset.sort;
      const direction = sortState.field === field && sortState.direction === 'asc' ? 'desc' : 'asc';
      sortState = { field, direction };
      renderCurrentRecords();
    });
  });
  previewClose.addEventListener('click', () => { previewModal.hidden = true; });
  previewModal.addEventListener('click', (event) => {
    if (event.target === previewModal) previewModal.hidden = true;
  });
  refreshBtn.addEventListener('click', () => loadRecords().catch((err) => {
    showToast(err.message || '刷新失败', 'error');
    status(err.message || '刷新失败');
  }));
  drop.addEventListener('dragover', (event) => {
    event.preventDefault();
    drop.classList.add('dragging');
  });
  drop.addEventListener('dragleave', () => drop.classList.remove('dragging'));
  drop.addEventListener('drop', (event) => {
    event.preventDefault();
    drop.classList.remove('dragging');
    setFiles(event.dataTransfer.files);
  });

  loadRecords().catch((err) => {
    showToast(err.message || '数据页面初始化失败', 'error');
    status(err.message || '数据页面初始化失败');
  });
}

initDataPage();
