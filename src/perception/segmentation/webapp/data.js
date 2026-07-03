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
  let selectedFiles = [];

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
    return badges.length ? badges : ['原图'];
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
      row.innerHTML = '<td colspan="6" class="data-empty">暂无数据，请先上传图片。</td>';
      tableBody.appendChild(row);
      return;
    }
    records.forEach((record) => {
      const row = document.createElement('tr');
      const woundId = record.wound_id || 'default';
      const visitText = record.visit_date ? `${record.visit_date} · ${record.visit_sequence || ''}` : record.visit_id;
      const badgeHtml = statusBadges(record).map((badge) => `<span class="badge">${badge}</span>`).join('');
      row.innerHTML = `
        <td><b>${record.patient_id || '-'}</b></td>
        <td>${woundId}</td>
        <td>${visitText || '-'}</td>
        <td><span title="${record.image_path || ''}">${record.image_local_id || record.image_id}</span><small>${record.image_id}</small></td>
        <td><span class="record-badges">${badgeHtml}</span></td>
        <td></td>
      `;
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
    const records = (payload.records || []).slice().sort((a, b) => {
      const left = `${a.patient_id || ''}_${a.wound_id || ''}_${a.visit_id || ''}_${a.image_id || ''}`;
      const right = `${b.patient_id || ''}_${b.wound_id || ''}_${b.visit_id || ''}_${b.image_id || ''}`;
      return left.localeCompare(right);
    });
    renderRecords(records);
    status(`当前共 ${records.length} 张图片。`);
  }

  input.addEventListener('change', () => setFiles(input.files));
  uploadBtn.addEventListener('click', uploadFiles);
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
