function initAnalysisPage() {
  const patientSelect = document.getElementById('analysisPatient');
  const woundSelect = document.getElementById('analysisWound');
  const refreshBtn = document.getElementById('analysisRefreshBtn');
  const runBtn = document.getElementById('analysisRunBtn');
  const statusEl = document.getElementById('analysisStatus');
  const countEl = document.getElementById('analysisCount');
  const timelineEl = document.getElementById('analysisTimeline');
  const resultEl = document.getElementById('analysisResult');
  const modelBadge = document.getElementById('analysisModelBadge');
  const promptBadge = document.getElementById('analysisPromptBadge');
  const promptPreviewEl = document.getElementById('analysisPromptPreview');
  const mediaModal = document.getElementById('analysisMediaModal');
  const mediaImage = document.getElementById('analysisMediaImage');
  const mediaCaption = document.getElementById('analysisMediaCaption');
  const mediaClose = document.getElementById('analysisMediaClose');

  let options = { patients: [], wounds_by_patient: {} };
  let currentContext = null;
  let currentAnalysisPayload = null;

  const analysisFields = [
    ['summary', '摘要', '人工修正摘要', 4],
    ['trend', '趋势判断', '人工修正趋势判断', 3],
    ['risk_flags', '风险提示', '每行一条风险提示', 4],
    ['care_suggestions', '照护建议草稿', '每行一条照护建议', 4],
    ['follow_up_focus', '下次随访关注点', '每行一条随访关注点', 4],
  ];

  function status(message) {
    statusEl.textContent = message || '';
  }

  function escapeHtml(value) {
    return String(value ?? '').replace(/[&<>"']/g, (char) => ({
      '&': '&amp;',
      '<': '&lt;',
      '>': '&gt;',
      '"': '&quot;',
      "'": '&#39;',
    }[char]));
  }

  function selectedPatient() {
    return patientSelect.value || '';
  }

  function selectedWound() {
    return woundSelect.value || '';
  }

  function fillSelect(select, values, selected) {
    select.innerHTML = '';
    values.forEach((value) => {
      const option = document.createElement('option');
      option.value = value;
      option.textContent = value;
      if (value === selected) option.selected = true;
      select.appendChild(option);
    });
  }

  function refreshWoundOptions(preferred = '') {
    const wounds = options.wounds_by_patient?.[selectedPatient()] || [];
    fillSelect(woundSelect, wounds, preferred || wounds[0] || '');
  }

  function renderSelectors(context) {
    const patients = options.patients || [];
    fillSelect(patientSelect, patients, context?.patient_id || patients[0] || '');
    refreshWoundOptions(context?.wound_id || '');
  }

  function measurementText(item) {
    const m = item.measurement;
    if (!m) return '未完成定量';
    return `面积 ${m.area_cm2 ?? '-'} cm² · 长 ${m.max_length_cm ?? '-'} cm · 宽 ${m.max_width_cm ?? '-'} cm · 周长 ${m.perimeter_cm ?? '-'} cm`;
  }

  function formatPercent(value) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return '-';
    return `${(numeric * 100).toFixed(numeric > 0.01 ? 1 : 2)}%`;
  }

  function formatArea(value) {
    const numeric = Number(value);
    if (!Number.isFinite(numeric)) return '-';
    return numeric.toFixed(4).replace(/0+$/, '').replace(/\.$/, '');
  }

  function tissueColorRegions(item) {
    return item.tissue_color_analysis?.regions || {};
  }

  function tissueColorText(item) {
    const regions = tissueColorRegions(item);
    const parts = [
      ['black', '黑', regions.black],
      ['red', '红', regions.red],
      ['yellow', '黄', regions.yellow],
    ].filter(([, , region]) => region);
    if (!parts.length) return '';
    return parts.map(([, label, region]) => (
      `${label} ${formatArea(region.area_cm2)} cm²/${formatPercent(region.ratio)}`
    )).join(' · ');
  }

  function renderTissueColorSummary(item) {
    const regions = tissueColorRegions(item);
    const items = [
      ['black', '黑色', regions.black],
      ['red', '红色', regions.red],
      ['yellow', '黄色', regions.yellow],
    ].filter(([, , region]) => region);
    if (!items.length) return '';
    return `
      <div class="analysis-color-summary" title="${escapeHtml(tissueColorText(item))}">
        ${items.map(([key, label, region]) => `
          <span class="${escapeHtml(key)}">
            <i aria-hidden="true"></i>
            ${escapeHtml(label)} ${escapeHtml(formatPercent(region.ratio))}
          </span>
        `).join('')}
      </div>
    `;
  }

  function renderMediaItems(item) {
    const media = Array.isArray(item.media) ? item.media : [];
    if (!media.length) return '<div class="analysis-media-empty">暂无图片信息</div>';
    return media.map((asset) => {
      const available = Boolean(asset.available);
      const label = escapeHtml(asset.label || asset.kind || '图片');
      if (!available) {
        return `
          <div class="analysis-media-tile unavailable" title="${label} 暂不可用">
            <div class="analysis-media-placeholder">未生成</div>
            <span>${label}</span>
          </div>
        `;
      }
      const url = `${asset.url}${asset.url?.includes('?') ? '&' : '?'}t=${Date.now()}`;
      return `
        <button
          type="button"
          class="analysis-media-tile"
          data-media-url="${escapeHtml(url)}"
          data-media-label="${label}"
          data-image-id="${escapeHtml(item.image_id)}"
          title="放大查看 ${label}"
        >
          <img src="${escapeHtml(url)}" alt="${label}" loading="lazy" />
          <span>${label}</span>
        </button>
      `;
    }).join('');
  }

  function renderTimeline(context) {
    currentContext = context;
    const timeline = context?.timeline || [];
    countEl.textContent = `${timeline.length} 张图片 · ${context?.measurement_count || 0} 个测量点`;
    if (!timeline.length) {
      timelineEl.innerHTML = '<div class="analysis-empty">暂无可分析图片。</div>';
      return;
    }
    timelineEl.innerHTML = timeline.map((item) => `
      <article class="analysis-visit-card">
        <div class="analysis-visit-info">
          <div class="analysis-visit-date">${escapeHtml(item.visit_date || item.visit_id || '未记录日期')}</div>
          <div class="analysis-visit-title">${escapeHtml(item.image_id)}</div>
          <div class="analysis-visit-meta">
            <span>${item.has_refined_mask ? '已精修' : item.has_sam2_mask ? 'SAM2 mask' : '未标注'}</span>
            <span>${item.has_calibration ? '已标定' : '未标定'}</span>
            <span>${item.has_measurement ? '已测量' : '未测量'}</span>
            ${item.has_tissue_color_analysis ? '<span>已分区</span>' : ''}
          </div>
          <p>${escapeHtml(measurementText(item))}</p>
          ${renderTissueColorSummary(item)}
        </div>
        <div class="analysis-media-strip" aria-label="${escapeHtml(item.image_id)} 图片预览">
          ${renderMediaItems(item)}
        </div>
      </article>
    `).join('');
  }

  function renderPromptPreview(payload) {
    const systemPrompt = payload.messages?.find((item) => item.role === 'system')?.content || '';
    const userPrompt = payload.messages?.find((item) => item.role === 'user')?.content || '';
    const schema = JSON.stringify(payload.output_schema || {}, null, 2);
    const contextPreview = JSON.stringify(payload.context_preview || {}, null, 2);
    promptBadge.textContent = payload.model ? `${payload.provider || 'LLM'} · ${payload.model}` : '未配置模型';
    promptPreviewEl.innerHTML = `
      <div class="analysis-prompt-grid">
        <div><strong>Base URL</strong><span>${escapeHtml(payload.base_url || '未配置')}</span></div>
        <div><strong>Temperature</strong><span>${escapeHtml(payload.temperature ?? '-')}</span></div>
        <div><strong>Max tokens</strong><span>${escapeHtml(payload.max_tokens ?? '-')}</span></div>
        <div><strong>Response format</strong><span>${escapeHtml(payload.response_format?.type || '-')}</span></div>
      </div>
      <h3>System Prompt</h3>
      <pre>${escapeHtml(systemPrompt)}</pre>
      <h3>User Prompt</h3>
      <pre>${escapeHtml(userPrompt)}</pre>
      <h3>输出字段</h3>
      <pre>${escapeHtml(schema)}</pre>
      <h3>当前上下文预览</h3>
      <pre>${escapeHtml(contextPreview)}</pre>
    `;
  }

  function listText(items) {
    return Array.isArray(items) ? items.filter(Boolean).join('\n') : '';
  }

  function fieldText(analysis, name) {
    const value = analysis?.[name];
    if (Array.isArray(value)) return listText(value);
    return String(value || '').trim();
  }

  function paragraphText(value) {
    const text = String(value || '').trim();
    return text ? text.split(/\n+/).map((line) => `<p>${escapeHtml(line)}</p>`).join('') : '<p class="muted">暂无</p>';
  }

  function editableField(name, label, value, rows = 3) {
    return `
      <label class="analysis-edit-field">
        <span>${escapeHtml(label)}</span>
        <textarea data-analysis-field="${escapeHtml(name)}" rows="${rows}">${escapeHtml(value || '')}</textarea>
      </label>
    `;
  }

  function editedAnalysisFromForm() {
    const fieldValue = (name) => resultEl.querySelector(`[data-analysis-field="${name}"]`)?.value.trim() || '';
    const listValue = (name) => fieldValue(name).split(/\n+/).map((item) => item.trim()).filter(Boolean);
    return {
      summary: fieldValue('summary'),
      trend: fieldValue('trend'),
      risk_flags: listValue('risk_flags'),
      care_suggestions: listValue('care_suggestions'),
      follow_up_focus: listValue('follow_up_focus'),
    };
  }

  function renderEditableFields(analysis) {
    return analysisFields.map(([name, label, editLabel, rows]) => `
      <section class="analysis-edit-section field-${escapeHtml(name)}">
        <h3>${escapeHtml(label)}</h3>
        ${editableField(name, editLabel, fieldText(analysis, name) || (name === 'summary' ? '暂无摘要。' : ''), rows)}
      </section>
    `).join('');
  }

  function diffBounds(before, after) {
    let prefix = 0;
    const maxPrefix = Math.min(before.length, after.length);
    while (prefix < maxPrefix && before[prefix] === after[prefix]) prefix += 1;

    let suffix = 0;
    const beforeRest = before.length - prefix;
    const afterRest = after.length - prefix;
    while (
      suffix < beforeRest &&
      suffix < afterRest &&
      before[before.length - suffix - 1] === after[after.length - suffix - 1]
    ) {
      suffix += 1;
    }
    return { prefix, suffix };
  }

  function renderInlineDiff(before, after, side) {
    if (before === after) return escapeHtml(side === 'before' ? before || '暂无' : after || '暂无');
    const { prefix, suffix } = diffBounds(before, after);
    const text = side === 'before' ? before : after;
    const other = side === 'before' ? after : before;
    const end = text.length - suffix;
    const otherEnd = other.length - suffix;
    const changed = text.slice(prefix, end);
    const otherChanged = other.slice(prefix, otherEnd);
    const tone = side === 'before' ? 'removed' : 'added';
    const marker = side === 'before' ? '新增位置' : '已删除位置';
    const head = escapeHtml(text.slice(0, prefix));
    const tail = escapeHtml(text.slice(end));

    if (!changed && otherChanged) {
      return `${head}<span class="analysis-diff-marker ${tone}">${marker}</span>${tail}`;
    }
    return `${head}<mark class="analysis-diff-token ${tone}">${escapeHtml(changed || ' ')}</mark>${tail}`;
  }

  function renderDiffRows(originalAnalysis, correctedAnalysis) {
    const rows = analysisFields.map(([name, label]) => {
      const before = fieldText(originalAnalysis, name);
      const after = fieldText(correctedAnalysis, name);
      const changed = before !== after;
      return `
        <article class="analysis-diff-row ${changed ? 'changed' : 'unchanged'}">
          <div class="analysis-diff-title">
            <strong>${escapeHtml(label)}</strong>
            <span>${changed ? '已修改' : '无变化'}</span>
          </div>
          <div class="analysis-diff-columns">
            <div>
              <small>AI 原始内容</small>
              <pre>${renderInlineDiff(before, after, 'before')}</pre>
            </div>
            <div>
              <small>人工修正后</small>
              <pre>${renderInlineDiff(before, after, 'after')}</pre>
            </div>
          </div>
        </article>
      `;
    }).join('');
    return rows;
  }

  function updateAnalysisDiff() {
    if (!currentAnalysisPayload) return;
    const diffBody = document.getElementById('analysisDiffBody');
    if (!diffBody) return;
    diffBody.innerHTML = renderDiffRows(currentAnalysisPayload.analysis || {}, editedAnalysisFromForm());
  }

  function resetAnalysisResult(message = '选择患者和伤口后，点击“生成 AI 分析”。如果千问服务未配置，系统会先给出规则兜底摘要。') {
    currentAnalysisPayload = null;
    modelBadge.textContent = '未生成';
    resultEl.className = 'analysis-result-empty';
    resultEl.textContent = message;
  }

  function renderAnalysis(payload) {
    const originalAnalysis = payload.original_analysis || payload.analysis || {};
    const analysis = payload.corrected_analysis || payload.analysis || {};
    const context = payload.context || currentContext || {};
    const badge = payload.provider || payload.model
      ? `${payload.provider || 'LLM'} · ${payload.model || 'model'}`
      : (payload.status === 'llm' ? 'LLM · model' : '规则兜底');
    currentAnalysisPayload = {
      ...payload,
      analysis: originalAnalysis,
    };
    modelBadge.textContent = payload.is_saved_review ? `${badge} · 已保存` : badge;
    const reviewStatusText = payload.review_id
      ? `已加载人工修正：${payload.review_id}`
      : '尚未保存人工修正。';
    resultEl.className = 'analysis-result';
    resultEl.innerHTML = `
      <div class="analysis-summary">
        <span>${escapeHtml(context.patient_id || '-')}</span>
        <span>${escapeHtml(context.wound_id || '-')}</span>
        <span>${context.measurement_count || 0} 个测量点</span>
      </div>
      <div class="analysis-edit-hint">
        直接在模型草稿上修正并保存。系统会保留 AI 原始输出、人工修正版本和差异记录，用于后续训练数据整理。
      </div>
      <div class="analysis-edit-panel">
        ${renderEditableFields(analysis)}
      </div>
      <div class="analysis-review-actions">
        <button id="analysisSaveReviewBtn" class="primary" type="button">保存人工修正</button>
        <span id="analysisReviewStatus" class="analysis-review-status">${escapeHtml(reviewStatusText)}</span>
      </div>
      <details class="analysis-audit-details">
        <summary>查看人工修改差异</summary>
        <section class="analysis-diff-panel">
          <div class="analysis-panel-head">
            <h3>AI 原文 vs 人工修正 Diff</h3>
            <span>实时对比</span>
          </div>
          <div id="analysisDiffBody" class="analysis-diff-body">
            ${renderDiffRows(originalAnalysis, analysis)}
          </div>
        </section>
      </details>
      <p class="analysis-disclaimer">${escapeHtml(payload.disclaimer || '本结果需临床人员复核。')}</p>
      ${payload.warning ? `<p class="analysis-warning">${escapeHtml(payload.warning)}</p>` : ''}
    `;
  }

  async function saveAnalysisReview() {
    if (!currentAnalysisPayload) {
      status('请先生成 AI 分析。');
      return;
    }
    const saveBtn = document.getElementById('analysisSaveReviewBtn');
    const reviewStatus = document.getElementById('analysisReviewStatus');
    if (saveBtn) {
      saveBtn.disabled = true;
      saveBtn.textContent = '保存中...';
    }
    if (reviewStatus) reviewStatus.textContent = '正在保存人工修正...';
    try {
      const resp = await fetch('/api/analysis/review', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          patient_id: selectedPatient(),
          wound_id: selectedWound(),
          original_result: currentAnalysisPayload,
          corrected_analysis: editedAnalysisFromForm(),
        }),
      });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload.detail || '保存失败');
      if (reviewStatus) reviewStatus.textContent = `已保存人工修正：${payload.review_id}`;
      status('人工修正已保存，可用于后续训练数据整理。');
    } catch (err) {
      if (reviewStatus) reviewStatus.textContent = err.message || '保存失败';
      status(err.message || '保存失败');
    } finally {
      if (saveBtn) {
        saveBtn.disabled = false;
        saveBtn.textContent = '保存人工修正';
      }
    }
  }

  async function loadContext(patient = selectedPatient(), wound = selectedWound()) {
    const query = new URLSearchParams();
    if (patient) query.set('patient_id', patient);
    if (wound) query.set('wound_id', wound);
    status('正在加载分析上下文...');
    const resp = await fetch(`/api/analysis/context?${query.toString()}`);
    const payload = await resp.json();
    if (!resp.ok) throw new Error(payload.detail || '加载失败');
    options = payload.options || options;
    renderSelectors(payload.context);
    renderTimeline(payload.context);
    loadPromptPreview(payload.context).catch((err) => {
      promptBadge.textContent = '加载失败';
      promptPreviewEl.textContent = err.message || 'Prompt 配置加载失败';
    });
    const hasSavedReview = await loadLatestAnalysisReview(payload.context).catch((err) => {
      resetAnalysisResult('最近一次报告加载失败，请重新生成 AI 分析。');
      status(err.message || '最近报告加载失败');
      return false;
    });
    if (!hasSavedReview) status('上下文已加载。');
  }

  async function loadPromptPreview(context = currentContext) {
    const query = new URLSearchParams();
    const patient = context?.patient_id || selectedPatient();
    const wound = context?.wound_id || selectedWound();
    if (patient) query.set('patient_id', patient);
    if (wound) query.set('wound_id', wound);
    promptBadge.textContent = '加载中';
    const resp = await fetch(`/api/analysis/prompt?${query.toString()}`);
    const payload = await resp.json();
    if (!resp.ok) throw new Error(payload.detail || 'Prompt 配置加载失败');
    renderPromptPreview(payload);
  }

  async function loadLatestAnalysisReview(context = currentContext) {
    const query = new URLSearchParams();
    const patient = context?.patient_id || selectedPatient();
    const wound = context?.wound_id || selectedWound();
    if (patient) query.set('patient_id', patient);
    if (wound) query.set('wound_id', wound);
    const resp = await fetch(`/api/analysis/review/latest?${query.toString()}`);
    const payload = await resp.json();
    if (!resp.ok) throw new Error(payload.detail || '最近报告加载失败');
    if (payload.found && payload.review) {
      renderAnalysis(payload.review);
      status('已加载最近一次人工修正报告。');
      return true;
    }
    resetAnalysisResult();
    return false;
  }

  async function runAnalysis() {
    if (!currentContext) return;
    runBtn.disabled = true;
    runBtn.textContent = '分析中...';
    modelBadge.textContent = '生成中';
    status('正在调用模型生成分析...');
    try {
      const resp = await fetch('/api/analysis/wound', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ patient_id: selectedPatient(), wound_id: selectedWound() }),
      });
      const payload = await resp.json();
      if (!resp.ok) throw new Error(payload.detail || '分析失败');
      renderAnalysis(payload);
      status(payload.status === 'llm' ? '模型分析已生成。' : '模型未可用，已生成规则兜底摘要。');
    } catch (err) {
      status(err.message || '分析失败');
      modelBadge.textContent = '失败';
    } finally {
      runBtn.textContent = '生成 AI 分析';
      runBtn.disabled = false;
    }
  }

  patientSelect.addEventListener('change', () => {
    refreshWoundOptions();
    loadContext().catch((err) => status(err.message || '加载失败'));
  });
  woundSelect.addEventListener('change', () => loadContext().catch((err) => status(err.message || '加载失败')));
  refreshBtn.addEventListener('click', () => loadContext().catch((err) => status(err.message || '刷新失败')));
  runBtn.addEventListener('click', () => runAnalysis());
  resultEl.addEventListener('click', (event) => {
    if (event.target.closest('#analysisSaveReviewBtn')) saveAnalysisReview();
  });
  resultEl.addEventListener('input', (event) => {
    if (event.target.matches('[data-analysis-field]')) updateAnalysisDiff();
  });
  timelineEl.addEventListener('click', (event) => {
    const button = event.target.closest('.analysis-media-tile[data-media-url]');
    if (!button) return;
    mediaImage.src = button.dataset.mediaUrl;
    mediaImage.alt = button.dataset.mediaLabel || '图片预览';
    mediaCaption.textContent = `${button.dataset.imageId || ''} · ${button.dataset.mediaLabel || ''}`;
    mediaModal.classList.add('open');
    mediaModal.setAttribute('aria-hidden', 'false');
  });
  function closeMediaModal() {
    mediaModal.classList.remove('open');
    mediaModal.setAttribute('aria-hidden', 'true');
    mediaImage.removeAttribute('src');
  }
  mediaClose.addEventListener('click', closeMediaModal);
  mediaModal.addEventListener('click', (event) => {
    if (event.target === mediaModal) closeMediaModal();
  });
  window.addEventListener('keydown', (event) => {
    if (event.key === 'Escape' && mediaModal.classList.contains('open')) closeMediaModal();
  });

  loadContext().catch((err) => {
    status(err.message || '分析页面初始化失败');
    timelineEl.innerHTML = '<div class="analysis-empty">暂无可分析数据。</div>';
    promptBadge.textContent = '未加载';
  });
}

initAnalysisPage();
