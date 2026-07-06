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

  let options = { patients: [], wounds_by_patient: {} };
  let currentContext = null;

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
    return `面积 ${m.area_cm2 ?? '-'} cm² · 长 ${m.max_length_cm ?? '-'} cm · 宽 ${m.max_width_cm ?? '-'} cm`;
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
        <div class="analysis-visit-date">${escapeHtml(item.visit_date || item.visit_id || '未记录日期')}</div>
        <div class="analysis-visit-title">${escapeHtml(item.image_id)}</div>
        <div class="analysis-visit-meta">
          <span>${item.has_refined_mask ? '已精修' : item.has_sam2_mask ? 'SAM2 mask' : '未标注'}</span>
          <span>${item.has_calibration ? '已标定' : '未标定'}</span>
          <span>${item.has_measurement ? '已测量' : '未测量'}</span>
        </div>
        <p>${escapeHtml(measurementText(item))}</p>
      </article>
    `).join('');
  }

  function listItems(items) {
    const values = Array.isArray(items) && items.length ? items : ['暂无'];
    return `<ul>${values.map((item) => `<li>${escapeHtml(item)}</li>`).join('')}</ul>`;
  }

  function renderAnalysis(payload) {
    const analysis = payload.analysis || {};
    const context = payload.context || currentContext || {};
    const badge = payload.status === 'llm' ? `${payload.provider || 'LLM'} · ${payload.model || 'model'}` : '规则兜底';
    modelBadge.textContent = badge;
    resultEl.className = 'analysis-result';
    resultEl.innerHTML = `
      <div class="analysis-summary">
        <span>${escapeHtml(context.patient_id || '-')}</span>
        <span>${escapeHtml(context.wound_id || '-')}</span>
        <span>${context.measurement_count || 0} 个测量点</span>
      </div>
      <section>
        <h3>摘要</h3>
        <p>${escapeHtml(analysis.summary || '暂无摘要。')}</p>
      </section>
      <section>
        <h3>趋势判断</h3>
        <p>${escapeHtml(analysis.trend || '暂无趋势判断。')}</p>
      </section>
      <section>
        <h3>风险提示</h3>
        ${listItems(analysis.risk_flags)}
      </section>
      <section>
        <h3>照护建议草稿</h3>
        ${listItems(analysis.care_suggestions)}
      </section>
      <section>
        <h3>下次随访关注点</h3>
        ${listItems(analysis.follow_up_focus)}
      </section>
      <p class="analysis-disclaimer">${escapeHtml(payload.disclaimer || '本结果需临床人员复核。')}</p>
      ${payload.warning ? `<p class="analysis-warning">${escapeHtml(payload.warning)}</p>` : ''}
    `;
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
    status('上下文已加载。');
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

  loadContext().catch((err) => {
    status(err.message || '分析页面初始化失败');
    timelineEl.innerHTML = '<div class="analysis-empty">暂无可分析数据。</div>';
  });
}

initAnalysisPage();
