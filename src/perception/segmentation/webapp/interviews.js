const $ = (id) => document.getElementById(id);

let currentBatch = '';
let batchState = null;
let activeJobId = '';
let selectedTranscriptDemo = '';
let selectedRedactionDemo = '';
let selectedSimulationId = '';
let simulationState = null;
let jobPollTimer = null;
let activeWorkflowStage = 'upload';

const workflowStages = {
  upload: 'uploadStage',
  transcription: 'transcriptionStage',
  redaction: 'redactionStage',
  sop: 'sopStage',
  simulation: 'simulationStage',
};

const roleLabels = {
  patient: '患者',
  clinician: '医护',
  caregiver: '照护者',
  other: '其他',
  unknown: '不确定',
};

function escapeHtml(value) {
  return String(value ?? '').replace(/[&<>"']/g, (ch) => ({
    '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;',
  }[ch]));
}

async function api(url, options = {}) {
  const response = await fetch(url, { credentials: 'same-origin', ...options });
  let data = {};
  try { data = await response.json(); } catch { /* empty response */ }
  if (!response.ok) throw new Error(data.detail || `请求失败（${response.status}）`);
  return data;
}

function toast(message, error = false) {
  const el = $('interviewToast');
  el.textContent = message;
  el.classList.toggle('error', error);
  el.classList.add('visible');
  window.clearTimeout(toast.timer);
  toast.timer = window.setTimeout(() => el.classList.remove('visible'), 4200);
}

function statusLabel(value) {
  const labels = {
    pending: '待处理', complete: '已完成', approved: '已确认', review_pending: '待复核',
    unreviewed: '待校对', candidate: '候选', rejected: '已驳回', unknown: '不确定',
  };
  return labels[value] || value || '待处理';
}

function isJobRunning() {
  return ['queued', 'running'].includes(batchState?.job?.status) || Boolean(activeJobId);
}

function clearReviewPanels() {
  selectedTranscriptDemo = '';
  selectedRedactionDemo = '';
  selectedSimulationId = '';
  simulationState = null;
  $('transcriptEditor').hidden = true;
  $('transcriptEditorEmpty').hidden = false;
  $('transcriptEditorEmpty').textContent = '转写任务完成后，选择一个 demo 复核。重要医学词、否定、日期和说话人请结合音频确认。';
  $('transcriptSegments').replaceChildren();
  const audio = $('interviewAudioPlayer');
  audio.pause();
  audio.removeAttribute('src');
  audio.load();
  $('redactionComparison').replaceChildren();
  $('redactionComparisonEmpty').hidden = false;
  $('redactionComparisonEmpty').textContent = '全部转写确认后，才可生成脱敏候选。';
  $('redactionReviewActions').hidden = true;
  $('redactionReviewMeta').hidden = true;
  $('sopCandidateList').replaceChildren();
  $('sopEditorEmpty').hidden = false;
  $('sopReviewActions').hidden = true;
  $('simulationSessionSelect').replaceChildren(new Option('暂无模拟会话', ''));
  $('simulationSessionSelect').disabled = true;
  $('refreshSimulationsBtn').disabled = true;
  $('simulationWorkspace').hidden = true;
  $('simulationEmpty').hidden = false;
  $('simulationEmpty').textContent = '生成 SOP 候选后，可以在这里开始一段隔离的问诊模拟。';
  $('simulationTranscript').replaceChildren();
  $('simulationFactList').replaceChildren();
  $('simulationMeta').textContent = '';
  $('simulationAnswer').value = '';
  $('simulationStageBadge').textContent = '等待 SOP 候选';
  $('simulationStageBadge').className = 'status-chip';
}

function selectWorkflowStage(stage, shouldScroll = true) {
  if (!workflowStages[stage]) return;
  if (stage !== 'upload' && !currentBatch) {
    toast('请先上传音频并建立批次，或选择已有批次。', true);
    stage = 'upload';
  }
  activeWorkflowStage = stage;
  document.querySelectorAll('.interview-step[data-stage]').forEach((button) => {
    const selected = button.dataset.stage === stage;
    button.classList.toggle('active', selected);
    button.setAttribute('aria-selected', String(selected));
    button.tabIndex = selected ? 0 : -1;
  });
  Object.entries(workflowStages).forEach(([key, panelId]) => {
    $(panelId).hidden = key !== stage;
  });
  if (stage === 'transcription' && batchState?.transcript_prepared > 0 && !selectedTranscriptDemo) {
    const firstDemo = batchState.demos.find((demo) => demo.transcript_prepared);
    if (firstDemo) loadTranscript(firstDemo.demo_id);
  }
  if (stage === 'redaction' && batchState?.redaction_ready > 0 && selectedRedactionDemo
    && $('redactionComparison').childElementCount === 0) loadRedaction();
  if (stage === 'sop' && batchState?.sop_candidate_ready
    && $('sopCandidateList').childElementCount === 0) loadSop();
  if (stage === 'simulation') {
    $('startSimulationBtn').disabled = !batchState?.sop_candidate_ready;
    $('refreshSimulationsBtn').disabled = !currentBatch;
    if (batchState?.sop_candidate_ready) loadSimulations();
  }
  if (shouldScroll) {
    const headerHeight = document.querySelector('.interview-body > header')?.getBoundingClientRect().height || 0;
    const top = window.scrollY + $('interviewStepper').getBoundingClientRect().top - headerHeight - 12;
    window.scrollTo({ top: Math.max(0, top), behavior: 'smooth' });
  }
}

function nextWorkflowStage(state) {
  if (state.transcript_approved < state.file_count) return 'transcription';
  if (state.redaction_approved < state.file_count) return 'redaction';
  return 'sop';
}

function renderBatches(batches, prefer = '') {
  const select = $('interviewBatchSelect');
  const previous = currentBatch;
  select.replaceChildren();
  if (!batches.length) {
    const option = new Option('暂无批次', '');
    select.add(option);
    currentBatch = '';
    clearReviewPanels();
    renderBatch(null);
    return;
  }
  batches.forEach((batch) => select.add(new Option(`${batch.batch_id} · ${batch.file_count} 个音频`, batch.batch_id)));
  currentBatch = batches.some((b) => b.batch_id === prefer)
    ? prefer
    : batches.some((b) => b.batch_id === previous) ? previous : batches[0].batch_id;
  const changedBatch = currentBatch !== previous;
  select.value = currentBatch;
  if (changedBatch) {
    clearReviewPanels();
    $('interviewAuthorizationConfirm').checked = false;
  }
  loadBatch(currentBatch, changedBatch);
}

async function refreshBatches(prefer = '') {
  const { batches } = await api('/api/interviews/batches');
  renderBatches(batches, prefer);
}

function updateSummary() {
  if (!batchState) return;
  const total = batchState.file_count;
  const cards = [
    ['音频', `${total} 份`],
    ['转写确认', `${batchState.transcript_approved}/${total}`],
    ['脱敏确认', `${batchState.redaction_approved}/${total}`],
    ['SOP 候选', batchState.sop_candidate_ready ? '已生成 draft' : '待生成'],
  ];
  $('interviewBatchSummary').innerHTML = cards.map(([label, value]) => `
    <div class="interview-summary-item"><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>
  `).join('');
  const transcriptBadge = $('transcriptStageBadge');
  transcriptBadge.textContent = batchState.transcript_approved === total ? '全部已确认' : `${batchState.transcript_approved}/${total} 已确认`;
  transcriptBadge.className = `status-chip ${batchState.transcript_approved === total ? 'ready' : 'progress'}`;
  const redactionBadge = $('redactionStageBadge');
  redactionBadge.textContent = batchState.redaction_approved === total ? '全部已确认' : `${batchState.redaction_approved}/${total} 已确认`;
  redactionBadge.className = `status-chip ${batchState.redaction_approved === total ? 'ready' : 'progress'}`;
  const sopBadge = $('sopStageBadge');
  sopBadge.textContent = batchState.sop_candidate_ready ? 'draft · 待临床审核' : '等待脱敏复核';
  sopBadge.className = `status-chip ${batchState.sop_candidate_ready ? 'progress' : ''}`;

  $('interviewTranscribeBtn').disabled = isJobRunning()
    || (batchState.asr_pending === 0 && batchState.transcript_prepared === total)
    || !$('interviewAuthorizationConfirm').checked;
  $('interviewTranscribeBtn').textContent = (batchState.asr_pending === 0 && batchState.transcript_prepared === total)
    ? '转写已完成'
    : batchState.asr_pending === 0 ? '补齐转写复核稿' : '开始音频转文字';
  $('interviewAuthorizationConfirm').disabled = isJobRunning()
    || batchState.authorization_approved === total
    || (batchState.asr_pending === 0 && batchState.transcript_prepared === total);
  const authorizationRecord = $('interviewAuthorizationRecord');
  authorizationRecord.hidden = batchState.authorization_approved === 0;
  authorizationRecord.textContent = batchState.authorization_approved
    ? `授权确认留痕：${batchState.authorization_approved}/${total} · ${formatReviewMeta(batchState.authorization_reviewer, batchState.authorization_reviewed_at)}`
    : '';
  $('interviewRedactBtn').disabled = isJobRunning()
    || batchState.transcript_approved !== total
    || batchState.redaction_pending === 0;
  $('interviewRedactBtn').textContent = batchState.redaction_pending === 0
    ? '脱敏候选已全部生成'
    : batchState.redaction_ready > 0 ? `继续生成剩余 ${batchState.redaction_pending} 份` : '生成脱敏候选';
  $('redactionDemoSelect').disabled = batchState.redaction_ready === 0;
  $('loadRedactionBtn').disabled = batchState.redaction_ready === 0;
  $('buildSopBtn').disabled = isJobRunning()
    || batchState.redaction_approved !== total
    || (batchState.sop_candidate_ready && batchState.sop_review_pack_ready);
  $('buildSopBtn').textContent = batchState.sop_candidate_ready
    ? batchState.sop_review_pack_ready ? 'SOP 候选已生成' : '补齐 SOP 评审表'
    : '生成 SOP 候选';
  $('startSimulationBtn').disabled = !batchState.sop_candidate_ready;
  $('simulationStageBadge').textContent = batchState.sop_candidate_ready ? '沙盒 · draft 可模拟' : '等待 SOP 候选';
  $('simulationStageBadge').className = `status-chip ${batchState.sop_candidate_ready ? 'progress' : ''}`;
  renderDemoLists();
  renderJob();
}

function renderJob() {
  const el = $('interviewJobStatus');
  const job = batchState?.job;
  if (!job) { el.textContent = ''; el.className = 'interview-job-status'; return; }
  const titles = { transcription: '音频转写', redaction: '脱敏候选生成', sop: '结构化抽取与 SOP 归纳' };
  const suffix = job.status === 'running' || job.status === 'queued' ? `（步骤 ${job.step}/${job.step_count}）` : '';
  el.textContent = `${titles[job.stage] || '任务'}：${statusLabel(job.status)}${suffix} · ${job.message || ''}`;
  el.className = `interview-job-status ${job.status}`;
}

function renderDemoLists() {
  if (!batchState) return;
  const transcriptList = $('transcriptDemoList');
  transcriptList.innerHTML = batchState.demos.map((demo) => {
    const label = demo.transcript_prepared ? statusLabel(demo.transcript_status) : '等待转写';
    const disabled = demo.transcript_prepared ? '' : 'disabled';
    return `
      <button class="interview-demo-button ${selectedTranscriptDemo === demo.demo_id ? 'selected' : ''}" type="button" data-transcript-demo="${escapeHtml(demo.demo_id)}" ${disabled}>
        <strong>${escapeHtml(demo.demo_id)}</strong><span>${escapeHtml(label)}</span>
      </button>
    `;
  }).join('');
  transcriptList.querySelectorAll('[data-transcript-demo]').forEach((button) => {
    button.addEventListener('click', () => loadTranscript(button.dataset.transcriptDemo));
  });

  const redactionOptions = batchState.demos.filter((demo) => ['review_pending', 'approved'].includes(demo.redaction_status));
  const select = $('redactionDemoSelect');
  const oldValue = selectedRedactionDemo;
  select.replaceChildren(...redactionOptions.map((demo) => new Option(`${demo.demo_id} · ${statusLabel(demo.redaction_status)}`, demo.demo_id)));
  if (redactionOptions.length) {
    selectedRedactionDemo = redactionOptions.some((x) => x.demo_id === oldValue) ? oldValue : redactionOptions[0].demo_id;
    select.value = selectedRedactionDemo;
  } else {
    selectedRedactionDemo = '';
  }
  select.onchange = () => { selectedRedactionDemo = select.value; loadRedaction(); };
}

async function loadBatch(batchId, autoSelectStage = false) {
  if (!batchId) {
    renderBatch(null);
    selectWorkflowStage('upload', false);
    return;
  }
  try {
    batchState = await api(`/api/interviews/batches/${encodeURIComponent(batchId)}`);
    currentBatch = batchId;
    $('interviewAuthorizationConfirm').checked = batchState.authorization_approved === batchState.file_count;
    renderBatch(batchState);
    if (autoSelectStage) selectWorkflowStage(nextWorkflowStage(batchState), false);
    if (!batchState.sop_candidate_ready) {
      $('sopCandidateList').replaceChildren();
      $('sopEditorEmpty').hidden = false;
      $('sopReviewActions').hidden = true;
    }
    if (!autoSelectStage && activeWorkflowStage === 'sop' && batchState.sop_candidate_ready) await loadSop();
    if (!autoSelectStage && activeWorkflowStage === 'redaction' && batchState.redaction_ready && selectedRedactionDemo) await loadRedaction();
    if (!autoSelectStage && activeWorkflowStage === 'simulation' && batchState.sop_candidate_ready) await loadSimulations();
    if (batchState.job?.status === 'queued' || batchState.job?.status === 'running') pollJob(batchState.job.job_id);
  } catch (error) { toast(error.message, true); }
}

function renderBatch(state) {
  batchState = state;
  $('interviewBatchEmpty').hidden = Boolean(state);
  $('interviewBatchContent').hidden = !state;
  if (!state) return;
  updateSummary();
}

async function loadTranscript(demoId) {
  if (!currentBatch || !demoId) return;
  selectedTranscriptDemo = demoId;
  $('transcriptEditor').hidden = true;
  $('transcriptEditorEmpty').hidden = false;
  $('transcriptEditorEmpty').textContent = `正在加载 ${demoId} 的转写和音频…`;
  try {
    const data = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/transcripts/${encodeURIComponent(demoId)}`);
    $('transcriptEditorEmpty').hidden = true;
    $('transcriptEditor').hidden = false;
    $('transcriptDemoTitle').textContent = `${demoId} · ${statusLabel(data.transcript_status)} · 复核：${formatReviewMeta(data.transcript_reviewer, data.transcript_reviewed_at)}`;
    const audio = $('interviewAudioPlayer');
    audio.src = data.audio_url;
    const segments = $('transcriptSegments');
    segments.replaceChildren();
    const locked = data.transcript_status === 'approved';
    data.segments.forEach((segment) => {
      const card = document.createElement('article');
      card.className = 'interview-segment-card';
      card.dataset.segmentId = segment.segment_id;
      const head = document.createElement('div');
      head.className = 'interview-segment-head';
      const time = document.createElement('span');
      time.textContent = `${segment.segment_id} · ${formatTime(segment.start_ms)} – ${formatTime(segment.end_ms)}`;
      const role = document.createElement('select');
      role.className = 'interview-role-select';
      role.disabled = locked;
      Object.entries(roleLabels).forEach(([value, label]) => role.add(new Option(label, value)));
      role.value = segment.speaker_role || 'unknown';
      role.dataset.field = 'speaker_role';
      head.append(time, role);
      const text = document.createElement('textarea');
      text.rows = Math.max(2, Math.min(6, Math.ceil(String(segment.raw_text || '').length / 62)));
      text.value = segment.raw_text || '';
      text.disabled = locked;
      text.dataset.field = 'raw_text';
      card.append(head, text);
      segments.append(card);
    });
    $('saveTranscriptBtn').disabled = locked || isJobRunning();
    $('approveTranscriptBtn').disabled = locked || isJobRunning();
    $('saveTranscriptBtn').textContent = locked ? '转写已确认' : '保存校对稿';
    renderDemoLists();
  } catch (error) {
    $('transcriptEditorEmpty').textContent = error.message;
    toast(error.message, true);
  }
}

function collectTranscriptSegments() {
  return [...$('transcriptSegments').querySelectorAll('.interview-segment-card')].map((card) => ({
    segment_id: card.dataset.segmentId,
    raw_text: card.querySelector('[data-field="raw_text"]').value,
    speaker_role: card.querySelector('[data-field="speaker_role"]').value,
  }));
}

async function saveTranscript(approve) {
  if (!selectedTranscriptDemo) return;
  try {
    const result = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/transcripts/${encodeURIComponent(selectedTranscriptDemo)}`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments: collectTranscriptSegments(), approve }),
    });
    toast(approve ? `${result.demo_id} 转写已确认` : `${result.demo_id} 校对稿已保存`);
    await loadBatch(currentBatch);
    await loadTranscript(result.demo_id);
  } catch (error) { toast(error.message, true); }
}

async function loadRedaction() {
  if (!currentBatch || !selectedRedactionDemo) return;
  $('redactionComparison').replaceChildren();
  $('redactionComparisonEmpty').textContent = '正在加载脱敏前后对照…';
  $('redactionComparisonEmpty').hidden = false;
  try {
    const data = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/redaction/${encodeURIComponent(selectedRedactionDemo)}`);
    $('redactionComparisonEmpty').hidden = true;
    $('redactionReviewMeta').hidden = false;
    $('redactionReviewMeta').textContent = `当前样本脱敏复核记录：${formatReviewMeta(data.redaction_reviewer, data.redaction_reviewed_at)}`;
    const locked = data.redaction_status === 'approved';
    data.segments.forEach((segment) => {
      const card = document.createElement('article');
      card.className = 'interview-comparison-card';
      card.dataset.segmentId = segment.segment_id;
      const head = document.createElement('div');
      head.className = 'interview-comparison-head';
      head.textContent = `${segment.segment_id} · ${formatTime(segment.start_ms)} – ${formatTime(segment.end_ms)} · ${roleLabels[segment.speaker_role] || '不确定'}`;
      const cols = document.createElement('div');
      cols.className = 'interview-comparison-columns';
      const original = document.createElement('div');
      original.className = 'interview-compare-pane';
      const originalLabel = document.createElement('strong'); originalLabel.textContent = '脱敏前（受控查看）';
      const originalText = String(segment.original_text || '');
      const originalDiff = document.createElement('div'); originalDiff.className = 'interview-diff-text';
      original.append(originalLabel, originalDiff);
      const revised = document.createElement('div');
      revised.className = 'interview-compare-pane';
      const revisedLabel = document.createElement('strong'); revisedLabel.textContent = '脱敏后候选（可修订）';
      const revisedToolbar = document.createElement('div'); revisedToolbar.className = 'interview-compare-toolbar';
      const editButton = document.createElement('button');
      editButton.type = 'button';
      editButton.className = 'interview-diff-edit-button';
      editButton.textContent = '编辑候选';
      editButton.hidden = locked;
      const textarea = document.createElement('textarea'); textarea.rows = Math.max(2, Math.min(5, Math.ceil(String(segment.deidentified_text || '').length / 70)));
      textarea.value = segment.deidentified_text || ''; textarea.disabled = locked; textarea.dataset.field = 'deidentified_text';
      textarea.hidden = true;
      const diffPreview = document.createElement('div'); diffPreview.className = 'interview-diff-preview';
      const diffLabel = document.createElement('small'); diffLabel.textContent = '脱敏候选颜色预览';
      const revisedDiff = document.createElement('div'); revisedDiff.className = 'interview-diff-text';
      diffPreview.append(diffLabel, revisedDiff);
      revisedToolbar.append(revisedLabel, editButton);
      const updateDiff = () => {
        const operations = textDiffOperations(originalText, textarea.value);
        renderDiffText(originalDiff, operations, 'removed');
        renderDiffText(revisedDiff, operations, 'added');
      };
      textarea.addEventListener('input', updateDiff);
      editButton.addEventListener('click', () => {
        const enteringEdit = textarea.hidden;
        textarea.hidden = !enteringEdit;
        diffPreview.hidden = enteringEdit;
        editButton.textContent = enteringEdit ? '完成修改' : '编辑候选';
        if (enteringEdit) textarea.focus();
        else updateDiff();
      });
      updateDiff();
      revised.append(revisedToolbar, textarea, diffPreview);
      cols.append(original, revised); card.append(head, cols); $('redactionComparison').append(card);
    });
    $('redactionReviewActions').hidden = false;
    $('saveRedactionBtn').disabled = locked || isJobRunning();
    $('approveRedactionBtn').disabled = locked || isJobRunning();
    $('saveRedactionBtn').textContent = locked ? '脱敏已确认' : '保存修订稿';
    $('approveRedactionBtn').hidden = locked;
  } catch (error) {
    $('redactionComparisonEmpty').textContent = error.message;
    $('redactionReviewMeta').hidden = true;
    $('redactionReviewActions').hidden = true;
  }
}

function textDiffOperations(beforeText, afterText) {
  const before = [...String(beforeText || '')];
  const after = [...String(afterText || '')];
  const n = before.length;
  const m = after.length;
  const operations = [];
  const push = (type, value) => {
    if (!value) return;
    const last = operations[operations.length - 1];
    if (last?.type === type) last.text += value;
    else operations.push({ type, text: value });
  };

  if (n * m > 80000) {
    let prefix = 0;
    while (prefix < n && prefix < m && before[prefix] === after[prefix]) prefix += 1;
    let suffix = 0;
    while (suffix < n - prefix && suffix < m - prefix
      && before[n - suffix - 1] === after[m - suffix - 1]) suffix += 1;
    push('equal', before.slice(0, prefix).join(''));
    push('removed', before.slice(prefix, n - suffix).join(''));
    push('added', after.slice(prefix, m - suffix).join(''));
    push('equal', before.slice(n - suffix).join(''));
    return operations;
  }

  const lcs = Array.from({ length: n + 1 }, () => new Uint16Array(m + 1));
  for (let i = n - 1; i >= 0; i -= 1) {
    for (let j = m - 1; j >= 0; j -= 1) {
      lcs[i][j] = before[i] === after[j]
        ? lcs[i + 1][j + 1] + 1
        : Math.max(lcs[i + 1][j], lcs[i][j + 1]);
    }
  }
  let i = 0;
  let j = 0;
  while (i < n || j < m) {
    if (i < n && j < m && before[i] === after[j]) {
      push('equal', before[i]);
      i += 1;
      j += 1;
    } else if (i < n && (j >= m || lcs[i + 1][j] >= lcs[i][j + 1])) {
      push('removed', before[i]);
      i += 1;
    } else {
      push('added', after[j]);
      j += 1;
    }
  }
  return operations;
}

function renderDiffText(container, operations, side) {
  container.replaceChildren();
  const changedType = side === 'removed' ? 'removed' : 'added';
  operations.forEach((operation) => {
    if (operation.type === 'removed' && side === 'added') return;
    if (operation.type === 'added' && side === 'removed') return;
    if (operation.type === changedType) {
      const mark = document.createElement('mark');
      mark.className = `interview-diff-${changedType}`;
      mark.textContent = operation.text;
      container.append(mark);
    } else {
      container.append(document.createTextNode(operation.text));
    }
  });
  if (!container.childNodes.length) container.textContent = side === 'added' ? '原文内容已移除，无新增文本。' : '无可显示文本。';
}

function collectRedactionSegments() {
  return [...$('redactionComparison').querySelectorAll('.interview-comparison-card')].map((card) => ({
    segment_id: card.dataset.segmentId,
    deidentified_text: card.querySelector('[data-field="deidentified_text"]').value,
  }));
}

async function saveRedaction(approve) {
  if (!selectedRedactionDemo) return;
  try {
    const result = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/redaction/${encodeURIComponent(selectedRedactionDemo)}`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments: collectRedactionSegments(), approve }),
    });
    toast(approve ? `${result.demo_id} 脱敏已确认` : `${result.demo_id} 脱敏修订已保存`);
    await loadBatch(currentBatch);
    selectedRedactionDemo = result.demo_id;
    await loadRedaction();
  } catch (error) { toast(error.message, true); }
}

async function loadSop() {
  if (!currentBatch || !batchState?.sop_candidate_ready) return;
  try {
    const { candidate, reviewed_count, review_pack_ready } = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/sop`);
    $('sopEditorEmpty').hidden = true;
    $('sopReviewActions').hidden = !review_pack_ready;
    $('sopReviewProgress').textContent = review_pack_ready
      ? `已登记 ${reviewed_count}/${candidate.nodes.length} 条评审意见 · 当前版本 ${candidate.version || 'draft'} · 自动问诊未启用`
      : '评审表尚未生成，请先点击“补齐 SOP 评审表”。';
    const root = $('sopCandidateList'); root.replaceChildren();
    candidate.nodes.forEach((node) => root.append(renderSopNode(node)));
  } catch (error) { toast(error.message, true); }
}

function renderSopNode(node) {
  const card = document.createElement('article');
  card.className = 'interview-sop-card';
  card.dataset.questionId = node.question_id;
  const head = document.createElement('div'); head.className = 'interview-sop-head';
  const title = document.createElement('div');
  const kicker = document.createElement('span'); kicker.textContent = `${node.question_id} · ${node.answer_type || '答案类型待确认'}`;
  const h = document.createElement('h4'); h.textContent = node.question_intent || node.question_id;
  title.append(kicker, h);
  const decision = document.createElement('select'); decision.dataset.field = 'decision';
  [['','待评审'],['approve','批准'],['edit','修改'],['reject','驳回']].forEach(([v,l])=>decision.add(new Option(l,v)));
  decision.value = node.review?.decision || '';
  head.append(title, decision);
  const grid = document.createElement('div'); grid.className = 'interview-sop-fields';
  grid.append(
    field('问题意图', node.question_intent || '', 'question_intent'),
    field('候选问法', node.candidate_question || '', 'candidate_question', true),
    field('概念字段（逗号分隔）', (node.concept_ids || []).join(', '), 'concept_ids'),
    field('触发假设', node.trigger_hypothesis || '', 'trigger_hypothesis', true),
    field('下一步假设', node.next_step_hypothesis || '', 'next_step_hypothesis', true),
  );
  const reason = document.createElement('label'); reason.className='interview-sop-reason'; reason.textContent='评审依据 / 修改原因';
  const reasonInput=document.createElement('textarea'); reasonInput.rows=2; reasonInput.value=node.review?.reason || ''; reasonInput.dataset.field='reason'; reason.append(reasonInput);
  const audit=document.createElement('p'); audit.className='interview-inline-note';
  audit.textContent=`审核记录：${formatReviewMeta(node.review?.reviewer, node.review?.reviewed_at)}`;
  const evidence=document.createElement('details'); evidence.className='interview-sop-evidence';
  const summary=document.createElement('summary'); summary.textContent=`查看证据（${(node.evidence || []).length} 条）`; evidence.append(summary);
  (node.evidence || []).forEach((item)=>{
    const p=document.createElement('p'); p.textContent=`${item.demo_id} · ${item.segment_id}：“${item.quote}”`; evidence.append(p);
  });
  card.append(head,grid,reason,audit,evidence);
  return card;
}

function field(label, value, name, multiline=false) {
  const wrap=document.createElement('label'); wrap.className='interview-sop-field'; wrap.textContent=label;
  const input=document.createElement(multiline?'textarea':'input');
  if (multiline) input.rows=2;
  input.value=Array.isArray(value)?value.join(', '):value;
  input.dataset.field=name;
  wrap.append(input);
  return wrap;
}

function collectSopReviews() {
  return [...$('sopCandidateList').querySelectorAll('.interview-sop-card')].map((card) => {
    const value = (key) => card.querySelector(`[data-field="${key}"]`)?.value ?? '';
    return {
      question_id: card.dataset.questionId,
      decision: value('decision'),
      question_intent: value('question_intent'),
      candidate_question: value('candidate_question'),
      concept_ids: value('concept_ids').split(',').map((x) => x.trim()).filter(Boolean),
      trigger_hypothesis: value('trigger_hypothesis'),
      next_step_hypothesis: value('next_step_hypothesis'),
      reason: value('reason'),
    };
  });
}

async function saveSopReviews() {
  try {
    const result = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/sop/reviews`, {
      method:'PUT', headers:{'Content-Type':'application/json'}, body:JSON.stringify({nodes:collectSopReviews()}),
    });
    $('sopReviewProgress').textContent=`已登记 ${result.reviewed_count}/${result.node_count} 条评审意见 · 当前仍为 draft`;
    toast('SOP 修改与评审意见已保存');
    await loadSop();
  } catch(error) { toast(error.message,true); }
}

async function loadSimulations(prefer = selectedSimulationId) {
  if (!currentBatch) return;
  try {
    const { sessions = [] } = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/simulations`);
    const select = $('simulationSessionSelect');
    select.replaceChildren();
    if (!sessions.length) {
      select.add(new Option('暂无模拟会话', ''));
      select.disabled = true;
      selectedSimulationId = '';
      simulationState = null;
      $('simulationWorkspace').hidden = true;
      $('simulationEmpty').hidden = false;
      $('simulationEmpty').textContent = batchState?.sop_candidate_ready
        ? '尚无模拟会话。点击“开始新模拟”按当前 SOP 快照开始。'
        : '生成 SOP 候选后，可以在这里开始一段隔离的问诊模拟。';
      return;
    }
    sessions.forEach((session) => {
      const progress = `${session.progress?.completed_nodes || 0}/${session.progress?.total_nodes || 0}`;
      const date = session.created_at ? new Date(session.created_at).toLocaleString() : '时间未知';
      select.add(new Option(`${date} · ${session.protocol_version} · ${progress} · ${session.status === 'completed' ? '已完成' : '进行中'}`, session.session_id));
    });
    select.disabled = false;
    selectedSimulationId = sessions.some((item) => item.session_id === prefer) ? prefer : sessions[0].session_id;
    select.value = selectedSimulationId;
    $('refreshSimulationsBtn').disabled = false;
    await loadSimulation(selectedSimulationId);
  } catch (error) { toast(error.message, true); }
}

async function loadSimulation(sessionId) {
  if (!currentBatch || !sessionId) return;
  try {
    simulationState = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/simulations/${encodeURIComponent(sessionId)}`);
    selectedSimulationId = sessionId;
    renderSimulation(simulationState);
  } catch (error) { toast(error.message, true); }
}

function renderSimulation(state) {
  $('simulationEmpty').hidden = true;
  $('simulationWorkspace').hidden = false;
  const completed = state.status !== 'in_progress';
  $('simulationStageBadge').textContent = completed ? '模拟完成 · 待医护复核' : '模拟进行中';
  $('simulationStageBadge').className = `status-chip ${completed ? 'ready' : 'progress'}`;
  $('simulationMeta').textContent = `SOP ${state.protocol_id} · ${state.protocol_version} · 修订 ${String(state.protocol_revision || '').slice(0, 12)} · 事实 schema ${state.fact_schema_id} ${state.fact_schema_version} · 模型 ${state.extractor_model}`;
  $('simulationProgress').textContent = `流程进度：${state.progress.completed_nodes}/${state.progress.total_nodes} 个 SOP 节点 · ${state.status_note}`;
  const transcript = $('simulationTranscript');
  transcript.replaceChildren();
  (state.turns || []).forEach((turn) => {
    const article = document.createElement('article');
    article.className = `interview-chat-message ${turn.role === 'patient' ? 'patient' : 'assistant'}`;
    const label = document.createElement('strong');
    label.textContent = turn.role === 'patient' ? '模拟患者' : '问诊系统';
    const body = document.createElement('p');
    body.textContent = turn.text || '';
    const meta = document.createElement('small');
    const responseClass = turn.response_class_label ? ` · 模型识别：${turn.response_class_label}` : '';
    meta.textContent = turn.question_id
      ? `${turn.question_id} · ${turn.kind === 'clarification' ? '澄清' : turn.role === 'patient' ? '模拟回答' : 'SOP 问题'}${responseClass}`
      : (turn.kind === 'completion' ? '流程结束' : '系统信息');
    article.append(label, body, meta);
    transcript.append(article);
  });
  transcript.scrollTop = transcript.scrollHeight;
  const factsRoot = $('simulationFactList');
  factsRoot.replaceChildren();
  if (!(state.facts || []).length) {
    const empty = document.createElement('p');
    empty.className = 'interview-empty';
    empty.textContent = '回答后生成的候选事实会显示在这里。';
    factsRoot.append(empty);
  }
  (state.facts || []).forEach((fact) => {
    const card = document.createElement('article');
    card.className = 'interview-fact-card';
    const concept = document.createElement('strong');
    concept.textContent = fact.concept_id || 'unknown';
    const value = document.createElement('p');
    const factValue = fact.value && typeof fact.value === 'object' ? JSON.stringify(fact.value) : (fact.value ?? '未提供');
    const assertionLabel = {present:'存在',absent:'否认',uncertain:'不确定',unknown:'不知道',declined:'拒绝回答',not_applicable:'不适用'}[fact.assertion_status] || '不确定';
    value.textContent = `值：${factValue} · 状态：${assertionLabel}`;
    const quote = document.createElement('blockquote');
    quote.textContent = `证据：“${fact.original_quote || ''}”`;
    const source = document.createElement('small');
    source.textContent = `来源轮次 ${String(fact.source_turn_id || '').slice(0, 8)} · 模拟候选 · 待复核`;
    card.append(concept, value, quote, source);
    factsRoot.append(card);
  });
  $('simulationComposer').hidden = completed;
  $('submitSimulationTurnBtn').disabled = completed;
}

async function startSimulation() {
  if (!currentBatch) return;
  $('startSimulationBtn').disabled = true;
  try {
    const session = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/simulations`, { method: 'POST' });
    selectedSimulationId = session.session_id;
    await loadSimulations(session.session_id);
    toast('模拟会话已建立，已固定当前 SOP 和事实 schema 版本。');
  } catch (error) { toast(error.message, true); }
  finally { $('startSimulationBtn').disabled = !batchState?.sop_candidate_ready; }
}

async function submitSimulationTurn() {
  if (!currentBatch || !selectedSimulationId || !simulationState || simulationState.status !== 'in_progress') return;
  const message = $('simulationAnswer').value.trim();
  if (!message) {
    toast('请先输入模拟患者回答。', true);
    $('simulationAnswer').focus();
    return;
  }
  const button = $('submitSimulationTurnBtn');
  button.disabled = true;
  button.textContent = '模型整理中…';
  try {
    simulationState = await api(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/simulations/${encodeURIComponent(selectedSimulationId)}/turn`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ message }),
    });
    $('simulationAnswer').value = '';
    renderSimulation(simulationState);
  } catch (error) { toast(error.message, true); }
  finally {
    button.textContent = '提交回答';
    button.disabled = simulationState?.status !== 'in_progress';
  }
}

function formatTime(ms) {
  if (!Number.isFinite(Number(ms))) return '--:--';
  const seconds = Math.floor(Number(ms) / 1000);
  return `${String(Math.floor(seconds / 60)).padStart(2,'0')}:${String(seconds % 60).padStart(2,'0')}`;
}

function formatReviewMeta(reviewer, reviewedAt) {
  if (!reviewer) return '尚未确认';
  const date = reviewedAt ? new Date(reviewedAt) : null;
  const timestamp = date && Number.isFinite(date.getTime()) ? date.toLocaleString() : (reviewedAt || '时间未记录');
  return `${reviewer} · ${timestamp}`;
}

async function startJob(url, options = {}) {
  try {
    const data = await api(url, options);
    activeJobId = data.job.job_id;
    batchState.job = data.job;
    updateSummary();
    pollJob(activeJobId);
  } catch (error) { toast(error.message, true); }
}

function pollJob(jobId) {
  activeJobId = jobId;
  window.clearTimeout(jobPollTimer);
  jobPollTimer = window.setTimeout(async () => {
    try {
      const data = await api(`/api/interviews/jobs/${encodeURIComponent(jobId)}`);
      if (!batchState || data.job.batch_id !== currentBatch) return;
      batchState.job = data.job;
      updateSummary();
      if (['queued','running'].includes(data.job.status)) pollJob(jobId);
      else {
        activeJobId = '';
        await loadBatch(currentBatch);
        toast(data.job.status === 'complete' ? '处理任务完成' : `处理任务结束：${data.job.message}`, data.job.status !== 'complete');
      }
    } catch (error) {
      activeJobId = '';
      toast(error.message, true);
    }
  }, 1400);
}

function bindEvents() {
  document.querySelectorAll('.interview-step[data-stage]').forEach((button) => {
    button.addEventListener('click', () => selectWorkflowStage(button.dataset.stage));
    button.addEventListener('keydown', (event) => {
      if (!['ArrowLeft', 'ArrowRight'].includes(event.key)) return;
      event.preventDefault();
      const tabs = [...document.querySelectorAll('.interview-step[data-stage]')];
      const offset = event.key === 'ArrowRight' ? 1 : -1;
      const next = tabs[(tabs.indexOf(button) + offset + tabs.length) % tabs.length];
      next.focus();
      next.click();
    });
  });
  $('interviewAudioFiles').addEventListener('change', (event) => {
    const files = [...(event.target.files || [])];
    $('interviewFileNames').textContent = files.length ? `${files.length} 个文件已选择` : '尚未选择文件';
    $('interviewUploadBtn').disabled = !files.length;
  });
  $('interviewUploadBtn').addEventListener('click', async () => {
    const files=[...$('interviewAudioFiles').files];
    if (!files.length) return;
    const form=new FormData();
    const batchId=$('interviewBatchInput').value.trim();
    if (batchId) form.append('batch_id',batchId);
    files.forEach((file)=>form.append('files',file,file.name));
    $('interviewUploadBtn').disabled=true;
    $('interviewUploadStatus').textContent='正在上传并建立匿名批次…';
    try {
      const result=await api('/api/interviews/upload',{method:'POST',body:form});
      $('interviewUploadStatus').textContent=`批次 ${result.batch_id} 已登记 ${result.file_count} 个音频。`;
      $('interviewAudioFiles').value=''; $('interviewFileNames').textContent='尚未选择文件'; $('interviewBatchInput').value='';
      clearReviewPanels();
      $('interviewAuthorizationConfirm').checked = false;
      await refreshBatches(result.batch_id);
      toast('音频上传完成。请确认授权后开始转写。');
    } catch(error) {
      $('interviewUploadStatus').textContent=error.message;
      toast(error.message,true);
    } finally { $('interviewUploadBtn').disabled=false; }
  });
  $('interviewRefreshBtn').addEventListener('click',()=>refreshBatches(currentBatch));
  $('interviewBatchSelect').addEventListener('change',(event)=>{
    currentBatch=event.target.value;
    clearReviewPanels();
    $('interviewAuthorizationConfirm').checked = false;
    loadBatch(currentBatch, true);
  });
  $('interviewAuthorizationConfirm').addEventListener('change', updateSummary);
  $('interviewTranscribeBtn').addEventListener('click',()=>startJob(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/transcribe`,{
    method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify({authorization_confirmed:$('interviewAuthorizationConfirm').checked}),
  }));
  $('saveTranscriptBtn').addEventListener('click',()=>saveTranscript(false));
  $('approveTranscriptBtn').addEventListener('click',()=>saveTranscript(true));
  $('interviewRedactBtn').addEventListener('click',()=>startJob(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/redact`,{method:'POST'}));
  $('loadRedactionBtn').addEventListener('click',()=>loadRedaction());
  $('saveRedactionBtn').addEventListener('click',()=>saveRedaction(false));
  $('approveRedactionBtn').addEventListener('click',()=>saveRedaction(true));
  $('buildSopBtn').addEventListener('click',()=>startJob(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/build-sop`,{method:'POST'}));
  $('saveSopReviewsBtn').addEventListener('click',saveSopReviews);
  $('startSimulationBtn').addEventListener('click',startSimulation);
  $('refreshSimulationsBtn').addEventListener('click',()=>loadSimulations(selectedSimulationId));
  $('simulationSessionSelect').addEventListener('change',(event)=>{
    if (event.target.value !== selectedSimulationId) $('simulationAnswer').value = '';
    loadSimulation(event.target.value);
  });
  $('submitSimulationTurnBtn').addEventListener('click',submitSimulationTurn);
}

document.addEventListener('DOMContentLoaded', async () => {
  bindEvents();
  syncInterviewHeaderHeight();
  window.addEventListener('resize', syncInterviewHeaderHeight);
  selectWorkflowStage('upload', false);
  try { await refreshBatches(); } catch(error) { toast(error.message,true); }
});

function syncInterviewHeaderHeight() {
  const height = document.querySelector('.interview-body > header')?.getBoundingClientRect().height || 100;
  document.documentElement.style.setProperty('--interview-header-height', `${Math.ceil(height)}px`);
}
