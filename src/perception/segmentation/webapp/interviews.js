import { createTopologyEditor } from './interview-topology.js?v=interview-detail-topology-1';

const $ = (id) => document.getElementById(id);

let currentBatch = '';
let batchState = null;
let batchListReady = false;
let uploadModeChoice = '';
let uploadPending = false;
let activeJobId = '';
let selectedTranscriptDemo = '';
let transcriptState = null;
let transcriptLoad = 0;
let transcriptSaving = null;
let selectedRedactionDemo = '';
let redactionState = null;
let redactionLoad = 0;
let redactionSaving = null;
let selectedSimulationId = '';
let simulationState = null;
let jobPollTimer = null;
let activeWorkflowStage = 'upload';
let simulationListLoad = 0;
let simulationSessionLoad = 0;
const simulationMutations = new Set();
const simulationRequests = new Map();
let startingSimulationBatch = '';
let observationsState = null;
let activeSopSubstage = '';
let selectedObservationId = '';
let observationsLoad = 0;
let observationSaving = false;
let batchLoad = 0;
let sopLoad = 0;
let sopState = null;
let savingSopState = null;
let transcriptPlaybackEnd = null;

const assertionLabels = { present: '存在 / 已提供', absent: '明确否认', uncertain: '不确定 / 估计', unknown: '不知道', declined: '暂不回答', not_applicable: '不适用' };
const conceptStateLabels = { known: '已知', answered: '已知', uncertain: '不确定', unknown: '不知道', declined: '暂不回答', not_applicable: '不适用', missing: '待补充', conflicting: '有冲突' };
const factReviewLabels = { pending_clinician_review: '待复核', approved: '已接受', rejected: '已驳回', superseded: '已被修订替代' };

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
  if (!response.ok) {
    const error = new Error(data.detail || `请求失败（${response.status}）`);
    error.status = response.status;
    throw error;
  }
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

function encounterLabel(id) {
  const match = typeof id === 'string' && /_e(\d{3,})$/.exec(id);
  return match ? `第 ${Number(match[1])} 次问诊` : '';
}

function isJobRunning() {
  return ['queued', 'running'].includes(batchState?.job?.status) || Boolean(activeJobId);
}

function sopCandidateExists() {
  return Boolean(batchState?.sop_candidate_exists ?? batchState?.sop_candidate_ready);
}

function sopCanStartSimulation() {
  return Boolean(batchState?.batch_id === currentBatch && batchState?.sop_candidate_ready && !batchState.sop_needs_rebuild);
}

const topologyEditor = createTopologyEditor({
  api, toast, getBatch: () => currentBatch,
  canEdit: () => sopCanStartSimulation(),
  isBusy: () => isJobRunning(),
  onAvailabilityChange: updateSimulationStart,
});

function updateSimulationStart() {
  const mode = $('simulationRoutingMode');
  const ready = sopCanStartSimulation();
  const hasTopology = topologyEditor.available();
  const hasTrial = topologyEditor.woundStatusTrialAvailable();
  if (!simulationState) {
    const badge = $('simulationStageBadge');
    badge.textContent = batchState?.sop_needs_rebuild ? '等待新版 SOP'
      : hasTopology ? '当前拓扑可回放' : ready ? '待完成问诊拓扑' : '等待 SOP 候选';
    badge.className = `status-chip ${hasTopology ? 'ready' : sopCandidateExists() ? 'progress' : ''}`;
  }
  mode.querySelector('[value="topology"]').disabled = !hasTopology;
  mode.querySelector('[value="wound_status_trial"]').disabled = !hasTrial;
  mode.disabled = !ready || Boolean(startingSimulationBatch);
  $('startSimulationBtn').disabled = mode.disabled || mode.selectedOptions[0]?.disabled;
  $('simulationRoutingNotice').hidden = !ready;
  if (mode.value === 'wound_status_trial') {
    $('simulationRoutingNotice').textContent = hasTrial
      ? '从近期变化回答中记录同一处伤口的疼痛与渗液。明确否认时复用回答，明确有症状时补问细节。'
      : '可在近期变化后紧接疼痛或渗液问题的草案上启用试跑。';
  } else {
    $('simulationRoutingNotice').textContent = hasTopology
      ? '新建会话将固定所选方式和当时的草案版本。'
      : '先在「SOP 优化 → 问诊拓扑」核对分流、合流和终点。拓扑评审后可回放完整流程。';
  }
}

function clearSopPanels() {
  observationsLoad += 1;
  sopLoad += 1;
  observationsState = null;
  activeSopSubstage = '';
  selectedObservationId = '';
  sopState = null;
  $('observationList').replaceChildren();
  $('observationDetail').replaceChildren();
  $('observationReviewLayout').hidden = true;
  $('observationsEmpty').hidden = false;
  $('observationSummary').textContent = '先抽取观察并复核，再生成 SOP。';
  $('buildCandidateSopBtn').hidden = true;
  $('sopCandidateList').replaceChildren();
  $('sopEditorEmpty').hidden = false;
  $('sopReviewActions').hidden = true;
  $('sopReviewConflict').hidden = true;
  $('sopVersionPicker').hidden = true;
  $('sopVersionSelect').replaceChildren();
  $('sopModulePicker').hidden = true;
  $('sopModuleSelect').replaceChildren();
  $('sopKnowledgeNotice').hidden = true;
  renderSopDialogueFlow(null);
  renderSopExcludedNodes([]);
  topologyEditor.reset();
}

function clearReviewPanels() {
  simulationListLoad += 1;
  simulationSessionLoad += 1;
  clearSopPanels();
  selectedTranscriptDemo = '';
  selectedRedactionDemo = '';
  selectedSimulationId = '';
  simulationState = null;
  resetTranscriptEditor('转写任务完成后，选择一个 demo 复核。重要医学词、否定、日期和说话人请结合音频确认。');
  resetRedactionComparison('全部转写确认后，才可生成脱敏候选。');
  $('simulationSessionSelect').replaceChildren(new Option('暂无模拟会话', ''));
  $('simulationSessionSelect').disabled = true;
  $('refreshSimulationsBtn').disabled = true;
  $('simulationWorkspace').hidden = true;
  $('simulationEmpty').hidden = false;
  $('simulationEmpty').textContent = '生成 SOP 候选后，可以在这里开始一段隔离的问诊模拟。';
  $('simulationTranscript').replaceChildren();
  $('simulationFactList').replaceChildren();
  $('simulationConceptStates').replaceChildren();
  $('simulationReviewHistory').replaceChildren();
  $('simulationFactFilter').value = 'active';
  $('simulationPendingNotice').hidden = true;
  $('simulationMeta').textContent = '';
  $('simulationRoutingHistory').replaceChildren();
  $('simulationRoutingMode').value = 'sequential';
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
  if (stage === 'transcription' && batchState?.batch_id === currentBatch && batchState.transcript_prepared > 0 && !selectedTranscriptDemo) {
    const firstDemo = batchState.demos.find((demo) => demo.transcript_prepared);
    if (firstDemo) loadTranscript(firstDemo.demo_id);
  }
  if (stage === 'redaction' && batchState?.redaction_ready > 0 && selectedRedactionDemo
    && $('redactionComparison').childElementCount === 0) loadRedaction();
  if (stage === 'sop') loadSopWorkspace();
  if (stage === 'simulation') {
    updateSimulationStart();
    topologyEditor.load();
    $('refreshSimulationsBtn').disabled = !currentBatch;
    loadSimulations();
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

function uploadMode() {
  return uploadModeChoice || (currentBatch ? 'append' : 'create');
}

function updateUploadControls() {
  const append = uploadMode() === 'append';
  const controlsDisabled = uploadPending || !batchListReady;
  $('interviewAppendMode').checked = append;
  $('interviewAppendMode').disabled = controlsDisabled || !currentBatch;
  $('interviewCreateMode').checked = !append;
  $('interviewCreateMode').disabled = controlsDisabled;
  $('interviewUploadBatchField').hidden = !batchListReady || !append;
  $('interviewNewBatchField').hidden = !batchListReady || append;
  $('interviewUploadBatchSelect').value = currentBatch;
  $('interviewUploadBatchSelect').disabled = controlsDisabled || !append || !currentBatch;
  $('interviewBatchInput').disabled = controlsDisabled || append;
  $('interviewAudioFiles').disabled = uploadPending;
  $('interviewBatchSelect').disabled = uploadPending || !currentBatch;
  $('interviewRefreshBtn').disabled = uploadPending;
  const button = $('interviewUploadBtn');
  button.textContent = append ? '上传到此批次' : '上传并新建批次';
  button.disabled = controlsDisabled || !$('interviewAudioFiles').files.length || (append && !currentBatch);
}

function renderBatches(batches, prefer = '', autoSelectStage = true) {
  const select = $('interviewBatchSelect');
  const uploadSelect = $('interviewUploadBatchSelect');
  const previous = currentBatch;
  batchListReady = true;
  select.replaceChildren();
  uploadSelect.replaceChildren();
  if (!batches.length) {
    select.add(new Option('暂无批次', ''));
    uploadSelect.add(new Option('暂无批次', ''));
    currentBatch = '';
    updateUploadControls();
    clearReviewPanels();
    renderBatch(null);
    return;
  }
  for (const batch of batches) {
    const label = `${batch.batch_id} · ${batch.file_count} 个音频`;
    select.add(new Option(label, batch.batch_id));
    uploadSelect.add(new Option(label, batch.batch_id));
  }
  currentBatch = batches.some((b) => b.batch_id === prefer)
    ? prefer
    : batches.some((b) => b.batch_id === previous) ? previous : batches[0].batch_id;
  const changedBatch = currentBatch !== previous;
  select.value = currentBatch;
  updateUploadControls();
  if (changedBatch) {
    clearReviewPanels();
    $('interviewAuthorizationConfirm').checked = false;
  }
  return loadBatch(currentBatch, autoSelectStage && changedBatch);
}

async function refreshBatches(prefer = '', autoSelectStage = true) {
  const { batches } = await api('/api/interviews/batches');
  return renderBatches(batches, prefer, autoSelectStage);
}

function updateSummary() {
  if (!batchState) return;
  const previewLink = $('sopPreviewLink');
  previewLink.hidden = !batchState.sop_preview_available;
  previewLink.href = `/interviews/sop-preview?batch_id=${encodeURIComponent(batchState.batch_id)}`;
  const total = batchState.file_count;
  const sopExists = sopCandidateExists();
  const needsRebuild = Boolean(batchState.sop_needs_rebuild);
  const observationsReviewed = Boolean(observationsState?.ready_for_sop);
  const canDraftFromCandidates = Boolean(observationsState?.ready_for_candidate_sop);
  const canBuildReviewedSop = (!sopExists || needsRebuild) && observationsReviewed;
  const canPrepareReviewPack = sopExists && !needsRebuild && !batchState.sop_review_pack_ready;
  const cards = [
    ['音频', `${total} 份`],
    ['转写确认', `${batchState.transcript_approved}/${total}`],
    ['脱敏确认', `${batchState.redaction_approved}/${total}`],
    ['SOP 候选', needsRebuild ? '来源已变化 · 待重建' : sopExists ? '已生成草案' : '待生成'],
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
  sopBadge.textContent = needsRebuild ? '来源已变化 · 待重建' : sopExists ? '草案 · 节点评审'
    : batchState.redaction_approved !== total ? '等待脱敏复核'
      : observationsReviewed ? '观察已复核 · 可生成 SOP'
        : canDraftFromCandidates ? '可生成试审草案' : '等待观察抽取与复核';
  sopBadge.className = `status-chip ${sopExists ? 'progress' : ''}`;
  if (!sopExists) {
    $('sopEditorEmpty').textContent = observationsReviewed
      ? '观察复核已完成，可以生成 SOP 候选。'
      : canDraftFromCandidates ? '生成试审草案后，可逐节点复核问题、字段和引文。' : '先完成观察抽取与复核。';
  }

  $('interviewTranscribeBtn').disabled = isJobRunning()
    || (batchState.asr_pending === 0 && batchState.transcript_prepared === total)
    || !$('interviewAuthorizationConfirm').checked;
  $('interviewTranscribeBtn').textContent = (batchState.asr_pending === 0 && batchState.transcript_prepared === total)
    ? '转写已完成'
    : batchState.asr_pending === 0 ? '补齐转写复核稿' : '开始音频转文字';
  updateTranscriptActions();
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
  updateRedactionActions();
  const sopBuildLocked = isJobRunning() || batchState.redaction_approved !== total;
  $('buildSopBtn').disabled = sopBuildLocked || !(canBuildReviewedSop || canPrepareReviewPack);
  $('buildSopBtn').hidden = canDraftFromCandidates && !(canBuildReviewedSop || canPrepareReviewPack);
  const candidateBuildButton = $('buildCandidateSopBtn');
  candidateBuildButton.hidden = !canDraftFromCandidates;
  candidateBuildButton.disabled = sopBuildLocked || !canDraftFromCandidates;
  candidateBuildButton.textContent = sopExists ? '重新生成全批试审草案' : '用全批脱敏文本生成试审草案';
  $('extractObservationsBtn').disabled = isJobRunning()
    || batchState.redaction_approved !== total
    || Boolean(observationsState?.extraction_complete);
  $('extractObservationsBtn').textContent = observationsState?.extraction_complete
    ? '结构化观察已抽取' : observationsState?.items?.length ? '继续抽取剩余观察' : '抽取结构化观察';
  $('buildSopBtn').textContent = needsRebuild ? '生成新版 SOP'
    : sopExists ? (batchState.sop_review_pack_ready ? 'SOP 候选已生成' : '补齐 SOP 评审表') : '生成 SOP 候选';
  updateSimulationStart();
  topologyEditor.updateControls();
  updateSopReviewActions();
  renderDemoLists();
  renderJob();
}

function renderJob() {
  const el = $('interviewJobStatus');
  const job = batchState?.job;
  if (!job) { el.textContent = ''; el.className = 'interview-job-status'; return; }
  const titles = { transcription: '音频转写', redaction: '脱敏候选生成', observations: '结构化观察抽取', sop: 'SOP 归纳' };
  const suffix = job.status === 'running' || job.status === 'queued' ? `（步骤 ${job.step}/${job.step_count}）` : '';
  el.textContent = `${titles[job.stage] || '任务'}：${statusLabel(job.status)}${suffix} · ${job.message || ''}`;
  el.className = `interview-job-status ${job.status}`;
}

function renderDemoLists() {
  if (!batchState) return;
  const batch = batchState.batch_id;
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
    button.addEventListener('click', () => {
      if (batch === currentBatch && mayDiscardTranscript()) loadTranscript(button.dataset.transcriptDemo);
    });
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
  select.onchange = () => {
    if (!mayDiscardRedaction()) { select.value = selectedRedactionDemo; return; }
    selectedRedactionDemo = select.value;
    loadRedaction();
  };
}

async function loadBatch(batchId, autoSelectStage = false) {
  const token = ++batchLoad;
  if (!batchId) {
    renderBatch(null);
    selectWorkflowStage('upload', false);
    return;
  }
  try {
    const data = await api(`/api/interviews/batches/${encodeURIComponent(batchId)}`);
    if (token !== batchLoad || batchId !== currentBatch) return;
    batchState = data;
    $('interviewAuthorizationConfirm').checked = batchState.authorization_approved === batchState.file_count;
    renderBatch(batchState);
    if (autoSelectStage) selectWorkflowStage(nextWorkflowStage(batchState), false);
    if (!sopCandidateExists()) {
      $('sopCandidateList').replaceChildren();
      $('sopModulePicker').hidden = true;
      $('sopEditorEmpty').hidden = false;
      $('sopReviewActions').hidden = true;
    }
    if (!autoSelectStage && activeWorkflowStage === 'sop') await loadSopWorkspace();
    if (!autoSelectStage && activeWorkflowStage === 'redaction' && batchState.redaction_ready && selectedRedactionDemo
      && !(isCurrentRedaction(redactionState) && (redactionState.revising || hasRedactionChanges() || redactionSaving === redactionState))) await loadRedaction();
    if (!autoSelectStage && activeWorkflowStage === 'simulation') {
      await Promise.all([loadSimulations(), topologyEditor.load()]);
    }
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

function isCurrentTranscript(state) {
  return Boolean(state && state === transcriptState && state.batch === currentBatch && state.demo === selectedTranscriptDemo);
}

function transcriptHasChanges(state) {
  return collectTranscriptSegments().some((segment, index) => {
    const original = state.data.segments[index];
    return segment.segment_id !== original?.segment_id || segment.raw_text !== (original?.raw_text || '')
      || segment.speaker_role !== (original?.speaker_role || 'unknown')
      || segment.encounter_start !== (index > 0 && original?.encounter_start === true);
  });
}

function mayDiscardTranscript() {
  const state = transcriptState;
  if (!isCurrentTranscript(state)) return true;
  if (state === transcriptSaving) return false;
  if (state.data.transcript_status === 'approved') return true;
  return !transcriptHasChanges(state) || window.confirm('放弃尚未保存的转写校对和问诊分段？');
}

function updateTranscriptActions() {
  const state = isCurrentTranscript(transcriptState) ? transcriptState : null;
  const locked = state?.data.transcript_status === 'approved';
  const saving = Boolean(state && transcriptSaving === state);
  const unavailable = !state?.data.transcript_revision || locked || saving || isJobRunning();
  $('saveTranscriptBtn').disabled = unavailable;
  $('approveTranscriptBtn').disabled = unavailable;
  $('saveTranscriptBtn').textContent = locked ? '转写已确认' : '保存校对稿';
  for (const input of $('transcriptSegments').querySelectorAll('textarea, select, input')) input.disabled = locked || saving;
  $('interviewEncounterActions').hidden = locked;
  $('interviewEncounterHint').hidden = locked;
  $('suggestEncountersBtn').disabled = unavailable || !state || state.data.segments.length < 2 || state.encounterSuggestionPending;
  $('suggestEncountersBtn').textContent = state?.encounterSuggestionPending ? '正在分析分段…' : '模型建议分段';
  $('applyEncounterSuggestionsBtn').disabled = unavailable;
  $('showEncounterSuggestionBtn').disabled = saving;
}

function pendingEncounterSuggestions(state) {
  return [...$('transcriptSegments').querySelectorAll('[data-field="encounter_start"]')]
    .filter((input) => !input.checked && state.encounterSuggestions.has(input.closest('article').dataset.segmentId));
}

function renderEncounterMarkers(state) {
  if (!isCurrentTranscript(state)) return;
  let count = 0;
  $('transcriptSegments').querySelectorAll('.interview-segment-card').forEach((card, index) => {
    const boundary = card.querySelector('[data-field="encounter_start"]');
    const isStart = index === 0 || (boundary ? boundary.checked : state.data.segments[index].encounter_start === true);
    const suggested = Boolean(boundary && !isStart && state.encounterSuggestions.has(card.dataset.segmentId));
    const badge = card.querySelector('.interview-encounter-badge');
    if (isStart) count += 1;
    badge.hidden = !isStart;
    if (isStart) badge.textContent = `第 ${count} 次问诊`;
    card.classList.toggle('encounter-start', isStart);
    card.querySelector('.interview-encounter-suggested').hidden = !suggested;
    card.querySelector('.interview-encounter-row').hidden = !isStart && !boundary;
  });
  $('interviewEncounterCount').textContent = `问诊分段 · ${count} 次问诊`;
  const pending = pendingEncounterSuggestions(state).length;
  $('showEncounterSuggestionBtn').hidden = !pending;
  $('applyEncounterSuggestionsBtn').hidden = !pending;
  $('interviewEncounterSuggestionStatus').textContent = state.encounterSuggestionMessage
    || (pending ? `发现 ${pending} 处候选边界。请回听核对，再勾选适用的分段。`
      : state.encounterSuggestions.size ? '建议位置已勾选，保存校对稿后生效。' : '');
}

async function suggestEncounters() {
  const state = transcriptState;
  if (!isCurrentTranscript(state) || $('suggestEncountersBtn').disabled) return;
  if (transcriptHasChanges(state)) {
    state.encounterSuggestionMessage = '模型使用已保存的校对稿。请先保存当前修改，再重新获取建议。';
    renderEncounterMarkers(state);
    return;
  }
  const { batch, demo, data } = state;
  state.encounterSuggestionPending = true;
  state.encounterSuggestionMessage = '正在分析已保存的校对稿…';
  renderEncounterMarkers(state);
  updateTranscriptActions();
  try {
    const result = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/transcripts/${encodeURIComponent(demo)}/encounter-suggestions`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expected_revision: data.transcript_revision }),
    });
    if (!isCurrentTranscript(state) || transcriptSaving === state) return;
    if (!Array.isArray(result.segment_ids)) throw new Error('分段建议格式异常。');
    const eligible = new Set(data.segments.slice(1).map((segment) => segment.segment_id));
    state.encounterSuggestions = new Set(result.segment_ids.filter((id) => eligible.has(id)));
    state.encounterSuggestionMessage = state.encounterSuggestions.size ? '' : '模型未发现明确的新问诊边界。可回听后手动分段。';
  } catch (error) {
    if (isCurrentTranscript(state)) state.encounterSuggestionMessage = error.message;
  } finally {
    state.encounterSuggestionPending = false;
    if (isCurrentTranscript(state)) {
      if (transcriptSaving === state) state.encounterSuggestionMessage = '';
      renderEncounterMarkers(state);
      updateTranscriptActions();
    }
  }
}

function resetTranscriptEditor(message) {
  transcriptLoad += 1;
  transcriptState = null;
  $('transcriptEditor').hidden = true;
  $('transcriptEditorEmpty').hidden = false;
  $('transcriptEditorEmpty').textContent = message;
  $('transcriptSegments').replaceChildren();
  const audio = $('interviewAudioPlayer');
  transcriptPlaybackEnd = null;
  audio.pause();
  audio.removeAttribute('src');
  audio.load();
  updateTranscriptActions();
}

async function loadTranscript(demoId) {
  const batch = currentBatch;
  if (!batch || !demoId) return;
  selectedTranscriptDemo = demoId;
  resetTranscriptEditor(`正在加载 ${demoId} 的转写和音频…`);
  const token = transcriptLoad;
  const stillCurrent = () => batch === currentBatch && demoId === selectedTranscriptDemo && token === transcriptLoad;
  try {
    const data = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/transcripts/${encodeURIComponent(demoId)}`);
    if (!stillCurrent()) return;
    if (data.demo_id !== demoId) throw new Error('返回的转写样本与当前选择不一致，请重新选择样本。');
    $('transcriptEditorEmpty').hidden = true;
    $('transcriptEditor').hidden = false;
    $('transcriptDemoTitle').textContent = `${demoId} · ${statusLabel(data.transcript_status)} · 复核：${formatReviewMeta(data.transcript_reviewer, data.transcript_reviewed_at)}`;
    const audio = $('interviewAudioPlayer');
    audio.src = data.audio_url;
    const segments = $('transcriptSegments');
    segments.replaceChildren();
    const locked = data.transcript_status === 'approved';
    data.segments.forEach((segment, index) => {
      const card = document.createElement('article');
      card.className = 'interview-segment-card';
      card.dataset.segmentId = segment.segment_id;
      const head = document.createElement('div');
      head.className = 'interview-segment-head';
      const start = segment.start_ms, end = segment.end_ms;
      const hasTime = Number.isFinite(start) && start >= 0;
      const time = document.createElement(hasTime ? 'button' : 'span');
      time.textContent = `${formatTime(start)} – ${formatTime(end)}`;
      if (hasTime) {
        time.type = 'button';
        time.className = 'interview-evidence-link';
        time.setAttribute('aria-label', `播放 ${segment.segment_id}，从 ${formatTime(start)} 开始`);
        time.addEventListener('click', () => {
          if (!stillCurrent()) return;
          transcriptPlaybackEnd = Number.isFinite(end) && end > start ? end / 1000 : null;
          audio.currentTime = start / 1000;
          audio.play().catch(() => toast('当前音频无法播放，请检查音频文件。', true));
        });
      }
      const segmentId = document.createElement('span'); segmentId.textContent = segment.segment_id;
      const role = document.createElement('select');
      role.className = 'interview-role-select';
      role.disabled = locked;
      Object.entries(roleLabels).forEach(([value, label]) => role.add(new Option(label, value)));
      role.value = segment.speaker_role || 'unknown';
      role.dataset.field = 'speaker_role';
      head.append(segmentId, time, role);
      const text = document.createElement('textarea');
      text.rows = Math.max(2, Math.min(6, Math.ceil(String(segment.raw_text || '').length / 62)));
      text.value = segment.raw_text || '';
      text.disabled = locked;
      text.dataset.field = 'raw_text';
      const encounter = document.createElement('div'); encounter.className = 'interview-encounter-row';
      const badge = document.createElement('strong'); badge.className = 'interview-encounter-badge';
      const suggestion = document.createElement('span'); suggestion.className = 'interview-encounter-suggested';
      suggestion.textContent = '模型建议';
      encounter.append(badge, suggestion);
      if (index > 0 && !locked) {
        const choice = document.createElement('label'); choice.className = 'interview-encounter-choice';
        const boundary = document.createElement('input'); boundary.type = 'checkbox';
        boundary.dataset.field = 'encounter_start';
        boundary.checked = segment.encounter_start === true;
        boundary.setAttribute('aria-label', `从片段 ${segment.segment_id} 开始新问诊`);
        choice.append(boundary, document.createTextNode('从本段开始新问诊'));
        encounter.prepend(choice);
      }
      card.append(head, encounter, text);
      segments.append(card);
    });
    transcriptState = { batch, demo: demoId, data, encounterSuggestions: new Set() };
    renderEncounterMarkers(transcriptState);
    updateTranscriptActions();
    renderDemoLists();
  } catch (error) {
    if (!stillCurrent()) return;
    $('transcriptEditorEmpty').textContent = error.message;
    toast(error.message, true);
  }
}

function collectTranscriptSegments() {
  return [...$('transcriptSegments').querySelectorAll('.interview-segment-card')].map((card) => ({
    segment_id: card.dataset.segmentId,
    raw_text: card.querySelector('[data-field="raw_text"]').value,
    speaker_role: card.querySelector('[data-field="speaker_role"]').value,
    encounter_start: card.querySelector('[data-field="encounter_start"]')?.checked === true,
  }));
}

async function saveTranscript(approve) {
  const state = transcriptState;
  if (!isCurrentTranscript(state) || !state.data.transcript_revision || state.data.transcript_status === 'approved'
    || transcriptSaving === state || isJobRunning()) return;
  const { batch, demo, data } = state;
  const segments = collectTranscriptSegments();
  transcriptSaving = state;
  updateTranscriptActions();
  try {
    await api(`/api/interviews/batches/${encodeURIComponent(batch)}/transcripts/${encodeURIComponent(demo)}`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ segments, approve, expected_revision: data.transcript_revision }),
    });
    if (!isCurrentTranscript(state)) return;
    toast(approve ? `${demo} 转写已确认` : `${demo} 校对稿已保存`);
    await loadBatch(batch);
    if (isCurrentTranscript(state)) await loadTranscript(demo);
  } catch (error) {
    if (isCurrentTranscript(state)) toast(error.message, true);
  } finally {
    if (transcriptSaving === state) transcriptSaving = null;
    updateTranscriptActions();
  }
}

function isCurrentRedaction(state) {
  return Boolean(state && state.batch === currentBatch && state.demo === selectedRedactionDemo);
}

function hasRedactionChanges() {
  return [...$('redactionComparison').querySelectorAll('[data-field="deidentified_text"]')]
    .some((textarea) => textarea.value !== textarea.defaultValue);
}

function mayDiscardRedaction() {
  if (!isCurrentRedaction(redactionState)) return true;
  if (redactionSaving === redactionState) return false;
  const dirty = hasRedactionChanges() || (redactionState.revising && $('redactionRevisionReason').value.trim());
  return !dirty || window.confirm('放弃尚未保存的脱敏修订？');
}

function updateRedactionActions() {
  const state = isCurrentRedaction(redactionState) ? redactionState : null;
  const saving = Boolean(state && redactionSaving === state);
  const busy = saving || isJobRunning();
  const approved = state?.data.redaction_status === 'approved';
  const revising = Boolean(state?.revising);
  const editable = Boolean(state && (!approved || revising));
  const canSave = !busy && (!revising || (hasRedactionChanges() && $('redactionRevisionReason').value.trim()));
  const hasSamples = batchState?.batch_id === currentBatch && batchState.redaction_ready > 0;
  $('redactionDemoSelect').disabled = !hasSamples || saving;
  $('loadRedactionBtn').disabled = !hasSamples || saving;
  $('reviseRedactionBtn').hidden = !approved || revising;
  $('reviseRedactionBtn').disabled = busy;
  $('redactionReviewActions').hidden = !editable;
  $('redactionRevisionFields').hidden = !revising;
  $('redactionRevisionReason').disabled = saving;
  $('cancelRedactionRevisionBtn').hidden = !revising;
  $('cancelRedactionRevisionBtn').disabled = saving;
  $('saveRedactionBtn').disabled = !canSave;
  $('approveRedactionBtn').disabled = !canSave;
  $('approveRedactionBtn').textContent = revising ? '保存并重新确认' : '保存并确认此样本脱敏';
  $('backToRedactionActionsBtn').hidden = !editable || state.data.segments.length < 4;
  for (const button of $('redactionComparison').querySelectorAll('.interview-diff-edit-button')) button.disabled = saving;
  for (const textarea of $('redactionComparison').querySelectorAll('textarea')) textarea.readOnly = saving;
}

function resetRedactionComparison(message) {
  redactionLoad += 1;
  redactionState = null;
  $('redactionComparison').replaceChildren();
  $('redactionRevisionReason').value = '';
  $('redactionComparisonEmpty').textContent = message;
  $('redactionComparisonEmpty').hidden = false;
  $('redactionReviewMeta').hidden = true;
  updateRedactionActions();
}

async function loadRedaction() {
  if (!currentBatch || !selectedRedactionDemo) return;
  const batch = currentBatch;
  const demo = selectedRedactionDemo;
  resetRedactionComparison('正在加载脱敏前后对照…');
  const token = redactionLoad;
  const stillCurrent = () => token === redactionLoad && batch === currentBatch && demo === selectedRedactionDemo;
  try {
    const data = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/redaction/${encodeURIComponent(demo)}`);
    if (!stillCurrent()) return;
    redactionState = { batch, demo, data, revising: false };
    renderRedaction();
  } catch (error) {
    if (stillCurrent()) $('redactionComparisonEmpty').textContent = error.message;
  }
}

function renderRedaction() {
  const { data, revising } = redactionState;
  const approved = data.redaction_status === 'approved';
  const locked = approved && !revising;
  const root = $('redactionComparison');
  root.replaceChildren();
  $('redactionRevisionReason').value = '';
  $('redactionComparisonEmpty').hidden = true;
  $('redactionReviewMeta').hidden = false;
  const reviewMeta = `${statusLabel(data.redaction_status)} · ${formatReviewMeta(data.redaction_reviewer, data.redaction_reviewed_at)}`;
  $('redactionReviewMeta').textContent = revising ? `正在修订 · 原记录 ${reviewMeta}` : `当前样本 · ${reviewMeta}`;
  data.segments.forEach((segment) => {
    const card = document.createElement('article');
    card.className = 'interview-comparison-card';
    card.dataset.segmentId = segment.segment_id;
    const head = document.createElement('div');
    head.className = 'interview-comparison-head';
    head.textContent = [segment.segment_id, encounterLabel(segment.encounter_id),
      `${formatTime(segment.start_ms)} – ${formatTime(segment.end_ms)}`, roleLabels[segment.speaker_role] || '不确定',
    ].filter(Boolean).join(' · ');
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
    const revisedLabel = document.createElement('strong');
    revisedLabel.textContent = revising ? '脱敏后（修订中）' : approved ? '脱敏后（已确认）' : '脱敏后候选';
    const revisedToolbar = document.createElement('div'); revisedToolbar.className = 'interview-compare-toolbar';
    const editButton = document.createElement('button');
    editButton.type = 'button';
    editButton.className = 'interview-diff-edit-button';
    editButton.textContent = '修订本段';
    editButton.hidden = locked;
    const textarea = document.createElement('textarea'); textarea.rows = Math.max(2, Math.min(5, Math.ceil(String(segment.deidentified_text || '').length / 70)));
    textarea.defaultValue = segment.deidentified_text || '';
    textarea.disabled = locked; textarea.dataset.field = 'deidentified_text';
    textarea.setAttribute('aria-label', `修订脱敏片段 ${segment.segment_id}`);
    textarea.hidden = true;
    const diffPreview = document.createElement('div'); diffPreview.className = 'interview-diff-preview';
    const diffLabel = document.createElement('small'); diffLabel.textContent = '颜色对照';
    const revisedDiff = document.createElement('div'); revisedDiff.className = 'interview-diff-text';
    diffPreview.append(diffLabel, revisedDiff);
    revisedToolbar.append(revisedLabel, editButton);
    const updateDiff = () => {
      const operations = textDiffOperations(originalText, textarea.value);
      renderDiffText(originalDiff, operations, 'removed');
      renderDiffText(revisedDiff, operations, 'added');
    };
    textarea.addEventListener('input', () => { updateDiff(); updateRedactionActions(); });
    editButton.addEventListener('click', () => {
      const enteringEdit = textarea.hidden;
      textarea.hidden = !enteringEdit;
      diffPreview.hidden = enteringEdit;
      editButton.textContent = enteringEdit ? '预览改动' : '修订本段';
      if (enteringEdit) textarea.focus();
      else updateDiff();
    });
    updateDiff();
    revised.append(revisedToolbar, textarea, diffPreview);
    cols.append(original, revised); card.append(head, cols); root.append(card);
  });
  updateRedactionActions();
}

function setRedactionRevision(revising) {
  if (!isCurrentRedaction(redactionState) || redactionState.data.redaction_status !== 'approved') return;
  if (!revising && !mayDiscardRedaction()) return;
  redactionState.revising = revising;
  renderRedaction();
  $(revising ? 'redactionRevisionReason' : 'reviseRedactionBtn').focus();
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
  const state = redactionState;
  if (!isCurrentRedaction(state) || redactionSaving === state || isJobRunning()) return;
  const { batch, demo, data, revising } = state;
  if (data.redaction_status === 'approved' && !revising) return;
  const revisionReason = $('redactionRevisionReason').value.trim();
  if (revising && (!revisionReason || !hasRedactionChanges())) return;
  const payload = { segments: collectRedactionSegments(), approve, expected_revision: data.redaction_revision,
    revise_approved: revising, revision_reason: revising ? revisionReason : '' };
  redactionSaving = state;
  updateRedactionActions();
  try {
    const result = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/redaction/${encodeURIComponent(demo)}`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(payload),
    });
    if (batch !== currentBatch) return;
    if (result.downstream_invalidated) {
      clearSopPanels();
      if (batchState?.batch_id === batch) {
        batchState.sop_candidate_exists = false;
        batchState.sop_candidate_ready = false;
        batchState.sop_needs_rebuild = false;
        batchState.sop_review_pack_ready = false;
        updateSummary();
      }
    }
    if (state === redactionState) resetRedactionComparison('正在加载已保存的脱敏稿…');
    const status = approve ? `${demo} 脱敏已确认` : `${demo} 修订稿已保存，待复核`;
    toast(result.downstream_invalidated ? `${status}。已归档旧结果，请重新抽取并复核观察，再生成 SOP 草案。` : status);
    await loadBatch(batch);
  } catch (error) {
    if (redactionState === state) toast(error.message, true);
  } finally {
    if (redactionSaving === state) redactionSaving = null;
    updateRedactionActions();
  }
}

function selectSopSubstage(stage) {
  activeSopSubstage = stage;
  $('sopObservationsWorkspace').hidden = stage !== 'observations';
  $('sopNodesWorkspace').hidden = stage !== 'nodes';
  $('sopTopologyWorkspace').hidden = stage !== 'topology';
  [['sopObservationsTab', 'observations'], ['sopNodesTab', 'nodes'], ['sopTopologyTab', 'topology']].forEach(([id, key]) => {
    $(id).classList.toggle('active', key === stage);
    $(id).setAttribute('aria-pressed', String(key === stage));
  });
  if (stage === 'topology') topologyEditor.load();
}

async function loadSopWorkspace() {
  if (!currentBatch) return;
  selectSopSubstage(activeSopSubstage || (sopCandidateExists() ? 'nodes' : 'observations'));
  const tasks = [loadObservations()];
  if (sopCandidateExists() || batchState?.sop_archive_count) tasks.push(loadSop());
  await Promise.all(tasks);
}

async function loadObservations() {
  const batch = currentBatch;
  if (!batch) return;
  const token = ++observationsLoad;
  try {
    const data = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/observations`);
    if (batch !== currentBatch || token !== observationsLoad) return;
    observationsState = data;
    renderObservations();
    updateSummary();
  } catch (error) {
    if (batch !== currentBatch || token !== observationsLoad) return;
    observationsState = null;
    $('observationReviewLayout').hidden = true;
    $('observationsEmpty').hidden = false;
    $('observationsEmpty').textContent = error.message;
    updateSummary();
  }
}

function renderObservations() {
  const data = observationsState;
  if (!data) return;
  const items = data.items || [];
  const summary = data.summary || {};
  const stale = data.stale_reviews ? ' · 来源已变化，请复核待处理项' : '';
  $('observationSummary').textContent = `${summary.total ?? items.length} 条观察 · ${summary.pending || 0} 条待复核 · ${summary.accepted || 0} 条已接受 · ${summary.rejected || 0} 条已排除${summary.unregistered ? ` · ${summary.unregistered} 条概念待归并` : ''}${stale}`;
  $('observationReviewLayout').hidden = !items.length;
  $('observationsEmpty').hidden = Boolean(items.length);
  $('observationsEmpty').textContent = batchState?.redaction_approved === batchState?.file_count
    ? '点击“抽取结构化观察”，生成带证据的观察候选。'
    : '全部样本脱敏确认后，可抽取带原句证据的观察。';
  const root = $('observationList'); root.replaceChildren();
  const filter = $('observationFilter').value;
  const visible = items.filter((item) => {
    const decision = item.review?.decision || 'pending';
    return filter === 'all' || (filter === 'accepted' ? ['approve', 'edit'].includes(decision) : decision === filter);
  });
  const selected = visible.find((item) => item.observation_id === selectedObservationId) || visible[0];
  selectedObservationId = selected?.observation_id || '';
  visible.forEach((item) => {
    const button = document.createElement('button'); button.type = 'button';
    button.className = 'interview-observation-button';
    if (item === selected) {
      button.classList.add('selected');
      button.setAttribute('aria-current', 'true');
    }
    const title = document.createElement('strong'); title.textContent = item.observation || item.question_intent || item.concept_id || '未命名观察';
    const meta = document.createElement('small');
    meta.textContent = [item.demo_id, encounterLabel(item.encounter_id),
      { pending: '待复核', approve: '已接受', edit: '已修订', reject: '已排除' }[item.review?.decision || 'pending'],
    ].filter(Boolean).join(' · ');
    button.append(title, meta);
    button.disabled = observationSaving;
    button.addEventListener('click', () => {
      if (item.observation_id === selectedObservationId) return;
      const previous = root.querySelector('.interview-observation-button.selected');
      previous?.classList.remove('selected');
      previous?.removeAttribute('aria-current');
      button.classList.add('selected');
      button.setAttribute('aria-current', 'true');
      selectedObservationId = item.observation_id;
      renderObservationDetail(item);
    });
    root.append(button);
  });
  renderObservationDetail(selected);
}

function renderObservationDetail(item) {
  const detail = $('observationDetail');
  detail.replaceChildren();
  if (item) detail.append(renderObservationEditor(item));
  else detail.textContent = '当前筛选下没有观察。可切换查看已复核记录。';
  if (observationsState.ready_for_sop && !sopCanStartSimulation()) {
    const next = document.createElement('button'); next.type = 'button'; next.className = 'primary';
    next.textContent = batchState?.sop_needs_rebuild ? '前往生成新版 SOP' : '前往生成 SOP';
    next.addEventListener('click', () => selectSopSubstage('nodes'));
    detail.append(next);
  }
}

function observationSelect(label, choices, value) {
  const wrap = document.createElement('label'); wrap.className = 'interview-sop-field'; wrap.textContent = label;
  const select = document.createElement('select');
  choices.forEach(([key, name]) => select.add(new Option(name, key)));
  const selectedValue = value ?? '';
  if (![...select.options].some((option) => option.value === selectedValue)) select.add(new Option(selectedValue || '未确定', selectedValue));
  select.value = selectedValue; wrap.append(select);
  return { element: wrap, input: select };
}

function renderObservationEditor(item) {
  const form = document.createElement('form'); form.className = 'interview-observation-form';
  const title = document.createElement('h4');
  title.textContent = [item.demo_id, encounterLabel(item.encounter_id), item.kind || '观察',
    item.directness === 'inferred' ? '含模型推断' : '',
  ].filter(Boolean).join(' · ');
  const concepts = observationsState.concepts || [];
  const concept = observationSelect('归并到标准概念', concepts.map((entry) => [entry.concept_id, `${entry.label || entry.concept_id} · ${entry.concept_id}`]), item.concept_id);
  const definition = document.createElement('p'); definition.className = 'interview-inline-note';
  const valueField = document.createElement('div'); valueField.className = 'interview-sop-field';
  const unitField = document.createElement('div'); unitField.className = 'interview-sop-field';
  let valueEditor;
  let unit;
  const updateDefinition = () => {
    const entry = concepts.find((value) => value.concept_id === concept.input.value);
    definition.textContent = entry ? entry.definition || '' : '当前概念尚未注册，请归并到目录中的概念，或排除此观察。';
    const original = item.value ?? null;
    const compatible = !entry || original === null || typeof original === entry.value_type;
    valueEditor = factValueEditor(compatible ? original : null, entry?.value_type);
    valueField.replaceChildren('记录值（可留空）', valueEditor.element);
    unit = observationSelect('单位', [['', '无单位'], ...(entry?.units || []).map((name) => [name, name])], item.unit || '');
    unitField.replaceChildren(unit.element);
  };
  concept.input.addEventListener('change', updateDefinition); updateDefinition();
  const observation = field('观察内容', item.observation || '', 'observation', true);
  const source = observationSelect('信息来源', [
    ['patient_report', '患者自述'], ['caregiver_report', '照护者代述'],
    ['clinician_observation', '医护观察'], ['clinician_statement', '医护陈述'], ['unknown', '来源待确认'],
  ], item.source_type || 'unknown');
  const assertion = observationSelect('事实状态', [['', '未标注 / 保留原话'], ...Object.entries(assertionLabels)], item.assertion_status ?? '');
  const effectiveTime = field('相关时间（保留原话）', item.effective_time || '', 'effective_time');
  const reason = field('复核理由（修订或排除时必填）', item.review?.reason || '', 'reason', true);
  const meta = document.createElement('p'); meta.className = 'interview-inline-note';
  meta.textContent = `审核记录：${formatReviewMeta(item.review?.reviewer, item.review?.reviewed_at)}`;
  if (!item.evidence_valid || !item.source_approved) {
    meta.textContent += ' · 来源证据需核对，当前只能排除。';
  }
  const evidence = document.createElement('div'); evidence.className = 'interview-observation-evidence';
  const evidenceTitle = document.createElement('strong'); evidenceTitle.textContent = '来源证据'; evidence.append(evidenceTitle);
  (item.evidence || []).forEach((entry) => {
    const quote = document.createElement('blockquote'); quote.textContent = `${entry.demo_id} · ${entry.segment_id}\n“${entry.quote}”`; evidence.append(quote);
  });
  const actions = document.createElement('div'); actions.className = 'interview-review-actions';
  [['approve', '接受观察'], ['edit', '保存修订'], ['reject', '排除此观察']].forEach(([decision, label]) => {
    const button = document.createElement('button'); button.type = 'button'; button.textContent = label;
    if (decision !== 'reject' && (!item.evidence_valid || !item.source_approved)) {
      button.disabled = true;
      button.dataset.invalidEvidence = 'true';
    }
    if (decision === 'approve') button.className = 'primary';
    button.addEventListener('click', () => {
      const reasonText = reason.querySelector('textarea').value.trim();
      if (decision === 'reject') { saveObservationReview(item, decision, { reason: reasonText }); return; }
      try {
        saveObservationReview(item, decision, {
          concept_id: concept.input.value,
          observation: observation.querySelector('textarea').value.trim(),
          source_type: source.input.value,
          assertion_status: assertion.input.value || null,
          effective_time: effectiveTime.querySelector('input').value.trim() || null,
          value: ['unknown', 'declined', 'not_applicable'].includes(assertion.input.value) ? null : valueEditor.getValue(),
          unit: unit.input.value || null,
          reason: reasonText,
        });
      } catch (error) { toast(error.message, true); }
    });
    actions.append(button);
  });
  form.addEventListener('submit', (event) => event.preventDefault());
  form.append(title, concept.element, definition, observation, source.element, assertion.element,
    valueField, unitField, effectiveTime, reason, evidence, meta, actions);
  if (observationSaving) form.querySelectorAll('button,input,textarea,select').forEach((el) => { el.disabled = true; });
  return form;
}

async function saveObservationReview(item, decision, fields) {
  if (!currentBatch || !observationsState || observationSaving) return;
  const batch = currentBatch;
  if (['edit', 'reject'].includes(decision) && !fields.reason) { toast('请填写修订或排除的理由。', true); return; }
  const changed = Object.entries(fields).some(([key, value]) => {
    if (key === 'reason') return false;
    const nullable = ['value', 'effective_time', 'unit', 'assertion_status'].includes(key);
    const original = nullable && item[key] === '' ? null : (item[key] ?? (nullable ? null : ''));
    return JSON.stringify(value) !== JSON.stringify(original);
  });
  if (decision === 'approve' && changed) { toast('内容发生修改，请选择“保存修订”并填写理由。', true); return; }
  observationSaving = true;
  $('observationDetail').querySelectorAll('button,input,textarea,select').forEach((el) => { el.disabled = true; });
  $('observationList').querySelectorAll('button').forEach((el) => { el.disabled = true; });
  try {
    const data = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/observations`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ expected_revision: observationsState.revision, source_revision: observationsState.source_revision,
        items: [{ observation_id: item.observation_id, decision, ...(decision === 'edit' ? fields : { reason: fields.reason }) }] }),
    });
    if (batch !== currentBatch) return;
    observationsLoad += 1; observationsState = data;
    renderObservations(); updateSummary(); toast('观察复核已保存');
    if (sopCandidateExists()) await loadBatch(batch);
  } catch (error) { if (batch === currentBatch) toast(error.message, true); }
  finally {
    observationSaving = false;
    if (batch === currentBatch) {
      $('observationDetail').querySelectorAll('button,input,textarea,select').forEach((el) => {
        el.disabled = el.dataset.invalidEvidence === 'true';
      });
      $('observationList').querySelectorAll('button').forEach((el) => { el.disabled = false; });
    }
  }
}

function sopReviewChanges() {
  if (sopState?.batch !== currentBatch) return [];
  return collectSopReviews().filter((node) => JSON.stringify(node) !== sopState.originalNodes.get(node.question_id));
}

function mayDiscardSopReviews() {
  if (savingSopState && savingSopState === sopState) return false;
  return !sopReviewChanges().length || window.confirm('放弃未保存的 SOP 评审修改？');
}

function updateSopReviewActions() {
  const state = sopState?.batch === currentBatch ? sopState : null;
  const data = state?.data;
  if (!data) return;
  const stale = Boolean(data.needs_rebuild || batchState?.sop_needs_rebuild);
  const readOnly = Boolean(data.archive_id || stale || !data.review_pack_ready || !data.review_revision);
  const saving = savingSopState === state;
  const dirtyCount = sopReviewChanges().length;
  const conflict = state.conflict || '';
  const locked = readOnly || saving || isJobRunning();
  $('sopCandidateList').querySelectorAll('input, textarea, select').forEach((el) => { el.disabled = locked; });
  $('sopReviewActions').hidden = readOnly && !dirtyCount;
  $('saveSopReviewsBtn').textContent = saving ? '正在保存…' : dirtyCount ? `保存 ${dirtyCount} 项修改` : '保存修改';
  $('saveSopReviewsBtn').disabled = locked || !dirtyCount || Boolean(conflict);
  $('reloadSopReviewsBtn').disabled = saving;
  $('sopVersionSelect').disabled = saving;
  $('sopReviewConflict').hidden = !conflict;
  $('sopReviewConflict').textContent = conflict;
  const nodeCount = data.candidate?.nodes?.length ?? 0;
  $('sopReviewProgress').textContent = `${data.reviewed_count || 0}/${nodeCount} 已评审${dirtyCount ? ` · ${dirtyCount} 项未保存` : ''}`;
  const reason = data.stale_reason || batchState?.sop_stale_reason;
  if (data.archive_id) {
    const archive = (data.archives || []).find((entry) => entry.archive_id === data.archive_id);
    $('sopDraftNotice').textContent = `当前查看历史草案 ${data.candidate?.version || ''}，节点和评审保持归档时的状态。${archive?.reason ? ` ${archive.reason}` : ''}`;
  } else if (stale) {
    $('sopDraftNotice').textContent = `${reason || '观察来源或结论已变化。'} 生成新版后可开启新模拟。`;
  } else if (data.provenance_status === 'legacy') {
    $('sopDraftNotice').textContent = `历史草案 · ${data.reviewed_count || 0}/${nodeCount} 已评审 · 当时尚未保存完整来源版本。`;
  } else if (data.candidate?.candidate_input_revision) {
    $('sopDraftNotice').textContent = `试审草案 · ${data.reviewed_count || 0}/${nodeCount} 已评审。请核对节点问法、字段与引文，驳回不适合的节点。`;
  } else if (data.candidate) {
    $('sopDraftNotice').textContent = `${data.candidate.version || '草案'} · ${data.reviewed_count || 0}/${nodeCount} 已评审。触发和下一步假设用于评审参考。`;
  } else {
    $('sopDraftNotice').textContent = '当前没有可用草案，可切换查看历史版本。';
  }
}

async function loadSop({ archiveId = sopState?.data.archive_id, force = false } = {}) {
  if (!currentBatch || (!sopCandidateExists() && !batchState?.sop_archive_count)) return;
  if (!force && (sopReviewChanges().length || (sopState && savingSopState === sopState))) return;
  const batch = currentBatch;
  const token = ++sopLoad;
  try {
    const query = archiveId ? `?archive_id=${encodeURIComponent(archiveId)}` : '';
    const data = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/sop${query}`);
    if (batch !== currentBatch || token !== sopLoad) return;
    if (!force && sopReviewChanges().length) return;
    const versionSelect = $('sopVersionSelect');
    const archives = data.archives || [];
    versionSelect.replaceChildren(new Option(sopCandidateExists() ? '当前草案' : '当前无草案', ''));
    archives.forEach((entry) => {
      const date = entry.archived_at ? new Date(entry.archived_at).toLocaleString() : '';
      versionSelect.add(new Option(`历史 · ${entry.version || '草案'}${date ? ` · ${date}` : ''}`, entry.archive_id));
    });
    versionSelect.value = data.archive_id || '';
    $('sopVersionPicker').hidden = !archives.length;
    $('sopEditorEmpty').hidden = Boolean(data.candidate);
    const nodes = data.candidate?.nodes || [];
    const concepts = data.concepts || [];
    renderSopReviewList(nodes, concepts, data.node_modules || []);
    renderKnowledgeNotice(data.candidate?.knowledge_retrieval, data.candidate?.generation);
    renderSopDialogueFlow(data.candidate?.dialogue_flow, concepts);
    renderSopExcludedNodes(data.candidate?.generation?.node_validation?.excluded_nodes || []);
    sopState = { batch, data, originalNodes: new Map(collectSopReviews().map((node) => [node.question_id, JSON.stringify(node)])) };
    if (!data.archive_id && typeof data.needs_rebuild === 'boolean') {
      batchState.sop_needs_rebuild = data.needs_rebuild;
      batchState.sop_stale_reason = data.stale_reason;
      if (data.needs_rebuild || !data.candidate) batchState.sop_candidate_ready = false;
    }
    updateSummary();
  } catch (error) {
    if (batch === currentBatch && token === sopLoad) toast(error.message, true);
  }
}

function filterSopModules() {
  const moduleId = $('sopModuleSelect').value;
  for (const section of $('sopCandidateList').children) {
    section.hidden = Boolean(moduleId && section.dataset.moduleId !== moduleId);
  }
}

function renderSopReviewList(nodes, concepts, modules) {
  const root = $('sopCandidateList');
  const select = $('sopModuleSelect');
  const previous = select.value;
  const byId = new Map(nodes.map((node) => [node.question_id ?? null, node]));
  const groups = byId.size === nodes.length ? modules : [];
  root.replaceChildren();
  select.replaceChildren(new Option('全部模块', ''), ...groups.map(({ module_id, label }) => new Option(label, module_id)));
  $('sopModulePicker').hidden = groups.length < 2;
  select.value = groups.length > 1 && groups.some(({ module_id }) => module_id === previous) ? previous : '';
  if (!groups.length) {
    nodes.forEach((node, index) => root.append(renderSopNode(node, concepts, index + 1, nodes.length)));
    return;
  }
  let position = 0;
  for (const { module_id, label, question_ids } of groups) {
    const section = document.createElement('section');
    section.dataset.moduleId = module_id;
    const heading = document.createElement('h4');
    heading.className = 'interview-sop-module-title';
    heading.textContent = `${label} · ${question_ids.length} 项`;
    const cards = document.createElement('div');
    cards.className = 'interview-sop-list';
    for (const questionId of question_ids) {
      cards.append(renderSopNode(byId.get(questionId), concepts, ++position, nodes.length));
    }
    section.append(heading, cards);
    root.append(section);
  }
  filterSopModules();
}

function sopConceptPicker(selected, catalog) {
  const picker = document.createElement('details'); picker.className = 'interview-sop-concepts';
  const label = document.createElement('summary');
  const list = document.createElement('div'); list.className = 'interview-sop-concept-list';
  const definitions = new Map(catalog.map((concept) => [concept.concept_id, concept]));
  const selectedIds = new Set(selected);
  const updateLabel = () => {
    const labels = [...list.querySelectorAll('input:checked')].map((el) => definitions.get(el.value)?.label || el.value);
    label.textContent = labels.length ? `采集字段（${labels.length}） · ${labels.join('、')}` : '选择采集字段';
  };
  for (const id of new Set([...selectedIds, ...definitions.keys()])) {
    const entry = definitions.get(id);
    const option = document.createElement('label');
    const input = document.createElement('input'); input.type = 'checkbox'; input.value = id;
    input.dataset.field = 'concept_ids'; input.checked = selectedIds.has(id);
    option.append(input, document.createTextNode(entry?.label || `${id}（旧字段）`));
    option.title = entry?.definition || '可保留此旧字段，或改用已登记字段。';
    list.append(option);
  }
  picker.append(label, list);
  list.addEventListener('change', updateLabel);
  updateLabel();
  return picker;
}

function renderSopNode(node, concepts, position, total) {
  const card = document.createElement('article');
  card.className = 'interview-sop-card';
  card.dataset.questionId = node.question_id;
  const head = document.createElement('div'); head.className = 'interview-sop-head';
  const title = document.createElement('div');
  const kicker = document.createElement('span');
  kicker.textContent = `第 ${position}/${total} 项 · 节点 ${node.question_id} · ${node.answer_type || '答案类型待确认'}`;
  const h = document.createElement('h5'); h.textContent = node.question_intent || node.question_id;
  title.append(kicker, h);
  const decision = document.createElement('select'); decision.dataset.field = 'decision';
  [['','待评审'],['approve','批准'],['edit','修改'],['reject','驳回']].forEach(([v,l])=>decision.add(new Option(l,v)));
  decision.value = node.review?.decision || '';
  head.append(title, decision);
  const grid = document.createElement('div'); grid.className = 'interview-sop-fields';
  grid.append(
    field('问题意图', node.question_intent || '', 'question_intent'),
    field('候选问法', node.candidate_question || '', 'candidate_question', true),
    sopConceptPicker(Array.isArray(node.concept_ids) ? node.concept_ids : [], concepts),
    field('触发假设', node.trigger_hypothesis || '', 'trigger_hypothesis', true),
    field('下一步假设', node.next_step_hypothesis || '', 'next_step_hypothesis', true),
  );
  const reason = document.createElement('label'); reason.className='interview-sop-reason'; reason.textContent='评审依据 / 修改原因';
  const reasonInput=document.createElement('textarea'); reasonInput.rows=2; reasonInput.value=node.review?.reason || ''; reasonInput.dataset.field='reason'; reason.append(reasonInput);
  const audit=document.createElement('p'); audit.className='interview-inline-note';
  audit.textContent=`审核记录：${formatReviewMeta(node.review?.reviewer, node.review?.reviewed_at)}`;
  const evidence=document.createElement('details'); evidence.className='interview-sop-evidence';
  const refs = node.evidence || [];
  const weakCount = refs.filter((ref) => ref.support_status === 'needs_review').length;
  const summary=document.createElement('summary');
  summary.textContent=`查看证据（${refs.length} 条${weakCount ? ` · ${weakCount} 条待核对` : ''}）`;
  evidence.append(summary);
  const speech = { question: '实际提问', answer: '回答', clinician_observation: '医护所见', plan: '明确安排', unknown: '发言类型待核对' };
  const roles = { clinician: '医护', patient: '患者', caregiver: '照护者', unknown: '说话人待核对' };
  const times = { past: '既往', current: '本次', planned: '计划' };
  refs.forEach((item)=>{
    const p=document.createElement('p');
    const location = [item.demo_id, encounterLabel(item.encounter_id), item.segment_id].filter(Boolean).join(' · ');
    const context = [speech[item.evidence_kind], roles[item.speaker_role], times[item.temporal_status],
      item.support_status === 'needs_review' && '来源或语义待核对'].filter(Boolean).join(' · ');
    p.textContent=[location, context, `“${item.quote}”`].filter(Boolean).join('\n'); evidence.append(p);
  });
  card.append(head,grid,reason,audit,evidence);
  if (node.knowledge_evidence?.length) {
    const sources = document.createElement('details');
    sources.className = 'interview-sop-evidence';
    const header = document.createElement('summary');
    header.textContent = `专业知识引用（${node.knowledge_evidence.length} 条）`;
    sources.append(header);
    node.knowledge_evidence.forEach((item) => {
      const entry = document.createElement('p');
      const reference = [item.title, item.source_version && `版本 ${item.source_version}`, item.locator, item.chunk_id]
        .filter(Boolean).join(' · ');
      entry.textContent = [reference, item.quote && `“${item.quote}”`].filter(Boolean).join('\n');
      if (item.source_url) {
        try {
          const url = new URL(item.source_url);
          if (['http:', 'https:'].includes(url.protocol) && !url.username && !url.password) {
            const link = document.createElement('a');
            link.href = url.href;
            link.target = '_blank';
            link.rel = 'noopener noreferrer';
            link.textContent = '查看原始出处';
            entry.append(' ', link);
          }
        } catch {
          // A legacy source with an invalid URL still has a readable excerpt.
        }
      }
      sources.append(entry);
    });
    card.append(sources);
  }
  return card;
}

function renderKnowledgeNotice(retrieval, generation) {
  const notice = $('sopKnowledgeNotice');
  const details = [];
  if (generation?.model) details.push(`生成模型 ${generation.model}`);
  const validation = generation?.node_validation;
  if (validation) {
    details.push(`模型返回 ${validation.returned_count} 项 · 校验排除 ${validation.excluded_nodes.length} 项`);
  }
  const coverage = generation?.transcript_coverage;
  if (coverage) {
    details.push(`研读 ${coverage.covered_recording_count}/${coverage.recording_count} 份录音的脱敏文本`,
      `${coverage.encounter_count} 次问诊 · ${coverage.segment_count} 段文本`,
      `${generation.candidate_observation_count} 条可用观察 · ${generation.prompt_observation_count} 条归并输入线索`);
  } else if (Number.isInteger(generation?.source_encounter_count)) {
    details.push(`抽样来源 ${generation.source_encounter_count} 次问诊`);
  }
  if (!coverage && Number.isInteger(generation?.candidate_observation_count)) {
    details.push(`本次输入 ${generation.prompt_observation_count}/${generation.candidate_observation_count} 条可用观察`);
  } else if (!coverage && Number.isInteger(generation?.prompt_observation_count) && generation.prompt_observation_count < generation.reviewed_observation_count) {
    details.push(`本次输入 ${generation.prompt_observation_count}/${generation.reviewed_observation_count} 条已纳入观察`);
  }
  const evidenceCoverage = generation?.evidence_coverage;
  if (evidenceCoverage) {
    details.push(`归并输入来自 ${evidenceCoverage.input_recording_count} 份录音`,
      `节点引文 ${evidenceCoverage.citation_count} 条 · 来自 ${evidenceCoverage.cited_recording_count} 份录音`);
    if (evidenceCoverage.needs_review_count) details.push(`${evidenceCoverage.needs_review_count} 条引文待核对`);
  }
  const retrievedCount = retrieval?.retrieved_chunk_ids?.length || 0;
  const labels = {
    retrieved: Number.isInteger(retrieval?.cited_chunk_count)
      ? `RAG 检索 ${retrievedCount} 条，节点引用 ${retrieval.cited_chunk_count} 条`
      : `检索了 ${retrievedCount} 条专业知识片段，逐条引用请查看节点证据`,
    no_matches: Number.isInteger(retrieval?.approved_chunk_count)
      ? `RAG 已审核 ${retrieval.approved_chunk_count} 条，本批主题未匹配`
      : '本次生成未检索到匹配的专业知识片段',
    not_configured: 'RAG 可检索 0 条（暂无已审核片段）',
  };
  if (retrieval) details.push(labels[retrieval.status] || '专业知识检索结果已记录');
  if (retrieval?.revision) details.push(`知识库修订 ${String(retrieval.revision).slice(0, 12)}`);
  notice.textContent = details.join(' · ');
  notice.hidden = !details.length;
}

function renderSopDialogueFlow(flow, concepts = []) {
  const panel = $('sopDialogueFlow');
  const body = $('sopDialogueFlowBody');
  body.replaceChildren();
  panel.hidden = !flow;
  panel.open = false;
  if (!flow) return;
  const labels = new Map(concepts.map((concept) => [concept.concept_id, concept.label]));
  const label = (id) => labels.get(id) || id;
  const add = (parent, content, tag = 'p') => {
    const element = document.createElement(tag);
    element.textContent = content;
    parent.append(element);
    return element;
  };
  add(body, `可追踪 ${flow.traced_recording_count}/${flow.recording_count} 份录音 · ${flow.traced_encounter_count}/${flow.encounter_count} 次问诊 · ${flow.paired_answer_count} 轮对齐问答 · ${flow.unmapped_question_count} 个提问待归并`);
  if (!flow.question_count) {
    add(body, '还缺少可定位到医护提问的引文。可从观察复核核对提问角色、采集字段和片段。');
    return;
  }
  flow.paths.slice(0, 3).forEach((path, index) => {
    add(body, `${index ? '其他实录路径' : '主要实录路径'} · ${path.concept_ids.map(label).join(' → ')} · ${path.encounters} 次问诊呈现此路径`);
  });
  const replay = flow.next_question_replay;
  if (replay?.evaluated) {
    add(body, `留一录音验证 · 仅看提问命中 ${replay.question_hits}/${replay.evaluated} · 加入回答命中 ${replay.answer_hits}/${replay.evaluated}`);
  }
  const describe = (row) => {
    const choices = row.next_questions.filter((item) => item.encounters).map((item) =>
      `${label(item.concept_id)} ${item.encounters}/${row.observed_next}`);
    const unobserved = row.encounters - row.observed_next;
    return [...choices, ...(unobserved ? [`${unobserved} 次后续未对齐`] : [])].join(' · ');
  };
  for (const question of flow.question_transitions) {
    const section = document.createElement('details');
    section.className = 'interview-sop-evidence';
    add(section, `${label(question.concept_id)} · ${question.encounters} 次提问`, 'summary');
    add(section, `下一问 · ${describe(question)}`);
    const later = flow.precedence.filter((row) => row.before === question.concept_id).slice(0, 3);
    if (later.length) {
      add(section, `常见先后 · ${later.map((row) => `先于${label(row.after)} ${row.encounters}/${row.cooccurrences}`).join(' · ')}`);
    }
    for (const row of flow.answer_transitions.filter((entry) => entry.concept_id === question.concept_id)) {
      const evidence = document.createElement('details');
      evidence.className = 'interview-sop-evidence';
      const assertion = assertionLabels[row.answer] || '有冲突';
      add(evidence, `${assertion} · ${describe(row)}`, 'summary');
      for (const item of row.next_questions.filter((entry) => entry.example)) {
        const example = item.example;
        add(evidence, `${label(item.concept_id)} · ${example.demo_id} · ${example.encounter_id}\n${example.segments.map((ref) => `${ref.segment_id} · “${ref.quote}”`).join('\n')}`);
      }
      section.append(evidence);
    }
    for (const row of flow.history_contrasts.filter((entry) => entry.concept_id === question.concept_id)) {
      const assertion = assertionLabels[row.answer] || '有冲突';
      add(section, `同样回答「${assertion}」时，前面已确认「${label(row.earlier_concept_id)}」的去向 · ${describe(row.earlier_explicit)}\n此前无明确记录的去向 · ${describe(row.earlier_unconfirmed)}`);
    }
    body.append(section);
  }
}

function renderSopExcludedNodes(excluded) {
  const details = $('sopExcludedNodes');
  details.hidden = !excluded.length;
  details.open = false;
  details.querySelector('ul').replaceChildren(...excluded.map((entry) => {
    const item = document.createElement('li');
    const id = entry.question_id ? `（${entry.question_id}）` : '';
    item.textContent = `模型返回第 ${entry.position} 项${id} · ${entry.reason}`;
    return item;
  }));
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
      concept_ids: [...card.querySelectorAll('[data-field="concept_ids"]:checked')].map((input) => input.value),
      trigger_hypothesis: value('trigger_hypothesis'),
      next_step_hypothesis: value('next_step_hypothesis'),
      reason: value('reason'),
    };
  });
}

async function saveSopReviews() {
  const state = sopState;
  if (state?.batch !== currentBatch || state.data.archive_id || state.data.needs_rebuild || state.conflict || savingSopState) return;
  const nodes = sopReviewChanges();
  if (!nodes.length || !state.data.review_revision) return;
  savingSopState = state;
  updateSopReviewActions();
  try {
    const result = await api(`/api/interviews/batches/${encodeURIComponent(state.batch)}/sop/reviews`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ nodes, expected_revision: state.data.review_revision }),
    });
    if (sopState !== state || state.batch !== currentBatch) return;
    for (const node of nodes) state.originalNodes.set(node.question_id, JSON.stringify(node));
    state.data.review_revision = result.review_revision;
    state.data.reviewed_count = result.reviewed_count;
    toast(`已保存 ${nodes.length} 项 SOP 评审`);
    await loadSop({ archiveId: null, force: true });
    await topologyEditor.load();
  } catch (error) {
    if (sopState === state && state.batch === currentBatch) {
      if (error.status === 409) state.conflict = `${error.message} 本页未保存修改仍保留。`;
      toast(error.message, true);
    }
  } finally {
    if (savingSopState === state) savingSopState = null;
    updateSopReviewActions();
  }
}

function simulationKey(batch = currentBatch, session = selectedSimulationId) {
  return `${batch}/${session}`;
}

function simulationIsCurrent(batch, session) {
  return batch === currentBatch && session === selectedSimulationId;
}

function requestId() {
  return globalThis.crypto?.randomUUID?.().replaceAll('-', '')
    || `${Date.now().toString(16)}${Math.random().toString(16).slice(2)}`;
}

function simulationModeLabel(state) {
  if (state.routing_mode === 'topology') return '拓扑分支';
  if (state.routing_mode === 'wound_status_trial') return '伤口现状试跑';
  return '顺序问诊';
}

async function loadSimulations(prefer = selectedSimulationId) {
  if (!currentBatch) return;
  const batch = currentBatch;
  const token = ++simulationListLoad;
  try {
    const { sessions = [] } = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/simulations`);
    if (currentBatch !== batch || token !== simulationListLoad) return;
    const select = $('simulationSessionSelect');
    select.replaceChildren();
    if (!sessions.length) {
      select.add(new Option('暂无模拟会话', ''));
      select.disabled = true;
      selectedSimulationId = '';
      simulationState = null;
      $('simulationWorkspace').hidden = true;
      $('simulationEmpty').hidden = false;
      $('simulationEmpty').textContent = batchState?.sop_needs_rebuild
        ? '观察来源或结论已变化。生成新版 SOP 后可开启新模拟。'
        : sopCanStartSimulation()
          ? '尚无模拟会话。完成拓扑评审后，可按当前版本回放完整流程。'
          : '生成 SOP 候选后，可以在这里开始一段隔离的问诊模拟。';
      return;
    }
    sessions.forEach((session) => {
      const progress = session.routing_mode === 'topology'
        ? `已访问 ${session.progress?.visited_nodes || 0} 题`
        : `${session.progress?.completed_nodes || 0}/${session.progress?.total_nodes || 0}`;
      const date = session.created_at ? new Date(session.created_at).toLocaleString() : '时间未知';
      select.add(new Option(`${date} · ${simulationModeLabel(session)} · ${session.protocol_version} · ${progress} · ${session.status === 'completed' ? '已完成' : '进行中'}`, session.session_id));
    });
    select.disabled = false;
    selectedSimulationId = sessions.some((item) => item.session_id === prefer) ? prefer : sessions[0].session_id;
    select.value = selectedSimulationId;
    $('refreshSimulationsBtn').disabled = false;
    await loadSimulation(selectedSimulationId);
  } catch (error) {
    if (currentBatch === batch && token === simulationListLoad) toast(error.message, true);
  }
}

async function loadSimulation(sessionId) {
  if (!currentBatch || !sessionId) return;
  const batch = currentBatch;
  if (simulationState?.session_id !== sessionId) {
    simulationState = null;
    $('simulationWorkspace').hidden = true;
    $('simulationEmpty').hidden = false;
    $('simulationEmpty').textContent = '正在加载模拟会话…';
  }
  selectedSimulationId = sessionId;
  const token = ++simulationSessionLoad;
  try {
    const state = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/simulations/${encodeURIComponent(sessionId)}`);
    if (!simulationIsCurrent(batch, sessionId) || token !== simulationSessionLoad) return;
    const local = simulationRequests.get(simulationKey(batch, sessionId));
    if (local && !state.pending_request && Number(state.session_revision || 0) > Number(local.expected_revision || 0)) {
      simulationRequests.delete(simulationKey(batch, sessionId));
    }
    simulationState = state;
    renderSimulation(state);
  } catch (error) {
    if (simulationIsCurrent(batch, sessionId) && token === simulationSessionLoad) toast(error.message, true);
  }
}

function renderSimulationControls(state) {
  const busy = simulationMutations.has(simulationKey());
  const pending = state.pending_request || simulationRequests.get(simulationKey());
  const completed = state.status !== 'in_progress';
  $('simulationComposer').hidden = completed && !pending;
  const notice = $('simulationPendingNotice');
  notice.hidden = !pending;
  if (pending) {
    notice.replaceChildren();
    const text = document.createElement('strong');
    text.textContent = busy ? '正在整理已保存的回答…' : '这条回答尚未处理完成，可以重试原回答。';
    notice.append(text);
    if (pending.error) {
      const error = document.createElement('p');
      error.textContent = pending.error;
      notice.append(error);
    }
    $('simulationAnswer').value = pending.message || '';
  }
  $('simulationAnswer').readOnly = busy || Boolean(pending);
  $('submitSimulationTurnBtn').hidden = Boolean(pending);
  $('submitSimulationTurnBtn').disabled = busy || completed;
  $('submitSimulationTurnBtn').textContent = busy ? '模型整理中…' : '提交回答';
  $('retrySimulationTurnBtn').hidden = !pending;
  $('retrySimulationTurnBtn').disabled = busy || completed;
  $('retrySimulationTurnBtn').textContent = busy ? '模型整理中…' : '重试原回答';
  updateSimulationStart();
  $('refreshSimulationsBtn').disabled = busy || !currentBatch;
  $('simulationFactList').querySelectorAll('button, input, select, textarea').forEach((el) => { el.disabled = busy || el.dataset.locked === 'true'; });
}

function renderSimulation(state) {
  $('simulationEmpty').hidden = true;
  $('simulationWorkspace').hidden = false;
  const completed = state.status !== 'in_progress';
  const branched = state.routing_mode === 'topology';
  const modeLabel = simulationModeLabel(state);
  const pendingFacts = (state.facts || []).filter((fact) => !fact.review_status || fact.review_status === 'pending_clinician_review').length;
  $('simulationStageBadge').textContent = completed ? `${modeLabel}完成 · ${pendingFacts} 条待复核` : `${modeLabel}进行中`;
  $('simulationStageBadge').className = `status-chip ${completed && !pendingFacts ? 'ready' : 'progress'}`;
  const topologyRevision = state.topology_revision ? ` · 拓扑修订 ${String(state.topology_revision).slice(0, 12)}` : '';
  $('simulationMeta').textContent = `${modeLabel} · SOP ${state.protocol_id} · ${state.protocol_version} · 修订 ${String(state.protocol_revision || '').slice(0, 12)}${topologyRevision} · 事实结构 ${state.fact_schema_id} ${state.fact_schema_version} · 模型 ${state.extractor_model}`;
  const progress = state.progress || {};
  const totalConcepts = progress.total_concepts ?? (state.concept_states || []).length;
  $('simulationProgress').innerHTML = [
    ...(branched
      ? [['已访问 / 全图节点', `${progress.visited_nodes || 0} / ${progress.total_nodes || 0}`]]
      : [['问题已处理', `${progress.completed_nodes || 0} / ${progress.total_nodes || 0}${progress.reused_nodes ? ` · 复用 ${progress.reused_nodes}` : ''}`]]),
    ['字段已处理', totalConcepts ? `${progress.processed_concepts || 0} / ${totalConcepts}` : '暂无映射字段'],
    ['已有明确值', String(progress.known_concepts || 0)],
    ['待补 / 有冲突', `${progress.missing_concepts || 0} / ${progress.conflicting_concepts || 0}`],
  ].map(([label, value]) => `<div><span>${escapeHtml(label)}</span><strong>${escapeHtml(value)}</strong></div>`).join('');
  const transcript = $('simulationTranscript');
  transcript.replaceChildren();
  (state.turns || []).forEach((turn) => {
    const article = document.createElement('article');
    article.className = `interview-chat-message ${turn.role === 'patient' ? 'patient' : 'assistant'}`;
    article.id = `simulation-turn-${turn.turn_id}`;
    const label = document.createElement('strong');
    label.textContent = turn.role === 'patient' ? '模拟患者' : '问诊系统';
    const body = document.createElement('p'); body.textContent = turn.text || '';
    const meta = document.createElement('small');
    const responseClass = turn.response_class_label ? ` · 模型识别：${turn.response_class_label}` : '';
    const processing = turn.processing_status === 'failed' ? ' · 处理失败，原回答已保留' : '';
    const labels = { clarification: '澄清', sop_followup: '按已知信息补问', simulated_answer: '模拟回答' };
    meta.textContent = turn.question_id
      ? `${turn.question_id} · ${labels[turn.kind] || 'SOP 问题'}${responseClass}${processing}`
      : (turn.kind === 'completion' ? '流程结束' : '系统信息');
    article.append(label, body, meta);
    transcript.append(article);
  });
  transcript.scrollTop = transcript.scrollHeight;
  renderSimulationRouting(state);
  renderConceptStates(state);
  renderSimulationFacts(state);
  renderFactReviewHistory(state);
  renderSimulationControls(state);
}

function renderSimulationRouting(state) {
  const history = $('simulationRoutingHistory');
  history.replaceChildren();
  const fields = { state: '采集状态', assertion_status: '明确断言', value: '字段值' };
  const labels = new Map((state.concept_states || []).map((item) => [item.concept_id, item.label]));
  const facts = new Map((state.facts || []).map((fact) => [fact.fact_id, fact]));
  for (const outcome of state.node_outcomes || []) {
    if (outcome.reason === 'reused_answer') {
      const item = document.createElement('li');
      const source = facts.get(outcome.fact_ids?.[0]);
      const quote = source?.original_quote ? ` · “${source.original_quote}”` : '';
      const label = labels.get(outcome.concept_id) || outcome.concept_id;
      item.textContent = `${outcome.question_id} 已复用 ${outcome.source_question_id} 的回答 · ${label}${quote}`;
      history.append(item);
      continue;
    }
    const step = outcome.transition;
    if (!step) continue;
    const rule = step.field === 'default' ? '兜底'
      : [labels.get(step.concept_id) || step.concept_id, fields[step.field], `优先级 ${step.priority}`].filter(Boolean).join(' · ');
    const item = document.createElement('li');
    item.textContent = `${outcome.question_id || step.from_node_id} → ${step.to_node_id || '结束模拟'}（${rule}）`;
    history.append(item);
  }
  history.hidden = !history.childElementCount;
}

function renderConceptStates(state) {
  const root = $('simulationConceptStates'); root.replaceChildren();
  if (!(state.concept_states || []).length) {
    const empty = document.createElement('p'); empty.className = 'interview-inline-note';
    empty.textContent = '此会话尚无字段状态，可在下方查看已有事实。'; root.append(empty); return;
  }
  const summary = document.createElement('details');
  summary.open = true;
  const title = document.createElement('summary'); title.textContent = `字段采集状态（${state.concept_states.length}）`;
  const list = document.createElement('div'); list.className = 'interview-concept-list';
  const incomplete = new Set((state.node_outcomes || []).filter((item) => item.reason === 'clarification_limit').flatMap((item) => item.missing_concept_ids || []));
  state.concept_states.forEach((item) => {
    const row = document.createElement('div'); row.className = `interview-concept-row state-${item.state || 'missing'}`;
    const label = document.createElement('span'); label.textContent = item.label || item.concept_id;
    label.title = item.concept_id;
    const status = document.createElement('b'); status.textContent = conceptStateLabels[item.state] || item.state || '待补充';
    if (item.state === 'missing' && incomplete.has(item.concept_id)) {
      status.textContent = '待补 · 澄清已达上限';
      row.title = '两轮澄清后仍未采集到此字段，需要医护复核或在后续版本完善问法。';
    }
    row.append(label, status); list.append(row);
  });
  summary.append(title, list); root.append(summary);
}

function renderSimulationFacts(state) {
  const root = $('simulationFactList'); root.replaceChildren();
  const filter = $('simulationFactFilter').value;
  const facts = (state.facts || []).filter((fact) => {
    const status = fact.review_status || 'pending_clinician_review';
    if (filter === 'active') return !['rejected', 'superseded'].includes(status);
    if (filter === 'history') return ['rejected', 'superseded'].includes(status);
    return filter === 'all' || status === filter;
  });
  if (!facts.length) {
    const empty = document.createElement('p'); empty.className = 'interview-empty';
    empty.textContent = (state.facts || []).length ? '当前筛选下没有事实。' : '回答后生成的事实会显示在这里。';
    root.append(empty);
  }
  facts.forEach((fact) => root.append(renderSimulationFact(fact, state)));
}

function displayFactValue(value) {
  if (value === null || value === undefined) return '未提供';
  if (typeof value === 'boolean') return value ? '是' : '否';
  return typeof value === 'object' ? JSON.stringify(value) : String(value);
}

function renderSimulationFact(fact, state) {
  const card = document.createElement('article');
  const reviewStatus = fact.review_status || 'pending_clinician_review';
  card.className = `interview-fact-card review-${reviewStatus}`;
  const head = document.createElement('div'); head.className = 'interview-fact-head';
  const concept = document.createElement('strong'); concept.textContent = fact.concept_label || fact.concept_id || '未命名字段';
  const badge = document.createElement('span'); badge.textContent = factReviewLabels[reviewStatus] || reviewStatus;
  head.append(concept, badge);
  const value = document.createElement('p'); value.textContent = `记录：${displayFactValue(fact.value)} · ${assertionLabels[fact.collection_status || fact.assertion_status] || '不确定'}`;
  const quote = document.createElement('blockquote');
  const evidence = fact.evidence?.length ? fact.evidence : [{ source_turn_id: fact.source_turn_id, quote: fact.original_quote }];
  evidence.forEach((item) => {
    const text = document.createElement('p'); text.textContent = `“${item.quote || ''}”`;
    quote.append(text);
    if (item.source_turn_id) {
      const source = document.createElement('button'); source.type = 'button'; source.className = 'interview-evidence-link';
      source.textContent = `定位回答 ${String(item.source_turn_id).slice(0, 8)}`;
      source.addEventListener('click', () => {
        const turn = document.getElementById(`simulation-turn-${item.source_turn_id}`);
        turn?.scrollIntoView({ behavior: 'smooth', block: 'nearest' });
        turn?.classList.add('evidence-highlight');
        window.setTimeout(() => turn?.classList.remove('evidence-highlight'), 1800);
      });
      quote.append(source);
    }
  });
  const source = document.createElement('small');
  source.textContent = fact.reviewer ? `模拟记录 · ${formatReviewMeta(fact.reviewer, fact.reviewed_at)}` : '模拟记录 · 待医护复核';
  card.append(head, value, quote, source);
  if (!['superseded', 'rejected'].includes(reviewStatus)) {
    const actions = document.createElement('div'); actions.className = 'interview-fact-actions';
    const approve = document.createElement('button'); approve.type = 'button'; approve.textContent = '接受';
    approve.disabled = reviewStatus === 'approved';
    approve.dataset.locked = String(reviewStatus === 'approved');
    approve.addEventListener('click', () => reviewSimulationFact(fact, 'approve', {}));
    const revise = document.createElement('button'); revise.type = 'button'; revise.textContent = '修订 / 驳回';
    const form = renderFactReviewForm(fact, state);
    revise.addEventListener('click', () => {
      form.hidden = !form.hidden;
      revise.textContent = form.hidden ? '修订 / 驳回' : '收起修订';
    });
    actions.append(approve, revise); card.append(actions, form);
  }
  return card;
}

function factValueEditor(value, valueType = null) {
  const wrap = document.createElement('div'); wrap.className = 'interview-fact-value-fields';
  if (value !== null && typeof value === 'object') {
    const editors = Object.entries(value).map(([key, child]) => {
      const label = document.createElement('div'); label.className = 'interview-fact-value-group';
      const names = { value: '数值', unit: '单位', text: '内容', normalized_value: '规范值', raw_value: '原始值', start: '起始', end: '结束' };
      const text = document.createElement('span'); text.textContent = Array.isArray(value) ? `第 ${Number(key) + 1} 项` : (names[key] || key);
      const editor = factValueEditor(child); label.append(text, editor.element); wrap.append(label);
      return [key, editor];
    });
    return { element: wrap, getValue: () => Array.isArray(value) ? editors.map(([, editor]) => editor.getValue()) : Object.fromEntries(editors.map(([key, editor]) => [key, editor.getValue()])) };
  }
  let input;
  const booleanValue = typeof value === 'boolean' || (value === null && valueType === 'boolean');
  const numericValue = typeof value === 'number' || (value === null && valueType === 'number');
  if (booleanValue) {
    input = document.createElement('select');
    if (value === null) input.add(new Option('未提供', ''));
    input.add(new Option('是', 'true')); input.add(new Option('否', 'false')); input.value = value === null ? '' : String(value);
  } else {
    input = document.createElement('input'); input.type = numericValue ? 'number' : 'text';
    if (input.type === 'number') input.step = 'any';
    input.value = value ?? ''; input.maxLength = 2000;
  }
  input.setAttribute('aria-label', '事实记录值'); wrap.append(input);
  return { element: wrap, getValue: () => {
    if (booleanValue) return input.value === '' ? null : input.value === 'true';
    if (numericValue) {
      if (!input.value.trim()) return null;
      if (!Number.isFinite(Number(input.value))) throw new Error('请填写有效数值。');
      return Number(input.value);
    }
    return value === null && !input.value.trim() ? null : input.value;
  } };
}

function renderFactReviewForm(fact, state) {
  const form = document.createElement('form'); form.className = 'interview-fact-review-form'; form.hidden = true;
  const valueLabel = document.createElement('div'); valueLabel.className = 'interview-fact-value-group'; valueLabel.textContent = '修订后的记录值';
  const definition = (state.concept_states || []).find((entry) => entry.concept_id === fact.concept_id);
  const editor = factValueEditor(fact.value ?? null, definition?.value_type); valueLabel.append(editor.element);
  const assertionLabel = document.createElement('label'); assertionLabel.textContent = '字段状态';
  const assertion = document.createElement('select');
  const allowedStates = definition?.allowed_states || Object.keys(assertionLabels);
  Object.entries(assertionLabels).forEach(([key, label]) => {
    if (allowedStates.includes(key)) assertion.add(new Option(label, key));
  });
  assertion.value = fact.collection_status || fact.assertion_status || 'uncertain'; assertionLabel.append(assertion);
  const reasonLabel = document.createElement('label'); reasonLabel.textContent = '修订 / 驳回原因';
  const reason = document.createElement('textarea'); reason.rows = 2; reason.maxLength = 2000;
  reason.placeholder = '例如：否定识别错误、遗漏时间、字段映射不正确。'; reasonLabel.append(reason);
  const actions = document.createElement('div'); actions.className = 'interview-fact-actions';
  const edit = document.createElement('button'); edit.type = 'submit'; edit.className = 'primary'; edit.textContent = '保存修订';
  const reject = document.createElement('button'); reject.type = 'button'; reject.textContent = '驳回此事实';
  form.addEventListener('submit', (event) => {
    event.preventDefault();
    if (!reason.value.trim()) { toast('请填写修订原因。', true); reason.focus(); return; }
    try { reviewSimulationFact(fact, 'edit', {
      value: ['unknown', 'declined', 'not_applicable'].includes(assertion.value) ? null : editor.getValue(),
      assertion_status: assertion.value, reason: reason.value.trim(),
    }); }
    catch (error) { toast(error.message, true); }
  });
  reject.addEventListener('click', () => {
    if (!reason.value.trim()) { toast('请填写驳回原因。', true); reason.focus(); return; }
    reviewSimulationFact(fact, 'reject', { reason: reason.value.trim() });
  });
  actions.append(edit, reject); form.append(valueLabel, assertionLabel, reasonLabel, actions);
  return form;
}

function renderFactReviewHistory(state) {
  const root = $('simulationReviewHistory'); root.replaceChildren();
  const history = state.fact_reviews || [];
  $('simulationReviewHistoryTitle').textContent = `事实复核历史（${history.length}）`;
  if (!history.length) { root.textContent = '尚无复核记录。'; return; }
  [...history].reverse().forEach((event) => {
    const item = document.createElement('div'); item.className = 'interview-review-history-item';
    const title = document.createElement('strong');
    title.textContent = `${event.concept_id || String(event.fact_id || '').slice(0, 8)} · ${{ approve: '接受', edit: '修订', reject: '驳回' }[event.decision] || event.decision}`;
    const meta = document.createElement('small'); meta.textContent = formatReviewMeta(event.reviewer, event.timestamp || event.reviewed_at);
    const reason = document.createElement('p'); reason.textContent = event.reason || '确认模拟记录';
    item.append(title, meta, reason); root.append(item);
  });
}

async function reviewSimulationFact(fact, decision, details) {
  if (!currentBatch || !selectedSimulationId || !simulationState) return;
  const batch = currentBatch; const session = selectedSimulationId; const key = simulationKey(batch, session);
  if (simulationMutations.has(key)) return;
  const expectedRevision = simulationState.session_revision || 0;
  simulationMutations.add(key); renderSimulationControls(simulationState);
  try {
    const state = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/simulations/${encodeURIComponent(session)}/facts/${encodeURIComponent(fact.fact_id)}/review`, {
      method: 'PUT', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ decision, ...details, expected_revision: expectedRevision, request_id: requestId() }),
    });
    if (!simulationIsCurrent(batch, session)) return;
    simulationSessionLoad += 1; simulationState = state; renderSimulation(state);
    toast({ approve: '模拟事实已接受', edit: '修订已保存，原事实已保留', reject: '模拟事实已驳回' }[decision]);
  } catch (error) {
    if (simulationIsCurrent(batch, session)) { toast(error.message, true); await loadSimulation(session); }
  } finally {
    simulationMutations.delete(key);
    if (simulationIsCurrent(batch, session) && simulationState) renderSimulationControls(simulationState);
  }
}

async function startSimulation() {
  if (!currentBatch || startingSimulationBatch || !sopCanStartSimulation()) return;
  const routingMode = $('simulationRoutingMode').value;
  if (routingMode === 'topology' && !topologyEditor.available()) return;
  if (routingMode === 'wound_status_trial' && !topologyEditor.woundStatusTrialAvailable()) return;
  const batch = currentBatch; startingSimulationBatch = batch;
  updateSimulationStart();
  try {
    const session = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/simulations`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ routing_mode: routingMode }),
    });
    if (currentBatch !== batch) return;
    selectedSimulationId = session.session_id;
    await loadSimulations(session.session_id);
    toast('模拟会话已建立，已固定当前 SOP 和事实结构版本。');
  } catch (error) {
    if (currentBatch === batch) {
      toast(error.message, true);
      await topologyEditor.load();
    }
  }
  finally {
    startingSimulationBatch = '';
    updateSimulationStart();
  }
}

async function submitSimulationTurn(retry = false) {
  if (!currentBatch || !selectedSimulationId || !simulationState || simulationState.status !== 'in_progress') return;
  const batch = currentBatch; const session = selectedSimulationId; const key = simulationKey(batch, session);
  if (simulationMutations.has(key)) return;
  const previous = simulationState.pending_request || simulationRequests.get(key);
  if (previous && !retry) return;
  const message = previous?.message || $('simulationAnswer').value.trim();
  if (!message) { toast('请先输入模拟患者回答。', true); $('simulationAnswer').focus(); return; }
  const request = {
    request_id: previous?.request_id || requestId(), message,
    expected_revision: simulationState.session_revision || 0,
  };
  simulationRequests.set(key, request); simulationMutations.add(key);
  renderSimulationControls(simulationState);
  try {
    const state = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/simulations/${encodeURIComponent(session)}/turn`, {
      method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(request),
    });
    simulationRequests.delete(key);
    if (!simulationIsCurrent(batch, session)) return;
    simulationSessionLoad += 1; simulationState = state;
    $('simulationAnswer').value = ''; renderSimulation(state);
  } catch (error) {
    const local = simulationRequests.get(key);
    if (local) local.error = error.message;
    if (simulationIsCurrent(batch, session)) { toast(error.message, true); await loadSimulation(session); }
  } finally {
    simulationMutations.delete(key);
    if (simulationIsCurrent(batch, session) && simulationState) renderSimulationControls(simulationState);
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
  if (!batchState || batchState.batch_id !== currentBatch || isJobRunning()) return;
  const batch = currentBatch;
  try {
    const data = await api(url, options);
    if (batch !== currentBatch || batchState?.batch_id !== batch) return;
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
      if (activeJobId !== jobId) return;
      if (!batchState || data.job.batch_id !== currentBatch) { activeJobId = ''; return; }
      batchState.job = data.job;
      updateSummary();
      if (['queued','running'].includes(data.job.status)) pollJob(jobId);
      else {
        activeJobId = '';
        await loadBatch(currentBatch);
        toast(data.job.status === 'complete' ? '处理任务完成' : `处理任务结束：${data.job.message}`, data.job.status !== 'complete');
      }
    } catch (error) {
      if (activeJobId !== jobId) return;
      activeJobId = '';
      toast(error.message, true);
      await loadBatch(currentBatch);
    }
  }, 1400);
}

function selectProcessingBatch(event) {
  const batch = event.target.value;
  if (!batch || batch === currentBatch || uploadPending) return;
  if (!mayDiscardTranscript() || !mayDiscardRedaction() || !mayDiscardSopReviews() || !topologyEditor.mayDiscard()) {
    event.target.value = currentBatch;
    return;
  }
  currentBatch = batch;
  $('interviewBatchSelect').value = batch;
  updateUploadControls();
  clearReviewPanels();
  $('interviewAuthorizationConfirm').checked = false;
  loadBatch(batch, activeWorkflowStage !== 'upload');
}

async function uploadAudio(event) {
  event.preventDefault();
  if ($('interviewUploadBtn').disabled || !mayDiscardTranscript() || !mayDiscardRedaction()
    || !mayDiscardSopReviews() || !topologyEditor.mayDiscard()) return;
  const files = [...$('interviewAudioFiles').files];
  const mode = uploadMode();
  const batchId = mode === 'append' ? currentBatch : $('interviewBatchInput').value.trim();
  const form = new FormData();
  form.append('mode', mode);
  if (batchId) form.append('batch_id', batchId);
  files.forEach((file) => form.append('files', file, file.name));
  uploadPending = true;
  updateUploadControls();
  const status = $('interviewUploadStatus');
  status.textContent = mode === 'append' ? `正在上传到批次 ${batchId}…` : '正在上传并建立批次…';
  try {
    const result = await api('/api/interviews/upload', { method: 'POST', body: form });
    status.textContent = mode === 'append'
      ? `批次 ${result.batch_id} 已追加 ${result.added_file_count ?? files.length} 个音频，共 ${result.file_count} 个。`
      : `已新建批次 ${result.batch_id}，登记 ${result.file_count} 个音频。`;
    $('interviewAudioFiles').value = '';
    $('interviewFileNames').textContent = '尚未选择文件';
    $('interviewBatchInput').value = '';
    try {
      await refreshBatches(activeWorkflowStage === 'upload' ? result.batch_id : currentBatch, false);
      uploadModeChoice = '';
      toast('音频上传完成。请确认新增录音的授权后开始转写。');
    } catch {
      toast('音频已上传，批次列表刷新失败。可点击「刷新」重试。', true);
    }
  } catch (error) {
    status.textContent = error.message;
    toast(error.message, true);
  } finally {
    uploadPending = false;
    updateUploadControls();
  }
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
    updateUploadControls();
  });
  for (const id of ['interviewAppendMode', 'interviewCreateMode']) {
    $(id).addEventListener('change', (event) => {
      uploadModeChoice = event.target.value;
      updateUploadControls();
    });
  }
  $('interviewUploadForm').addEventListener('submit', uploadAudio);
  $('interviewUploadBatchSelect').addEventListener('change', selectProcessingBatch);
  $('interviewBatchSelect').addEventListener('change', selectProcessingBatch);
  $('interviewRefreshBtn').addEventListener('click', async () => {
    try { await refreshBatches(currentBatch); }
    catch (error) { toast(error.message, true); }
  });
  $('interviewAuthorizationConfirm').addEventListener('change', updateSummary);
  $('interviewAudioPlayer').addEventListener('timeupdate', (event) => {
    if (transcriptPlaybackEnd === null || event.target.currentTime < transcriptPlaybackEnd) return;
    transcriptPlaybackEnd = null;
    event.target.pause();
  });
  $('interviewTranscribeBtn').addEventListener('click',()=>startJob(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/transcribe`,{
    method: 'POST', headers: { 'Content-Type': 'application/json' },
    body: JSON.stringify({
      authorization_confirmed: $('interviewAuthorizationConfirm').checked,
      expected_file_count: batchState?.file_count,
    }),
  }));
  $('saveTranscriptBtn').addEventListener('click',()=>saveTranscript(false));
  $('approveTranscriptBtn').addEventListener('click',()=>saveTranscript(true));
  $('suggestEncountersBtn').addEventListener('click', suggestEncounters);
  $('transcriptSegments').addEventListener('change', (event) => {
    if (event.target.dataset.field === 'encounter_start' && isCurrentTranscript(transcriptState)) {
      if (!transcriptState.encounterSuggestionPending) transcriptState.encounterSuggestionMessage = '';
      renderEncounterMarkers(transcriptState);
    }
  });
  $('showEncounterSuggestionBtn').addEventListener('click', () => {
    if (!isCurrentTranscript(transcriptState)) return;
    const first = pendingEncounterSuggestions(transcriptState)[0];
    first?.closest('article').scrollIntoView({ block: 'start', behavior: 'smooth' });
    first?.focus({ preventScroll: true });
  });
  $('applyEncounterSuggestionsBtn').addEventListener('click', () => {
    if (!isCurrentTranscript(transcriptState)) return;
    for (const boundary of pendingEncounterSuggestions(transcriptState)) boundary.checked = true;
    renderEncounterMarkers(transcriptState);
  });
  $('interviewRedactBtn').addEventListener('click',()=>startJob(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/redact`,{method:'POST'}));
  $('loadRedactionBtn').addEventListener('click',()=>{ if (mayDiscardRedaction()) loadRedaction(); });
  $('reviseRedactionBtn').addEventListener('click',()=>setRedactionRevision(true));
  $('cancelRedactionRevisionBtn').addEventListener('click',()=>setRedactionRevision(false));
  $('redactionRevisionReason').addEventListener('input', updateRedactionActions);
  $('backToRedactionActionsBtn').addEventListener('click',()=>{
    $('redactionReviewActions').scrollIntoView({ block: 'start', behavior: 'smooth' });
    const firstAction = $('redactionRevisionFields').hidden ? $('approveRedactionBtn') : $('redactionRevisionReason');
    firstAction.focus({ preventScroll: true });
  });
  $('saveRedactionBtn').addEventListener('click',()=>saveRedaction(false));
  $('approveRedactionBtn').addEventListener('click',()=>saveRedaction(true));
  for (const [id, includePending] of [['buildSopBtn', false], ['buildCandidateSopBtn', true]]) {
    $(id).addEventListener('click', () => {
      if (!mayDiscardSopReviews()) return;
      if (sopReviewChanges().length) clearSopPanels();
      startJob(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/build-sop`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({
          rebuild: includePending ? sopCandidateExists() : Boolean(batchState?.sop_needs_rebuild),
          include_pending_observations: includePending,
        }),
      });
    });
  }
  $('extractObservationsBtn').addEventListener('click',()=>startJob(`/api/interviews/batches/${encodeURIComponent(currentBatch)}/extract-observations`,{method:'POST'}));
  $('sopObservationsTab').addEventListener('click',()=>selectSopSubstage('observations'));
  $('sopNodesTab').addEventListener('click',()=>selectSopSubstage('nodes'));
  $('sopTopologyTab').addEventListener('click',()=>selectSopSubstage('topology'));
  $('observationFilter').addEventListener('change',renderObservations);
  $('saveSopReviewsBtn').addEventListener('click',saveSopReviews);
  $('sopCandidateList').addEventListener('input', updateSopReviewActions);
  $('sopCandidateList').addEventListener('change', updateSopReviewActions);
  $('sopModuleSelect').addEventListener('change', filterSopModules);
  $('reloadSopReviewsBtn').addEventListener('click', () => {
    if (mayDiscardSopReviews()) loadSop({ force: true });
  });
  $('sopVersionSelect').addEventListener('change', (event) => {
    if (mayDiscardSopReviews()) loadSop({ archiveId: event.target.value, force: true });
    else event.target.value = sopState?.data.archive_id || '';
  });
  $('startSimulationBtn').addEventListener('click',startSimulation);
  $('simulationRoutingMode').addEventListener('change', updateSimulationStart);
  $('refreshSimulationsBtn').addEventListener('click',()=>{
    loadSimulations(selectedSimulationId);
    topologyEditor.load();
  });
  $('simulationSessionSelect').addEventListener('change',(event)=>{
    simulationListLoad += 1;
    if (event.target.value !== selectedSimulationId) $('simulationAnswer').value = '';
    loadSimulation(event.target.value);
  });
  $('submitSimulationTurnBtn').addEventListener('click',()=>submitSimulationTurn(false));
  $('retrySimulationTurnBtn').addEventListener('click',()=>submitSimulationTurn(true));
  $('simulationFactFilter').addEventListener('change',()=>{
    if (simulationState) { renderSimulationFacts(simulationState); renderSimulationControls(simulationState); }
  });
}

document.addEventListener('DOMContentLoaded', async () => {
  bindEvents();
  syncInterviewHeaderHeight();
  window.addEventListener('resize', syncInterviewHeaderHeight);
  selectWorkflowStage('upload', false);
  try { await refreshBatches(); }
  catch (error) {
    batchListReady = true;
    updateUploadControls();
    toast(error.message, true);
  }
});

function syncInterviewHeaderHeight() {
  const height = document.querySelector('.interview-body > header')?.getBoundingClientRect().height || 100;
  document.documentElement.style.setProperty('--interview-header-height', `${Math.ceil(height)}px`);
}
