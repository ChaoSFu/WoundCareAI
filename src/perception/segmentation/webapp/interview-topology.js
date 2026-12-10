import {
  renderTopologyDiagram, renderTopologyFlow, topologyFields, topologyLayout,
} from './interview-topology-diagram.js?v=interview-topology-flow-1';

const $ = (id) => document.getElementById(id);

const topologyStatuses = {
  missing: '顺序模板', draft: '拓扑草案', approved: '沙盒已批准', stale: '需要重新评审',
};
const ruleFields = {
  state: '采集状态', assertion_status: '明确断言', value: '字段值', default: '兜底分支',
};
const ruleStates = {
  known: '已知', missing: '待补充', conflicting: '有冲突', uncertain: '不确定 / 估计',
  unknown: '不知道', declined: '暂不回答', not_applicable: '不适用',
};
const assertions = { present: '明确提供', absent: '明确否认' };
const endLabel = '结束问诊';
const ruleKeys = ['from_node_id', 'concept_id', 'field', 'operator', 'value', 'to_node_id', 'priority'];

function ruleKey(rule) {
  return JSON.stringify(ruleKeys.map((key) => rule[key] ?? null));
}

function replaceOptions(select, choices, value, modules = []) {
  select.replaceChildren(...choices.map(([id, label]) => new Option(label, id)));
  if (modules.length) {
    const options = new Map([...select.options].map((option) => [option.value, option]));
    for (const { label, question_ids } of modules) {
      const group = document.createElement('optgroup');
      group.label = label;
      group.append(...question_ids.map((id) => options.get(id)).filter(Boolean));
      if (group.childElementCount) select.append(group);
    }
  }
  if (value && !choices.some(([id]) => id === value)) {
    select.add(new Option(`${value}（当前不可用）`, value));
  }
  select.value = value ?? '';
}

function fieldLabel(text, input) {
  const label = document.createElement('label');
  label.className = 'interview-topology-field';
  label.append(text, input);
  return label;
}

function selectField(text, choices, value, onChange, modules) {
  const select = document.createElement('select');
  replaceOptions(select, choices, value, modules);
  select.addEventListener('change', () => onChange(select.value));
  return fieldLabel(text, select);
}

function ruleValueText(rule) {
  if (rule.field === 'state') return ruleStates[rule.value] || '待选择';
  if (rule.field === 'assertion_status') return assertions[rule.value] || '待选择';
  if (typeof rule.value === 'boolean') return rule.value ? '是' : '否';
  return rule.value === null || rule.value === '' ? '待填写' : String(rule.value);
}

function nodeLabel(node) {
  return `${node.question_id} · ${node.candidate_question || node.question_intent || '未填写问题'}`;
}

export function createTopologyEditor({ api, toast, getBatch, canEdit, isBusy, onAvailabilityChange }) {
  let record = null;
  let previewView = null;
  let draft = null;
  let validated = null;
  let modelSuggestion = null;
  let baseline = '';
  let revision = null;
  let candidateRevision = '';
  let selected = '';
  let flowView = 'detail';
  let loadToken = 0;
  let saving = false;
  let generating = '';
  let error = '';
  const evidenceByRule = new WeakMap();

  const nodes = () => previewView?.nodes || record?.nodes || [];
  const modules = () => previewView?.node_modules || record?.node_modules;
  const orphanedRules = () => {
    const ids = new Set(nodes().map((node) => node.question_id));
    return (draft?.rules || []).filter((rule) => !ids.has(rule.from_node_id));
  };
  const concepts = () => new Map((record?.concepts || []).map((item) => [item.concept_id, item]));
  const serialize = () => JSON.stringify([draft, modelSuggestion?.suggestion_id ?? null]);
  const hasChanges = () => Boolean(draft && serialize() !== baseline);
  const hasConflict = () => Boolean(hasChanges()
    && (revision !== record?.editing_revision || candidateRevision !== record?.candidate_revision));
  const controlsLocked = () => saving || generating || isBusy() || !canEdit() || hasConflict();
  const available = () => Boolean(record?.available && canEdit());

  function reset() {
    loadToken += 1;
    record = null;
    previewView = null;
    draft = null;
    validated = null;
    modelSuggestion = null;
    selected = '';
    error = '';
    saving = false;
    generating = '';
    render();
    onAvailabilityChange();
  }

  function adopt(next, force) {
    const preserve = hasChanges() && !force;
    record = next;
    if (!preserve) {
      previewView = null;
      const topology = next.topology;
      draft = {
        entry_node_id: topology?.entry_node_id || nodes()[0]?.question_id || '',
        rules: (topology?.rules || []).map((rule) => ({ ...rule })),
        ...(topology?.detail_profile ? { detail_profile: topology.detail_profile } : {}),
      };
      validated = { topology: JSON.stringify(draft), branchNodes: next.branch_node_ids, examples: next.branch_examples };
      modelSuggestion = next.model_suggestion || null;
      baseline = serialize();
      revision = next.editing_revision;
      candidateRevision = next.candidate_revision;
    }
    if (!nodes().some((node) => node.question_id === selected)) {
      selected = nodes().find((node) => node.question_id === draft.entry_node_id)?.question_id
        || nodes()[0]?.question_id || '';
    }
  }

  function ruleCondition(rule, fields) {
    if (rule.field === 'default') return '兜底';
    const label = fields.get(rule.concept_id)?.label || rule.concept_id || '待选字段';
    return `${rule.priority || '—'} · ${label} / ${ruleFields[rule.field] || '条件'} = ${ruleValueText(rule)}`;
  }

  function renderBranchExamples() {
    const checked = validated?.topology === JSON.stringify(draft);
    const examples = checked ? validated.examples?.[selected] || [] : [];
    const definitions = concepts();
    const byId = new Map(nodes().map((node) => [node.question_id, node]));
    $('topologyBranchExamples').hidden = !examples.length;
    $('topologyBranchExampleList').replaceChildren(...examples.map(({ states, to_node_id: target }) => {
      const item = document.createElement('li');
      const answer = states.map((state) => {
        const label = definitions.get(state.concept_id)?.label || state.concept_id;
        const detail = typeof state.value === 'boolean' ? (state.value ? '是' : '否') : String(state.value ?? '').slice(0, 60);
        const value = state.state === 'known'
          ? `${assertions[state.assertion_status] || ruleStates.known}${detail ? `（${detail}）` : ''}`
          : ruleStates[state.state];
        return `${label} ${value}`;
      }).join(' · ');
      const destination = byId.get(target);
      item.textContent = `${answer} → ${destination ? nodeLabel(destination) : target || endLabel}`;
      return item;
    }));
  }

  function renderGraph() {
    const definitions = concepts();
    const grouped = new Map(nodes().map((node) => [node.question_id, []]));
    draft.rules.forEach((rule) => grouped.get(rule.from_node_id)?.push(rule));
    const layout = topologyLayout(nodes(), grouped, draft.entry_node_id);
    const moduleById = new Map();
    const groups = (modules() || []).filter(({ question_ids }) => question_ids.some((id) => grouped.has(id)));
    for (const { label, question_ids } of groups) {
      question_ids.forEach((id) => moduleById.set(id, label));
    }
    const selectedModule = groups.find(({ question_ids }) => question_ids.includes(selected));
    const moduleSelect = $('topologyModuleSelect');
    const destinations = groups.map(({ module_id, label, question_ids }) => {
      const option = new Option(label, module_id);
      option.dataset.nodeId = layout.order.find((id) => question_ids.includes(id));
      return option;
    });
    moduleSelect.replaceChildren(new Option('选择模块', ''), ...destinations);
    moduleSelect.value = selectedModule?.module_id || '';
    $('topologyModulePicker').hidden = groups.length < 2;

    const matchesValidation = validated?.topology === JSON.stringify(draft);
    const branchNodes = matchesValidation ? validated.branchNodes : null;
    $('topologyBranchStatus').textContent = !branchNodes ? '分流待校验'
      : branchNodes.length ? `${branchNodes.length} 个可分流节点`
        : '当前为顺序流程 · 0 个可分流节点';
    $('topologyBranchNodes').replaceChildren(...(branchNodes || []).map((id) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.dataset.nodeId = id;
      button.textContent = id;
      button.setAttribute('aria-label', `查看 ${id} 的分流条件`);
      button.setAttribute('aria-pressed', String(id === selected));
      button.addEventListener('click', () => chooseNode(id, { reveal: true, focus: true }));
      return button;
    }));
    renderBranchExamples();

    const overview = flowView === 'overview';
    $('topologyGraph').hidden = overview;
    $('topologyOverview').hidden = !overview;
    $('topologyDetailViewBtn').setAttribute('aria-pressed', String(!overview));
    $('topologyOverviewBtn').setAttribute('aria-pressed', String(overview));
    const graph = $(overview ? 'topologyDiagram' : 'topologyGraph');
    const { scrollTop, scrollLeft } = graph;
    const renderFlow = overview ? renderTopologyDiagram : renderTopologyFlow;
    renderFlow(graph, {
      layout, grouped, moduleById, concepts: definitions, entry: draft.entry_node_id, selected, endLabel,
      branchNodes: new Set(branchNodes || []),
      choose: (id, reveal = false) => chooseNode(id, { reveal, focus: true }),
      describe: (rule) => ruleCondition(rule, definitions),
    });
    graph.scrollTop = scrollTop;
    graph.scrollLeft = scrollLeft;
  }

  function updateRule(rule, changes, redraw = false) {
    Object.assign(rule, changes);
    renderGraph();
    if (redraw) renderRules();
    else renderRuleEvidence(rule);
    updateControls();
  }

  function renderRuleEvidence(rule) {
    const region = evidenceByRule.get(rule);
    if (!region) return;
    const key = ruleKey(rule);
    const note = modelSuggestion?.notes?.find((entry) => ruleKey(entry.rule) === key);
    region.replaceChildren();
    region.hidden = !note;
    if (!note) return;
    const details = document.createElement('details');
    details.className = 'interview-sop-evidence';
    const summary = document.createElement('summary');
    summary.textContent = modelSuggestion.source === 'wound_details' ? '分支依据 · 待复核'
      : note.sources.length ? '模型理由与引用' : '模型理由 · 待核对的流程假设';
    details.append(summary);
    const addParagraph = (text) => {
      const p = document.createElement('p');
      p.textContent = text;
      details.append(p);
    };
    if (note.reason) addParagraph(note.reason);
    for (const source of note.sources) {
      if (source.kind === 'transcript') {
        addParagraph(`${source.demo_id} · ${source.encounter_id}`);
        if (source.route_support) {
          const support = source.route_support;
          const answer = source.answer_candidate;
          const state = assertions[answer.assertion_status] || ruleStates[answer.assertion_status] || answer.assertion_status;
          addParagraph(`对齐问答 · ${state}后有 ${support.encounters}/${support.observed_next} 次接 ${answer.later_matched_node_id} · 同类回答共 ${support.paired} 次${support.history_dependent ? ' · 此前信息不同，去向有差异' : ''}`);
        }
        source.segments.forEach((segment) => addParagraph(`${segment.segment_id} · “${segment.quote}”`));
      } else {
        addParagraph(`专业资料 · ${source.title} · ${source.locator} · ${source.chunk_id}`);
        addParagraph(source.text);
      }
    }
    region.append(details);
  }

  function valueField(rule) {
    const saveValue = (value) => updateRule(rule, { value });
    const options = rule.field === 'state' ? ruleStates : rule.field === 'assertion_status' ? assertions : null;
    if (options) {
      return selectField('匹配条件', [['', '请选择'], ...Object.entries(options)], rule.value, (value) => saveValue(value || null));
    }
    const type = concepts().get(rule.concept_id)?.value_type;
    if (type === 'boolean') {
      return selectField('匹配条件', [['', '请选择'], ['true', '是'], ['false', '否']],
        rule.value === null ? '' : String(rule.value), (value) => saveValue(value === '' ? null : value === 'true'));
    }
    const input = document.createElement('input');
    const numeric = type === 'number' || type === 'integer';
    input.type = numeric ? 'number' : 'text';
    input.step = type === 'integer' ? '1' : 'any';
    input.maxLength = 500;
    input.value = rule.value ?? '';
    input.addEventListener('input', () => {
      saveValue(input.value === '' ? null : numeric ? input.valueAsNumber : input.value);
    });
    return fieldLabel('匹配值（完全一致）', input);
  }

  function renderRule(rule, index, node) {
    const fieldset = document.createElement('fieldset');
    fieldset.className = 'interview-topology-rule';
    const legend = document.createElement('legend');
    legend.textContent = `规则 ${index + 1}`;
    const fields = concepts();
    const nodeConcepts = (node.concept_ids || []).map((id) => [id, fields.get(id)?.label || id]);
    fieldset.append(legend, selectField('规则类型', Object.entries(ruleFields), rule.field, (field) => {
      updateRule(rule, {
        field,
        operator: field === 'default' ? 'always' : 'eq',
        concept_id: field === 'default' ? null : nodeConcepts[0]?.[0] || null,
        value: null,
        priority: field === 'default' ? null : nextPriority(node.question_id),
      }, true);
    }));
    if (rule.field !== 'default') {
      fieldset.append(selectField('依据字段', [['', '请选择'], ...nodeConcepts], rule.concept_id, (conceptId) => {
        updateRule(rule, { concept_id: conceptId || null, value: null }, true);
      }), valueField(rule));
      const priority = document.createElement('input');
      priority.type = 'number';
      priority.min = '1';
      priority.step = '1';
      priority.value = rule.priority ?? '';
      priority.addEventListener('input', () => updateRule(rule, { priority: priority.valueAsNumber || null }));
      fieldset.append(fieldLabel('优先级（小的先匹配）', priority));
    }
    const targets = nodes().filter((item) => item.question_id !== selected)
      .map((item) => [item.question_id, nodeLabel(item)]);
    fieldset.append(selectField('下一步', [['', endLabel], ...targets], rule.to_node_id, (target) => {
      updateRule(rule, { to_node_id: target || null });
    }, modules()));
    const remove = document.createElement('button');
    remove.type = 'button';
    remove.textContent = '移除规则';
    remove.addEventListener('click', () => {
      draft.rules.splice(draft.rules.indexOf(rule), 1);
      renderGraph();
      renderRules();
      updateControls();
      $('addTopologyRuleBtn').focus();
    });
    fieldset.append(remove);
    const evidence = document.createElement('div');
    evidence.className = 'interview-topology-rule-evidence';
    fieldset.append(evidence);
    evidenceByRule.set(rule, evidence);
    renderRuleEvidence(rule);
    return fieldset;
  }

  function renderRules() {
    const root = $('topologyRules');
    root.replaceChildren();
    const context = $('topologySelectedContext');
    context.replaceChildren();
    const node = nodes().find((item) => item.question_id === selected);
    context.hidden = !node;
    if (!node) return;
    const title = document.createElement('strong');
    title.textContent = nodeLabel(node);
    context.append(title, topologyFields(node, concepts()));
    const rules = draft.rules.filter((rule) => rule.from_node_id === selected);
    if (!rules.length) {
      const empty = document.createElement('p');
      empty.className = 'interview-empty';
      empty.textContent = '此问题尚未配置分支。';
      root.append(empty);
    }
    rules.forEach((rule, index) => root.append(renderRule(rule, index, node)));
  }

  function nextPriority(nodeId) {
    const priorities = draft.rules.filter((rule) => rule.from_node_id === nodeId)
      .map((rule) => rule.priority || 0);
    return Math.max(0, ...priorities) + 1;
  }

  function positionSelectedNode({ reveal = false, focus = false } = {}) {
    if (!reveal && !focus) return;
    const root = $(flowView === 'overview' ? 'topologyDiagram' : 'topologyGraph');
    const card = [...root.querySelectorAll('button[data-node-id]')].find((item) => item.dataset.nodeId === selected);
    if (!card) return;
    if (reveal) {
      const frame = root.getBoundingClientRect();
      const bounds = card.getBoundingClientRect();
      root.scrollTop += bounds.top - frame.top - 12;
      if (flowView === 'overview') root.scrollLeft += bounds.left - frame.left - (frame.width - bounds.width) / 2;
    }
    if (focus) card.focus({ preventScroll: true });
  }

  function chooseNode(nodeId, navigation) {
    selected = nodeId;
    $('topologyNode').value = nodeId;
    const module = (modules() || []).find(({ question_ids }) => question_ids.includes(nodeId));
    $('topologyModuleSelect').value = module?.module_id || '';
    for (const button of $('topologyEditor').querySelectorAll('button[data-node-id]')) {
      const active = String(button.dataset.nodeId === nodeId);
      button.setAttribute('aria-pressed', active);
      const card = button.closest('.interview-topology-node, .interview-topology-diagram-node');
      if (card) card.dataset.selected = active;
    }
    renderBranchExamples();
    renderRules();
    updateControls();
    positionSelectedNode(navigation);
  }

  function addRule() {
    const node = nodes().find((item) => item.question_id === selected);
    if (!node || controlsLocked()) return;
    const hasDefault = draft.rules.some((rule) => rule.from_node_id === selected && rule.field === 'default');
    draft.rules.push({
      from_node_id: selected,
      concept_id: hasDefault ? node.concept_ids?.[0] || null : null,
      field: hasDefault ? 'state' : 'default',
      operator: hasDefault ? 'eq' : 'always',
      priority: hasDefault ? nextPriority(selected) : null,
      value: null,
      to_node_id: null,
    });
    renderGraph();
    renderRules();
    updateControls();
    $('topologyRules').lastElementChild?.querySelector('select')?.focus();
  }

  function updateControls() {
    const enabled = Boolean(draft && nodes().length);
    const locked = controlsLocked();
    const conflict = hasConflict();
    const preview = modelSuggestion?.suggestion_id && modelSuggestion.suggestion_id !== record?.model_suggestion?.suggestion_id;
    $('topologyEditor').hidden = !enabled;
    $('topologyStatus').className = `status-chip ${available() && !preview ? 'ready' : enabled ? 'progress' : ''}`;
    const previewLabel = { wound_details: '分流草案 · 待确认', qwen_baseline: 'Qwen 对照草案 · 待保存' }[modelSuggestion?.source]
      || '模型草案 · 待确认';
    $('topologyStatus').textContent = preview ? previewLabel : topologyStatuses[record?.status] || '待配置';
    const review = record?.reviewer ? ` · ${record.reviewer}${record.reviewed_at ? ` · ${new Date(record.reviewed_at).toLocaleString()}` : ''}` : '';
    const progressText = {build: '正在建立主干与条件补问…', suggest: '本机模型正在生成拓扑草案…', 'preview-baseline': '正在读取 Qwen 对照结果…'};
    $('topologyNotice').textContent = error || (conflict
      ? '当前 SOP 或拓扑已在别处更新。请重新加载后再提交。'
      : !enabled ? '有可用的 SOP 草案后，可设置入口和分支。'
        : generating ? progressText[generating]
          : preview ? '核对哪些回答进入补问、补问后回到哪里，以及各条路径是否完整，再保存草案。'
            : review && record.status === 'approved' ? `已批准用于管理员沙盒${review}`
              : record.status === 'stale' ? '原批准版本已失效，请按当前草案复核并批准分支。'
                : record?.status === 'missing' ? '当前显示 SOP 顺序模板。先建立并核对分流草案。'
                  : '条件分支按优先级匹配。请一并核对补问返回点和问诊终点。');
    const nodeCoverage = record?.node_coverage;
    const coverageNote = $('topologyNodeCoverage');
    coverageNote.hidden = !nodeCoverage?.candidate_count;
    const excluded = nodeCoverage?.excluded_nodes?.map((node) => `${node.question_id}（${node.reason}）`).join('、');
    coverageNote.textContent = nodeCoverage?.candidate_count ? [
      record.sop_version ? `SOP ${record.sop_version}` : '当前 SOP',
      `候选 ${nodeCoverage.candidate_count} 个`, `拓扑纳入 ${nodeCoverage.included_count} 个`,
      ...(excluded ? [`未纳入 ${excluded}`] : []),
    ].join(' · ') : '';
    const pathNote = $('topologyPathCoverage');
    const bypassed = (previewView || record)?.bypassed_sop_node_ids;
    const checked = validated?.topology === JSON.stringify(draft) && Array.isArray(validated?.branchNodes);
    const detailCount = nodes().filter((node) => node.refines_question_id).length;
    pathNote.hidden = !checked || !Array.isArray(bypassed) || (!bypassed.length && !detailCount);
    pathNote.textContent = bypassed?.length
      ? `有路径可绕过 ${bypassed.join('、')}。请核对需要保留的采集问题。`
      : `所有路径均经过 ${nodeCoverage?.included_count || 0} 个主干问题 · ${detailCount} 个条件补问`;
    const suggestionSummary = $('topologySuggestionSummary');
    suggestionSummary.hidden = !modelSuggestion;
    const excerpts = modelSuggestion?.excerpt_recording_count;
    const sourceScope = typeof excerpts === 'number'
      ? `（来自 ${excerpts} 份录音、${modelSuggestion.excerpt_encounter_count} 次问诊）` : '';
    const adjusted = modelSuggestion?.adjusted_conditions?.length || 0;
    const adjustedPriorities = modelSuggestion?.adjusted_priorities?.length || 0;
    const deduplicatedConditions = modelSuggestion?.deduplicated_conditions?.length || 0;
    suggestionSummary.textContent = modelSuggestion?.source === 'wound_details'
      ? '明确有症状时补问细节，随后回到通用采集。'
      : modelSuggestion ? [
      modelSuggestion.model,
      `匹配 ${modelSuggestion.observed_encounter_count} 次问诊`,
      ...(Number.isInteger(modelSuggestion.dialogue_answer_count)
        ? [`全批对齐 ${modelSuggestion.dialogue_answer_count} 轮问答`] : []),
      `模型输入 ${modelSuggestion.transcript_excerpt_count} 组脱敏摘录${sourceScope}`,
      `RAG 纳入 ${modelSuggestion.knowledge_chunk_count} 条`,
      ...(modelSuggestion.default_route_source === 'sop_order' ? ['兜底按 SOP 顺序生成'] : []),
      ...(modelSuggestion.branch_method === 'followup_selection' ? ['模型从补问候选中筛选分支'] : []),
      ...(adjusted ? [`生成时规范 ${adjusted} 条肯否条件`] : []),
      ...(adjustedPriorities ? [`${adjustedPriorities} 条规则的优先级已重排`] : []),
      ...(deduplicatedConditions ? [`${deduplicatedConditions} 条重复条件已归并`] : []),
    ].join(' · ') : '';
    const errors = $('topologyErrors');
    errors.replaceChildren(...(preview ? [] : (record?.validation_errors || [])).map((message) => {
      const item = document.createElement('li');
      item.textContent = message;
      return item;
    }));
    errors.hidden = !errors.childElementCount;
    $('topologyEntry').disabled = locked;
    $('topologyRules').querySelectorAll('fieldset').forEach((field) => { field.disabled = locked; });
    $('addTopologyRuleBtn').disabled = locked || !selected;
    const orphanCount = orphanedRules().length;
    const removeOrphans = $('removeOrphanTopologyRulesBtn');
    removeOrphans.hidden = !orphanCount;
    removeOrphans.disabled = locked;
    removeOrphans.textContent = `移除 ${orphanCount} 条失效来源规则`;
    $('reloadTopologyBtn').disabled = saving || generating;
    $('buildTopologyBtn').hidden = !record?.can_build_wound_details;
    $('buildTopologyBtn').disabled = locked || !enabled;
    $('buildTopologyBtn').textContent = generating === 'build' ? '正在建立分流…' : '建立分流草案';
    $('suggestTopologyBtn').disabled = locked || !enabled;
    $('suggestTopologyBtn').textContent = generating === 'suggest' ? '正在生成拓扑…' : '模型生成拓扑草案';
    $('previewTopologyBaselineBtn').disabled = locked || !enabled;
    $('saveTopologyBtn').disabled = locked || !hasChanges();
    $('approveTopologyBtn').disabled = locked || (available() && !hasChanges());
    $('saveTopologyBtn').textContent = saving ? '正在保存…' : '保存草案';
  }

  function render() {
    if (draft && nodes().length) {
      const choices = nodes().map((item) => [item.question_id, nodeLabel(item)]);
      replaceOptions($('topologyEntry'), choices, draft.entry_node_id, modules());
      replaceOptions($('topologyNode'), choices, selected, modules());
      renderGraph();
      renderRules();
    } else {
      $('topologyGraph').replaceChildren();
      $('topologyDiagram').replaceChildren();
      $('topologyBranchStatus').textContent = '';
      $('topologyBranchNodes').replaceChildren();
      $('topologyBranchExamples').hidden = true;
      $('topologyBranchExampleList').replaceChildren();
      $('topologyRules').replaceChildren();
      $('topologySelectedContext').hidden = true;
      $('topologySelectedContext').replaceChildren();
    }
    updateControls();
  }

  async function load(force = false) {
    const batch = getBatch();
    if (!batch || saving || generating) return;
    const token = ++loadToken;
    try {
      const next = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/sop/topology`);
      if (batch !== getBatch() || token !== loadToken) return;
      error = '';
      adopt(next, force);
      render();
      onAvailabilityChange();
    } catch (err) {
      if (batch !== getBatch() || token !== loadToken) return;
      error = err.message;
      if (!hasChanges()) reset();
      error = err.message;
      updateControls();
    }
  }

  async function previewSuggestion(action) {
    const batch = getBatch();
    if (!draft || !batch || controlsLocked() || !mayDiscard()) return;
    const token = ++loadToken;
    generating = action;
    error = '';
    updateControls();
    try {
      const next = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/sop/topology/${action}`, {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ expected_revision: revision }),
      });
      if (batch !== getBatch() || token !== loadToken) return;
      previewView = next;
      draft = next.topology;
      validated = { topology: JSON.stringify(draft), branchNodes: next.branch_node_ids, examples: next.branch_examples };
      modelSuggestion = next.model_suggestion;
      selected = next.branch_node_ids?.[0] || draft.entry_node_id;
      render();
      positionSelectedNode({ reveal: true });
    } catch (err) {
      if (batch !== getBatch() || token !== loadToken) return;
      const previous = hasChanges() ? '图中显示当前编辑的草案'
        : record?.status === 'missing' ? '图中显示顺序模板' : '图中显示已保存的拓扑';
      const failure = { build: '建图未完成', suggest: '生成未完成', 'preview-baseline': '对照未载入' }[action];
      error = `${failure}，${previous}。${err.message}`;
      toast(error, true);
    } finally {
      if (batch === getBatch() && token === loadToken) {
        generating = '';
        updateControls();
      }
    }
  }

  async function save(action) {
    const batch = getBatch();
    if (!draft || controlsLocked() || !batch) return;
    const token = ++loadToken;
    saving = true;
    error = '';
    updateControls();
    try {
      const next = await api(`/api/interviews/batches/${encodeURIComponent(batch)}/sop/topology`, {
        method: 'PUT', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ topology: draft, expected_revision: revision, action, suggestion_id: modelSuggestion?.suggestion_id }),
      });
      if (batch !== getBatch() || token !== loadToken) return;
      adopt(next, true);
      render();
      onAvailabilityChange();
      toast(action === 'approve' ? '拓扑已批准，可用于新建模拟' : '拓扑草案已保存');
    } catch (err) {
      if (batch !== getBatch() || token !== loadToken) return;
      error = err.message;
      toast(error, true);
    } finally {
      if (batch === getBatch() && token === loadToken) {
        saving = false;
        updateControls();
      }
    }
  }

  function mayDiscard() {
    return !saving && !generating && (!hasChanges() || window.confirm('放弃未保存的拓扑规则修改？'));
  }

  $('topologyEntry').addEventListener('change', (event) => {
    draft.entry_node_id = event.target.value;
    renderGraph();
    updateControls();
  });
  function showFlow(view) {
    if (!draft || view === flowView) return;
    flowView = view;
    renderGraph();
    positionSelectedNode({ reveal: true });
  }

  $('topologyNode').addEventListener('change', (event) => chooseNode(event.target.value, { reveal: true }));
  $('topologyModuleSelect').addEventListener('change', (event) => {
    const target = event.target.selectedOptions[0]?.dataset.nodeId;
    if (target) chooseNode(target, { reveal: true });
  });
  $('topologyDetailViewBtn').addEventListener('click', () => showFlow('detail'));
  $('topologyOverviewBtn').addEventListener('click', () => showFlow('overview'));
  $('addTopologyRuleBtn').addEventListener('click', addRule);
  $('removeOrphanTopologyRulesBtn').addEventListener('click', () => {
    if (controlsLocked()) return;
    const removed = new Set(orphanedRules());
    draft.rules = draft.rules.filter((rule) => !removed.has(rule));
    render();
  });
  $('reloadTopologyBtn').addEventListener('click', () => { if (mayDiscard()) load(true); });
  $('buildTopologyBtn').addEventListener('click', () => previewSuggestion('build'));
  $('suggestTopologyBtn').addEventListener('click', () => previewSuggestion('suggest'));
  $('previewTopologyBaselineBtn').addEventListener('click', () => previewSuggestion('preview-baseline'));
  $('saveTopologyBtn').addEventListener('click', () => save('save'));
  $('approveTopologyBtn').addEventListener('click', () => save('approve'));

  return {
    reset, load, available, mayDiscard, updateControls,
    woundStatusTrialAvailable: () => Boolean(record?.wound_status_trial_available),
  };
}
