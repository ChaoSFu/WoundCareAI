const $ = (id) => document.getElementById(id);

const stepLabels = { collect: '采集', detail: '补问细节', clarify: '核对说法' };
const conditionLabels = {
  present: '已明确肯定或提供',
  absent: '已明确否认',
  uncertain: '不确定',
  unknown: '未知',
  declined: '拒答',
  conflicting: '回答有冲突',
  not_applicable: '确认不适用',
  missing: '尚未获取',
  known: '已有适用的明确回答',
  needs_clarification: '回答不确定或有冲突',
  detail_missing: '已明确肯定，但细节缺失',
};

function element(tag, className, text) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (text) node.textContent = text;
  return node;
}

function questionCard(step, position, concepts) {
  const card = element('article', 'sop-preview-step');
  const prompts = element('dl', 'sop-preview-prompts');
  for (const [concept, question] of Object.entries(step.prompts)) {
    const field = element('div');
    field.append(element('dt', '', concepts[concept]), element('dd', 'sop-preview-question', question));
    prompts.append(field);
  }
  card.append(element('h4', 'sop-preview-step-heading', `${position} · ${stepLabels[step.kind]}`), prompts);
  if (step.reuse_confirmed) {
    card.append(element('p', 'sop-preview-reuse', '同一问诊范围内已确认的字段可复用，只补问余下字段。'));
  }
  const details = element('details', 'sop-preview-step-details');
  details.append(element('summary', '', '记录要求与依据'));
  if (step.captures) details.append(element('p', '', step.captures));
  const evidence = Array.isArray(step.evidence_ids) ? step.evidence_ids : [];
  const basis = step.basis === 'observed' ? '问答汇总线索' : '流程设计 · 待试审';
  details.append(element('p', 'interview-inline-note', evidence.length ? `${basis} · ${evidence.join('、')}` : basis));
  card.append(details);
  return card;
}

function flowStep(step, position, concepts) {
  const row = element('div', 'sop-preview-flow-step');
  const card = questionCard(step, position, concepts);
  if (!step.when.length) {
    row.append(card);
    return row;
  }
  const condition = element('div', 'sop-preview-condition');
  condition.append(element('strong', '', step.when.length > 1 ? '同时满足以下条件' : '分流条件'));
  const terms = element('ul');
  for (const term of step.when) {
    terms.append(element('li', '', `${concepts[term.field]} · ${conditionLabels[term.test]}`));
  }
  condition.append(terms);

  const branches = element('div', 'sop-preview-branches');
  const matched = element('div', 'sop-preview-match');
  matched.append(element('p', 'sop-preview-route-label', '满足条件'), card);
  const fallback = element('div', 'sop-preview-skip');
  fallback.append(element('p', 'sop-preview-route-label', '条件未满足'),
    element('p', '', '跳过此步，进入下一步'));
  branches.append(matched, fallback);
  row.append(condition, branches, element('p', 'sop-preview-join', '汇合后继续问诊'));
  return row;
}

function render({ model, source_sop_version, draft, module_labels, concept_labels }, batch) {
  const { steps, closing } = draft;
  const navigation = $('previewModules');
  const flow = $('previewFlow');
  const modules = new Set();
  const coreFields = new Set();
  let group;
  let currentModule;
  let conditions = 0;
  steps.forEach((step, index) => {
    if (step.module !== currentModule) {
      currentModule = step.module;
      group = element('section', 'sop-preview-module');
      group.id = `module-${index}`;
      const label = module_labels[currentModule];
      group.append(element('h3', '', label));
      flow.append(group);
      if (!modules.has(currentModule)) {
        const item = element('li');
        const link = element('a', '', label);
        link.href = `#${group.id}`;
        item.append(link);
        navigation.append(item);
        modules.add(currentModule);
      }
    }
    if (step.when.length) conditions += 1;
    else if (step.kind === 'collect') Object.keys(step.prompts).forEach((field) => coreFields.add(field));
    group.append(flowStep(step, index + 1, concept_labels));
  });

  const closeItem = element('li');
  const closeLink = element('a', '', '结束核对');
  closeLink.href = '#previewClosing';
  closeItem.append(closeLink);
  navigation.append(closeItem);
  $('previewTitle').textContent = draft.title;
  $('previewSource').textContent = `${model} · 待试审`;
  $('previewReference').textContent = `批次 ${batch} · 参考 SOP ${source_sop_version}`;
  $('previewModuleCount').textContent = modules.size;
  $('previewFieldCount').textContent = coreFields.size;
  $('previewConditionCount').textContent = conditions;
  $('previewSummaryPrompt').textContent = closing.summary_prompt;
  $('previewComplete').textContent = closing.complete;
  $('previewUnresolved').textContent = closing.unresolved;
  const notes = Array.isArray(draft.review_notes) ? draft.review_notes : [];
  $('previewReviewNotes').replaceChildren(...notes.map((note) => element('li', '', note)));
  $('previewReview').hidden = notes.length === 0;
  $('previewStatus').hidden = true;
  $('previewContent').hidden = false;
}

async function loadPreview() {
  const batch = new URLSearchParams(location.search).get('batch_id');
  if (!batch) {
    $('previewStatus').textContent = '请从问诊工作台选择批次并打开 SOP 流程。';
    return;
  }
  try {
    const response = await fetch(`/api/interviews/batches/${encodeURIComponent(batch)}/sop/preview`);
    if (response.status === 401) {
      location.assign(`/login?next=${encodeURIComponent(location.pathname + location.search)}`);
      return;
    }
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || 'SOP 预览载入失败。');
    render(payload, batch);
  } catch (error) {
    $('previewStatus').textContent = error.message;
  }
}

loadPreview();
