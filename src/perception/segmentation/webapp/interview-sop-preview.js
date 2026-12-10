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

function closingCard(closing) {
  const card = element('section', 'card sop-preview-closing');
  const endings = element('dl', 'sop-preview-endings');
  for (const [label, description] of [['采集完整', closing.complete], ['仍有待核项', closing.unresolved]]) {
    const ending = element('div');
    ending.append(element('dt', '', label), element('dd', '', description));
    endings.append(ending);
  }
  card.append(element('h3', '', '结束核对'), element('p', 'sop-preview-question', closing.summary_prompt), endings);
  return card;
}

function modelColumn({ model, draft }, modules, concepts, index) {
  const { steps, closing } = draft;
  const column = element('section', 'sop-preview-column card');
  const heading = element('h2', '', model);
  heading.id = `sop-model-${index}`;
  column.setAttribute('aria-labelledby', heading.id);
  const header = element('div', 'sop-preview-column-head');
  const counts = element('dl', 'sop-preview-counts');
  header.append(heading, element('p', 'sop-preview-draft-title', draft.title), counts);
  const flow = element('div', 'sop-preview-flow');
  flow.tabIndex = 0;
  flow.setAttribute('role', 'region');
  flow.setAttribute('aria-label', `${model} 问诊流程`);
  const anchors = new Map();
  const coreFields = new Set();
  let group;
  let currentModule;
  let conditions = 0;
  steps.forEach((step, position) => {
    if (step.module !== currentModule) {
      currentModule = step.module;
      group = element('section', 'sop-preview-module');
      group.append(element('h3', '', modules[currentModule]));
      flow.append(group);
      if (!anchors.has(currentModule)) anchors.set(currentModule, group);
    }
    if (step.when.length) conditions += 1;
    else if (step.kind === 'collect') Object.keys(step.prompts).forEach((field) => coreFields.add(field));
    group.append(flowStep(step, position + 1, concepts));
  });

  for (const [label, value] of [['步骤', steps.length], ['通用采集字段', coreFields.size], ['条件步骤', conditions]]) {
    const count = element('div');
    count.append(element('dt', '', label), element('dd', '', String(value)));
    counts.append(count);
  }
  const ending = closingCard(closing);
  anchors.set('closing', ending);
  flow.append(ending);
  const notes = Array.isArray(draft.review_notes) ? draft.review_notes : [];
  if (notes.length) {
    const review = element('details', 'card sop-preview-review');
    const list = element('ul');
    list.append(...notes.map((note) => element('li', '', note)));
    review.append(element('summary', '', '试审时核对'), list);
    flow.append(review);
  }
  column.append(header, flow);
  return { column, flow, anchors };
}

function render({ model, source_sop_version, draft, module_labels, concept_labels }, batch) {
  const entries = [{ model, draft }];
  // Both drafts are stored in one batch snapshot so they always share the source revision.
  if (draft.comparison) entries.push(draft.comparison);
  const columns = $('previewColumns');
  const models = entries.map((entry, index) => modelColumn(entry, module_labels, concept_labels, index));
  columns.replaceChildren(...models.map(({ column }) => column));

  const view = $('previewView');
  const moduleSelect = $('previewModule');
  Object.entries(module_labels).forEach(([module, label]) => {
    if (models.some(({ anchors }) => anchors.has(module))) moduleSelect.add(new Option(label, module));
  });
  moduleSelect.add(new Option('结束核对', 'closing'));
  entries.forEach((entry, index) => view.add(new Option(entry.model, String(index))));
  $('previewViewControl').hidden = models.length < 2;

  function jumpToModule() {
    for (const { column, flow, anchors } of models) {
      if (column.hidden) continue;
      const section = anchors.get(moduleSelect.value);
      if (section) {
        flow.scrollTop += section.getBoundingClientRect().top - flow.getBoundingClientRect().top - 10;
      } else if (moduleSelect.value === 'start') {
        flow.scrollTop = 0;
      }
    }
  }

  function updateColumns() {
    const both = view.value === 'both';
    models.forEach(({ column }, index) => { column.hidden = !both && view.value !== String(index); });
    columns.classList.toggle('single', !both || models.length === 1);
  }

  view.addEventListener('change', () => { updateColumns(); jumpToModule(); });
  $('previewJump').addEventListener('click', jumpToModule);
  updateColumns();
  $('previewReference').textContent = `批次 ${batch} · 参考 SOP ${source_sop_version} · 待试审`;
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
