const svgNamespace = 'http://www.w3.org/2000/svg';

function svgElement(name, attributes) {
  const element = document.createElementNS(svgNamespace, name);
  for (const [key, value] of Object.entries(attributes)) element.setAttribute(key, value);
  return element;
}

function layoutLayers(questionIds, edges, entry) {
  const knownIds = new Set(questionIds);
  const outgoing = new Map(questionIds.map((id) => [id, new Set()]));
  const incoming = new Map(questionIds.map((id) => [id, 0]));
  for (const { from, to } of edges) {
    if (!knownIds.has(to) || outgoing.get(from).has(to)) continue;
    outgoing.get(from).add(to);
    incoming.set(to, incoming.get(to) + 1);
  }
  let current = questionIds.filter((id) => incoming.get(id) === 0).sort((a, b) => Number(b === entry) - Number(a === entry));
  const layers = [];
  let placed = 0;
  while (current.length) {
    layers.push(current);
    placed += current.length;
    const next = [];
    for (const id of current) {
      for (const target of outgoing.get(id)) {
        incoming.set(target, incoming.get(target) - 1);
        if (incoming.get(target) === 0) next.push(target);
      }
    }
    current = next;
  }
  if (placed !== questionIds.length) return null;
  if (edges.some(({ to }) => to === null)) layers.push([null]);
  return layers;
}

export function topologyLayout(nodes, grouped, entry) {
  const nodesById = new Map(nodes.map((node) => [node.question_id, node]));
  const edges = [];
  for (const [id, rules] of grouped) {
    const targets = new Map();
    for (const rule of rules) {
      if (rule.to_node_id !== null && !nodesById.has(rule.to_node_id)) continue;
      if (!targets.has(rule.to_node_id)) targets.set(rule.to_node_id, []);
      targets.get(rule.to_node_id).push(rule);
    }
    for (const [to, conditions] of targets) edges.push({ from: id, to, conditions });
  }
  const layers = layoutLayers([...nodesById.keys()], edges, entry);
  const reachable = new Set();
  const pending = nodesById.has(entry) ? [entry] : [];
  while (pending.length) {
    const id = pending.pop();
    if (reachable.has(id)) continue;
    reachable.add(id);
    for (const rule of grouped.get(id)) {
      if (nodesById.has(rule.to_node_id)) pending.push(rule.to_node_id);
    }
  }
  const incoming = new Map();
  for (const edge of edges) {
    if (edge.to !== null && reachable.has(edge.from)) {
      incoming.set(edge.to, (incoming.get(edge.to) || 0) + 1);
    }
  }
  const sorted = (layers?.flat() || [...new Set([entry, ...nodesById.keys()])]).filter((id) => nodesById.has(id));
  const order = [...sorted.filter((id) => reachable.has(id)), ...sorted.filter((id) => !reachable.has(id))];
  return { nodesById, edges, layers, order, reachable, incoming };
}

export function renderTopologyDiagram(root, { layout, entry, selected, branchNodes, choose, describe, endLabel }) {
  const { nodesById, edges, layers } = layout;
  if (!layers) {
    const message = document.createElement('p');
    message.className = 'interview-empty';
    message.textContent = '流程存在循环。切换到详细流程可查看并调整分支规则。';
    root.replaceChildren(message);
    return;
  }

  const cardWidth = 148;
  const cardHeight = 48;
  const horizontalGap = 26;
  const rowHeight = 95;
  const padding = 25;
  const layerWidth = (size) => size * cardWidth + (size - 1) * horizontalGap;
  const width = Math.max(236, layerWidth(Math.max(...layers.map((layer) => layer.length))) + padding * 2);
  const height = padding * 2 + (layers.length - 1) * rowHeight + cardHeight;
  const positions = new Map();
  layers.forEach((layer, row) => {
    const left = (width - layerWidth(layer.length)) / 2;
    layer.forEach((id, column) => {
      positions.set(id, { x: left + column * (cardWidth + horizontalGap), y: padding + row * rowHeight, row });
    });
  });

  const board = document.createElement('div');
  board.className = 'interview-topology-board';
  board.style.width = `${width}px`;
  board.style.height = `${height}px`;
  const lines = svgElement('svg', { viewBox: `0 0 ${width} ${height}`, 'aria-hidden': 'true' });
  const defs = svgElement('defs', {});
  for (const type of ['condition', 'fallback']) {
    const marker = svgElement('marker', {
      id: `interview-topology-${type}-arrow`, markerWidth: '6', markerHeight: '6',
      refX: '5', refY: '3', orient: 'auto',
    });
    marker.append(svgElement('path', { d: 'M 0 0 L 6 3 L 0 6 Z', class: `interview-topology-arrow-${type}` }));
    defs.append(marker);
  }
  lines.append(defs);
  edges.forEach(({ from, to, conditions }, index) => {
    const source = positions.get(from);
    const target = positions.get(to);
    const startX = source.x + cardWidth / 2;
    const endX = target.x + cardWidth / 2;
    const startY = source.y + cardHeight;
    const endY = target.y - 3;
    const gutter = width - 8 - (index % 4) * 4;
    const path = target.row === source.row + 1
      ? `M ${startX} ${startY} C ${startX} ${startY + 24} ${endX} ${endY - 24} ${endX} ${endY}`
      : `M ${startX} ${startY} V ${startY + 14} H ${gutter} V ${endY - 19} H ${endX} V ${endY}`;
    const type = conditions.every((rule) => rule.field === 'default') ? 'fallback' : 'condition';
    const line = svgElement('path', {
      d: path, class: `interview-topology-line-${type}`, 'marker-end': `url(#interview-topology-${type}-arrow)`,
    });
    const tooltip = svgElement('title', {});
    tooltip.textContent = conditions.map(describe).join('；');
    line.append(tooltip);
    lines.append(line);
  });
  board.append(lines);

  for (const [id, { x, y }] of positions) {
    const node = nodesById.get(id);
    const card = document.createElement(node ? 'button' : 'div');
    card.className = 'interview-topology-diagram-node';
    card.style.setProperty('--node-x', `${x}px`);
    card.style.setProperty('--node-y', `${y}px`);
    card.style.setProperty('--node-width', `${cardWidth}px`);
    card.style.setProperty('--node-height', `${cardHeight}px`);
    const label = document.createElement('b');
    label.textContent = node
      ? `${id}${id === entry ? ' · 入口' : ''}${branchNodes.has(id) ? ' · 分流' : ''}${node.refines_question_id ? ' · 补问' : ''}`
      : endLabel;
    card.append(label);
    if (node) {
      card.type = 'button';
      card.dataset.nodeId = id;
      card.dataset.selected = String(id === selected);
      card.title = node.candidate_question || node.question_intent || '';
      card.setAttribute('aria-pressed', String(id === selected));
      const summary = document.createElement('span');
      summary.textContent = card.title;
      card.append(summary);
      card.addEventListener('click', () => choose(id));
    }
    board.append(card);
  }
  root.replaceChildren(board);
}

function element(tag, className, value) {
  const node = document.createElement(tag);
  if (className) node.className = className;
  if (value) node.textContent = value;
  return node;
}

export function topologyFields(node, concepts) {
  const list = element('ul', 'interview-topology-field-chips');
  const ids = node.concept_ids || [];
  for (const id of ids) list.append(element('li', '', concepts.get(id)?.label || id));
  if (!ids.length) list.append(element('li', '', '待配置'));
  const fields = element('div', 'interview-topology-collection');
  fields.append(element('span', '', '采集字段'), list);
  return fields;
}

function questionText(node) {
  return node.candidate_question || node.question_intent || '未填写问题';
}

function flowRoutes(rules, nodesById, describe, choose, endLabel) {
  const list = element('ul', 'interview-topology-edges');
  const priority = (rule) => rule.field === 'default' ? Infinity : rule.priority || Infinity;
  const ordered = [...rules].sort((a, b) => priority(a) - priority(b));
  const hasConditions = ordered.some((rule) => rule.field !== 'default');
  for (const rule of ordered) {
    const fallback = rule.field === 'default';
    const route = element('li');
    route.dataset.route = fallback ? 'fallback' : 'condition';
    const condition = fallback ? (hasConditions ? '未命中条件 · 兜底' : '下一步') : describe(rule);
    route.append(element('span', 'interview-topology-route-condition', condition));
    const target = nodesById.get(rule.to_node_id);
    if (target) {
      const link = element('button', 'interview-topology-route-target');
      link.type = 'button';
      link.append(element('span', '', `→ ${target.question_id}`),
        element('span', 'interview-topology-route-question', questionText(target)));
      link.addEventListener('click', () => choose(target.question_id, true));
      route.append(link);
    } else {
      const label = rule.to_node_id === null ? endLabel : `${rule.to_node_id || '下一步'}（不可用）`;
      route.append(element('p', 'interview-topology-route-terminal', `→ ${label}`));
    }
    list.append(route);
  }
  return list;
}

export function renderTopologyFlow(root, { layout, grouped, moduleById, concepts, entry, selected,
  branchNodes, describe, choose, endLabel }) {
  const { nodesById, edges, order, reachable, incoming } = layout;
  const expanded = new Set([...root.querySelectorAll('details[open]')].map((item) => item.dataset.nodeId));
  const flow = document.createDocumentFragment();
  let group;
  let lastSection;
  for (const id of order) {
    const node = nodesById.get(id);
    const inFlow = reachable.has(id);
    const sectionLabel = moduleById.get(id) || '待归类';
    const section = `${inFlow} ${sectionLabel}`;
    if (section !== lastSection) {
      group = element('section', 'interview-topology-flow-module');
      group.append(element('h6', '', sectionLabel));
      flow.append(group);
      lastSection = section;
    }

    const card = element('article', 'interview-topology-node');
    card.dataset.selected = String(id === selected);
    const title = element('button', 'interview-topology-question');
    title.type = 'button';
    title.dataset.nodeId = id;
    title.setAttribute('aria-pressed', String(id === selected));
    const labels = [id];
    if (id === entry) labels.push('入口');
    if (branchNodes.has(id)) labels.push('分流');
    if (incoming.get(id) > 1) labels.push('合流');
    if (node.refines_question_id) labels.push(`补问 ${node.refines_question_id}`);
    if (!inFlow) labels.push('入口未连通');
    title.append(element('span', 'interview-topology-node-label', labels.join(' · ')),
      element('strong', '', questionText(node)));
    title.addEventListener('click', () => choose(id));
    card.append(title, topologyFields(node, concepts));

    const definitions = (node.concept_ids || []).map((field) => concepts.get(field)).filter((field) => field?.definition);
    if (definitions.length) {
      const requirements = element('details', 'interview-topology-requirements');
      requirements.dataset.nodeId = id;
      requirements.open = expanded.has(id);
      requirements.append(element('summary', '', '记录要求'),
        ...definitions.map((field) => element('p', '', `${field.label} · ${field.definition}`)));
      card.append(requirements);
    }

    const rules = grouped.get(id);
    if (rules.length) card.append(flowRoutes(rules, nodesById, describe, choose, endLabel));
    if (!rules.some((rule) => rule.field === 'default')) {
      card.append(element('p', 'interview-topology-missing', '缺少兜底分支'));
    }
    group.append(card);
  }
  if (edges.some((edge) => edge.to === null)) {
    const terminal = element('div', 'interview-topology-end');
    terminal.append(element('span', '', '终点'), element('strong', '', endLabel));
    flow.append(terminal);
  }
  root.replaceChildren(flow);
}
