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

export function renderTopologyDiagram(root, { nodes, grouped, entry, selected, branchNodes, choose, describe }) {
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
  if (!layers) {
    const message = document.createElement('p');
    message.className = 'interview-empty';
    message.textContent = '流程存在循环。调整分支清单中的规则后，可重新查看连线图。';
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
      : '结束问诊';
    card.append(label);
    if (node) {
      card.type = 'button';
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
