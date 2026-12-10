"""Validate administrator-reviewed routing rules for the interview sandbox."""

from __future__ import annotations

import re
from collections import Counter, defaultdict, deque
from itertools import combinations, groupby
from math import isfinite
from typing import Any, Sequence

from .interview_simulation_state import WOUND_STATUS_FOLLOWUPS


FIELD_STATES = (
    "known", "missing", "conflicting", "uncertain", "unknown", "declined", "not_applicable",
)
KNOWN_ASSERTIONS = ("present", "absent")
CONDITION_FIELDS = ("state", "assertion_status", "value")
WOUND_DETAILS_PROFILE = "wound_details"
_PRESENCE_QUESTIONS = {
    "wound.pain": "这处伤口现在有疼痛或不适吗？",
    "wound.exudate": "这处伤口现在有渗液吗？",
}
_DETAIL_INTENTS = {"wound.pain": "补问疼痛或不适的感觉和程度", "wound.exudate": "补问渗液的颜色和量"}


class TopologyValidationError(ValueError):
    """A proposed topology cannot be used to start a sandbox session."""

    def __init__(self, errors: list[str]) -> None:
        self.errors = errors
        super().__init__(" ".join(errors))


def _scalar_kind(value: Any) -> str | None:
    if isinstance(value, bool):
        return "boolean"
    if isinstance(value, int) or (isinstance(value, float) and isfinite(value)):
        return "number"
    if isinstance(value, str) and value.strip():
        return "string"
    return None


def _nodes_by_id(nodes: Sequence[dict[str, Any]]) -> dict[str, set[str]]:
    index: dict[str, set[str]] = {}
    for node in nodes:
        review = node.get("review")
        if node.get("review_decision") == "reject" or (isinstance(review, dict) and review.get("decision") == "reject"):
            continue
        node_id = node.get("question_id")
        if not isinstance(node_id, str) or not node_id.strip() or node_id in index:
            raise TopologyValidationError(["候选 SOP 的节点编号缺失或重复。"])
        index[node_id] = set(node.get("concept_ids") or [])
    if not index:
        raise TopologyValidationError(["候选 SOP 没有可用于拓扑的问诊节点。"])
    return index


def sequential_topology(nodes: Sequence[dict[str, Any]]) -> dict[str, Any]:
    question_ids = [node["question_id"] for node in nodes]
    return {
        "entry_node_id": question_ids[0] if question_ids else None,
        "rules": [
            {"from_node_id": source, "to_node_id": target, "field": "default", "operator": "always",
             "concept_id": None, "priority": None, "value": None}
            for source, target in zip(question_ids, [*question_ids[1:], None])
        ],
    }


def wound_detail_topology(
    nodes: list[dict[str, Any]], concepts: Sequence[dict[str, Any]],
) -> tuple[list[dict[str, Any]], dict[str, Any]] | None:
    """Keep all SOP questions on the main path and split out symptom details."""
    defined = {field["concept_id"] for field in concepts if "present" in field.get("allowed_states", [])}
    ids = {node["question_id"] for node in nodes}
    questions = []
    additions = []
    topology = sequential_topology(nodes)
    for node, fallback in zip(nodes, topology["rules"]):
        fields = node["concept_ids"]
        if len(fields) != 1 or fields[0] not in _PRESENCE_QUESTIONS or fields[0] not in defined:
            questions.append(node)
            continue
        concept, = fields
        detail_id = f'{node["question_id"]}.detail'
        if detail_id in ids:
            questions.append(node)
            continue
        ids.add(detail_id)
        questions.extend([
            {**node, "candidate_question": _PRESENCE_QUESTIONS[concept], "review_decision": "pending"},
            {
                **node, "question_id": detail_id, "question_intent": _DETAIL_INTENTS[concept],
                "candidate_question": WOUND_STATUS_FOLLOWUPS[concept], "answer_type": "string",
                "review_decision": "pending", "refines_question_id": node["question_id"],
            },
        ])
        additions.extend([
            {**fallback, "field": "assertion_status", "operator": "eq", "value": "present",
             "concept_id": concept, "priority": 1, "to_node_id": detail_id},
            {**fallback, "from_node_id": detail_id},
        ])
    if not additions:
        return None
    topology["rules"].extend(additions)
    return questions, {**topology, "detail_profile": WOUND_DETAILS_PROFILE}


def questions_on_every_path(topology: dict[str, Any]) -> set[str]:
    """Return questions common to all routes in a validated, acyclic graph."""
    edges = defaultdict(set)
    for rule in topology["rules"]:
        edges[rule["from_node_id"]].add(rule["to_node_id"])
    shared: dict[str | None, set[str]] = {None: set()}

    def common(node: str | None) -> set[str]:
        if node not in shared:
            shared[node] = {node} | set.intersection(*(common(target) for target in edges[node]))
        return shared[node]

    return common(topology["entry_node_id"])


def normalize_workbench_topology(
    topology: Any, nodes: list[dict[str, Any]], concepts: list[dict[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    profile = topology.get("detail_profile") if isinstance(topology, dict) else None
    if profile is None:
        return normalize_topology(topology, nodes, concepts), nodes
    if profile != WOUND_DETAILS_PROFILE:
        raise TopologyValidationError(["拓扑引用了未知的补问配置。"])
    proposal = wound_detail_topology(nodes, concepts)
    if proposal is None:
        raise TopologyValidationError(["当前 SOP 已无可用于该拓扑的疼痛或渗液问题。"])
    expanded, _ = proposal
    normalized = normalize_topology(topology, expanded, concepts)
    common = questions_on_every_path(normalized)
    skipped = [node["question_id"] for node in nodes if node["question_id"] not in common]
    if skipped:
        raise TopologyValidationError([f"有路径会绕过主干问题 {'、'.join(skipped)}，请调整分流后回到主干。"])
    detail_nodes = {node["question_id"]: node for node in expanded if node.get("refines_question_id")}
    for rule in normalized["rules"]:
        detail = detail_nodes.get(rule["to_node_id"])
        if detail and (rule["from_node_id"], rule["concept_id"], rule["field"], rule["value"]) != (
            detail["refines_question_id"], detail["concept_ids"][0], "assertion_status", "present",
        ):
            raise TopologyValidationError([f'{detail["question_id"]} 须在对应症状明确肯定后进入。'])
    examples = branch_examples(normalized, concepts)
    reachable_details = {example["to_node_id"] for cases in examples.values() for example in cases}
    if set(detail_nodes) - reachable_details:
        raise TopologyValidationError(["有条件补问被其他规则挡住，请调整分支优先级。"])
    return {**normalized, "detail_profile": profile}, expanded


def _rule_errors(
    rule: Any, nodes: dict[str, set[str]], catalog: dict[str, dict[str, Any]], label: str,
) -> list[str]:
    if not isinstance(rule, dict):
        return [f"{label}须为对象。"]

    errors = []
    source = rule.get("from_node_id")
    target = rule.get("to_node_id")
    field = rule.get("field")
    concept = rule.get("concept_id")
    operator = rule.get("operator")
    priority = rule.get("priority")
    value = rule.get("value")
    source_valid = isinstance(source, str) and source in nodes
    if not source_valid:
        errors.append(f"{label}引用了无效或已驳回的起点。")
    if "to_node_id" not in rule:
        errors.append(f"{label}须指定可用的目标节点或明确结束。缺少 to_node_id。")
    elif target is not None and (not isinstance(target, str) or target not in nodes):
        actual = type(target).__name__
        if isinstance(target, str) and re.fullmatch(r"(?:Q[0-9]{1,6}|null|none|end|next|finish|default)?", target, re.IGNORECASE):
            actual = repr(target)
        location = f"（起点 {source}）" if source_valid else ""
        errors.append(f"{label}{location}须指定可用的目标节点或明确结束。收到 to_node_id={actual}，结束用 JSON null。")

    if field == "default":
        if operator != "always" or any(item is not None for item in (concept, priority, value)):
            errors.append(f"{label}的默认去向须无条件执行，并且无字段、条件值或优先级。")
        return errors

    if field not in CONDITION_FIELDS:
        errors.append(f"{label}的等于条件字段无效。field 须为 {', '.join(CONDITION_FIELDS)} 之一。")
    if operator != "eq":
        errors.append(f"{label}仅支持等于条件。operator 须为 eq。")
    if type(priority) is not int or priority < 1:
        errors.append(f"{label}的优先级须为正整数。")
    if not isinstance(concept, str) or not source_valid or concept not in nodes[source]:
        errors.append(f"{label}只可引用起点节点采集的字段。")
        return errors
    if field == "state" and value not in FIELD_STATES:
        errors.append(f"{label}的字段状态无效。可用状态为 {', '.join(FIELD_STATES)}。")
    if field == "assertion_status" and value not in KNOWN_ASSERTIONS:
        errors.append(f"{label}的明确断言仅支持肯定或否定。")
    if field == "value":
        kind = _scalar_kind(value)
        expected_kind = catalog.get(concept, {}).get("value_type")
        if kind is None or (expected_kind and expected_kind != kind):
            errors.append(f"{label}的精确值须为有效标量，并且符合该字段的类型。")
    return errors


def _graph_errors(
    entry: str, nodes: dict[str, set[str]], grouped: dict[str, list[dict[str, Any]]],
) -> list[str]:
    errors = []
    edges = {
        node: {rule["to_node_id"] for rule in rules if rule["to_node_id"] is not None}
        for node, rules in grouped.items()
    }
    reachable = {entry}
    queue = deque([entry])
    while queue:
        for target in edges[queue.popleft()] - reachable:
            reachable.add(target)
            queue.append(target)
    if len(reachable) != len(nodes):
        errors.append(f"入口无法到达这些节点：{', '.join(node for node in nodes if node not in reachable)}。")

    incoming = Counter(target for targets in edges.values() for target in targets)
    queue = deque(node for node in nodes if not incoming[node])
    removed = 0
    while queue:
        removed += 1
        for target in edges[queue.popleft()]:
            incoming[target] -= 1
            if incoming[target] == 0:
                queue.append(target)
    if removed != len(nodes):
        errors.append("问诊拓扑存在循环，请为分支配置可结束的路径。")
    return errors


def _condition_key(rule: dict[str, Any]) -> tuple[Any, ...]:
    return rule["concept_id"], rule["field"], _scalar_kind(rule["value"]), rule["value"]


def _collapse_duplicate_conditions(node_id: str, conditions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Keep the first effective rule for each identical predicate."""
    kept = {}
    for rule in conditions:
        predicate = _condition_key(rule)
        first = kept.setdefault(predicate, rule)
        if first["priority"] == rule["priority"] and first["to_node_id"] != rule["to_node_id"]:
            targets = "、".join(item["to_node_id"] or "结束模拟" for item in (first, rule))
            raise TopologyValidationError([
                f"节点 {node_id} 的同一条件在优先级 {rule['priority']} 有多个去向（{targets}）。请保留一个去向。",
            ])
    return list(kept.values())


def normalize_topology(
    topology: Any,
    nodes: Sequence[dict[str, Any]],
    concept_catalog: Sequence[dict[str, Any]] | None = None,
    *, resolve_priority_ties: bool = False, collapse_duplicate_conditions: bool = False,
) -> dict[str, Any]:
    """Return a validated, canonical graph bound to the supplied SOP nodes.

    Each node needs a default route. The graph is acyclic, so following any
    combination of routes eventually reaches an explicit null destination.
    """
    index = _nodes_by_id(nodes)
    if not isinstance(topology, dict) or not isinstance(topology.get("rules"), list):
        raise TopologyValidationError(["拓扑须包含入口节点和分支规则列表。"])
    entry = topology.get("entry_node_id")
    if not isinstance(entry, str) or entry not in index:
        raise TopologyValidationError(["拓扑入口须为可用的问诊节点。"])
    catalog = {definition["concept_id"]: definition for definition in concept_catalog or []}

    errors = []
    grouped: dict[str, list[dict[str, Any]]] = {node: [] for node in index}
    for position, rule in enumerate(topology["rules"], 1):
        rule_errors = _rule_errors(rule, index, catalog, f"第 {position} 条规则")
        errors.extend(rule_errors)
        if not rule_errors:
            grouped[rule["from_node_id"]].append({
                key: rule.get(key) for key in (
                    "from_node_id", "concept_id", "field", "operator", "value", "to_node_id", "priority",
                )
            })
    if errors:
        raise TopologyValidationError(errors)

    normalized = []
    for node_id, rules in grouped.items():
        defaults = [rule for rule in rules if rule["field"] == "default"]
        conditions = sorted((rule for rule in rules if rule["field"] != "default"), key=lambda rule: rule["priority"])
        if len(defaults) != 1:
            errors.append(f"节点 {node_id} 须有且仅有一个默认去向。")
        if len({_condition_key(rule) for rule in conditions}) != len(conditions):
            if collapse_duplicate_conditions:
                try:
                    conditions = _collapse_duplicate_conditions(node_id, conditions)
                except TopologyValidationError as exc:
                    errors.extend(exc.errors)
                    continue
            else:
                errors.append(f"节点 {node_id} 存在重复条件。")
        priorities = {rule["priority"] for rule in conditions}
        if len(priorities) != len(conditions):
            if resolve_priority_ties:
                try:
                    conditions = _resolve_priority_ties(node_id, conditions, catalog)
                except TopologyValidationError as exc:
                    errors.extend(exc.errors)
            else:
                errors.append(f"节点 {node_id} 的条件优先级须各不相同。")
        grouped[node_id] = conditions + defaults
        normalized.extend(grouped[node_id])
    if errors:
        raise TopologyValidationError(errors)
    errors = _graph_errors(entry, index, grouped)
    if errors:
        raise TopologyValidationError(errors)
    return {"entry_node_id": entry, "rules": normalized}


def _condition_matches(rule: dict[str, Any], state: dict[str, Any]) -> bool:
    field = rule["field"]
    expected = rule["value"]
    if field == "state":
        return state.get("state", "missing") == expected
    actual = state.get(field)
    return state.get("state") == "known" and _scalar_kind(actual) == _scalar_kind(expected) and actual == expected


def choose_transition(
    topology: dict[str, Any], node_id: str, concept_states: Sequence[dict[str, Any]],
) -> dict[str, Any]:
    """Match the first condition for this node and fall back to its default."""
    states = {item["concept_id"]: item for item in concept_states}
    for rule in topology["rules"]:
        if rule["from_node_id"] != node_id:
            continue
        if rule["field"] == "default" or _condition_matches(rule, states.get(rule["concept_id"], {})):
            return rule
    raise TopologyValidationError(["当前节点缺少默认去向，请重新核对拓扑。"])


def _condition_examples(conditions: list[dict[str, Any]], definition: dict[str, Any]) -> list[dict[str, Any]]:
    """Represent the distinct values that can affect the equality conditions."""
    allowed = set(definition.get("allowed_states", (*FIELD_STATES, *KNOWN_ASSERTIONS)))
    states = [{"state": state} for state in FIELD_STATES
              if state != "known" and (state in allowed or state in {"missing", "conflicting"})]
    observed_values = [rule["value"] for rule in conditions if rule["field"] == "value"]
    if definition.get("value_type") == "boolean":
        known = {"present": [True], "absent": [False, None]}
    else:
        kind = definition.get("value_type")
        if kind == "number":
            other = next(value for value in range(len(observed_values) + 1) if value not in observed_values)
        else:
            other = "其他"
            while other in observed_values:
                other += "情况"
        values = [*observed_values, other]
        known = {"present": values, "absent": [*values, None]}
    states.extend({"state": "known", "assertion_status": assertion, "value": value}
                  for assertion, values in known.items() if assertion in allowed for value in values)
    return states


def _resolve_priority_ties(
    node_id: str, conditions: list[dict[str, Any]], catalog: dict[str, dict[str, Any]],
) -> list[dict[str, Any]]:
    """Reorder equal priorities only when all their possible orders route identically."""
    by_concept = defaultdict(list)
    for rule in conditions:
        by_concept[rule["concept_id"]].append(rule)
    examples = {concept: _condition_examples(rules, catalog.get(concept, {})) for concept, rules in by_concept.items()}
    remaining = {concept: set(range(len(states))) for concept, states in examples.items()}
    for priority, tier in groupby(conditions, key=lambda rule: rule["priority"]):
        matches = []
        for rule in tier:
            concept = rule["concept_id"]
            hits = {index for index in remaining[concept] if _condition_matches(rule, examples[concept][index])}
            if hits:
                matches.append((rule, concept, hits))
        for (first, first_concept, left), (second, second_concept, right) in combinations(matches, 2):
            if first["to_node_id"] == second["to_node_id"]:
                continue
            if first_concept != second_concept or left & right:
                targets = "、".join(rule["to_node_id"] or "结束模拟" for rule in (first, second))
                raise TopologyValidationError([
                    f"节点 {node_id} 的优先级 {priority} 有条件可同时匹配，去向为 {targets}。请明确先匹配哪条条件。",
                ])
        # An answer reaches the next tier only when it misses every rule in this one.
        for _, concept, hits in matches:
            remaining[concept].difference_update(hits)
        if any(not states for states in remaining.values()):
            break
    return [{**rule, "priority": position} for position, rule in enumerate(conditions, 1)]


def branch_examples(topology: dict[str, Any], concept_catalog: Sequence[dict[str, Any]]) -> dict[str, list[dict[str, Any]]]:
    """Find field states that lead to distinct destinations after applying rule priority."""
    grouped = defaultdict(list)
    catalog = {definition["concept_id"]: definition for definition in concept_catalog}
    for rule in topology["rules"]:
        grouped[rule["from_node_id"]].append(rule)

    destinations: dict[str, dict[str | None, list[dict[str, Any]]]] = {}
    for node, rules in grouped.items():
        conditions = defaultdict(list)
        for rule in rules:
            if rule["field"] != "default":
                conditions[rule["concept_id"]].append(rule)
        remaining = {concept: _condition_examples(entries, catalog.get(concept, {}))
                     for concept, entries in conditions.items()}
        targets = destinations[node] = {}
        # Later rules only see field states that missed all earlier conditions.
        for rule in rules:
            target = rule["to_node_id"]
            if rule["field"] == "default":
                targets.setdefault(target, [{"concept_id": concept, **states[0]} for concept, states in remaining.items()])
                break
            concept = rule["concept_id"]
            examples = remaining[concept]
            unmatched = [state for state in examples if not _condition_matches(rule, state)]
            if len(examples) != len(unmatched) and target not in targets:
                matched = next(state for state in examples if _condition_matches(rule, state))
                targets[target] = [{"concept_id": field, **(matched if field == concept else states[0])}
                                   for field, states in remaining.items()]
            if not unmatched:
                break
            remaining[concept] = unmatched

    reachable = set()
    queued = [topology["entry_node_id"]]
    while queued:
        node = queued.pop()
        if node in reachable:
            continue
        reachable.add(node)
        queued.extend(target for target in destinations[node] if target is not None)
    return {
        node: [{"to_node_id": target, "states": states} for target, states in targets.items()]
        for node, targets in destinations.items() if node in reachable and len(targets) > 1
    }


def branching_nodes(topology: dict[str, Any], concept_catalog: Sequence[dict[str, Any]]) -> list[str]:
    return list(branch_examples(topology, concept_catalog))
