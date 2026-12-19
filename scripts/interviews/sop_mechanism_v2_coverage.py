"""Freeze development denominators and score physician questions independently."""

from __future__ import annotations

from fractions import Fraction

from scripts.interviews.offline_sop_pipeline import PipelineError
from scripts.interviews.sop_core_study import _digest
from scripts.interviews.sop_dialogue_runtime import _messages


CATALOG_SCHEMA = "interview-evaluation-catalog/v2-candidate"
REFERENCE_SCHEMA = "sop-interview-reference-ledger/v2"
SCOPES = {"current", "other_wound"}
PERIODS = {"past", "current", "planned", "unspecified"}
QUESTION_JUDGE = """
独立评价医护实际对患者提出的问题。输入只提供已发医护问句、目标与此前医生问句；不会提供患者答案。
逐句列出明确询问的目标及属性。对象或时段不符，不计入该目标。指代只能依据此前医生问句解析。
对象或时段凭医生问句无法判断时输出 scope_unclear。只以提问要求计算，确认、澄清同样有效。
必须逐字引用当前医生问句。泛泛询问不能猜为具体属性。允许一个问题覆盖多个明确的属性。
覆核每一个 question，按原顺序返回每个 turn_id。没有匹配时仍须返回空 matches 数组。
只返回 {"questions":[{"turn_id":"T002","matches":[{"target_id":"目标编号","component_id":"属性编号",
"evidence":"医生问句逐字子串","scope":"matched|wrong_scope|scope_unclear"}]}]}。
""".strip()


def validate_catalog(catalog: dict, fields: set[str]) -> dict:
    if catalog.get("schema") != CATALOG_SCHEMA or catalog.get("status") != "pending_clinical_review":
        raise ValueError("评价目录版本或临床审核状态不符。")
    rows = {}
    for row in catalog["targets"]:
        components = row["components"]
        ids = {item["id"] for item in components}
        weights = row["component_weights"]
        if (row["concept_id"] not in fields or row["evaluation_id"] in rows or not components
                or len(ids) != len(components) or set(weights) != ids
                or any(type(weight) is not int or not 0 < weight <= 100 for weight in weights.values())
                or row["review_status"] != catalog["status"] or row["subject_scope"] not in {"patient", "wound"}
                or not set(row["temporal_scope"]) <= PERIODS):
            raise ValueError("评价目录含重复、未登记或无效评价目标。")
        rows[row["evaluation_id"]] = row
    if {row["concept_id"] for row in rows.values()} != fields or len(rows) != len(fields):
        raise ValueError("评价目录必须覆盖现有冻结字段，各字段仅一个评价定义。")
    return rows


def freeze_reference(cases: list[dict], catalog: dict, fields: set[str], *, overrides: dict | None = None) -> dict:
    """Create case targets from reference metadata, without looking at results."""
    definitions = validate_catalog(catalog, fields)
    if overrides is not None and not set(overrides) <= {case["case_id"] for case in cases}:
        raise ValueError("人工预设含不在计划中的病例。")
    frozen = {}
    for case in cases:
        case_id = case["case_id"]
        facts = case["facts"]
        selected = (overrides or {}).get(case_id)
        rows, excluded = [], []
        for name, row in definitions.items():
            relevant = [fact for fact in facts if fact["field"] == row["concept_id"] and fact["scorable"] is True]
            for fact in relevant:
                if fact.get("scope") != "current":
                    excluded.append({"fact_id": fact["id"], "reason": "case_scope_not_resolved_by_default"})
            if selected is not None:
                continue
            periods = sorted({fact["temporal_status"] for fact in relevant if fact["scope"] == "current"})
            if "unspecified" in periods and len(periods) > 1:
                periods.remove("unspecified")
            for period in periods:
                present = any(fact["state"] == "present" for fact in relevant
                              if fact["scope"] == "current" and fact["temporal_status"] == period)
                rows.append({"evaluation_id": name, "scope": "current", "period": period,
                             "subject_label": "本次讨论的伤口" if row["subject_scope"] == "wound" else "本次问诊的患者",
                             "component_ids": [component["id"] for component in row["components"]
                                               if present or not component.get("requires_present_reference")]})
        if selected is not None:
            rows = selected
        result, used = [], set()
        for number, spec in enumerate(rows, 1):
            row = definitions[spec["evaluation_id"]]
            ids = spec["component_ids"]
            weight = row["component_weights"]
            label = spec["subject_label"]
            key = (row["evaluation_id"], spec["scope"], spec["period"], label)
            if (not isinstance(label, str) or not label.strip() or len(label) > 100
                    or spec["scope"] not in SCOPES or (row["subject_scope"] == "patient" and spec["scope"] != "current")
                    or spec["period"] not in row["temporal_scope"] or key in used or not isinstance(ids, list)
                    or not ids or len(ids) != len(set(ids)) or not set(ids) <= weight.keys()):
                raise ValueError("病例适用目标、对象、时段或属性无效。")
            used.add(key)
            result.append({
                "target_id": f"E{number:03d}", "evaluation_id": row["evaluation_id"], "concept_id": row["concept_id"],
                "definition": row["definition"], "subject_scope": row["subject_scope"], "scope": spec["scope"],
                "subject_label": label, "period": spec["period"],
                "components": [{**component, "weight": weight[component["id"]]} for component in row["components"]
                               if component["id"] in ids],
                "reuse_criteria": row["reuse_criteria"], "clarification_criteria": row["clarification_criteria"],
            })
        frozen[case_id] = {"reference_sha256": _digest(facts), "source_revision": case["source_revision"],
                           "target_sha256": _digest(result), "targets": result, "excluded_reference_facts": excluded,
                           "basis": "predeclared_override" if selected is not None else "scorable_reference_metadata",
                           "review_status": "pending_clinical_review"}
    return {"schema": REFERENCE_SCHEMA, "catalog_version": catalog["version"],
            "catalog_sha256": _digest(catalog), "cases": frozen}


def _parse_matches(raw: dict, questions: list[dict], targets: dict) -> list[dict]:
    if not isinstance(raw, dict) or not isinstance(raw.get("questions"), list):
        raise ValueError("question_judge_shape")
    by_id = {item["turn_id"]: item["text"] for item in questions}
    seen = set()
    validated = []
    for item in raw["questions"]:
        turn = item["turn_id"]
        if turn not in by_id or turn in seen or not isinstance(item["matches"], list):
            raise ValueError("question_judge_turn")
        seen.add(turn)
        matches = []
        keys = set()
        for match in item["matches"]:
            pair = match["target_id"], match["component_id"]
            evidence = match["evidence"]
            if (pair in keys or pair[0] not in targets or pair[1] not in targets[pair[0]]
                    or not isinstance(evidence, str) or not evidence.strip() or evidence not in by_id[turn]
                    or match["scope"] not in {"matched", "wrong_scope", "scope_unclear"}):
                raise ValueError("question_judge_evidence_or_target")
            keys.add(pair)
            matches.append(dict(zip(("target_id", "component_id"), pair)) |
                           {"scope": match["scope"], "evidence": evidence})
        validated.append({"turn_id": turn, "matches": matches})
    if seen != by_id.keys():
        raise ValueError("question_judge_missing_turn")
    return validated


def score_questions(turns: list[dict], targets: list[dict], judge) -> dict:
    # The scoring request cannot see any patient reply, disclosure, arm or state.
    questions = [{"turn_id": turn["turn_id"], "text": turn["text"]} for turn in turns
                 if turn["role"] == "doctor" and turn.get("action") == "ask"]
    weights = {target["target_id"]: {item["id"]: item["weight"] for item in target["components"]} for target in targets}
    matched = {}
    errors = []
    for index, question in enumerate(questions):
        batch = [question]
        if not targets:
            continue
        payload = {"prior_doctor_questions": questions[:index], "questions": batch, "targets": targets}
        for attempt in range(2):
            try:
                ratings = _parse_matches(judge(_messages(QUESTION_JUDGE, payload)), batch, weights)
                matched.update({item["turn_id"]: item["matches"] for item in ratings})
                break
            except (PipelineError, OSError, TypeError, ValueError, KeyError):
                if attempt == 0:
                    payload["response_correction"] = "完整返回当前话轮。所有引文须逐字出现在当前问句，编号须来自输入。"
                else:
                    errors.extend(item["turn_id"] for item in batch)
    seen = {}
    for target, values in weights.items():
        seen[target] = {component: [] for component in values}
    cumulative = Fraction(0)
    snapshots = [{"question_number": 0, "covered_components": [],
                  "uncovered_components": [[target, component] for target, components in seen.items()
                                           for component in components], "coverage_points": 0.0}]
    questions_scored = []
    for index, question in enumerate(questions, 1):
        turn = question["turn_id"]
        matches = matched.get(turn, []) if turn not in errors else None
        incremental = Fraction(0)
        repeated_components = []
        if matches is not None:
            for match in matches:
                if match["scope"] != "matched":
                    continue
                target, component = match["target_id"], match["component_id"]
                previous = seen[target][component]
                if not previous:
                    incremental += Fraction(weights[target][component], sum(weights[target].values()))
                else:
                    repeated_components.append([target, component])
                previous.append(turn)
        cumulative += incremental
        questions_scored.append({"turn_id": turn, "question_number": index, "matches": matches,
                                 "previously_asked_components": repeated_components,
                                 "new_coverage_points": float(incremental) if matches is not None else None})
        snapshots.append({
            "turn_id": turn, "question_number": index,
            "covered_components": [[target, component] for target in seen for component, refs in seen[target].items() if refs],
            "uncovered_components": [[target, component] for target in seen for component, refs in seen[target].items() if not refs],
            "coverage_points": float(cumulative), "incomplete_to_here": any(item["turn_id"] in errors for item in questions[:index]),
        })
    complete = sum(all(components.values()) for components in seen.values()) if not errors else None
    return {"cqcr": float(cumulative / len(targets)) if targets and not errors else None,
            "complete_coverage": complete / len(targets) if targets and complete is not None else None,
            "target_count": len(targets), "complete_target_count": complete,
            "coverage_points": float(cumulative) if not errors else None, "scoring_failed_turns": errors,
            "questions": questions_scored, "components": seen, "snapshots": snapshots}
