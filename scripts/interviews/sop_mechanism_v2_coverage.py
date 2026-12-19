"""Freeze development denominators and score physician questions independently."""

from __future__ import annotations

import re
from fractions import Fraction

from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError
from scripts.interviews.sop_core_study import _digest
from scripts.interviews.sop_dialogue_runtime import _messages


CATALOG_SCHEMA = "interview-evaluation-catalog/v2-candidate"
REFERENCE_SCHEMA = "sop-interview-reference-ledger/v2"
SCOPES = {"current", "other_wound"}
PERIODS = {"past", "current", "planned", "unspecified"}
COVERAGE_PROTOCOL = "doctor-question-coverage/numbered-evidence-v2"
QUESTION_JUDGE = """
独立评价当前医生问句明确询问了哪些临床属性。先前医生问句仅用于解析当前指代，不给先前问题打分。
没有提供患者答案。对象或时段不符用 wrong_scope；仅凭医生问句无法判断用 scope_unclear。
确认、澄清可计入；泛泛询问不能猜为具体属性。只选 options 中登记的属性编号。
每个属性最多评价一次，并用当前 question.clauses 中一个片段的编号定位证据。不要抄写问句，也不要回显话轮编号。
只返回 {"matches":[{"component":"A001","clause":"Q1","scope":"matched"}]}。
scope 仅允许 matched、wrong_scope 或 scope_unclear。完全没有相应属性时返回 {"matches":[]}。
""".strip()
MATCH_SCOPES = {"matched", "wrong_scope", "scope_unclear"}
CLAUSE_BOUNDARY = re.compile(r"(?<=[。！？?；;])\s*|[\r\n]+")
RECOVERY = {
    "response_shape": "只返回一个含 matches 数组的 JSON 对象。",
    "match_shape": "每项只填写 component、clause 和 scope。",
    "unknown_component": "component 必须从 options 中复制属性编号。",
    "unknown_clause": "clause 必须从当前问句的 clauses 中复制编号。",
    "unknown_scope": "scope 只使用 matched、wrong_scope 或 scope_unclear。",
    "conflicting_scope": "同一属性保留一项范围判断，勿列互相矛盾的结论。",
}


class CoverageOutputError(ValueError):
    """A validated, non-identifying response error code."""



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


def _options(targets: list[dict]) -> dict[str, dict]:
    options = {}
    for target in targets:
        for component in target["components"]:
            key = f"A{len(options) + 1:03d}"
            options[key] = {
                "target_id": target["target_id"], "component_id": component["id"],
                "target": target["definition"], "attribute": component["definition"],
                "subject": target["subject_label"], "scope": target["scope"], "period": target["period"],
            }
    return options


def _parse_matches(raw: object, clauses: dict[str, str], options: dict[str, dict]) -> list[dict]:
    if not isinstance(raw, dict) or set(raw) != {"matches"} or not isinstance(raw["matches"], list):
        raise CoverageOutputError("response_shape")
    matches = {}
    for match in raw["matches"]:
        if not isinstance(match, dict) or set(match) != {"component", "clause", "scope"}:
            raise CoverageOutputError("match_shape")
        key, clause, scope = match["component"], match["clause"], match["scope"]
        if not isinstance(key, str) or key not in options:
            raise CoverageOutputError("unknown_component")
        if not isinstance(clause, str) or clause not in clauses:
            raise CoverageOutputError("unknown_clause")
        if not isinstance(scope, str) or scope not in MATCH_SCOPES:
            raise CoverageOutputError("unknown_scope")
        if key in matches:
            if matches[key]["scope"] != scope:
                raise CoverageOutputError("conflicting_scope")
            continue
        matches[key] = {**{field: options[key][field] for field in ("target_id", "component_id")},
                        "clause_id": clause, "scope": scope, "evidence": clauses[clause]}
    return list(matches.values())


def _score_question(question: dict, previous: list[dict], options: dict, judge) -> tuple[list[dict] | None, list[str]]:
    pieces = [piece.strip() for piece in CLAUSE_BOUNDARY.split(question["text"]) if piece.strip()]
    clauses = {f"Q{i}": piece for i, piece in enumerate(pieces, 1)}
    payload = {"prior_doctor_questions": previous, "question": {**question, "clauses": clauses}, "options": options}
    issues = []
    for _ in range(2):
        try:
            return _parse_matches(judge(_messages(QUESTION_JUDGE, payload)), clauses, options), issues
        except CoverageOutputError as exc:
            code = str(exc)
        except LLMOutputError:
            code = "model_output_error"
        except (PipelineError, OSError):
            code = "judge_service_error"
        issues.append(code)
        payload["response_correction"] = RECOVERY.get(code, "请按指定 JSON 结构返回，仅引用列出的编号。")
    return None, issues


def score_questions(turns: list[dict], targets: list[dict], judge) -> dict:
    # The scoring request cannot see any patient reply, disclosure, arm or state.
    questions = [{"turn_id": turn["turn_id"], "text": turn["text"]} for turn in turns
                 if turn["role"] == "doctor" and turn.get("action") == "ask"]
    weights = {target["target_id"]: {item["id"]: item["weight"] for item in target["components"]} for target in targets}
    options = _options(targets)
    matched = {}
    errors = []
    issues = {}
    for index, question in enumerate(questions):
        if options:
            turn = question["turn_id"]
            matches, codes = _score_question(question, questions[:index], options, judge)
            if codes:
                issues[turn] = codes
            if matches is None:
                errors.append(turn)
            else:
                matched[turn] = matches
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
    return {"protocol": COVERAGE_PROTOCOL, "attempt_errors_by_turn": issues,
            "cqcr": float(cumulative / len(targets)) if targets and not errors else None,
            "complete_coverage": complete / len(targets) if targets and complete is not None else None,
            "target_count": len(targets), "complete_target_count": complete,
            "coverage_points": float(cumulative) if not errors else None, "scoring_failed_turns": errors,
            "questions": questions_scored, "components": seen, "snapshots": snapshots}
