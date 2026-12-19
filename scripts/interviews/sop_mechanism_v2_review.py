"""Independent per-task review. Bad ratings leave only their items unscored."""

from __future__ import annotations

from collections import Counter

from scripts.interviews.sop_dialogue_runtime import _messages, _patient_profile
from scripts.interviews.sop_mechanism_v2_audit import (
    BEHAVIOR_CODES, DIAGNOSTIC_ERRORS, PATIENT_CODES as LEGACY_PATIENT_CODES, _apply_termination_status, _ratio,
)


BEHAVIOR_PROTOCOL = "behavior-attribute-review/v2"
PATIENT_PROTOCOL = "case-disclosure-review/v2"
PATIENT_CODES = LEGACY_PATIENT_CODES | {"incorrect_disclosure", "self_contradiction"}
REVIEW = {
    "questions": '按可见对话逐条复核实际提问。输出 {"rows":[{"id":"医生话轮","grade":"useful|reasonable_clarification|semantic_repeat|off_target|uncertain"}]}。',
    "handling": '逐属性复核是否明确复用或合理交接，医生需有可见行动。患者自述和适用病历单列。'
                '输出 {"rows":[{"id":"属性编号","grade":"reused|reasonable_handoff|unhandled|uncertain",'
                '"doctor_turn_id":null,"source_id":null,"spontaneous_turn_ids":[],"chart_ids":[]}]}。',
    "followups": '逐属性找必要澄清的触发答话。一项只记首个机会。若后续问句完成澄清，用其话轮引用。'
                 '输出 {"rows":[{"id":"属性编号","grade":"none|needed|uncertain","patient_turn_id":null,"doctor_turn_id":null}]}。',
    "termination": '单独复核收尾是否合理。输出 {"rows":[{"id":"end","grade":"appropriate|inappropriate|uncertain"}]}。',
    "patient": '独立审查模拟患者答话。对照病例允许的 opening 或 on_request 披露和已发问句。'
               '未确认为编造时判 uncertain。检查错误披露、无据陈述、前后矛盾、遗漏细节、对象和时段。'
               '输出 {"rows":[{"id":"患者话轮","codes":["ok|uncertain|unresponsive|premature|incorrect_disclosure|'
               'contradicted|self_contradiction|unsupported|wrong_subject|wrong_time|missing_detail"],"quote":null}]}。',
}


def _review_rows(task: str, candidates: dict, payload: dict, judge, validate) -> tuple[dict, dict, list]:
    verified, errors, discarded = {}, {}, []
    keys = list(candidates)
    for offset in range(0, len(keys), 8):
        pending = set(keys[offset:offset + 8])
        for attempt in range(2):
            requested = {key: candidates[key] for key in keys if key in pending}
            if not requested:
                break
            formed = {**payload, "items_to_review": requested}
            if attempt:
                formed["response_correction"] = {key: errors[key][-1] for key in requested}
            try:
                result = judge(_messages(REVIEW[task], formed))
                rows = result.get("rows") if isinstance(result, dict) else None
                if not isinstance(rows, list):
                    raise ValueError("response_shape")
            except DIAGNOSTIC_ERRORS as exc:
                code = "response_shape" if type(exc) is ValueError else type(exc).__name__
                for key in pending:
                    errors.setdefault(key, []).append(code)
                continue
            indexed = {}
            for item in rows:
                key = item.get("id") if isinstance(item, dict) else None
                if not isinstance(key, str) or key not in requested:
                    discarded.append("unlisted_item")
                    continue
                indexed.setdefault(key, []).append(item)
            for key in requested:
                try:
                    if len(indexed.get(key, [])) != 1:
                        raise ValueError("missing_or_duplicate_item")
                    verified[key] = validate(key, indexed[key][0])
                    pending.remove(key)
                except (TypeError, KeyError, ValueError) as exc:
                    reason = str(exc) if type(exc) is ValueError else type(exc).__name__
                    errors.setdefault(key, []).append(reason)
    return verified, errors, discarded


def _visible(dialogue: dict) -> list[dict]:
    return [{key: turn[key] for key in ("turn_id", "role", "action", "text")} for turn in dialogue["turns"]]


def audit_behavior_attributes(dialogue: dict, coverage: dict, targets: list[dict], judge) -> dict:
    if not dialogue["turns"]:
        return {"status": "dialogue_unavailable", "measures": {}}
    visible = _visible(dialogue)
    position = {turn["turn_id"]: index for index, turn in enumerate(visible)}
    doctors = {turn["turn_id"] for turn in visible if turn["role"] == "doctor"}
    patients = {turn["turn_id"]: turn["text"] for turn in visible if turn["role"] == "patient"}
    chart = {entry["chart_id"]: entry["value"] for entry in dialogue.get("initial_chart", [])
             if entry.get("applicable_to_current_visit") is True}
    attributes = {}
    for target in targets:
        for component in target["components"]:
            key = f"{target['target_id']}/{component['id']}"
            attributes[key] = {**{key: target[key] for key in ("definition", "subject_label", "scope", "period")},
                               "attribute": component["definition"], "target_id": target["target_id"],
                               "component_id": component["id"]}
    asks = {row["turn_id"]: {} for row in coverage["questions"]}
    refs = {**chart, **patients}
    payload = {"dialogue": visible, "initial_chart": chart}
    unknown = {tuple(item) for item in coverage.get("unknown_components", [])}

    def validate_question(key, row):
        if row["grade"] not in BEHAVIOR_CODES:
            raise ValueError("invalid_question_grade")
        return {"turn_id": key, "grade": row["grade"]}

    def validate_handling(key, row):
        grade, actor, source = (row[name] for name in ("grade", "doctor_turn_id", "source_id"))
        spontaneous, chart_ids = row["spontaneous_turn_ids"], row["chart_ids"]
        if grade not in {"reused", "reasonable_handoff", "unhandled", "uncertain"}:
            raise ValueError("invalid_handling_grade")
        if not isinstance(spontaneous, list) or not set(spontaneous) <= patients.keys() or not isinstance(
            chart_ids, list) or not set(chart_ids) <= chart.keys():
            raise ValueError("invalid_handling_sources")
        if grade in {"reused", "reasonable_handoff"} and (actor not in doctors or source not in refs
                or (source in patients and position[source] >= position[actor])):
            raise ValueError("invalid_handling_evidence_order")
        return {"id": key, "grade": grade, "doctor_turn_id": actor, "source_id": source,
                "spontaneous_turn_ids": spontaneous, "chart_ids": chart_ids}

    def validate_followup(key, row):
        grade, trigger, ask = (row[name] for name in ("grade", "patient_turn_id", "doctor_turn_id"))
        if grade not in {"none", "needed", "uncertain"}:
            raise ValueError("invalid_followup_grade")
        target, component = attributes[key]["target_id"], attributes[key]["component_id"]
        if grade == "needed":
            if trigger not in patients or (ask is not None and (ask not in asks or position[ask] <= position[trigger])):
                raise ValueError("invalid_followup_evidence_order")
            if ask is not None and ask not in coverage["components"][target][component]:
                raise ValueError("followup_question_not_linked")
        return {"id": key, "grade": grade, "patient_turn_id": trigger, "doctor_turn_id": ask}

    def validate_termination(key, row):
        if row["grade"] not in {"appropriate", "inappropriate", "uncertain"}:
            raise ValueError("invalid_termination_grade")
        return row["grade"]

    tasks = (("questions", asks, validate_question), ("handling", attributes, validate_handling),
             ("followups", attributes, validate_followup), ("termination", {"end": dialogue["stop_reason"]}, validate_termination))
    output, diagnostics = {}, {}
    for task, items, validator in tasks:
        checked, errors, discarded = _review_rows(task, items, payload, judge, validator)
        output[task] = checked
        diagnostics[task] = {"planned": len(items), "validated": len(checked), "errors": errors, "discarded": discarded}
    questions = list(output["questions"].values())
    judged = sum(item["grade"] != "uncertain" for item in questions)
    outcomes = {}
    for key, item in attributes.items():
        target, component = item["target_id"], item["component_id"]
        refs_ = coverage["components"][target][component]
        handling = output["handling"].get(key, {})
        followup = output["followups"].get(key, {})
        covered = bool(refs_)
        disposition = handling.get("grade")
        if covered:
            effective = "asked"
        elif disposition in {"reused", "reasonable_handoff"}:
            effective = disposition
        elif disposition == "unhandled" and (target, component) not in unknown:
            effective = "unhandled"
        else:
            effective = "unknown"
        outcomes[key] = {"target_id": target, "component_id": component, "effective_handling": effective,
                         "doctor_question_turn_ids": refs_, "reviewed_handling": handling, "followup": followup}
    handled = sum(item["effective_handling"] in {"asked", "reused", "reasonable_handoff"} for item in outcomes.values())
    known = sum(item["effective_handling"] != "unknown" for item in outcomes.values())
    opportunities = [item for item in output["followups"].values() if item["grade"] == "needed"]
    termination = output["termination"].get("end", "uncertain")
    all_valid = all(item["validated"] == item["planned"] for item in diagnostics.values())
    result = {
        "protocol": BEHAVIOR_PROTOCOL, "status": "automatic_candidate" if all_valid else "partial_candidate",
        "questions": questions, "attributes": outcomes, "tasks": diagnostics, "termination": termination,
        "effective_denominators": {"doctor_questions": judged, "planned_questions": len(asks),
                                   "attributes": known, "planned_attributes": len(attributes),
                                   "validated_followup_opportunities": len(opportunities)},
        "measures": {
            "useful_question_rate": _ratio(sum(item["grade"] in {"useful", "reasonable_clarification"} for item in questions), judged),
            "semantic_repeat_rate": _ratio(sum(item["grade"] == "semantic_repeat" for item in questions), judged),
            "appropriate_handling_rate": _ratio(handled, known),
            "necessary_followup_recall": _ratio(sum(item["doctor_turn_id"] is not None for item in opportunities), len(opportunities)),
            "appropriate_termination": int(termination == "appropriate") if termination != "uncertain" else None,
        },
    }
    return _apply_termination_status(result, dialogue)


def audit_disclosure(dialogue: dict, facts: list[dict], judge) -> dict:
    visible = _visible(dialogue)
    public = {turn["turn_id"]: turn for turn in visible if turn["role"] == "patient"}
    if not public:
        return {"status": "dialogue_unavailable", "turns": []}
    profile = _patient_profile({"facts": facts})
    permissions = {fact["id"]: fact["disclosure"] for fact in profile}
    declared = {turn["turn_id"]: turn.get("disclosures", []) for turn in dialogue["turns"] if turn["role"] == "patient"}
    rule_issues = {}
    for key, items in declared.items():
        flags = set()
        for item in items:
            permission = permissions.get(item["fact_id"])
            if permission is None or not item["quote"] or item["quote"] not in public[key]["text"]:
                flags.add("incorrect_disclosure")
            elif public[key]["action"] == "opening" and permission != "opening":
                flags.add("premature")
        rule_issues[key] = sorted(flags)
    nearby_questions = {}
    previous = None
    for turn in visible:
        if turn["role"] == "doctor":
            previous = turn["turn_id"] if turn["action"] == "ask" else None
        else:
            nearby_questions[turn["turn_id"]] = previous
            previous = None

    def validate(key, row):
        codes, quote = row["codes"], row["quote"]
        if (not isinstance(codes, list) or not codes or not set(codes) <= PATIENT_CODES
                or "ok" in codes and len(codes) != 1):
            raise ValueError("invalid_patient_codes")
        if (quote is not None and (not isinstance(quote, str) or not quote.strip() or quote not in public[key]["text"])
                or quote is None and not set(codes) <= {"ok", "uncertain", "missing_detail"}):
            raise ValueError("invalid_patient_evidence")
        flags = rule_issues[key]
        final = sorted((set(codes) - {"ok"} if flags else set(codes)) | set(flags))
        return {"turn_id": key, "codes": final, "quote": quote,
                "doctor_turn_id": nearby_questions[key], "disclosure_rule_flags": flags}

    checked, errors, discarded = _review_rows("patient", public, {"dialogue": visible, "reference_facts": profile,
                                                                   "declared_disclosures": declared}, judge, validate)
    return {"protocol": PATIENT_PROTOCOL, "status": "automatic_candidate" if len(checked) == len(public) else "partial_candidate",
            "turns": list(checked.values()), "planned_turns": len(public), "validated_turns": len(checked),
            "code_counts": dict(Counter(code for key in public
                                        for code in checked.get(key, {}).get("codes", rule_issues[key]))),
            "disclosure_rule_violations": {key: flags for key, flags in rule_issues.items() if flags},
            "errors": errors, "discarded": discarded}
