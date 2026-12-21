"""Independent per-task review. Bad ratings leave only their items unscored."""

from __future__ import annotations

from collections import Counter

from scripts.interviews.sop_dialogue_runtime import _messages, _patient_profile
from scripts.interviews.sop_mechanism_v2_audit import (
    BEHAVIOR_CODES, DIAGNOSTIC_ERRORS, PATIENT_CODES as LEGACY_PATIENT_CODES, _apply_termination_status, _ratio,
)


BEHAVIOR_PROTOCOL = "behavior-attribute-review/v3"
PATIENT_PROTOCOL = "case-disclosure-review/v2"
PATIENT_CODES = LEGACY_PATIENT_CODES | {"incorrect_disclosure", "self_contradiction", "unknown_answer", "declined_answer"}
REVIEW = {
    "questions": '按实际发出的问句逐条复核。只有此前已发过同对象、时段及属性的问句，本问又没有新属性或有价值的澄清时，'
                 '才判 semantic_repeat。有具体新缺口的澄清判 reasonable_clarification。'
                 '患者曾主动说过某事实，或当前患者答错或拒答，均不能单独作为重复依据。'
                 '判 semantic_repeat 时，prior_turn_id 必须是此前同意图的医生问句话轮。'
                 '输出 {"rows":[{"id":"医生话轮","grade":"useful|reasonable_clarification|semantic_repeat|off_target|uncertain",'
                 '"prior_turn_id":null}]}。',
    "handling": '逐属性复核是否明确复用或合理交接，医生需有可见行动。患者自述和适用病历单列。'
                '输出 {"rows":[{"id":"属性编号","grade":"reused|reasonable_handoff|unhandled|uncertain",'
                '"doctor_turn_id":null,"source_id":null,"spontaneous_turn_ids":[],"chart_ids":[]}]}。',
    "followups": '逐属性依据给定 clarification_criteria，检查此前实际患者答话是否存在需要澄清的具体缺口、歧义或冲突。'
                 '必要性以触发当时可见信息判断，与医生后来是否提问无关。一项只记首个机会。'
                 'needed 必须给出患者触发话轮，none 表示没有机会，uncertain 表示无法判断。'
                 '输出 {"rows":[{"id":"属性编号","grade":"none|needed|uncertain","patient_turn_id":null}]}。',
    "fulfillment": '机会已独立成立。根据该属性、触发话轮及其后的实际问句，判断是否进行了针对该缺口的澄清。'
                   '不需要患者回答正确。fulfilled 必须指定后续相关医生问句。unfulfilled 表示未找到，uncertain 表示无法核实。'
                   '输出 {"rows":[{"id":"属性编号","grade":"fulfilled|unfulfilled|uncertain","doctor_turn_id":null}]}。',
    "termination": '根据实际可见对话单独判断问诊结束是否合理。预算耗尽或固定调度完成本身无法证明临床合理。'
                   '内部交接计划未向患者发出时不能视为患者已收到结束说明。'
                   '输出 {"rows":[{"id":"end","grade":"appropriate|inappropriate|uncertain"}]}。',
    "sufficiency": '按照给定适用目标及此前可见问答，单独判断信息采集是否充分。存在需进一步核对的问题判 insufficient，'
                   '无法判断时用 uncertain；不要仅根据程序完成或问诊覆盖率判断。'
                   '输出 {"rows":[{"id":"end","grade":"sufficient|insufficient|uncertain"}]}。',
    "patient": '独立审查模拟患者答话。对照病例允许的 opening 或 on_request 披露和已发问句。'
               '未确认为编造时判 uncertain。检查错误披露、无据陈述、前后矛盾、遗漏细节、对象和时段。'
               '输出 {"rows":[{"id":"患者话轮","codes":["ok|uncertain|unresponsive|premature|incorrect_disclosure|'
               'contradicted|self_contradiction|unsupported|wrong_subject|wrong_time|missing_detail|unknown_answer|declined_answer"],"quote":null}]}。'
               '明确说不知道用 unknown_answer，明确拒绝回答用 declined_answer，两者必须引用患者原话。',
}


def _review_rows(task: str, candidates: dict, payload: dict, judge, validate, *,
                 retained: dict | None = None) -> tuple[dict, dict, list]:
    verified, errors, discarded = dict(retained or {}), {}, []
    keys = [key for key in candidates if key not in verified]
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


def review_question_behavior(dialogue: dict, judge) -> tuple[dict, dict, list]:
    visible = _visible(dialogue)
    order = {row["turn_id"]: index for index, row in enumerate(visible)
             if row["role"] == "doctor" and row["action"] == "ask"}
    asks = {key: {} for key in order}

    def validate_question(key, row):
        grade, prior = row["grade"], row.get("prior_turn_id")
        if grade not in BEHAVIOR_CODES:
            raise ValueError("invalid_question_grade")
        if grade == "semantic_repeat" and (not isinstance(prior, str) or prior not in order or order[prior] >= order[key]):
            raise ValueError("repeat_reference_not_prior_doctor_question")
        return {"turn_id": key, "grade": grade, "prior_turn_id": prior if grade == "semantic_repeat" else None}

    return _review_rows("questions", asks, {"dialogue": visible}, judge, validate_question)


def audit_behavior_attributes(dialogue: dict, coverage: dict, targets: list[dict], judge, *,
                              question_review: tuple[dict, dict, list] | None = None,
                              prior: dict | None = None) -> dict:
    if not dialogue["turns"]:
        planned = sum(len(target["components"]) for target in targets)
        return {"status": "dialogue_unavailable", "measures": {},
                "handling_bounds": [0.0, 1.0] if planned else None,
                "effective_denominators": {"attributes": 0, "planned_attributes": planned},
                "followup_counts": {"opportunity_grades": {"none": 0, "needed": 0, "uncertain": 0, "missing": planned},
                                    "opportunities": 0, "fulfilled": 0, "unfulfilled": 0, "pending": 0,
                                    "unknown_opportunity_attributes": planned}}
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
                               "component_id": component["id"],
                               "clarification_criteria": target.get("clarification_criteria", ""),
                               "reuse_criteria": target.get("reuse_criteria", "")}
    asks = {row["turn_id"]: {} for row in coverage["questions"]}
    refs = {**chart, **patients}
    payload = {"dialogue": visible, "initial_chart": chart}
    unknown = {tuple(item) for item in coverage.get("unknown_components", [])}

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
        grade, trigger = (row[name] for name in ("grade", "patient_turn_id"))
        if grade not in {"none", "needed", "uncertain"}:
            raise ValueError("invalid_followup_grade")
        if grade == "needed" and trigger not in patients:
            raise ValueError("invalid_followup_trigger")
        return {"id": key, "grade": grade, "patient_turn_id": trigger}

    def validate_termination(key, row):
        if row["grade"] not in {"appropriate", "inappropriate", "uncertain"}:
            raise ValueError("invalid_termination_grade")
        return row["grade"]

    def validate_sufficiency(key, row):
        if row["grade"] not in {"sufficient", "insufficient", "uncertain"}:
            raise ValueError("invalid_sufficiency_grade")
        return row["grade"]

    tasks = (("handling", attributes, validate_handling),
             ("followups", attributes, validate_followup),
             ("termination", {"end": {"stop_reason": dialogue["stop_reason"],
                                       "patient_visible_finish": any(turn["role"] == "doctor" and turn["action"] == "finish"
                                                                     for turn in visible)}}, validate_termination),
             ("sufficiency", {"end": {"applicable_attributes": attributes}}, validate_sufficiency))
    if prior is not None:
        original_tasks = prior["tasks"]
        question_review = ({row["turn_id"]: row for row in prior["questions"]}, original_tasks["questions"]["errors"],
                           original_tasks["questions"]["discarded"])
    checked, errors, discarded = question_review if question_review is not None else review_question_behavior(dialogue, judge)
    output = {"questions": checked}
    diagnostics = {"questions": {"planned": len(asks), "validated": len(checked),
                                 "errors": errors, "discarded": discarded}}
    for task, items, validator in tasks:
        if prior is not None and task != "followups":
            if task == "handling":
                output[task] = {key: item["reviewed_handling"] for key, item in prior["attributes"].items()
                                if item["reviewed_handling"]}
            else:
                output[task] = {"end": prior[task]} if original_tasks[task]["validated"] else {}
            diagnostics[task] = original_tasks[task]
            continue
        retained = None
        if prior is not None:
            retained = {key: {name: value for name, value in item["followup"].items() if name != "fulfillment"}
                        for key, item in prior["attributes"].items() if item["followup"]}
        checked, errors, discarded = _review_rows(task, items, payload, judge, validator, retained=retained)
        output[task] = checked
        diagnostics[task] = {"planned": len(items), "validated": len(checked), "errors": errors, "discarded": discarded}
    opportunities = {}
    for key, item in output["followups"].items():
        if item["grade"] != "needed":
            continue
        trigger = item["patient_turn_id"]
        opportunities[key] = {**attributes[key], **item,
                              "subsequent_doctor_turn_ids": [turn for turn in asks if position[turn] > position[trigger]]}

    def validate_fulfillment(key, row):
        grade, ask = row["grade"], row["doctor_turn_id"]
        if grade not in {"fulfilled", "unfulfilled", "uncertain"}:
            raise ValueError("invalid_followup_fulfillment_grade")
        if grade == "fulfilled":
            if ask not in opportunities[key]["subsequent_doctor_turn_ids"]:
                raise ValueError("invalid_followup_evidence_order")
            attribute = attributes[key]
            if ask not in coverage["components"][attribute["target_id"]][attribute["component_id"]]:
                raise ValueError("followup_question_not_linked")
        return {"grade": grade, "doctor_turn_id": ask}

    # No later question is deterministic non-fulfillment. For every other
    # opportunity review fulfillment separately; failed linkage cannot erase it.
    remaining = {key: item for key, item in opportunities.items() if item["subsequent_doctor_turn_ids"]}
    retained = None
    if prior is not None:
        retained = {}
        for key in remaining:
            previous = prior["attributes"][key]["followup"].get("fulfillment")
            previous_errors = original_tasks["fulfillment"]["errors"]
            if previous and (previous["grade"] != "uncertain" or key not in previous_errors):
                retained[key] = previous
    fulfilled, errors, discarded = _review_rows("fulfillment", remaining, payload, judge, validate_fulfillment, retained=retained)
    for key in opportunities.keys() - remaining.keys():
        fulfilled[key] = {"grade": "unfulfilled", "doctor_turn_id": None}
    diagnostics["fulfillment"] = {"planned": len(opportunities), "validated": len(fulfilled),
                                  "errors": errors, "discarded": discarded}
    questions = list(output["questions"].values())
    judged = sum(item["grade"] != "uncertain" for item in questions)
    outcomes = {}
    for key, item in attributes.items():
        target, component = item["target_id"], item["component_id"]
        refs_ = coverage["components"][target][component]
        handling = output["handling"].get(key, {})
        followup = output["followups"].get(key, {})
        if key in opportunities:
            followup = {**followup, "fulfillment": fulfilled.get(key, {"grade": "uncertain", "doctor_turn_id": None})}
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
    grades = Counter(output["followups"].get(key, {}).get("grade", "missing") for key in attributes)
    fulfillment_counts = Counter(fulfilled.get(key, {}).get("grade", "uncertain") for key in opportunities)
    done = fulfillment_counts["fulfilled"]
    pending = fulfillment_counts["uncertain"]
    unfulfilled = fulfillment_counts["unfulfilled"]
    total = len(opportunities)
    unknown_opportunities = grades["uncertain"] + grades["missing"]
    termination = output["termination"].get("end", "uncertain")
    all_valid = all(item["validated"] == item["planned"] for item in diagnostics.values())
    result = {
        "protocol": BEHAVIOR_PROTOCOL, "status": "automatic_candidate" if all_valid else "partial_candidate",
        "questions": questions, "attributes": outcomes, "tasks": diagnostics, "termination": termination,
        "sufficiency": output["sufficiency"].get("end", "uncertain"),
        "followup_counts": {"opportunity_grades": {key: grades[key] for key in ("none", "needed", "uncertain", "missing")},
                            "opportunities": total, "fulfilled": done, "unfulfilled": unfulfilled, "pending": pending,
                            "recall_bounds_established": [done / total, (done + pending) / total] if total else None,
                            "unknown_opportunity_attributes": unknown_opportunities},
        "handling_bounds": [handled / len(attributes), (handled + len(attributes) - known) / len(attributes)]
        if attributes else None,
        "effective_denominators": {"doctor_questions": judged, "planned_questions": len(asks),
                                   "attributes": known, "planned_attributes": len(attributes),
                                   "validated_followup_opportunities": total},
        "measures": {
            "useful_question_rate": _ratio(sum(item["grade"] in {"useful", "reasonable_clarification"} for item in questions), judged),
            "semantic_repeat_rate": _ratio(sum(item["grade"] == "semantic_repeat" for item in questions), judged),
            "appropriate_handling_rate": _ratio(handled, known),
            "necessary_followup_recall": _ratio(done, total) if not pending else None,
            "appropriate_termination": int(termination == "appropriate") if termination != "uncertain" else None,
        },
    }
    return _apply_termination_status(result, dialogue)


def audit_disclosure(dialogue: dict, facts: list[dict], judge, *, prior: dict | None = None) -> dict:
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

    retained = None if prior is None else {row["turn_id"]: row for row in prior["turns"] if row["turn_id"] in public}
    checked, errors, discarded = _review_rows("patient", public, {"dialogue": visible, "reference_facts": profile,
                                                                   "declared_disclosures": declared}, judge, validate, retained=retained)
    return {"protocol": PATIENT_PROTOCOL, "status": "automatic_candidate" if len(checked) == len(public) else "partial_candidate",
            "turns": list(checked.values()), "planned_turns": len(public), "validated_turns": len(checked),
            "code_counts": dict(Counter(code for key in public
                                        for code in checked.get(key, {}).get("codes", rule_issues[key]))),
            "disclosure_rule_violations": {key: flags for key, flags in rule_issues.items() if flags},
            "errors": errors, "discarded": discarded}
