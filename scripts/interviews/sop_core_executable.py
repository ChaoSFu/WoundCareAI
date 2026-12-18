"""Map and apply the frozen Qwen SOP in the four-arm study."""

from __future__ import annotations

import re
from collections import Counter
from copy import deepcopy
from dataclasses import asdict
from time import monotonic

from scripts.interviews.offline_sop_pipeline import PipelineError
from scripts.interviews.sop_core_dialogue import GENERAL_INTERVIEW_STRATEGY
from scripts.interviews.sop_evaluation_runtime import _matches
from scripts.interviews.sop_executable_interview import model_callbacks
from scripts.interviews.sop_state_tracker import TEMPORAL_SCOPES, FieldTarget, StateTracker


FROZEN_QWEN_SHA256 = "e38fc2733fd0fee6ee30479b9ef7b14c266221cbb631eead9962f0fffead3092"
_STEP_KEYS = ("id", "module", "kind", "prompts", "reuse_confirmed", "when", "captures")
_EXECUTION_SEMANTICS = {
    "schedule": "Follow source step order and source prompt order. Each mapped prompt reserves one slot.",
    "prompt": "Emit the original prompt literally. Multiple clauses in one field's source prompt consume one question turn.",
    "conditions": "Use the existing synthetic SOP condition predicate. A needs_clarification condition matches uncertain or conflicting observations in any separately tracked temporal scope for the current encounter/wound. Evaluate once at the source step.",
    "scope": "The extractor uses only visible data and the frozen capture text. A generic scope key of current denotes this encounter or its wound. Temporal scopes remain separate; observations about other or unidentified wounds are not reused.",
    "reuse": "Reuse only when the source step has reuse_confirmed=true and compatible state is complete. When false, emit the original collect question even after an earlier disclosure.",
    "completion": "The required/optional partition comes from the shared SOP input. A required field needs a complete current-encounter observation with no unresolved uncertainty or conflict in its observed temporal scopes. Applicability and sufficiency are model annotations grounded in the frozen descriptions.",
    "closure": "After the original schedule, use the source confirmation prompt once if budget permits. Its reply can update state. Do not add a question after confirmation. Unresolved required fields are handed off. Exhausting the budget before a remaining question or confirmation is recorded separately.",
}


def _supported_condition(condition: object, fields: set[str]) -> bool:
    return (isinstance(condition, dict) and set(condition) == {"field", "test"}
            and isinstance(condition["field"], str) and condition["field"] in fields
            and condition["test"] == "needs_clarification")


def map_qwen_sop(draft: dict, field_source: dict, sop_sha256: str) -> dict:
    """Return a traceable mapping without guessing unsupported clinical rules."""
    if not isinstance(sop_sha256, str) or not re.fullmatch(r"[0-9a-f]{64}", sop_sha256):
        raise ValueError("应登记来源 SOP 的实际 SHA256。")
    fields = [row["id"] for row in field_source["fields"]]
    required = field_source["required_fields"]
    optional = field_source["optional_fields"]
    if (not isinstance(required, list) or not isinstance(optional, list)
            or len(fields) != len(set(fields)) or len(required) + len(optional) != len(fields)
            or set(required + optional) != set(fields)):
        raise ValueError("冻结字段目录和必填、可选分组不一致。")
    if draft.get("schema") != "sop-comparison/v1" or not isinstance(draft.get("steps"), list):
        raise ValueError("冻结 SOP 的结构无效。")
    allowed = set(fields)
    module_fields = {row["module_id"]: set(row["concept_ids"]) for row in field_source["modules"]}
    rules, reasons, step_ids = [], [], set()
    steps = []
    for index, step in enumerate(draft["steps"], 1):
        if not isinstance(step, dict):
            raise ValueError("冻结 SOP 步骤须为对象。")
        step_id, kind, prompts = step.get("id"), step.get("kind"), step.get("prompts")
        if not isinstance(step_id, str) or not step_id.strip() or step_id in step_ids:
            raise ValueError("冻结 SOP 步骤须有唯一编号。")
        step_ids.add(step_id)
        steps.append({key: step[key] for key in _STEP_KEYS if key in step})
        condition = step.get("when")
        problems = []
        if kind not in {"collect", "clarify"}:
            problems.append("unsupported_action")
        if (not isinstance(condition, list)
                or not all(_supported_condition(item, allowed) for item in condition)
                or (kind == "clarify" and not condition)):
            problems.append("condition_requires_review")
        if type(step.get("reuse_confirmed")) is not bool or (kind != "collect" and step.get("reuse_confirmed")):
            problems.append("reuse_requires_review")
        if not isinstance(step.get("captures"), str) or not step["captures"].strip():
            problems.append("capture_description_missing")
        if not isinstance(prompts, dict) or not prompts:
            problems.append("missing_field_prompts")
        if problems:
            reasons.extend({"source_step_id": step_id, "reason": reason} for reason in problems)
        for position, (field, prompt) in enumerate(prompts.items() if isinstance(prompts, dict) else (), 1):
            invalid_prompt = (field not in allowed or field not in module_fields.get(step.get("module"), set())
                              or not isinstance(prompt, str) or not prompt.strip() or len(prompt) > 1200)
            if invalid_prompt:
                reasons.append({"source_step_id": step_id, "reason": "invalid_field_prompt", "field": field})
            rules.append({
                "source_sop_sha256": sop_sha256,
                "source_step_id": step_id,
                "executable_rule_id": f"S{index:02d}.{position:02d}",
                "field": field,
                "kind": kind,
                "original_prompt": prompt,
                "original_condition": condition,
                "executable_condition": (
                    {"all": [{"field": item["field"], "test": item["test"]} for item in condition]}
                    if not problems and not invalid_prompt else None
                ),
                "reuse_confirmed": step.get("reuse_confirmed"),
                "mapping_status": "needs_review" if problems or invalid_prompt else "mapped",
            })
    closing = draft.get("closing")
    valid_close = (isinstance(closing, dict) and set(closing) == {"summary_prompt", "complete", "unresolved"}
                   and all(isinstance(prompt, str) and prompt.strip() and len(prompt) <= 1200
                           for prompt in closing.values())
                   and "{{missing_fields}}" in closing["unresolved"])
    if not valid_close:
        reasons.append({"source_step_id": "closing", "reason": "closing_requires_review"})
    if sop_sha256 != FROZEN_QWEN_SHA256:
        reasons.append({"source_step_id": None, "reason": "source_version_requires_review"})
    if set(rule["field"] for rule in rules if rule["kind"] == "collect") != allowed:
        reasons.append({"source_step_id": None, "reason": "incomplete_collection_field_coverage"})
    mapped = Counter(rule["kind"] for rule in rules if rule["mapping_status"] == "mapped")
    return deepcopy({
        "schema": "wound-sop-qwen-executable-map/v1",
        "source_sop_sha256": sop_sha256,
        "source_step_count": len(steps),
        "mapped_prompt_counts": dict(mapped),
        "knowledge": {"steps": steps, "closing": closing, "required_fields": required, "optional_fields": optional},
        "rules": rules,
        "closing_rule": {
            "source_sop_sha256": sop_sha256,
            "source_step_id": "closing",
            "executable_rule_id": "CLOSE.CONFIRM",
            "original_prompt": closing["summary_prompt"] if valid_close else None,
            "original_condition": None,
            "executable_condition": {"after_source_steps": True, "budget_available": True, "at_most_once": True},
            "mapping_status": "mapped_with_execution_semantics" if valid_close and sop_sha256 == FROZEN_QWEN_SHA256
            else "needs_review",
        },
        "execution_semantics": _EXECUTION_SEMANTICS,
        "needs_review": reasons,
        "ready_for_run": not reasons,
    })


def map_qwen_static(mapping: dict) -> dict:
    """Preserve the source rules while recording which actions the ablation schedules."""
    if (mapping["schema"] != "wound-sop-qwen-executable-map/v1" or not mapping["ready_for_run"]
            or mapping["source_sop_sha256"] != FROZEN_QWEN_SHA256):
        raise ValueError("静态消融须基于已核验的冻结 Qwen 执行映射。")
    static = deepcopy(mapping)
    static["schema"] = "wound-sop-qwen-static-map/v1"
    for rule in static["rules"]:
        rule["static_action"] = "ask" if rule["kind"] == "collect" else "skip"
        rule["static_condition"] = None
    static["closing_rule"]["static_action"] = "ask"
    static["closing_rule"]["static_condition"] = {"after_collect_steps": True, "budget_available": True}
    static["execution_semantics"] = {
        "schedule": "Every source collect prompt in original step and prompt order, followed by source confirmation if budget remains.",
        "prompt": _EXECUTION_SEMANTICS["prompt"],
        "conditions": "Skip all clarify steps. Ignore clinical state conditions for base collection in this ablation.",
        "reuse": "Ask every collect prompt, including prompts whose source rule permits reuse.",
        "state": "No state extraction, state tracker or chart-based scheduling. Clinical completion and handoff are not assessed.",
        "closure": "No clinical completion decision. Distinguish static schedule completion from budget exhaustion or execution failure.",
    }
    static["scheduled_prompt_counts"] = {"collect": sum(rule["static_action"] == "ask" for rule in static["rules"]),
                                         "clarify": 0, "closing": 1}
    return static


def _validate_execution_inputs(mapping: dict, fields: dict, max_questions: int) -> None:
    if (not mapping["ready_for_run"] or mapping["source_sop_sha256"] != FROZEN_QWEN_SHA256
            or type(max_questions) is not int or max_questions < 0):
        raise ValueError("执行前须核验 Qwen 映射和提问预算。")
    knowledge = mapping["knowledge"]
    if set(fields) != set(knowledge["required_fields"] + knowledge["optional_fields"]):
        raise ValueError("执行字段与冻结 Qwen SOP 映射不一致。")


def _observed_states(tracker: StateTracker, field: str) -> list:
    states = [tracker.state(FieldTarget(field, temporal_scope=scope)) for scope in sorted(TEMPORAL_SCOPES)]
    return [state for state in states if state.evidence_refs]


def _confirmed(tracker: StateTracker, field: str) -> bool:
    states = _observed_states(tracker, field)
    return any(state.resolved for state in states) and not any(
        state.assertion in {"uncertain", "conflicting", "unknown", "declined"} and not state.resolved
        for state in states
    )


def _public_turns(turns: list[dict]) -> list[dict]:
    return [{key: turn[key] for key in ("turn_id", "role", "action", "text")} for turn in turns]


def _append_turn(turns: list[dict], role: str, action: str, text: str, **values) -> dict:
    if not isinstance(text, str) or not text.strip() or len(text) > 1200:
        raise ValueError("Qwen 执行话语无效。")
    turn = {"turn_id": f"T{len(turns) + 1:03d}", "role": role, "action": action, "text": text, **values}
    turns.append(turn)
    return turn


def run_qwen_executable(mapping: dict, fields: dict, public_chart: list[dict], doctor_chat, patient_reply, *,
                        opening: dict, max_questions: int) -> dict:
    """Apply the mapped source policy, with no model-generated doctor questions."""
    _validate_execution_inputs(mapping, fields, max_questions)
    if mapping["schema"] != "wound-sop-qwen-executable-map/v1":
        raise ValueError("动态执行须使用冻结 Qwen 执行映射。")
    knowledge = mapping["knowledge"]
    tracker = StateTracker([FieldTarget(field) for field in fields])
    def chat_with_shared_strategy(messages):
        system = messages[0]["content"] + "\n\n共同问诊策略用于理解证据。本轮只返回候选观测。\n"
        return doctor_chat([{**messages[0], "content": system + GENERAL_INTERVIEW_STRATEGY}, *messages[1:]])

    extract, _ = model_callbacks(chat_with_shared_strategy)
    descriptions = {field: [] for field in fields}
    for step in knowledge["steps"]:
        for field in step["prompts"]:
            descriptions[field].append(step["captures"])
    field_view = [
        {"target": asdict(FieldTarget(field)), "label": label,
         "completeness": list(dict.fromkeys(descriptions[field]))}
        for field, label in fields.items()
    ]
    turns, trace = [], []
    remaining = max_questions
    matched_steps = {}
    status, reason, failure_stage = "completed", "natural_finish", None
    stage = "state_extraction"
    started = monotonic()

    def observe(response: dict, phase: str) -> dict:
        turn = _append_turn(turns, "patient", phase, response["text"], disclosures=deepcopy(response.get("disclosures", [])))
        payload = {"dialogue": _public_turns(turns), "fields": field_view,
                   "scope_note": "current 表示本次问诊相关信息或所讨论伤口。时段另行记录。确认内容只依据患者原话。"}
        if public_chart:
            payload["initial_chart"] = deepcopy(public_chart)
        return tracker.observe(turn, extract(payload))

    try:
        opening_event = {"action": "opening", "state_before": tracker.snapshot(), "remaining_budget": remaining}
        trace.append(opening_event)
        opening_event["state_update"] = observe(opening, "opening")
        for rule in [*mapping["rules"], mapping["closing_rule"]]:
            field = rule.get("field")
            event = {"source_step_id": rule["source_step_id"], "executable_rule_id": rule["executable_rule_id"],
                     "target_field": field, "state_before": tracker.snapshot(), "remaining_budget": remaining}
            trace.append(event)
            if field is not None:
                step_id = rule["source_step_id"]
                if step_id not in matched_steps:
                    conditions = rule["executable_condition"]["all"]
                    matched_steps[step_id] = all(
                        any(_matches({"state": "not_applicable" if state.applicability == "not_applicable"
                                      else state.assertion}, condition["test"])
                            for state in _observed_states(tracker, condition["field"]))
                        for condition in conditions
                    )
                if not matched_steps[step_id]:
                    event.update(action="skip", reason="conditions_not_met")
                    continue
                if rule["reuse_confirmed"] and _confirmed(tracker, field):
                    event.update(action="reuse", reason="source_allows_confirmed_reuse")
                    continue
            if remaining == 0:
                event.update(action="handoff", reason="budget_exhaustion")
                reason = "budget_exhaustion"
                break
            turn = _append_turn(turns, "doctor", "ask", rule["original_prompt"], source_step_id=rule["source_step_id"],
                                executable_rule_id=rule["executable_rule_id"], target_field=field)
            remaining -= 1
            event.update(action="ask", turn_id=turn["turn_id"], remaining_budget=remaining)
            if field is not None:
                tracker.note_question(FieldTarget(field), rule["kind"])
            stage = "patient_reply"
            response = patient_reply(_public_turns(turns))
            stage = "state_extraction"
            event["state_update"] = observe(response, "reply")
    except (KeyError, TypeError, ValueError, PipelineError, OSError) as exc:
        status, reason, failure_stage = "failed", "engineering_failure", stage
        trace[-1].update(error_type=type(exc).__name__, stop_reason=reason)

    unresolved = [field for field in knowledge["required_fields"] if not _confirmed(tracker, field)]
    if reason == "natural_finish" and unresolved:
        reason = "unresolved_handoff"
    close_text = knowledge["closing"]["unresolved" if unresolved else "complete"]
    trace.append({"action": "finish", "stop_reason": reason, "remaining_budget": remaining,
                  "source_close": close_text.replace("{{missing_fields}}", "、".join(unresolved))})
    return {
        "status": status, "stop_reason": reason, "failure_stage": failure_stage,
        "turns": turns, "states": tracker.snapshot(), "trace": trace,
        "handoff": [{"field": field, "reason": "required_capture_unresolved"} for field in unresolved],
        "doctor_questions": max_questions - remaining,
        "model_elapsed_seconds": round(monotonic() - started, 3),
    }


def run_qwen_static(mapping: dict, fields: dict, public_chart: list[dict], patient_reply, *,
                    opening: dict, max_questions: int) -> dict:
    """Run the fixed collection schedule without model-based state observations."""
    _validate_execution_inputs(mapping, fields, max_questions)
    if mapping["schema"] != "wound-sop-qwen-static-map/v1":
        raise ValueError("静态消融须使用独立静态映射。")
    turns, trace = [], []
    remaining = max_questions
    started = monotonic()
    status, reason, failure_stage = "completed", "static_schedule_completed", None
    stage = "patient_opening"

    try:
        trace.append({"action": "opening", "remaining_budget": remaining})
        _append_turn(turns, "patient", "opening", opening["text"], disclosures=deepcopy(opening.get("disclosures", [])))
        for rule in [*mapping["rules"], mapping["closing_rule"]]:
            stage = "schedule"
            field = rule.get("field")
            event = {"source_step_id": rule["source_step_id"], "executable_rule_id": rule["executable_rule_id"],
                     "target_field": field, "remaining_budget": remaining}
            trace.append(event)
            if rule["static_action"] == "skip":
                event.update(action="skip", reason="static_ablation_no_conditions")
                continue
            if remaining == 0:
                event.update(action="stop", reason="budget_exhaustion")
                reason = "budget_exhaustion"
                break
            if rule["static_action"] != "ask":
                raise ValueError("静态消融动作无效。")
            turn = _append_turn(turns, "doctor", "ask", rule["original_prompt"], source_step_id=rule["source_step_id"],
                                executable_rule_id=rule["executable_rule_id"], target_field=field)
            remaining -= 1
            event.update(action="ask", turn_id=turn["turn_id"], remaining_budget=remaining)
            stage = "patient_reply"
            response = patient_reply(_public_turns(turns))
            _append_turn(turns, "patient", "reply", response["text"], disclosures=deepcopy(response.get("disclosures", [])))
    except (KeyError, TypeError, ValueError, PipelineError, OSError) as exc:
        status, reason, failure_stage = "failed", "engineering_failure", stage
        trace[-1].update(error_type=type(exc).__name__, stop_reason=reason)

    trace.append({"action": "finish", "stop_reason": reason, "remaining_budget": remaining,
                  "clinical_completion_assessed": False})
    return {
        "status": status, "stop_reason": reason, "failure_stage": failure_stage,
        "turns": turns, "states": None, "trace": trace, "handoff": None,
        "initial_chart": deepcopy(public_chart), "clinical_completion_assessed": False,
        "doctor_questions": max_questions - remaining,
        "model_elapsed_seconds": round(monotonic() - started, 3),
    }
