"""Execute frozen SOP comparison drafts against scripted synthetic patients."""

from __future__ import annotations

from copy import deepcopy
from typing import Any, Iterable

from src.perception.segmentation.interview_sop import sop_preview_payload


KNOWN = {"present", "absent", "not_applicable"}
KINDS = {"collect", "detail", "clarify"}
UNGUIDED_FIELDS = {
    "visit.purpose", "wound.location", "wound.onset", "wound.cause", "wound.change",
    "wound.pain", "wound.exudate", "care.current_treatment", "care.dressing_change",
}


def _observation(raw: dict, source: str) -> dict:
    return {**deepcopy(raw), "scope": raw.get("scope", "current"),
            "complete": raw.get("complete", True), "source": source}


def _matches(answer: dict | None, test: str) -> bool:
    state = answer["state"] if answer else "missing"
    if test == "known":
        return state in KNOWN
    if test == "needs_clarification":
        return state in {"uncertain", "conflicting"}
    if test == "detail_missing":
        return state == "present" and not answer["complete"]
    return state == test


def validate_draft(draft: dict, source: dict) -> None:
    """Use the comparison page's validation and check executor-specific invariants."""
    sop_preview_payload(
        {"draft": draft, "model": "SOP evaluation", "source_sop_version": "frozen"},
        [{"concept_id": item["id"], "label": item["label"]} for item in source["fields"]],
    )
    modules = {module["module_id"]: set(module["concept_ids"]) for module in source["modules"]}
    ids = set()
    for step in draft["steps"]:
        step_id = step.get("id")
        if not isinstance(step_id, str) or not step_id.strip() or step_id in ids:
            raise ValueError("SOP 步骤须有互不重复的编号。")
        ids.add(step_id)
        if not set(step["prompts"]) <= modules.get(step["module"], set()):
            raise ValueError(f"SOP 步骤 {step_id} 的采集字段与模块不符。")
        if step["kind"] != "collect" and step["reuse_confirmed"]:
            raise ValueError(f"SOP 步骤 {step_id} 的补问须实际核对。")


def build_baselines(source: dict) -> dict[str, dict]:
    """Return one fixed checklist and a scripted subset for a harness control."""
    module_by_field = {field: module["module_id"] for module in source["modules"]
                       for field in module["concept_ids"]}
    labels = {field["id"]: field["label"] for field in source["fields"]}
    return {
        key: {
            "schema": "sop-comparison/v1", "title": title,
            "steps": [
                {
                    "id": f"baseline_{position}", "module": module_by_field[field], "kind": "collect",
                    "prompts": {field: f"请说一下{labels[field]}。"},
                    "reuse_confirmed": False, "when": [],
                }
                for position, field in enumerate(source["required_fields"], 1)
                if field in fields
            ],
            "closing": {
                "summary_prompt": "请核对这次记录的信息，有需要更正的地方吗？",
                "complete": "结束本轮采集。",
                "unresolved": "请医护复核仍待确认的事项。",
            },
        }
        for key, title, fields in (
            ("synthetic_unguided", "固定子集模拟基线", UNGUIDED_FIELDS),
            ("fixed_checklist", "固定顺序清单", set(source["required_fields"])),
        )
    }


class Interview:
    """Give all policies the same synthetic answers to matching question actions."""

    def __init__(self, case: dict, required_fields: Iterable[str]):
        self._case_id = case["id"]
        self._facts = case["facts"]
        self._required = set(required_fields)
        self._closed = False
        self.events: list[dict] = []
        self.state: dict[str, dict] = {}
        self.fields: dict[str, dict] = {}
        for initial in case.get("initial", []):
            field = initial["field"]
            source = initial["source"]
            answer = _observation({k: v for k, v in initial.items() if k != "field"}, source)
            applies = answer["scope"] == "current"
            if applies:
                self.state[field] = answer
                if source == "spontaneous":
                    self.fields[field] = answer
            self.events.append({
                "action": "initial", "field": field, "response": answer, "applies": applies,
            })

    def _event(self, action: str, field: str, kind: str, step_id: str | None,
               prompt: str, conditions: Iterable[dict]) -> dict:
        if self._closed:
            raise ValueError("本轮采集已结束。")
        if field not in self._facts or kind not in KINDS:
            raise ValueError(f"无效的合成问诊动作 {kind} / {field}。")
        event = {
            "action": action, "field": field, "kind": kind, "step_id": step_id,
            "prompt": prompt, "before": deepcopy(self.state.get(field)),
            "conditions": list(conditions),
        }
        self.events.append(event)
        return event

    def ask(self, field: str, kind: str = "collect", *, step_id: str | None = None,
            prompt: str = "", conditions: Iterable[dict] = ()) -> dict:
        event = self._event("ask", field, kind, step_id, prompt, conditions)
        current = self.state.get(field)
        if _matches(current, "declined"):
            event.update(action="skip", reason="declined")
            return event
        script = self._facts[field]
        if kind == "collect":
            raw = script.get("collect", script["expected"])
        elif kind == "detail" and _matches(current, "present"):
            raw = script.get("detail", script["expected"])
        elif kind == "clarify":
            raw = script.get("clarify")
        else:
            raw = None
        if raw is None:
            event.update(response=None, after=deepcopy(current))
            return event
        answer = _observation(raw, "patient")
        event["response"] = answer
        if answer["scope"] == "current":
            recorded = answer
            if (current and current["state"] == answer["state"] == "present"
                    and (not answer.get("value") or current.get("value") == answer["value"])):
                recorded = {**current, **answer, "complete": current["complete"] or answer["complete"],
                            "details": {**current.get("details", {}), **answer.get("details", {})}}
            self.state[field] = self.fields[field] = recorded
        event["after"] = deepcopy(self.state.get(field))
        return event

    def reuse(self, field: str, *, step_id: str | None = None, prompt: str = "",
              conditions: Iterable[dict] = ()) -> dict:
        event = self._event("reuse", field, "collect", step_id, prompt, conditions)
        answer = self.state.get(field)
        if not _matches(answer, "known"):
            event.update(action="skip", reason="no_confirmed_current_fact")
            return event
        self.fields[field] = answer
        event["after"] = deepcopy(answer)
        return event

    def apply(self, step: dict) -> None:
        conditions = step["when"]
        if not all(_matches(self.state.get(condition["field"]), condition["test"]) for condition in conditions):
            for field, prompt in step["prompts"].items():
                event = self._event("skip", field, step["kind"], step["id"], prompt, conditions)
                event["reason"] = "conditions_not_met"
            return
        for field, prompt in step["prompts"].items():
            args = {"step_id": step["id"], "prompt": prompt, "conditions": conditions}
            if step["reuse_confirmed"] and _matches(self.state.get(field), "known"):
                self.reuse(field, **args)
            else:
                self.ask(field, step["kind"], **args)

    def close(self, *, prompt: str = "", forced: bool = False,
              instructions: dict[str, str] | None = None) -> dict[str, Any]:
        if self._closed:
            raise ValueError("本轮采集已结束。")
        self._closed = True
        handoff = sorted(field for field in self._required
                         if not _matches(self.fields.get(field), "known")
                         or _matches(self.fields.get(field), "detail_missing"))
        closing = "unresolved" if handoff else "complete"
        event = {"action": "close", "prompt": prompt, "closing": closing, "forced": forced}
        if instructions:
            event["instruction"] = instructions[closing].replace("{{missing_fields}}", "、".join(handoff))
        self.events.append(event)
        return {
            "case_id": self._case_id, "events": self.events, "fields": self.fields,
            "handoff": handoff, "closing": closing, "forced": forced,
            "question_count": sum(event["action"] == "ask" for event in self.events),
        }


def run_case(case: dict, draft: dict, required_fields: Iterable[str]) -> dict:
    """Apply one draft in stored order with AND conditions and an explicit handoff."""
    interview = Interview(case, required_fields)
    for step in draft["steps"]:
        interview.apply(step)
    return interview.close(prompt=draft["closing"]["summary_prompt"], instructions=draft["closing"])
