"""Evidence and persistence helpers for the administrator interview sandbox."""

from __future__ import annotations

from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
from typing import Any, Iterator


ASSERTIONS = {"present", "absent", "uncertain", "unknown", "declined", "not_applicable"}
INACTIVE_REVIEWS = {"rejected", "superseded"}
WOUND_STATUS_TRIAL = "wound_status_trial"
WOUND_STATUS_FOLLOWUPS = {
    "wound.pain": "您刚才提到这处伤口不舒服，能描述一下具体感觉和程度吗？",
    "wound.exudate": "您刚才提到这处伤口有渗液，能描述一下它的颜色和大概的量吗？",
}
WOUND_STATUS_TERMS = {
    "wound.pain": ("疼", "痛", "不适"),
    "wound.exudate": ("渗液", "渗出", "流液", "流水", "流脓"),
}


class SimulationConflict(ValueError):
    """The caller is working on a stale session or another pending answer."""


@contextmanager
def session_write_lock(path: Path) -> Iterator[None]:
    """Serialize read/modify/write across processes, including model requests."""
    path.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
    descriptor = os.open(path.with_suffix(".lock"), os.O_RDWR | os.O_CREAT, 0o600)
    try:
        os.fchmod(descriptor, 0o600)
        fcntl.flock(descriptor, fcntl.LOCK_EX)
        yield
    finally:
        fcntl.flock(descriptor, fcntl.LOCK_UN)
        os.close(descriptor)


def check_revision(session: dict[str, Any], expected: int | None) -> None:
    if expected is not None and (
        isinstance(expected, bool) or not isinstance(expected, int)
        or expected != int(session.get("session_revision", 0))
    ):
        raise SimulationConflict("会话已更新，请刷新后再操作，避免覆盖其他窗口的回答或复核。")


def active_facts(session: dict[str, Any]) -> list[dict[str, Any]]:
    return [fact for fact in session.get("facts", [])
            if fact.get("review_status") not in INACTIVE_REVIEWS]


def wound_status_trial_plan(nodes: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Find the current wound question and its adjacent detail questions."""
    for index, node in enumerate(nodes):
        if node["concept_ids"] != ["wound.change"]:
            continue
        targets = {}
        for next_node in nodes[index + 1:]:
            fields = next_node["concept_ids"]
            if len(fields) != 1 or fields[0] not in WOUND_STATUS_FOLLOWUPS or fields[0] in targets:
                break
            targets[fields[0]] = next_node["question_id"]
        if targets:
            return {"source_question_id": node["question_id"], "target_question_ids": targets}
    return None


def concept_states(session: dict[str, Any], *, question_ids: set[str] | None = None) -> list[dict[str, Any]]:
    concepts = list(dict.fromkeys(
        concept for node in session.get("protocol_snapshot", {}).get("nodes", [])
        if question_ids is None or node.get("question_id") in question_ids
        for concept in node.get("concept_ids", [])
    ))
    definitions = {item.get("concept_id"): item
                   for item in session.get("concept_snapshot", []) if isinstance(item, dict)}
    facts = active_facts(session)
    states = []
    for concept in concepts:
        matching = [fact for fact in facts if fact.get("concept_id") == concept]
        approved = [fact for fact in matching if fact.get("review_status") == "approved"]
        refined = {(fact["refines_question_id"], fact.get("assertion_status"))
                   for fact in matching if fact.get("refines_question_id")}
        # A reviewed fact remains visible alongside conflicting new candidates.
        signatures = {json.dumps([fact.get("value"), fact.get("collection_status")
                                  or fact.get("assertion_status")], sort_keys=True, ensure_ascii=False)
                      for fact in matching if (fact.get("question_id"), fact.get("assertion_status")) not in refined}
        latest = (approved or matching or [{}])[-1]
        assertion = latest.get("collection_status") or latest.get("assertion_status")
        if len(signatures) > 1:
            state = "conflicting"
        elif not matching:
            state = "missing"
        elif assertion in {"unknown", "declined", "not_applicable", "uncertain"}:
            state = assertion
        elif assertion in {"present", "absent"} and (latest.get("value") is not None or assertion == "absent"):
            state = "known"
        else:
            state = "missing"
        states.append({
            "concept_id": concept,
            "label": definitions.get(concept, {}).get("label") or concept,
            "value_type": definitions.get(concept, {}).get("value_type"),
            "allowed_states": definitions.get(concept, {}).get("allowed_states", sorted(ASSERTIONS)),
            "state": state,
            "value": latest.get("value"),
            "assertion_status": latest.get("assertion_status"),
            "fact_ids": [fact["fact_id"] for fact in matching],
            "review_status": latest.get("review_status"),
        })
    return states


def progress_fields(states: list[dict[str, Any]]) -> dict[str, int]:
    return {
        "total_concepts": len(states),
        "processed_concepts": sum(item["state"] not in {"missing", "conflicting"} for item in states),
        "known_concepts": sum(item["state"] == "known" for item in states),
        "missing_concepts": sum(item["state"] == "missing" for item in states),
        "conflicting_concepts": sum(item["state"] == "conflicting" for item in states),
    }


def valid_fact_value(session: dict[str, Any], concept: str, value: Any, assertion: str) -> bool:
    """Validate new-session values against the frozen development catalog."""
    if session.get("fact_schema_version") != "1.2.0":
        return True
    definition = next((item for item in session.get("concept_snapshot", [])
                       if item.get("concept_id") == concept), None)
    if definition is None:
        # Preserve concept IDs in legacy SOP candidates; never rename them implicitly.
        return True
    if assertion not in definition.get("allowed_states", ASSERTIONS):
        return False
    if value is None:
        return assertion != "present"
    kind = definition.get("value_type")
    if kind == "string":
        return isinstance(value, str) and bool(value.strip())
    if kind == "boolean":
        return isinstance(value, bool) and not (
            (assertion == "present" and value is False) or (assertion == "absent" and value is True)
        )
    if kind == "number":
        return isinstance(value, (int, float)) and not isinstance(value, bool)
    return True


def evidence_for_item(
    item: dict[str, Any], turns: list[dict[str, Any]], current_turn_id: str,
) -> list[dict[str, str]]:
    patients = {turn["turn_id"]: str(turn.get("text") or "")
                for turn in turns if turn.get("role") == "patient"}
    refs = item.get("evidence")
    if refs is None:
        refs = [{"source_turn_id": item.get("source_turn_id") or current_turn_id,
                 "quote": item.get("quote")}]
    if not isinstance(refs, list) or not refs or len(refs) > 30:
        return []
    valid = []
    for ref in refs:
        if not isinstance(ref, dict):
            return []
        turn_id = str(ref.get("source_turn_id") or "")
        quote = str(ref.get("quote") or "").strip()
        if not quote or turn_id not in patients or quote not in patients[turn_id]:
            return []
        if {"source_turn_id": turn_id, "quote": quote} not in valid:
            valid.append({"source_turn_id": turn_id, "quote": quote})
    return valid


def request_fingerprint(payload: dict[str, Any]) -> str:
    return json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
