"""Private local-provider transcripts and text-free six-arm wire diagnostics."""

from __future__ import annotations

import json
from collections import defaultdict

from scripts.interviews.sop_dialogue_runtime import _dialogue


def traced_completion(chat, setup: dict, role: str, messages: list[dict], seed: int, trace: dict,
                      *, temperature: float | None = None, usage_observer=None):
    params = {"seed": seed, "request_observer": lambda data: trace.update(wire=data),
              "wire_observer": lambda data: trace.update(request_body=data.decode("utf-8")),
              "response_content_observer": lambda text: trace.update(raw_model_output=text),
              "usage_observer": usage_observer}
    if temperature is not None:
        params["temperature"] = temperature
    output = chat(setup["endpoints"][role], setup["models"][role], messages, setup["timeout_seconds"],
                  setup["max_tokens"][role], **params)
    trace["parsed_output"] = output
    return output


def wire_dialogue(messages: list[dict]) -> list[dict]:
    """Read interview history from either the original JSON or the multi-message probe."""
    last = json.loads(messages[-1]["content"])
    if "dialogue" in last:
        return last["dialogue"]
    return [json.loads(message["content"]) for message in messages[1:-1]] + [last["turn"]]


def safe_wire(trace: dict, expected_turns: list[dict]) -> dict:
    rows = trace.get("wire")
    if not rows or not trace.get("request_body"):
        return {"status": "wire_unavailable"}
    body = json.loads(trace["request_body"])
    messages = body["messages"]
    history = wire_dialogue(messages)
    expected = _dialogue(expected_turns)
    patients = [turn for turn in history if turn["role"] == "patient"]
    message_roles_valid = (len(messages) == 2 and "dialogue" in json.loads(messages[-1]["content"])) or all(
        message["role"] == {"patient": "user", "doctor": "assistant"}[turn["role"]]
        for message, turn in zip(messages[1:], history, strict=True))
    return {**rows, "message_count": len(messages), "request_bytes": len(trace["request_body"].encode("utf-8")),
            "doctor_turns": len(history) - len(patients),
            "patient_turns": len(patients), "last_patient_turn_id": patients[-1]["turn_id"] if patients else None,
            "history_matches_expected": history == expected, "message_roles_match": bool(message_roles_valid),
            "history_action_transport": "omitted_from_historical_wire_schema"}


def repeated_content_with_distinct_requests(rows: list[dict]) -> dict:
    groups = defaultdict(set)
    for row in rows:
        if row.get("content_sha256") and row.get("request_sha256"):
            groups[row["content_sha256"]].add(row["request_sha256"])
    return {"distinct_response_texts": len(groups),
            "response_texts_shared_across_requests": sum(len(ids) > 1 for ids in groups.values()),
            "max_distinct_requests_for_same_text": max(map(len, groups.values()), default=0)}
