"""M2-P action bookkeeping. Inputs contain only source SOP and visible turns."""

from __future__ import annotations

from copy import deepcopy

from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput


PROGRESS_REVISION = "step_field_intent_v3"
TERMINAL = {"handled", "deferred", "skipped"}
DISPOSITIONS = {
    "handled": {"answered", "reused_visible_information"},
    "deferred": {"uncertain", "declined", "conflict", "clarification_exhausted"},
    "skipped": {"condition_not_met", "not_applicable"},
}
FINISH_REASONS = {"interview_complete", "remaining_items_deferred", "no_useful_action"}


class ActionProgress:
    """Record procedural choices and their justifications, without inferring facts."""

    def __init__(self, knowledge: dict):
        slots = [(step["id"], field, step["kind"]) for step in knowledge["steps"] for field in step["prompts"]]
        slots.append(("closing", None, "close"))
        if len(slots) != len(set(slots)):
            raise ValueError("冻结 SOP 动作编号重复。")
        self.actions = {
            f"A{index:03d}": {"source_step_id": step, "field": field, "intent": intent,
                             "state": "unvisited", "question_turn_ids": [], "disposition": None}
            for index, (step, field, intent) in enumerate(slots, 1)
        }
        steps = {step["id"]: step for step in knowledge["steps"]}
        self.rules = {key: {"prompt": steps[slot["source_step_id"]]["prompts"][slot["field"]],
                            "when": steps[slot["source_step_id"]].get("when", []),
                            "captures": steps[slot["source_step_id"]].get("captures")}
                      if slot["intent"] != "close" else {"prompt": knowledge.get("closing", {}).get("summary_prompt"),
                                                         "when": []}
                      for key, slot in self.actions.items()}
        self.required = {key for key, slot in self.actions.items() if slot["intent"] == "collect"
                         and slot["field"] in knowledge.get("required_fields", [])}

    def _eligible(self, slot: dict) -> bool:
        state, intent = slot["state"], slot["intent"]
        if state in TERMINAL or state == "clarified":
            return False
        if intent == "collect":
            return state in {"unvisited", "asked"}
        if intent == "close":
            return state == "unvisited"
        return state == "unvisited" and any(
            other["field"] == slot["field"] and other["intent"] == "collect" and other["state"] == "asked"
            for other in self.actions.values()
        )

    def snapshot(self) -> dict:
        return {"revision": PROGRESS_REVISION, "actions": deepcopy(self.actions),
                "required_action_ids": sorted(self.required),
                "selectable_action_ids": [key for key, slot in self.actions.items() if self._eligible(slot)],
                "visited_node_ids": sorted({slot["source_step_id"] for slot in self.actions.values()
                                            if slot["question_turn_ids"]}),
                "deferred_node_ids": sorted({slot["source_step_id"] for slot in self.actions.values()
                                             if slot["state"] == "deferred"})}

    def validate(self, response: dict, action: str, turns: list[dict]) -> tuple[str | None, dict]:
        key, finish, dispositions = (response[name] for name in ("action_id", "finish_reason", "dispositions"))
        if action == "ask" and (not isinstance(key, str) or key not in self.snapshot()["selectable_action_ids"]
                                or finish is not None):
            raise InvalidModelOutput("invalid_progress_action")
        if action == "finish" and (key is not None or not isinstance(finish, str) or finish not in FINISH_REASONS):
            raise InvalidModelOutput("invalid_progress_finish_reason")
        if not isinstance(dispositions, list):
            raise InvalidModelOutput("invalid_progress_disposition")
        evidence = {turn["turn_id"]: turn for turn in turns}
        order = {turn["turn_id"]: index for index, turn in enumerate(turns)}
        picked = set()
        for item in dispositions:
            if not isinstance(item, dict) or set(item) != {"action_id", "state", "reason", "turn_ids"}:
                raise InvalidModelOutput("invalid_progress_disposition_shape")
            slot, state, why, cites = (item[name] for name in ("action_id", "state", "reason", "turn_ids"))
            if (not isinstance(slot, str) or slot not in self.actions or slot == key or slot in picked
                    or self.actions[slot]["state"] in TERMINAL or not isinstance(state, str)
                    or state not in DISPOSITIONS or not isinstance(why, str) or why not in DISPOSITIONS[state]
                    or not isinstance(cites, list) or not cites or any(not isinstance(ref, str) or ref not in evidence for ref in cites)):
                raise InvalidModelOutput("invalid_progress_disposition_evidence")
            if why == "answered":
                action_slot = self.actions[slot]
                asked = action_slot["question_turn_ids"] + ([action_slot["clarification_turn_id"]]
                                                           if action_slot.get("clarification_turn_id") else [])
                patient_positions = [order[ref] for ref in cites if evidence[ref]["role"] == "patient"]
                if (not asked or any(ref not in order for ref in asked) or not patient_positions
                        or min(patient_positions) <= min(order[question] for question in asked)
                        or max(patient_positions) <= max(order[question] for question in asked)):
                    raise InvalidModelOutput("invalid_progress_answered_evidence")
            if why == "condition_not_met" and not self.rules[slot]["when"]:
                raise InvalidModelOutput("invalid_progress_skip_without_condition")
            if why == "clarification_exhausted" and self.actions[slot]["state"] != "clarified":
                raise InvalidModelOutput("invalid_progress_clarification_disposition")
            picked.add(slot)
        parent_id = None
        if key is not None and self.actions[key]["intent"] == "clarify":
            field = self.actions[key]["field"]
            parents = [(slot["question_turn_ids"][-1], identity) for identity, slot in self.actions.items()
                       if slot["field"] == field and slot["intent"] == "collect"
                       and slot["state"] == "asked" and identity not in picked]
            if not parents:
                raise InvalidModelOutput("invalid_progress_clarification_parent")
            parent_id = max(parents)[1]
        if action == "finish" and finish == "remaining_items_deferred" and not (
            any(item["state"] == "deferred" for item in dispositions)
            or any(slot["state"] == "deferred" for slot in self.actions.values())
        ):
            raise InvalidModelOutput("invalid_progress_finish_disposition")
        if action == "finish" and finish == "interview_complete":
            updated = {item["action_id"]: item["state"] for item in dispositions}
            if any(updated.get(slot, self.actions[slot]["state"]) not in {"handled", "skipped"}
                   for slot in self.required):
                raise InvalidModelOutput("invalid_progress_incomplete_required_actions")
        return key, {"finish_reason": finish, "dispositions": dispositions, "clarification_parent_id": parent_id}

    def review_input(self, key: str | None, metadata: dict) -> dict:
        """Only selected source rules and attributed visible-evidence decisions."""
        selected = ({**self.actions[key], **self.rules[key]} if key is not None else None)
        dispositions = [{**item, "source_action": {**self.actions[item["action_id"]], **self.rules[item["action_id"]]}}
                        for item in metadata["dispositions"]]
        return {"selected_action": selected, "dispositions": dispositions, "finish_reason": metadata["finish_reason"]}

    def apply(self, key: str | None, metadata: dict, turn_id: str) -> None:
        for item in metadata["dispositions"]:
            slot = self.actions[item["action_id"]]
            slot.update(state=item["state"], disposition=deepcopy(item))
        if key is not None:
            slot = self.actions[key]
            slot["state"] = "clarified" if slot["state"] == "asked" or slot["intent"] == "clarify" else "asked"
            slot["question_turn_ids"].append(turn_id)
            parent_id = metadata["clarification_parent_id"]
            if parent_id is not None:
                parent = self.actions[parent_id]
                parent["state"] = "clarified"
                parent["clarification_turn_id"] = turn_id
