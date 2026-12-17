"""Track scoped observations in the research interview, outside the clinical workflow."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, replace


ASSERTIONS = {"present", "absent", "uncertain", "unknown", "declined", "conflicting"}
APPLICABILITIES = {"applicable", "not_applicable", "undetermined"}
COMPLETENESS = {"complete", "partial", "undetermined"}
TEMPORAL_SCOPES = {"current", "past", "planned", "unspecified"}
IDENTIFIER = re.compile(r"[a-z][a-z0-9_.-]{0,79}")
OBSERVATION_KEYS = {
    "concept_id", "subfield_id", "temporal_scope", "wound_scope", "assertion", "applicability",
    "completeness", "turn_id", "quote",
}


@dataclass(frozen=True)
class FieldTarget:
    concept_id: str
    subfield_id: str | None = None
    temporal_scope: str = "current"
    wound_scope: str = "current"

    def __post_init__(self):
        identifiers = [self.concept_id, self.wound_scope]
        if self.subfield_id is not None:
            identifiers.append(self.subfield_id)
        if (any(not isinstance(value, str) or not IDENTIFIER.fullmatch(value) for value in identifiers)
                or not isinstance(self.temporal_scope, str) or self.temporal_scope not in TEMPORAL_SCOPES):
            raise ValueError("研究状态的字段、伤口范围或时段无效。")


@dataclass(frozen=True)
class Evidence:
    turn_id: str
    quote: str


@dataclass(frozen=True)
class FieldState:
    applicability: str = "undetermined"
    assertion: str = "unobserved"
    completeness: str = "undetermined"
    evidence_refs: tuple[Evidence, ...] = ()
    question_count: int = 0
    clarification_count: int = 0
    last_updated_turn: str | None = None
    unresolved_reason: str | None = "not_asked"
    last_correction_turn: str | None = None

    @property
    def resolved(self) -> bool:
        return (self.applicability == "not_applicable"
                or (self.applicability == "applicable" and self.assertion in {"present", "absent"}
                    and self.completeness == "complete"))


def _reason(state: FieldState) -> str | None:
    if state.resolved:
        return None
    if state.assertion == "unobserved":
        return "awaiting_supported_answer" if state.question_count else "not_asked"
    if state.assertion in {"unknown", "declined", "uncertain", "conflicting"}:
        return state.assertion
    if state.applicability == "undetermined":
        return "applicability_unresolved"
    return "insufficient_detail"


class StateTracker:
    """Keep structured interpretations with literal evidence and a revision trail.

    Quote checks establish location only. A candidate's scope, meaning and clinical
    sufficiency remain provisional even after its citation passes validation.
    """

    def __init__(self, targets: list[FieldTarget]):
        self._known_fields = {(item.concept_id, item.subfield_id) for item in targets}
        self._states = dict.fromkeys(targets, FieldState())
        self._patient_turn_ids: set[str] = set()
        self._history: list[dict] = []

    def state(self, target: FieldTarget) -> FieldState:
        return self._states.get(target, FieldState())

    def snapshot(self) -> list[dict]:
        return [{**asdict(target), **asdict(state)} for target, state in self._states.items()]

    def note_question(self, target: FieldTarget, kind: str) -> None:
        state = self.state(target)
        state = replace(state, question_count=state.question_count + 1,
                        clarification_count=state.clarification_count + int(kind == "clarify"))
        self._states[target] = replace(state, unresolved_reason=_reason(state))

    def observe(self, turn: dict, proposals: list[dict]) -> dict:
        turn_id, text = turn.get("turn_id"), turn.get("text")
        if (turn.get("role") != "patient" or not isinstance(turn_id, str) or not turn_id.strip()
                or turn_id in self._patient_turn_ids or not isinstance(text, str)):
            raise ValueError("状态更新须对应新保存的患者话轮。")
        self._patient_turn_ids.add(turn_id)
        accepted, pending = [], []
        if not isinstance(proposals, list):
            return {"accepted": [], "pending": [{"index": None, "reason": "invalid_observations"}]}

        seen = set()
        for index, item in enumerate(proposals, 1):
            try:
                target, correction = self._validate(item, turn_id, text)
            except ValueError as exc:
                pending.append({"index": index, "reason": str(exc)})
                continue
            if target in seen:
                pending.append({"index": index, "reason": "duplicate_target_in_turn"})
                continue
            seen.add(target)
            before = self.state(target)
            after = self._update(before, item, correction)
            self._states[target] = after
            event = {"target": asdict(target), "before": asdict(before), "after": asdict(after),
                     "proposal": dict(item), "corrects_turn_id": correction}
            accepted.append(event)
            self._history.append({"target": target, "turn_id": turn_id})
        return {"accepted": accepted, "pending": pending}

    def _validate(self, item: dict, turn_id: str, text: str) -> tuple[FieldTarget, str | None]:
        if not isinstance(item, dict) or set(item) - {"corrects_turn_id"} != OBSERVATION_KEYS:
            raise ValueError("invalid_observation_shape")
        quote = item["quote"]
        if (item["turn_id"] != turn_id or not isinstance(quote, str) or not quote.strip()
                or len(quote) > 400 or quote not in text):
            raise ValueError("invalid_patient_quote")
        target = FieldTarget(**{key: item[key] for key in ("concept_id", "subfield_id", "temporal_scope", "wound_scope")})
        if (target.concept_id, target.subfield_id) not in self._known_fields:
            raise ValueError("unknown_field")
        for key, choices in (("assertion", ASSERTIONS), ("completeness", COMPLETENESS),
                             ("applicability", APPLICABILITIES)):
            if not isinstance(item[key], str) or item[key] not in choices:
                raise ValueError(f"invalid_{key}")
        correction = item.get("corrects_turn_id")
        if correction is not None and (not isinstance(correction, str)
                                       or {"target": target, "turn_id": correction} not in self._history):
            raise ValueError("correction_has_no_matching_scoped_history")
        return target, correction

    def _update(self, prior: FieldState, item: dict, correction: str | None) -> FieldState:
        assertion, completeness = item["assertion"], item["completeness"]
        applicability = item["applicability"]
        if applicability == "undetermined" and correction is None:
            applicability = prior.applicability
        if ({prior.applicability, applicability} == {"applicable", "not_applicable"} and correction is None):
            applicability = "undetermined"
        references = (Evidence(item["turn_id"], item["quote"]),)
        if (correction is None and prior.assertion in {"present", "absent"}
                and assertion in {"unknown", "uncertain", "declined"}):
            return prior
        if correction is None and prior.assertion == assertion:
            references = (*prior.evidence_refs, *references)
            if prior.completeness == "complete":
                completeness = "complete"
        incompatible_assertions = {prior.assertion, assertion} == {"present", "absent"}
        if correction is None and (incompatible_assertions or prior.assertion == "conflicting"):
            assertion, completeness = "conflicting", "undetermined"
            references = (*prior.evidence_refs, Evidence(item["turn_id"], item["quote"]))
        state = replace(prior, assertion=assertion, completeness=completeness, applicability=applicability,
                        evidence_refs=references, last_updated_turn=item["turn_id"],
                        last_correction_turn=item["turn_id"] if correction else prior.last_correction_turn)
        return replace(state, unresolved_reason=_reason(state))
