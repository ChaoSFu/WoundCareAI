"""Evidence-scoped candidate facts for research, independent of the frozen interview tracker."""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from copy import deepcopy
from dataclasses import asdict, dataclass

from scripts.interviews.sop_state_tracker import IDENTIFIER, TEMPORAL_SCOPES


SUBJECT_TYPES = ("patient", "wound", "unknown")
ASSERTIONS = ("present", "absent", "uncertain", "unknown", "declined")
FACT_KEYS = frozenset({
    "concept_id", "subfield_id", "subject_type", "subject_id", "value", "assertion",
    "temporal_status", "event_time", "evidence_refs",
})
EVIDENCE_KEYS = frozenset({"source_type", "source_id", "quote"})
SOURCE_IDENTIFIER = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,79}")
EXPLICIT_CORRECTION = re.compile(r"说错了|记错了|更正|纠正|不是.{1,80}?而是|\bi meant\b|\bi misspoke\b|\bcorrection\b", re.I)
SCHEMA = "clinical-fact-ledger/v1"
ENGINEERING_REVIEW_STATUS = "engineering_frozen"


def _nonblank(value: object) -> bool:
    return isinstance(value, str) and bool(value.strip())


@dataclass(frozen=True)
class FactDefinition:
    """Reviewed or explicitly registered engineering-only field description."""

    concept_id: str
    label: str
    source: str
    review_status: str
    subfield_id: str | None = None
    subject_types: tuple[str, ...] = ("unknown",)
    value_cardinality: str = "multiple"
    definition: str | None = None

    def __post_init__(self):
        if (not isinstance(self.concept_id, str) or not IDENTIFIER.fullmatch(self.concept_id)
                or (self.subfield_id is not None and (not isinstance(self.subfield_id, str)
                                                     or not IDENTIFIER.fullmatch(self.subfield_id)))
                or not _nonblank(self.label) or not _nonblank(self.source)
                or self.review_status not in ("approved", ENGINEERING_REVIEW_STATUS)
                or (self.definition is not None and not _nonblank(self.definition))
                or self.value_cardinality not in ("single", "multiple")
                or not isinstance(self.subject_types, tuple) or not self.subject_types
                or any(item not in SUBJECT_TYPES for item in self.subject_types)
                or len(self.subject_types) != len(set(self.subject_types))):
            raise ValueError("原子事实须使用来源明确、已审核或已登记为冻结工程研究的字段定义。")


class ClinicalFactLedger:
    """Validate provenance and track candidate interpretations and reviewed revisions."""

    def __init__(self, definitions: Iterable[FactDefinition], *, subjects: Mapping[str, Iterable[str]],
                 allow_engineering_fields: bool = False):
        if type(allow_engineering_fields) is not bool:
            raise ValueError("工程字段许可须为布尔值。")
        self._definitions: dict[tuple[str, str | None], FactDefinition] = {}
        for definition in definitions:
            if not isinstance(definition, FactDefinition):
                raise ValueError("原子事实字段定义无效。")
            if definition.review_status == ENGINEERING_REVIEW_STATUS and not allow_engineering_fields:
                raise ValueError("冻结工程研究字段仅允许显式选择研究模式后用于事实抽取。")
            key = definition.concept_id, definition.subfield_id
            if key in self._definitions:
                raise ValueError("原子事实字段定义重复。")
            self._definitions[key] = definition
        if not isinstance(subjects, Mapping) or not subjects.keys() <= {"patient", "wound"}:
            raise ValueError("请登记可见的患者和伤口对象。")
        self._subjects: dict[str, tuple[str, ...]] = {}
        for kind, ids in subjects.items():
            if isinstance(ids, (str, bytes)):
                raise ValueError("对象编号须提供为序列。")
            values = tuple(ids)
            if any(not isinstance(value, str) or not SOURCE_IDENTIFIER.fullmatch(value) for value in values):
                raise ValueError("可见对象编号无效。")
            self._subjects[kind] = tuple(sorted(set(values)))
        self._turns: dict[str, dict] = {}
        self._question_context: dict[str, dict] = {}
        self._pending_question: dict | None = None
        self._include_question_context = False
        self._chart: dict[str, dict] = {}
        self._facts: dict[str, dict] = {}
        self._history: list[dict] = []

    @staticmethod
    def _register_source(target: dict, identifier: str, item: dict) -> None:
        if not isinstance(identifier, str) or not SOURCE_IDENTIFIER.fullmatch(identifier):
            raise ValueError("引用来源编号无效。")
        if identifier in target and target[identifier] != item:
            raise ValueError("引用来源编号指向不同内容。")
        target[identifier] = item

    def register_turns(self, visible_dialogue: Iterable[Mapping], *, include_question_context: bool = False) -> None:
        """Project visible patient wording and optional preceding questions, without hidden actor metadata.

        A preceding question provides context for short answers. Only patient
        turn wording can be cited through the patient_turn evidence source.
        """
        if type(include_question_context) is not bool:
            raise ValueError("是否保留问题上下文须为布尔值。")
        staged = dict(self._turns)
        context = dict(self._question_context)
        question = self._pending_question if include_question_context else None
        carried = question is not None
        for turn in visible_dialogue:
            if not isinstance(turn, Mapping):
                raise ValueError("患者来源话轮无效。")
            if include_question_context and turn.get("role") == "doctor" and turn.get("action") == "ask":
                if (not _nonblank(turn.get("text")) or not isinstance(turn.get("turn_id"), str)
                        or not SOURCE_IDENTIFIER.fullmatch(turn["turn_id"])):
                    raise ValueError("医护问题上下文格式无效。")
                question = {"doctor_turn_id": turn["turn_id"], "text": turn["text"]}
                carried = False
                continue
            if turn.get("role") != "patient":
                question = None
                carried = False
                continue
            if not _nonblank(turn.get("text")):
                raise ValueError("患者来源话轮缺少可见文字。")
            item = {key: turn.get(key) for key in ("turn_id", "role", "text")}
            duplicate = item["turn_id"] in staged
            self._register_source(staged, item["turn_id"], item)
            if question is not None and not (carried and duplicate):
                self._register_source(context, item["turn_id"], question)
            question = None
            carried = False
        self._turns = staged
        self._question_context = context
        self._pending_question = question
        self._include_question_context |= include_question_context

    def register_chart(self, approved_chart: Iterable[Mapping]) -> None:
        """Project relevant visible chart rows without using hidden case facts."""
        staged = dict(self._chart)
        for row in approved_chart:
            if not isinstance(row, Mapping):
                raise ValueError("可用临床病历格式无效。")
            if row.get("applicable_to_current_visit") is not True:
                continue
            field = row.get("field")
            if not isinstance(field, str) or not any(key[0] == field for key in self._definitions):
                continue
            if not _nonblank(row.get("value")):
                raise ValueError("可用临床病历缺少原文。")
            item = {key: row[key] for key in ("chart_id", "field", "value", "state", "scope", "temporal_status")
                    if key in row and isinstance(row[key], str)}
            self._register_source(staged, item.get("chart_id"), item)
        self._chart = staged

    def extraction_input(self) -> dict:
        """Return registered definitions, identities, and public evidence sources."""
        payload = {"field_definitions": [asdict(item) for item in self._definitions.values()],
                   "subjects": self._subjects, "patient_turns": list(self._turns.values()),
                   "initial_chart": list(self._chart.values())}
        if self._include_question_context:
            payload["question_context"] = self._question_context
        return deepcopy(payload)

    def _evidence(self, refs: object, concept: str) -> list[dict]:
        if not isinstance(refs, list) or not refs:
            raise ValueError("missing_evidence")
        result = []
        for ref in refs:
            if not isinstance(ref, dict) or ref.keys() != EVIDENCE_KEYS:
                raise ValueError("invalid_evidence_shape")
            kind, identifier, quote = ref["source_type"], ref["source_id"], ref["quote"]
            if not isinstance(identifier, str) or not _nonblank(quote) or len(quote) > 400:
                raise ValueError("invalid_evidence_reference")
            if kind == "patient_turn":
                visible = self._turns.get(identifier, {}).get("text", "")
            elif kind == "chart":
                chart = self._chart.get(identifier, {})
                visible = chart.get("value", "") if chart.get("field") == concept else ""
            else:
                raise ValueError("invalid_evidence_source")
            if quote not in visible:
                raise ValueError("invalid_evidence_quote")
            if ref not in result:
                result.append(dict(ref))
        return result

    @staticmethod
    def _identity(item: dict) -> tuple:
        return tuple(item[key] for key in ("concept_id", "subfield_id", "subject_type", "subject_id",
                                            "temporal_status", "event_time"))

    @staticmethod
    def _has_known_scope(item: dict) -> bool:
        return item["subject_type"] != "unknown" and item["temporal_status"] != "unspecified"

    def _proposal(self, raw: object) -> tuple[dict, str | None]:
        if not isinstance(raw, dict) or raw.keys() - {"corrects_fact_id"} != FACT_KEYS:
            raise ValueError("invalid_fact_shape")
        concept, subfield = raw["concept_id"], raw["subfield_id"]
        if not isinstance(concept, str) or (subfield is not None and not isinstance(subfield, str)):
            raise ValueError("unknown_field")
        definition = self._definitions.get((concept, subfield))
        if definition is None:
            raise ValueError("unknown_field")
        subject_type, subject_id = raw["subject_type"], raw["subject_id"]
        if subject_type not in definition.subject_types:
            raise ValueError("unregistered_or_incompatible_subject")
        known_subject = isinstance(subject_id, str) and subject_id in self._subjects.get(subject_type, ())
        if not known_subject and (subject_type != "unknown" or subject_id is not None):
            raise ValueError("unregistered_or_incompatible_subject")
        assertion = raw["assertion"]
        if assertion not in ASSERTIONS:
            raise ValueError("invalid_assertion")
        value = raw["value"]
        if value is not None and (not _nonblank(value) or assertion in {"unknown", "declined"}):
            raise ValueError("invalid_fact_value")
        period = "unspecified" if raw["temporal_status"] is None else raw["temporal_status"]
        if not isinstance(period, str) or period not in TEMPORAL_SCOPES:
            raise ValueError("invalid_temporal_status")
        evidence = self._evidence(raw["evidence_refs"], concept)
        event_time = raw["event_time"]
        if event_time is not None and (not _nonblank(event_time)
                                       or not any(event_time in ref["quote"] for ref in evidence)):
            raise ValueError("event_time_without_literal_evidence")
        correction = raw.get("corrects_fact_id")
        item = {**{key: raw[key] for key in sorted(FACT_KEYS)}, "temporal_status": period,
                "value": value.strip() if value is not None else None, "evidence_refs": evidence}
        if correction is not None:
            self._validate_correction(correction, item)
        return item, correction

    def _validate_correction(self, identifier: str, item: dict) -> None:
        original = self._facts.get(identifier) if isinstance(identifier, str) else None
        if (original is None or original["superseded_by"] is not None
                or original["verification_status"] == "semantically_rejected"
                or not self._has_known_scope(item) or self._identity(item)[:-1] != self._identity(original)[:-1]
                or item["assertion"] not in {"present", "absent"}):
            raise ValueError("correction_has_no_compatible_fact")
        positions = dict(zip(self._turns, range(len(self._turns))))
        original_positions = [positions[ref["source_id"]] for ref in original["evidence_refs"]
                              if ref["source_type"] == "patient_turn"]
        if not any(ref["source_type"] == "patient_turn" and EXPLICIT_CORRECTION.search(ref["quote"])
                   and positions[ref["source_id"]] > max(original_positions, default=-1)
                   for ref in item["evidence_refs"]):
            raise ValueError("correction_without_explicit_new_evidence")

    @staticmethod
    def _source_type(evidence: list[dict]) -> str:
        kinds = {ref["source_type"] for ref in evidence}
        return next(iter(kinds)) if len(kinds) == 1 else "mixed"

    def _matching_fact(self, item: dict, correction: str | None) -> dict | None:
        for fact in self._facts.values():
            if (fact["superseded_by"] is not None or fact["verification_status"] == "semantically_rejected"
                    or fact["corrects_fact_id"] != correction or self._identity(fact) != self._identity(item)
                    or any(fact[key] != item[key] for key in ("assertion", "value"))):
                continue
            if self._has_known_scope(item) or all(ref in fact["evidence_refs"] for ref in item["evidence_refs"]):
                return fact
        return None

    def ingest(self, proposals: list[dict]) -> dict:
        """Save independently validated proposals. Invalid proposals produce coded rejections."""
        if not isinstance(proposals, list):
            raise ValueError("原子事实候选须为数组。")
        accepted, rejected = [], []
        for index, raw in enumerate(proposals, 1):
            try:
                item, correction = self._proposal(raw)
            except ValueError as exc:
                rejected.append({"index": index, "reason": str(exc)})
                continue
            existing = self._matching_fact(item, correction)
            if existing is None:
                identifier = f"CF{len(self._facts) + 1:04d}"
                self._facts[identifier] = {
                    **item, "fact_id": identifier, "source_type": self._source_type(item["evidence_refs"]),
                    "verification_status": "semantic_review_pending", "evidence_location_verified": True,
                    "corrects_fact_id": correction, "superseded_by": None,
                }
                operation = "correction_proposed" if correction else "added"
                self._history.append({"action": operation, "fact_id": identifier, "corrects_fact_id": correction})
            else:
                identifier = existing["fact_id"]
                extra = [ref for ref in item["evidence_refs"] if ref not in existing["evidence_refs"]]
                operation = "merged_evidence" if extra else "duplicate"
                if extra:
                    existing["evidence_refs"].extend(extra)
                    existing["source_type"] = self._source_type(existing["evidence_refs"])
                    self._history.append({"action": operation, "fact_id": identifier, "evidence_refs": extra})
            accepted.append({"index": index, "fact_id": identifier, "operation": operation})
        return {"accepted": accepted, "rejected": rejected}

    def review(self, fact_id: str, *, decision: str, reviewer: str) -> None:
        """Apply a caller-authorized semantic decision. Require a reviewed correction to replace a fact."""
        fact = self._facts.get(fact_id) if isinstance(fact_id, str) else None
        if (fact is None or fact["verification_status"] != "semantic_review_pending" or fact["superseded_by"]
                or decision not in ("accept", "reject") or not _nonblank(reviewer)):
            raise ValueError("事实审核须指定待审核事实、决定及审核人。")
        correction = fact["corrects_fact_id"]
        if correction is not None and decision == "accept":
            self._validate_correction(correction, fact)
            self._facts[correction]["superseded_by"] = fact_id
        fact["verification_status"] = "semantically_verified" if decision == "accept" else "semantically_rejected"
        self._history.append({"action": "semantic_review", "fact_id": fact_id, "decision": decision,
                              "reviewer": reviewer.strip(), "superseded_fact_id": correction if decision == "accept" else None})

    def _conflict(self, left: dict, right: dict) -> bool:
        # With missing time or subject resolution, retain both candidates for review without asserting a contradiction.
        if not self._has_known_scope(left) or self._identity(left) != self._identity(right):
            return False
        if {left["assertion"], right["assertion"]} == {"present", "absent"}:
            absent = left if left["assertion"] == "absent" else right
            present = right if absent is left else left
            return absent["value"] is None or absent["value"] == present["value"]
        definition = self._definitions[(left["concept_id"], left["subfield_id"])]
        return (definition.value_cardinality == "single" and left["assertion"] == right["assertion"] == "present"
                and left["value"] is not None and right["value"] is not None and left["value"] != right["value"])

    def snapshot(self) -> dict:
        """Preserve all facts, evidence and review history, including rejected and superseded candidates."""
        active = [fact for fact in self._facts.values() if fact["superseded_by"] is None
                  and fact["verification_status"] != "semantically_rejected"]
        active_ids = {fact["fact_id"] for fact in active}
        repairs: dict[str, list[str]] = {}
        for fact in active:
            if fact["corrects_fact_id"] and fact["verification_status"] == "semantic_review_pending":
                repairs.setdefault(fact["corrects_fact_id"], []).append(fact["fact_id"])
        facts = []
        for fact_id, item in self._facts.items():
            related = [other["fact_id"] for other in active if other["fact_id"] != fact_id and self._conflict(item, other)]
            facts.append({**item, "conflict_fact_ids": related if fact_id in active_ids else [],
                          "pending_correction_fact_ids": repairs.get(fact_id, [])})
        return deepcopy({"schema": SCHEMA, "facts": facts, "history": self._history})
