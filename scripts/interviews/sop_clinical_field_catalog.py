"""Build an extraction-only research catalog from the frozen SOP field definitions."""

from __future__ import annotations

import re
from dataclasses import asdict

from scripts.interviews.sop_clinical_fact_ledger import ENGINEERING_REVIEW_STATUS, FactDefinition


SCHEMA = "sop-clinical-field-catalog/v1"
_SHA256 = re.compile(r"[0-9a-f]{64}")
_SOURCE_KEYS = ("sop_input_sha256", "source_sop_sha256", "m2_m3_shared_knowledge_sha256")

# These are object-typing constraints for the existing frozen taxonomy. No
# clinical necessity, completeness, reuse or skip criteria follow from them.
_PATIENT_FIELDS = frozenset({
    "visit.purpose", "patient.goal", "history.diabetes", "history.hypertension", "history.allergies",
    "medication.current", "care.support",
})
_WOUND_FIELDS = frozenset({
    "wound.location", "wound.onset", "wound.cause", "wound.change", "wound.pain", "wound.exudate", "wound.odor",
    "care.current_treatment", "care.dressing_change",
})


def _frozen_provenance(provenance: dict) -> dict:
    if (not isinstance(provenance, dict)
            or any(not isinstance(provenance.get(key), str) or not _SHA256.fullmatch(provenance[key])
                   for key in _SOURCE_KEYS)):
        raise ValueError("冻结 SOP 工程字段须登记输入、规则及共享知识校验值。")
    return {key: provenance[key] for key in _SOURCE_KEYS}


def _subject_types(concept_id: str) -> tuple[str, ...]:
    if concept_id in _PATIENT_FIELDS:
        return ("patient", "unknown")
    if concept_id in _WOUND_FIELDS:
        return ("wound", "unknown")
    return ("unknown",)


def build_frozen_field_catalog(source: dict, provenance: dict) -> dict:
    """Project field descriptions only, from the previously validated SOP input.

    The caller verifies the frozen files. Generic encounter handles identify the
    context of the conversation, without inferring a body site or other wound
    identity. Unknown or other-wound references remain unresolved unless later
    confirmed by eligible evidence.
    """
    if not isinstance(source, dict) or not isinstance(source.get("fields"), list) or not source["fields"]:
        raise ValueError("冻结 SOP 缺少字段目录。")
    frozen = _frozen_provenance(provenance)

    fields = []
    ids = set()
    for item in source["fields"]:
        if not isinstance(item, dict) or not isinstance(item.get("id"), str) or item["id"] in ids:
            raise ValueError("冻结 SOP 字段编号缺失或重复。")
        concept = item["id"]
        ids.add(concept)
        definition = item.get("definition")
        if isinstance(definition, str) and not definition.strip():
            definition = None
        field = FactDefinition(
            concept_id=concept, label=item.get("label"),
            source=f"frozen_sop_input_sha256:{frozen['sop_input_sha256']}#fields/{concept}",
            review_status=ENGINEERING_REVIEW_STATUS, subject_types=_subject_types(concept),
            definition=definition,
        )
        fields.append({**asdict(field), "subject_types": list(field.subject_types)})

    return {
        "schema": SCHEMA,
        "purpose": "research_extraction_only",
        "clinical_review_status": "pending",
        "provenance": frozen,
        "field_definitions": fields,
        "subjects": {"patient": ["patient_current"], "wound": ["wound_current"]},
        "subject_scopes": {"patient": {"patient_current": "current"}, "wound": {"wound_current": "current"}},
    }


def catalog_definitions(catalog: dict) -> list[FactDefinition]:
    """Convert the engineering catalog to the ledger's strict typed definitions."""
    if (not isinstance(catalog, dict) or catalog.get("schema") != SCHEMA
            or catalog.get("purpose") != "research_extraction_only"
            or catalog.get("clinical_review_status") != "pending"
            or not isinstance(catalog.get("field_definitions"), list) or not catalog["field_definitions"]):
        raise ValueError("冻结工程研究字段目录无效。")
    provenance = _frozen_provenance(catalog.get("provenance"))
    definitions = []
    ids = set()
    for row in catalog["field_definitions"]:
        if (not isinstance(row, dict) or row.get("review_status") != ENGINEERING_REVIEW_STATUS
                or not isinstance(row.get("subject_types"), list)):
            raise ValueError("冻结工程研究字段定义无效。")
        definition = FactDefinition(**{**row, "subject_types": tuple(row["subject_types"])})
        if (definition.subject_types != _subject_types(definition.concept_id)
                or definition.subfield_id is not None or definition.value_cardinality != "multiple"
                or definition.source != f"frozen_sop_input_sha256:{provenance['sop_input_sha256']}#fields/{definition.concept_id}"):
            raise ValueError("冻结研究字段定义包含未登记约束或来源变化。")
        if definition.concept_id in ids:
            raise ValueError("冻结工程研究字段定义重复。")
        ids.add(definition.concept_id)
        definitions.append(definition)
    return definitions
