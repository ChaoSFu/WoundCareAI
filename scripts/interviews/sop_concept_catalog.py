"""Read the standalone concept proposal and expand its inherited review rows."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from scripts.interviews.offline_sop_pipeline import read_json
from src.perception.segmentation.interview_observations import load_concept_catalog


CATALOG_PATH = Path("configs/interview_concepts_v2_candidate.json")
V1_PATH = Path("configs/interview_concepts.json")
PENDING = "pending_clinical_review"
TOKEN = re.compile(r"[a-z][a-z0-9_]*(?:[.:-][a-z][a-z0-9_]*)*")
REVIEW_DECISIONS = (
    "agree", "change_definition", "merge", "split", "add_concept", "make_subfield",
    "scenario_only", "out_of_scope", "reject", "insufficient_evidence",
)


@dataclass(frozen=True)
class ConceptCatalog:
    v1: dict
    candidate: dict
    fields: dict[str, dict]
    aliases: dict[str, str]
    extension_aliases: dict[str, str]


def load_candidate_catalog(project: Path, candidate_path: Path) -> ConceptCatalog:
    v1 = load_concept_catalog(project)
    base = {field["concept_id"]: field for field in v1["concepts"]}
    candidate = read_json(candidate_path)
    if (not isinstance(candidate, dict) or candidate.get("schema") != "interview-concepts-candidate/v1"
            or candidate.get("base_catalog") != {key: v1[key] for key in ("catalog_id", "version")}
            or candidate.get("review_status") != PENDING
            or not isinstance(candidate.get("version"), str)
            or not re.fullmatch(r"\d+\.\d+\.\d+-candidate\.\d+", candidate["version"])
            or not isinstance(candidate.get("fields"), list)):
        raise ValueError("V2 候选目录的继承版本、结构或审核状态无效。")

    aliases = candidate.get("aliases_to_v1")
    if (not isinstance(aliases, dict)
            or any(not TOKEN.fullmatch(key) or key in base or not isinstance(target, str) or target not in base
                   for key, target in aliases.items())):
        raise ValueError("V2 历史别名必须指向唯一的 V1 字段。")

    fields = {}
    extension_aliases = {}
    for field in candidate["fields"]:
        if not isinstance(field, dict):
            raise ValueError("V2 扩展字段格式无效。")
        concept = field.get("concept_id")
        names = field.get("aliases")
        if (not isinstance(concept, str) or not TOKEN.fullmatch(concept) or concept in base or concept in fields
                or not isinstance(names, list) or any(not isinstance(name, str) or not TOKEN.fullmatch(name) for name in names)
                or not all(isinstance(field.get(key), str) and field[key] for key in
                           ("label", "definition", "category", "value_type", "cardinality", "design_question"))
                or not all(isinstance(field.get(key), list) and field[key]
                           and all(isinstance(value, str) and value for value in field[key]) for key in
                           ("subfields", "subject_scope", "temporal_scope", "overlaps_with"))):
            raise ValueError("V2 扩展字段的编号、别名或结构定义无效。")
        for name in [concept, *names]:
            if name in aliases or name in base or name in extension_aliases:
                raise ValueError("V2 扩展字段别名存在冲突。")
            extension_aliases[name] = concept
        fields[concept] = field
    for field in fields.values():
        if not set(field["overlaps_with"]).issubset(base.keys() | fields.keys()):
            raise ValueError("V2 扩展字段引用了未知的重叠字段。")
    return ConceptCatalog(v1, candidate, {**base, **fields}, aliases, extension_aliases)


def candidate_snapshot(catalog: ConceptCatalog) -> dict:
    base = {field["concept_id"] for field in catalog.v1["concepts"]}
    fields = []
    for concept, field in catalog.fields.items():
        inherited = concept in base
        fields.append({
            "aliases": sorted(alias for alias, target in catalog.aliases.items() if target == concept),
            "category": concept.split(".")[0],
            "cardinality": None,
            "subfields": [],
            "subject_scope": None,
            "temporal_scope": None,
            **field,
            "allowed_sources": None if inherited else ["patient_report", "caregiver_report"],
            "applicability": None,
            "sufficiency_criteria": None,
            "clarification_conditions": None,
            "evidence_requirements": {"literal_anchor": True, "semantic_review": PENDING},
            "mandatory": None,
            "provenance": {
                "definition_origin": "v1_development_catalog" if inherited else "research_design_proposal",
                "corpus_evidence": None, "guideline_evidence": None, "expert_decision": None,
            },
            "review_status": PENDING,
        })
    return {**{key: catalog.candidate[key] for key in ("schema", "catalog_id", "version", "review_status")},
            "base_catalog_revision": catalog.v1["revision"], "fields": fields, "aliases_to_v1": catalog.aliases}
