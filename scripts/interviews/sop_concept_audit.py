#!/usr/bin/env python3
"""Audit and normalize stored concept candidates without modifying the source corpus."""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import (
    PipelineError, batch_root, digest_file, manifest_for, read_json, secure_mkdir, secure_write, write_json, write_jsonl,
)
from scripts.interviews.sop_concept_catalog import (
    CATALOG_PATH, PENDING, REVIEW_DECISIONS, TOKEN, V1_PATH, ConceptCatalog, candidate_snapshot, load_candidate_catalog,
)
from scripts.interviews.sop_concept_evidence import (
    ASSERTIONS, KINDS, QUESTION_LOOKBACK_SEGMENTS, SOURCE_ROLES, TEMPORAL,
    audit_evidence, encounter_id, pick, read_transcript,
)
from scripts.interviews.sop_dialogue_cases import APPROVALS, DEMO_ID
from scripts.interviews.sop_trajectory_audit import _write_csv
from src.perception.segmentation.interview_observations import get_observations, stable_observation_id


SCHEMA = "sop-concept-audit/v1"
LEGACY = "legacy_without_encounter_metadata"
CURRENT = "with_encounter_metadata"
CATEGORIES = {
    "MAP_EXISTING": "现有字段映射候选",
    "EXTENSION_CANDIDATE": "字段或属性扩展候选",
    "CLINICAL_OBSERVATION": "临床检查和资料信息",
    "CLINICAL_WORKFLOW": "临床决策与交接",
    "ADMINISTRATIVE": "行政与服务流程",
    "REVIEW_REQUIRED": "证据或语义待核",
}
OBSID = re.compile(r"obs_[0-9a-f]{24}")
SHA256 = re.compile(r"[0-9a-f]{64}")
SAFE_VERSION = re.compile(r"v?\d+(?:\.\d+){0,3}")
SUBJECT_KEY = re.compile(r"(?:patient|wound)_(?:current|[0-9]{1,3})")
ADMIN = re.compile(r"(?:^|[._])(?:admin|registration|payment|billing|appointment|insurance|identity|queue|scheduling)(?:$|[._])")
OBJECTIVE = re.compile(r"(?:^|[._])(?:blood_glucose|blood_sugar|glucose|hba1c|exam|test_result|lab|vital_sign|wound_measurement)(?:$|[._])")
WORKFLOW = re.compile(r"(?:^|[._])(?:handoff|workflow|follow_up|clinical_decision|counseling|recommendation|care_plan)(?:$|[._])")
OPENINGS = re.compile(r"(?:^|[._])(?:openings?|wound_count|multiple_wounds)(?:$|[._])")
SAFE_NAMESPACE = re.compile(
    r"^(?:visit|wound|history|medication|care|patient|clinical|admin|workflow|lab|exam|procedure|symptom)[._]"
)
ALIAS_GUARDS = {
    "history.diabetes": re.compile(r"血糖(?:偏高|升高|高)|糖化血红蛋白|\b(?:glucose|blood sugar|hba1c)\b", re.I),
    "medication.current": re.compile(r"以前|之前|曾经|已经停|\b(?:previously|stopped)\b", re.I),
    "care.current_treatment": re.compile(r"打算|计划|拟[于行]|准备|下次|\b(?:planned|will)\b", re.I),
}
HUMAN_COLUMNS = (
    "review_status", "review_decision", "review_concept_id", "reviewer", "reviewed_at", "review_reason", "review_evidence",
)
OBSERVATION_COLUMNS = (
    "demo_id", "annotation_item", "observation_id", "original_observation_id", "raw_concept_id", "original_kind",
    "annotation_format", "annotation_declared_version", "encounter_id", "encounter_origin", "annotation_sha256",
    "transcript_sha256", "v1_catalog_revision", "candidate_catalog_version", "registered_v1_concept_id",
    "candidate_category", "classification_reason", "classification_source", "source_type", "assertion_status",
    "temporal_status", "scope", "subject_type", "subject_id", "semantic_support",
)
SHEET_COLUMNS = (*OBSERVATION_COLUMNS, "candidate_targets", "evidence_locations", "quality_flags", "privacy_flags",
                 "exploratory_category", "exploratory_target", "exploratory_csv_line", *HUMAN_COLUMNS)


def _source_path(root: Path, relative: str) -> Path:
    path = (root / relative).resolve()
    if root not in path.parents:
        raise ValueError("语料文件必须位于指定批次目录内。")
    return path


def _code(value: object) -> str:
    return value.strip().casefold() if isinstance(value, str) else ""


def _choice(category: str, reason: str, *targets: str) -> dict:
    return {"candidate_category": category, "classification_reason": reason,
            "candidate_targets": sorted(set(targets)), "classification_source": "versioned_rules"}


def _classify(raw: dict, registered: str | None, catalog: ConceptCatalog) -> dict:
    code = _code(raw.get("concept_id"))
    kind = pick(raw.get("kind"), KINDS)
    fragments = [part.strip() for part in re.split(r"[+/、,，;；|]", code)]
    targets = {catalog.aliases.get(part) or catalog.extension_aliases.get(part) or part for part in fragments}
    targets.intersection_update(catalog.fields)
    # Prefer strong boundaries over naming and external suggestions.
    if any(ADMIN.search(part) for part in fragments):
        return _choice("ADMINISTRATIVE", "administrative_identifier")
    if any(OBJECTIVE.search(part) for part in fragments):
        return _choice("CLINICAL_OBSERVATION", "objective_measurement_identifier")
    if kind in {"plan", "decision", "handoff"} or any(WORKFLOW.search(part) for part in fragments):
        return _choice("CLINICAL_WORKFLOW", "clinical_workflow_kind_or_identifier")
    if kind == "clinician_observation" or raw.get("source_type") == "clinician_observation":
        return _choice("CLINICAL_OBSERVATION", "clinical_observation_source")
    if any(OPENINGS.search(part) for part in fragments):
        return _choice("REVIEW_REQUIRED", "opening_count_and_wound_identity_distinct")
    if len(fragments) > 1:
        return _choice("REVIEW_REQUIRED", "compound_annotation_review", *targets)
    target = registered or catalog.aliases.get(code)
    temporal = pick(raw.get("temporal_status"), TEMPORAL)
    time_target = target or catalog.extension_aliases.get(code)
    if time_target in {"medication.current", "care.current_treatment", "medication.history", "care.treatment_history"}:
        if temporal == "planned":
            return _choice("CLINICAL_WORKFLOW", "planned_action_not_delivered")
        if (time_target, temporal) in {("medication.current", "past"), ("care.current_treatment", "past"),
                                       ("medication.history", "current"), ("care.treatment_history", "current")}:
            return _choice("REVIEW_REQUIRED", "field_time_conflict", time_target)
    ref_text = [ref.get("quote") for ref in raw["evidence"] if isinstance(ref, dict)] if isinstance(raw.get("evidence"), list) else []
    if target in ALIAS_GUARDS and any(ALIAS_GUARDS[target].search(text) for text in
                                      [raw.get("observation"), *ref_text] if isinstance(text, str)):
        return _choice("REVIEW_REQUIRED", "field_scope_needs_review", target)
    if registered:
        return _choice("MAP_EXISTING", "exact_v1_identifier", registered)
    if target:
        return _choice("MAP_EXISTING", "explicit_versioned_alias", target)
    if not code or code == "unknown":
        return _choice("REVIEW_REQUIRED", "concept_missing" if not code else "concept_unknown")
    if code in catalog.extension_aliases:
        return _choice("EXTENSION_CANDIDATE", "proposal_alias", catalog.extension_aliases[code])
    proposed = [key for key, field in catalog.fields.items()
                if code == field["label"].casefold() or (code.startswith(key + ".") and TOKEN.fullmatch(code))]
    if len(proposed) == 1:
        reason = "catalog_label_match" if code == catalog.fields[proposed[0]]["label"].casefold() else "possible_subattribute"
        return _choice("EXTENSION_CANDIDATE" if reason == "possible_subattribute" else "REVIEW_REQUIRED", reason, *proposed)
    return _choice("REVIEW_REQUIRED", "unmatched_identifier")


def _attributes(raw: dict, kind: str | None) -> tuple[dict, set[str]]:
    assertion = pick(raw.get("assertion_status"), ASSERTIONS)
    temporal = pick(raw.get("temporal_status"), TEMPORAL)
    source = pick(raw.get("source_type"), set(SOURCE_ROLES) | {"unknown"})
    scope = pick(raw.get("scope"), {"current", "other_wound", "unknown"})
    subject_type = pick(raw.get("subject_type"), {"patient", "wound", "unknown"})
    # Exact source objects and times are recoverable using the original locator.
    # Text values (including free-form time and body site) are excluded from this export.
    explicit_subject = raw.get("subject_id") or raw.get("wound_id")
    has_subject = isinstance(explicit_subject, str) and bool(explicit_subject.strip())
    subject_id = explicit_subject if has_subject and SUBJECT_KEY.fullmatch(explicit_subject) else None
    wound_ids = raw.get("wound_ids")
    safe_wounds = []
    if isinstance(wound_ids, list):
        safe_wounds = sorted({key for key in wound_ids
                              if isinstance(key, str) and key.startswith("wound_") and SUBJECT_KEY.fullmatch(key)})
    has_time = isinstance(raw.get("effective_time"), str) and bool(raw["effective_time"].strip())
    flags = set()
    if kind in {"answer", "clinician_observation", "plan", "decision"}:
        if not assertion:
            flags.add("assertion_status_missing_or_invalid")
        if not temporal and not has_time:
            flags.add("structured_time_missing")
        if not has_subject:
            flags.add("explicit_subject_id_missing")
        elif subject_id is None:
            flags.add("explicit_subject_id_withheld")
    if kind == "question" and (assertion or raw.get("value") is not None):
        flags.add("question_has_assertion_or_value")
    if source in {None, "unknown"}:
        flags.add("source_type_missing")
    if raw.get("directness") == "inferred":
        flags.add("inferred_annotation")
    return {
        "source_type": source, "raw_assertion_status": assertion, "assertion_status": None if kind == "question" else assertion,
        "temporal_status": temporal, "scope": scope, "subject_type": subject_type, "subject_id": subject_id,
        "wound_ids": safe_wounds,
        "effective_time_in_source": has_time, "explicit_subject_id_in_source": has_subject,
        "possible_multiple_wounds_in_source": len(safe_wounds) > 1,
        "directness": pick(raw.get("directness"), {"direct", "inferred"}),
    }, flags


def _make_row(raw: dict, position: int, demo: str, annotation: dict, source: dict, transcript, catalog: ConceptCatalog) -> dict:
    v1 = {entry["concept_id"] for entry in catalog.v1["concepts"]}
    raw_id = raw.get("concept_id")
    registered = raw_id if isinstance(raw_id, str) and raw_id in v1 else None
    kind = pick(raw.get("kind"), KINDS)
    declared = encounter_id(raw.get("encounter_id"), demo)
    evidence, quality, risks = audit_evidence(raw, demo, declared, transcript)
    attributes, flags = _attributes(raw, kind)
    quality.update(flags)
    inferred = {ref["encounter_id"] for ref in evidence if ref["literal_status"] == "literal_match"}
    if declared:
        actual, encounter_origin = declared, "annotation_declared"
        if transcript.encounters and declared not in transcript.encounters:
            quality.add("annotation_encounter_not_in_transcript")
    elif len(inferred) == 1:
        actual = next(iter(inferred))
        encounter_origin = ("literal_evidence_projection" if transcript.encounters[actual] == "declared"
                            else "legacy_transcript_projection")
    elif len(transcript.encounters) == 1:
        actual, encounter_origin = next(iter(transcript.encounters)), "single_transcript_encounter_projection"
    else:
        actual, encounter_origin = None, "unresolved"
    if actual is None:
        quality.add("annotation_encounter_unresolved")
    if raw.get("encounter_id") and declared is None:
        quality.add("annotation_encounter_invalid")
    if not kind:
        quality.add("annotation_kind_missing_or_invalid")
    original_id = raw.get("observation_id")
    if original_id is not None and (not isinstance(original_id, str) or not OBSID.fullmatch(original_id)):
        quality.add("original_observation_id_withheld")
    safe_id = (not risks and isinstance(raw_id, str) and len(raw_id) <= 90 and TOKEN.fullmatch(raw_id)
               and (raw_id in catalog.fields or raw_id in catalog.aliases or raw_id in catalog.extension_aliases
                    or raw_id == "unknown" or SAFE_NAMESPACE.match(raw_id)))
    if raw_id is not None and not safe_id:
        quality.add("original_concept_id_withheld")
    version = annotation.get("schema_version")
    version = str(version) if isinstance(version, (int, str)) and SAFE_VERSION.fullmatch(str(version)) else None
    catalog_revision = annotation.get("concept_catalog_revision")
    return {
        "observation_id": stable_observation_id(demo, position, raw),
        "original_observation_id": original_id if isinstance(original_id, str) and OBSID.fullmatch(original_id) else None,
        "raw_concept_id": raw_id if safe_id else None,
        "registered_v1_concept_id": registered,
        "demo_id": demo, "annotation_item": position + 1, "encounter_id": actual, "encounter_origin": encounter_origin,
        "annotation_format": source["annotation_format"], "annotation_declared_version": version,
        "annotation_catalog_revision": catalog_revision if isinstance(catalog_revision, str) and SHA256.fullmatch(catalog_revision) else None,
        "original_kind": kind, "source_approved": source["source_approved"],
        "annotation_sha256": source["annotation_sha256"], "transcript_sha256": source["transcript_sha256"],
        "v1_catalog_revision": catalog.v1["revision"], "candidate_catalog_version": catalog.candidate["version"],
        "evidence": evidence, "semantic_support": PENDING, "quality_flags": sorted(quality),
        "privacy_flags": sorted(risks), "external_use_status": "blocked_pending_privacy_review",
        **attributes, **_classify(raw, registered, catalog),
        "review_status": PENDING, "normalized_fact": None,
    }


def _context_and_duplicates(rows: list[dict], raw_rows: list[dict]) -> int:
    questions: dict[tuple[str, str], list[tuple[int, str]]] = defaultdict(list)
    duplicates: dict[tuple, list[dict]] = defaultdict(list)
    for row, raw in zip(rows, raw_rows, strict=True):
        targets = row["candidate_targets"]
        field = targets[0] if len(targets) == 1 else _code(raw.get("concept_id"))
        if not field or field == "unknown":
            continue
        for ref in row["evidence"]:
            if (row["original_kind"] == "question" and ref["literal_status"] == "literal_match"
                    and ref["speaker_role"] == "clinician"):
                questions[(ref["encounter_id"], field)].append((ref["segment_position_in_encounter"], row["observation_id"]))
        if (all(ref["literal_status"] == "literal_match" for ref in row["evidence"]) and row["evidence"]
                and not any(flag.startswith("evidence_") for flag in row["quality_flags"])):
            spans = {(ref.get("segment_id"), ref.get("quote")) for ref in raw["evidence"]}
            signature = (row["encounter_id"], field, row["original_kind"], row["source_type"], row["temporal_status"],
                         row["assertion_status"], json.dumps([raw.get(key) for key in
                         ("scope", "subject_id", "wound_id", "wound_ids", "effective_time", "value")], sort_keys=True),
                         tuple(sorted(spans)))
            duplicates[signature].append(row)
    for row, raw in zip(rows, raw_rows, strict=True):
        row["nearby_question_candidate_ids"] = []
        if row["original_kind"] != "answer":
            continue
        targets = row["candidate_targets"]
        field = targets[0] if len(targets) == 1 else _code(raw.get("concept_id"))
        answers = [ref for ref in row["evidence"] if ref["short_reply"]]
        if not answers:
            continue
        found = set()
        for ref in answers:
            if ref["literal_status"] != "literal_match" or ref["speaker_role"] not in {"patient", "caregiver"}:
                continue
            position = ref["segment_position_in_encounter"]
            found.update(key for index, key in questions[(ref["encounter_id"], field)]
                         if 0 < position - index <= QUESTION_LOOKBACK_SEGMENTS)
        row["nearby_question_candidate_ids"] = sorted(found)
        if not found:
            row["quality_flags"] = sorted(set(row["quality_flags"]) | {"short_reply_context_unverified"})
    groups = 0
    for members in duplicates.values():
        if len(members) > 1:
            groups += 1
            for row in members:
                row["possible_duplicate_group"] = members[0]["observation_id"]
    return groups


def _candidate_indication(raw: str) -> str | None:
    # Column aliases are terminology only; descriptive free text stays in the source CSV.
    for code, label in CATEGORIES.items():
        if raw == code or raw == label:
            return code
    return None


def _import_review(path: Path, rows: list[dict], catalog: ConceptCatalog) -> dict:
    by_stable = {row["observation_id"]: row for row in rows}
    by_locator = {(row["demo_id"], str(row["annotation_item"])): row for row in rows}
    base = {field["concept_id"] for field in catalog.v1["concepts"]}
    original = defaultdict(list)
    for row in rows:
        if row["original_observation_id"]:
            original[row["original_observation_id"]].append(row)
    observed = set()
    source_sha256 = digest_file(path)
    with path.open(encoding="utf-8-sig", newline="") as handle:
        reader = csv.DictReader(handle)
        columns = set(reader.fieldnames or ())
        if (not reader.fieldnames or len(columns) != len(reader.fieldnames)
                or not columns.intersection({"candidate_category", "候选分类"})
                or not (columns.intersection({"observation_id", "观察ID"})
                        or (columns.intersection({"demo_id", "录音编号"})
                            and columns.intersection({"annotation_item", "标注序号"})))):
            raise ValueError("探索审核 CSV 缺少表头或列名重复。")
        for entry in reader:
            line = reader.line_num
            category_text = (entry.get("candidate_category") or entry.get("候选分类") or "").strip()
            target = (entry.get("candidate_concept_id") or entry.get("候选映射概念") or "").strip()
            if None not in entry and not category_text and not target:
                continue
            stable = entry.get("observation_id") or entry.get("观察ID") or ""
            demo = entry.get("demo_id") or entry.get("录音编号") or ""
            position = entry.get("annotation_item") or entry.get("标注序号") or ""
            stable, demo, position = stable.strip(), demo.strip(), position.strip()
            stable_row = by_stable.get(stable)
            if not stable_row and len(original.get(stable, ())) == 1:
                stable_row = original[stable][0]
            locator_row = by_locator.get((demo, position)) if demo and position else None
            row = stable_row or locator_row
            category = _candidate_indication(category_text)
            if (None in entry or not row or (stable and not stable_row)
                    or (demo and demo != row["demo_id"]) or (position and position != str(row["annotation_item"]))
                    or row["registered_v1_concept_id"] or row["observation_id"] in observed
                    or not category or (target and target not in catalog.fields)
                    or (category == "MAP_EXISTING" and target not in base)):
                raise ValueError(f"探索审核 CSV 第 {line} 行的标识、分类或候选目标无效或重复。")
            observed.add(row["observation_id"])
            row["exploratory_input"] = {"category": category, "target": target or None, "line": line}
    if digest_file(path) != source_sha256:
        raise ValueError("探索审核 CSV 在读取期间变动，请重新运行。")
    return {"sha256": source_sha256, "imported_candidates": len(observed), "status": "exploratory_only"}


def _read_annotation(path: Path, demo: str) -> tuple[dict, str | None, str | None]:
    if not path.is_file():
        return {}, None, "annotation_missing"
    try:
        revision = digest_file(path)
        annotation = read_json(path)
        if (not isinstance(annotation, dict) or annotation.get("demo_id", demo) != demo
                or not isinstance(annotation.get("items"), list)
                or any(not isinstance(item, dict) for item in annotation["items"])):
            raise ValueError("invalid annotation")
        if digest_file(path) != revision:
            return {}, None, "annotation_changed_during_read"
    except (OSError, ValueError, PipelineError):
        return {}, None, "annotation_invalid"
    return annotation, revision, None


def _group_counts(rows: list[dict]) -> dict:
    registered = sum(row["registered_v1_concept_id"] is not None for row in rows)
    unmapped = [row for row in rows if row["registered_v1_concept_id"] is None]
    proposals = sum(row["candidate_category"] == "MAP_EXISTING" and bool(row["candidate_targets"]) for row in unmapped)
    outside = sum(row["candidate_category"] in {"CLINICAL_OBSERVATION", "CLINICAL_WORKFLOW", "ADMINISTRATIVE"}
                  for row in rows)
    return {
        "observation_count": len(rows), "registered": registered, "unregistered": len(unmapped),
        "raw_registration_rate": registered / len(rows) if rows else None,
        "candidate_existing_mapping_count": proposals,
        "candidate_existing_mapping_rate_among_unregistered": proposals / len(unmapped) if unmapped else None,
        "mapped_candidate_reason_counts": dict(Counter(row["classification_reason"] for row in unmapped
                                                      if row["candidate_category"] == "MAP_EXISTING")),
        "scope_exclusions_candidate_count": outside,
        "scope_exclusions_candidate_rate": outside / len(rows) if rows else None,
        "by_kind": dict(Counter(row["original_kind"] or "unknown" for row in rows)),
        "by_source_type": dict(Counter(row["source_type"] or "missing" for row in rows)),
        "by_assertion_status": dict(Counter(row["assertion_status"] or "missing" for row in rows)),
        "by_temporal_status": dict(Counter(row["temporal_status"] or "missing" for row in rows)),
        "unregistered_by_candidate_category": dict(Counter(row["candidate_category"] for row in unmapped)),
        "unregistered_by_reason": dict(Counter(row["classification_reason"] for row in unmapped)),
        "unregistered_by_imported_category": dict(Counter(row["exploratory_input"]["category"]
                                                        for row in unmapped if row.get("exploratory_input"))),
    }


def _review_counts(project: Path, batch: str, source: Path, source_issues: Counter) -> dict:
    path = _source_path(source, "review/observation_reviews.json")
    if not path.is_file():
        return {"status": "no_v1_review_file", "v1_review_count": 0}
    revision = digest_file(path)
    if source_issues:
        return {"status": "v1_review_source_unverified", "v1_review_sha256": revision, "v1_review_count": None}
    try:
        state = get_observations(project, batch)
    except (KeyError, TypeError, OSError, ValueError):
        return {"status": "v1_review_source_unverified", "v1_review_sha256": revision, "v1_review_count": None}
    if state["stale_reviews"] or digest_file(path) != revision:
        return {"status": "stale_or_changed_v1_reviews", "v1_review_sha256": revision, "v1_review_count": None}
    return {"status": "v1_observation_review_roles_unverified", "v1_review_sha256": revision,
            "v1_review_count": state["summary"]["accepted"] + state["summary"]["rejected"]}


def audit_corpus(project: Path, batch: str, catalog_path: Path, review_csv: Path | None = None) -> tuple[dict, list[dict], dict, dict]:
    root = batch_root(batch, project).resolve()
    v1_path = project / V1_PATH
    if not v1_path.is_file():
        v1_path = ROOT / V1_PATH
    manifest = _source_path(root, "corpus_manifest.csv")
    if not manifest.is_file():
        raise ValueError("批次缺少语料清单。")
    manifest_sha = digest_file(manifest)
    _, entries = manifest_for(root)
    catalog_sha = digest_file(catalog_path)
    v1_sha = digest_file(v1_path)
    catalog = load_candidate_catalog(project, catalog_path)
    demos = [row.get("demo_id") for row in entries]
    if any(not isinstance(demo, str) or not DEMO_ID.fullmatch(demo) for demo in demos) or len(set(demos)) != len(demos):
        raise ValueError("清单中录音编号无效或重复。")
    rows = []
    sources = {}
    by_recording = {}
    by_encounter = {}
    privacy_locations = []
    issues: Counter = Counter()
    duplicate_groups = 0
    for entry in sorted(entries, key=lambda row: row["demo_id"]):
        demo = entry["demo_id"]
        approved = all(entry.get(key) == "approved" for key in APPROVALS)
        transcript = read_transcript(_source_path(root, f"redaction/{demo}.jsonl"), demo, approved)
        if approved:
            annotation, revision, annotation_issue = _read_annotation(
                _source_path(root, f"annotations/{demo}.json"), demo,
            )
        else:
            annotation, revision, annotation_issue = {}, None, None
        for issue in (transcript.issue, annotation_issue):
            if issue:
                issues[issue] += 1
        raw_rows = annotation.get("items", [])
        format_name = None
        if annotation:
            format_name = CURRENT if "encounter_ids" in annotation or any(item.get("encounter_id") for item in raw_rows) else LEGACY
        source = {
            "annotation_sha256": revision, "transcript_sha256": transcript.sha256, "source_approved": approved,
            "annotation_format": format_name, "annotation_issue": annotation_issue, "transcript_issue": transcript.issue,
            "annotation_metadata_presence": {
                key: sum(key in item for item in raw_rows)
                for key in ("observation_id", "encounter_id", "source_type", "assertion_status", "temporal_status",
                            "effective_time", "subject_id", "wound_id", "value", "unit")
            } if annotation else None,
        }
        sources[demo] = source
        candidates = [_make_row(raw, index, demo, annotation, source, transcript, catalog)
                      for index, raw in enumerate(raw_rows)]
        duplicate_groups += _context_and_duplicates(candidates, raw_rows)
        rows.extend(candidates)
        declared = {key for key, origin in transcript.encounters.items() if origin == "declared"}
        projected = set(transcript.encounters) - declared
        by_recording[demo] = {"declared_transcript_encounters": len(declared),
                             "projected_transcript_encounters": len(projected)}
        for key in sorted(declared | projected | {row["encounter_id"] for row in candidates if row["encounter_id"]}):
            by_encounter[key] = {"source": "transcript_declared" if key in declared else
                                 "legacy_transcript_projection" if key in projected else "annotation_only",
                                 **_group_counts([row for row in candidates if row["encounter_id"] == key])}
        privacy_locations.extend({"demo_id": demo, **location} for location in transcript.risks)
    imported = _import_review(review_csv, rows, catalog) if review_csv else {"status": "not_supplied", "imported_candidates": 0}
    for demo in by_recording:
        by_recording[demo].update(_group_counts([row for row in rows if row["demo_id"] == demo]))
    stats = {
        "schema": SCHEMA, "batch_id": batch, "status": "partial" if issues or not entries else "computed",
        "manifest_recordings": len(entries), "annotation_recordings": sum(bool(source["annotation_sha256"]) for source in sources.values()),
        "transcript_recordings": sum(bool(source["transcript_sha256"]) for source in sources.values()),
        "declared_transcript_encounters": sum(row["declared_transcript_encounters"] for row in by_recording.values()),
        "projected_transcript_encounters": sum(row["projected_transcript_encounters"] for row in by_recording.values()),
        "annotation_only_encounters": sum(row["source"] == "annotation_only" for row in by_encounter.values()),
        "observations_without_encounter": sum(row["encounter_id"] is None for row in rows),
        "independent_patients": None, "independent_clinical_facts": None,
        "by_annotation_format": {
            name: {"annotation_recordings": sum(source["annotation_format"] == name for source in sources.values()),
                   **_group_counts([row for row in rows if row["annotation_format"] == name])}
            for name in (LEGACY, CURRENT)
        },
        "by_declared_annotation_version": {
            version: _group_counts([row for row in rows if (row["annotation_declared_version"] or "not_declared") == version])
            for version in sorted({row["annotation_declared_version"] or "not_declared" for row in rows})
        },
        "overall": _group_counts(rows), "by_recording": by_recording, "by_encounter": by_encounter,
        "possible_duplicate_groups": duplicate_groups,
        "possible_duplicate_observations": sum("possible_duplicate_group" in row for row in rows),
        "source_issues": dict(issues),
        "clinical_review": {"status": PENDING, "expert_mapping_accuracy": None, "expert_review_completion_rate": None,
                            **_review_counts(project, batch, root, issues)},
    }
    quality = {
        "schema": SCHEMA, "semantic_support_status": PENDING,
        "evidence_references_by_literal_status": dict(Counter(
            ref["literal_status"] for row in rows for ref in row["evidence"])),
        "observation_flags": dict(Counter(flag for row in rows for flag in row["quality_flags"])),
        "assertion_unknown_count": sum(row["assertion_status"] == "unknown" for row in rows),
        "short_reply_matching_question_candidates": sum(bool(row["nearby_question_candidate_ids"]) for row in rows),
        "privacy": {
            "clearance": PENDING, "external_use_status": "blocked_pending_privacy_review",
            "potential_risk_observations": sum(bool(row["privacy_flags"]) for row in rows),
            "potential_risk_segments": len(privacy_locations), "segment_locations": privacy_locations,
            "observation_flags": dict(Counter(flag for row in rows for flag in row["privacy_flags"])),
        },
    }
    if (digest_file(manifest) != manifest_sha or digest_file(catalog_path) != catalog_sha or digest_file(v1_path) != v1_sha
            or any(
                digest_file(_source_path(root, f"{directory}/{demo}.{suffix}")) != source[key]
                for demo, source in sources.items()
                for key, directory, suffix in (("annotation_sha256", "annotations", "json"), ("transcript_sha256", "redaction", "jsonl"))
                if source[key])):
        raise ValueError("审计期间输入发生变动，请重新运行。")
    source_manifest = {
        "schema": SCHEMA, "batch_id": batch, "corpus_manifest_sha256": manifest_sha,
        "v1_catalog_sha256": v1_sha, "v1_catalog_revision": catalog.v1["revision"],
        "candidate_catalog_sha256": catalog_sha, "candidate_catalog_version": catalog.candidate["version"],
        "sources": sources, "exploratory_review": imported,
        "model_calls": 0, "privacy_clearance": PENDING,
    }
    return stats, rows, quality, {"manifest": source_manifest, "catalog": candidate_snapshot(catalog)}


def _review_fields() -> dict:
    return {key: PENDING if key == "review_status" else "" for key in HUMAN_COLUMNS}


def _render_observation(row: dict) -> dict:
    review = row.get("exploratory_input") or {}
    return {
        **{key: row[key] for key in OBSERVATION_COLUMNS}, "candidate_targets": "|".join(row["candidate_targets"]),
        "evidence_locations": json.dumps(row["evidence"], ensure_ascii=False, separators=(",", ":")),
        "quality_flags": "|".join(row["quality_flags"]), "privacy_flags": "|".join(row["privacy_flags"]),
        "exploratory_category": review.get("category"), "exploratory_target": review.get("target"),
        "exploratory_csv_line": review.get("line"), **_review_fields(),
    }


def _registered_sample(rows: list[dict], per_field: int) -> list[dict]:
    groups: dict[str, dict[str, list[dict]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        concept = row["registered_v1_concept_id"]
        if concept:
            groups[concept][row["demo_id"]].append(row)
    selected = []
    for recordings in groups.values():
        remaining = per_field
        for index in range(max(map(len, recordings.values()))):
            for queue in recordings.values():
                if index < len(queue) and remaining:
                    selected.append(queue[index])
                    remaining -= 1
            if not remaining:
                break
    return selected


def _field_review(snapshot: dict, rows: list[dict]) -> list[dict]:
    registered = Counter(row["registered_v1_concept_id"] for row in rows)
    candidates = Counter(target for row in rows if row["registered_v1_concept_id"] is None
                         for target in row["candidate_targets"])
    return [{
        "concept_id": field["concept_id"], "label": field["label"], "definition": field["definition"],
        "catalog_version": snapshot["version"], "origin": field["provenance"]["definition_origin"],
        "aliases": "|".join(field["aliases"]), "category": field["category"], "value_type": field["value_type"],
        "subfields": "|".join(field["subfields"]), "overlaps_with": "|".join(field.get("overlaps_with", ())),
        "design_question": field.get("design_question"), "exact_v1_observations": registered[field["concept_id"]],
        "unregistered_target_mentions": candidates[field["concept_id"]], "guideline_reference": "",
        "allowed_review_decisions": "|".join(REVIEW_DECISIONS), **_review_fields(),
    } for field in snapshot["fields"]]


def _output_directory(project: Path, batch: str, out: Path) -> Path:
    resolved = out.resolve()
    research = (project / "data/processed/interviews/sop_evaluation").resolve()
    if research not in resolved.parents or resolved == batch_root(batch, project).resolve():
        raise ValueError("输出目录须为项目数据下 sop_evaluation 中的新目录。")
    if out.exists() or out.is_symlink():
        raise ValueError("输出目录已存在，请使用新的名称。")
    return resolved


def _write_tables(out: Path, rows: list[dict], snapshot: dict, sample: int) -> None:
    unmapped = [row for row in rows if row["registered_v1_concept_id"] is None]
    tables = {
        "unmapped_concept_audit.csv": unmapped,
        "legacy_mapping_candidates.csv": [row for row in unmapped if row["annotation_format"] == LEGACY],
        "extension_candidates.csv": [
            row for row in unmapped if row["candidate_category"] == "EXTENSION_CANDIDATE"
            or (row.get("exploratory_input") or {}).get("category") == "EXTENSION_CANDIDATE"
        ],
        "registered_sample_review.csv": _registered_sample(rows, sample),
    }
    for name, selected in tables.items():
        _write_csv(out / name, [_render_observation(row) for row in selected], SHEET_COLUMNS)
    frequency = Counter((row["annotation_format"], row["raw_concept_id"] or row["registered_v1_concept_id"] or "(withheld_or_missing)",
                         row["registered_v1_concept_id"] or "", row["original_kind"] or "unknown") for row in rows)
    frequency_columns = ("annotation_format", "raw_concept_id", "registered_v1_concept_id", "original_kind", "observation_count")
    _write_csv(out / "concept_frequency.csv", [dict(zip(frequency_columns, (*key, count), strict=True))
                                             for key, count in sorted(frequency.items())], frequency_columns)
    fields = _field_review(snapshot, rows)
    _write_csv(out / "clinical_catalog_review.csv", fields, tuple(fields[0]))
    for name, review_keys in (
        ("field_necessity_review.csv", ("clinical_priority", "applicability", "scenarios", "evidence_reference")),
        ("field_sufficiency_review.csv", ("sufficient_answer", "necessary_followup", "reuse_conditions", "evidence_reference")),
    ):
        keys = ("concept_id", "label", "definition", "catalog_version", "origin", "allowed_review_decisions")
        values = [{**{key: field[key] for key in keys}, **dict.fromkeys(review_keys, ""), **_review_fields()} for field in fields]
        _write_csv(out / name, values, (*keys, *review_keys, *HUMAN_COLUMNS))
    _write_csv(out / "exploratory_import_template.csv",
               [{"observation_id": row["observation_id"], "demo_id": row["demo_id"], "annotation_item": row["annotation_item"],
                 "candidate_category": "", "candidate_concept_id": ""} for row in unmapped],
               ("observation_id", "demo_id", "annotation_item", "candidate_category", "candidate_concept_id"))


def _markdown(stats: dict, quality: dict, manifest: dict) -> str:
    total = stats["overall"]

    def rate(value: float | None) -> str:
        return f"{value:.1%}" if value is not None else "待核实"

    lines = [
        "# 伤口问诊临床概念审计", "",
        f"清单 {stats['manifest_recordings']} 份，读到 {stats['annotation_recordings']} 份标注及 "
        f"{stats['transcript_recordings']} 份获准读取的脱敏转写。状态 `{stats['status']}`。",
        f"转写明确标注问诊段 {stats['declared_transcript_encounters']} 个，旧格式投影 "
        f"{stats['projected_transcript_encounters']} 个，仅标注侧可见 {stats['annotation_only_encounters']} 个。"
        f"有 {stats['observations_without_encounter']} 条记录无法定位问诊段。独立患者数和独立临床事实数待核实。",
        "", "| 标注格式 | 文件 | 候选观察 | V1 已注册 | 未注册 | 注册率 |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for label, group in stats["by_annotation_format"].items():
        lines.append(f"| {label} | {group['annotation_recordings']} | {group['observation_count']} | {group['registered']} | "
                     f"{group['unregistered']} | {rate(group['raw_registration_rate'])} |")
    lines.extend([
        "", f"全部 {total['observation_count']} 条候选观察，原始注册率 {rate(total['raw_registration_rate'])}。"
        f"在 {total['unregistered']} 条未注册观察中，规则提出 {total['candidate_existing_mapping_count']} 条 V1 映射候选"
        f"（{rate(total['candidate_existing_mapping_rate_among_unregistered'])}）。",
        "", "## 未注册观察的规则候选", "", "| 分类 | 条数 |", "| --- | ---: |",
    ])
    for key, label in CATEGORIES.items():
        lines.append(f"| {label} | {total['unregistered_by_candidate_category'].get(key, 0)} |")
    lines.extend([
        "", f"可能超出患者自述采集范围的候选共 {total['scope_exclusions_candidate_count']} 条，"
        f"分母为全部观察（{rate(total['scope_exclusions_candidate_rate'])}）。其他来源可按独立证据类型复核。",
        f"导入探索审核 {manifest['exploratory_review']['imported_candidates']} 条。导入意见单列，保留规则原始结果。",
        f"检测到 {stats['possible_duplicate_groups']} 个潜在重复组。各原始条目继续保留。",
        f"隐私检查标记 {quality['privacy']['potential_risk_segments']} 个脱敏片段，"
        f"涉及 {quality['privacy']['potential_risk_observations']} 条观察。须在服务器按位置复核。",
        "临床语义、专家映射正确率和专家审核完成率待复核。报告中的引文匹配表示可逐字定位。",
        "输出仅包含安全编号、候选状态和证据位置。审核人应在授权服务器核对来源。", "",
    ])
    return "\n".join(lines)


def write_audit(project: Path, batch: str, catalog_path: Path, out: Path, *, review_csv: Path | None = None,
                sample_per_field: int = 5) -> dict:
    if sample_per_field < 1:
        raise ValueError("每字段抽样数量必须大于零。")
    out = _output_directory(project, batch, out)
    stats, rows, quality, source = audit_corpus(project, batch, catalog_path, review_csv)
    manifest, snapshot = source["manifest"], source["catalog"]
    code_files = (
        "scripts/interviews/sop_concept_audit.py", "scripts/interviews/sop_concept_catalog.py",
        "scripts/interviews/sop_concept_evidence.py", "scripts/interviews/offline_sop_pipeline.py",
        "src/perception/segmentation/interview_observations.py", "src/perception/segmentation/interview_encounters.py",
    )
    manifest.update({"code_sha256": {key: digest_file(ROOT / key) for key in code_files},
                     "sample_per_field": sample_per_field, "short_reply_context_lookback_segments": QUESTION_LOOKBACK_SEGMENTS})
    secure_mkdir(out.parent)
    out.mkdir(mode=0o700, exist_ok=False)
    write_json(out / "corpus_statistics.json", stats)
    write_json(out / "data_quality_report.json", quality)
    write_json(out / "clinical_catalog_v2_candidate.json", snapshot)
    write_jsonl(out / "normalized_observations.jsonl", rows)
    _write_tables(out, rows, snapshot, sample_per_field)
    secure_write(out / "report.md", _markdown(stats, quality, manifest))
    manifest["artifacts_sha256"] = {path.name: digest_file(path) for path in sorted(out.iterdir())}
    write_json(out / "audit_manifest.json", manifest)
    return stats


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--batch-id", default="demo_2026_11_17_all")
    parser.add_argument("--catalog", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--review-csv", type=Path)
    parser.add_argument("--sample-per-field", type=int, default=5)
    args = parser.parse_args()
    try:
        stats = write_audit(args.project_root, args.batch_id, args.catalog or args.project_root / CATALOG_PATH,
                            args.out, review_csv=args.review_csv, sample_per_field=args.sample_per_field)
    except (OSError, PipelineError, ValueError) as exc:
        print(f"概念审计失败 · {exc}", file=sys.stderr)
        return 1
    total = stats["overall"]
    print(f"{stats['status']} · 清单 {stats['manifest_recordings']} 份 · 候选 {total['observation_count']} 条 · "
          f"未注册 {total['unregistered']} 条")
    print(args.out / "report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
