"""A common, structured-only record comparison with conservative metadata credit."""

from __future__ import annotations

import hashlib
from collections import Counter
from copy import deepcopy
from pathlib import Path

from scripts.interviews.sop_clinical_fact_ledger import ASSERTIONS, EVIDENCE_KEYS, SUBJECT_TYPES
from scripts.interviews.sop_clinical_record_methods import ATOMIC_RECORD_SCHEMA
from scripts.interviews.sop_dialogue_runtime import SCOPES, TEMPORAL_STATES
from scripts.interviews.sop_dialogue_scoring import _dialogue_inputs
from scripts.interviews.sop_independent_scoring import _digest, score_record


PROJECTION_SCHEMA = "sop-common-structured-record/v1"
EVALUATION_SCHEMA = "sop-common-structured-record-score/v1"
METHODS = ("G0", "G1", "G2")
KNOWN_TIMES = TEMPORAL_STATES - {"unspecified"}
KNOWN_SCOPES = SCOPES - {"uncertain"}


def _scope_map(subject_scopes: dict | None) -> dict:
    mapping = {} if subject_scopes is None else subject_scopes
    if not isinstance(mapping, dict) or set(mapping) - {"patient", "wound"}:
        raise ValueError("对象范围映射须明确登记患者或伤口编号。")
    for kind, items in mapping.items():
        allowed = {"current", "uncertain"} if kind == "patient" else SCOPES
        if not isinstance(items, dict) or any(not isinstance(key, str) or not key.strip()
                or not isinstance(value, str) or value not in allowed for key, value in items.items()):
            raise ValueError("对象范围映射无效。")
    return deepcopy(mapping)


def _visible_sources(dialogue: dict) -> tuple[dict, dict]:
    patients = {turn["turn_id"]: turn["text"] for turn in dialogue["turns"] if turn["role"] == "patient"}
    chart = {row["chart_id"]: row for row in dialogue.get("initial_chart") or []
             if row.get("applicable_to_current_visit") is True}
    all_chart_ids = {row["chart_id"] for row in dialogue.get("initial_chart") or []}
    if patients.keys() & all_chart_ids:
        raise ValueError("患者话轮编号与病历编号冲突。")
    return patients, chart


def _ordered_facts(generation: dict) -> list[dict]:
    record = generation["record"]
    if generation.get("schema") != ATOMIC_RECORD_SCHEMA or not isinstance(record, dict):
        raise ValueError("原子终稿协议不符。")
    facts = {}
    for group, status in (("reviewed_facts", "reviewed"), ("candidate_facts", "candidate")):
        items = record.get(group)
        if not isinstance(items, list):
            raise ValueError("原子终稿须保留候选与已审核事实数组。")
        for item in items:
            if not isinstance(item, dict) or item.get("record_status") != status:
                raise ValueError("原子事实审核状态不符。")
            key = item.get("fact_id")
            verification = item.get("verification_status")
            if (not isinstance(key, str) or not key or key in facts or item.get("superseded_by") is not None
                    or item.get("evidence_location_verified") is not True
                    or verification not in {"semantic_review_pending", "semantically_verified"}
                    or (status == "reviewed" and verification != "semantically_verified")):
                raise ValueError("原子终稿须保留唯一、活动且有定位证据的原子事实。")
            facts[key] = item
    order = generation.get("record_fact_ids")
    if (not isinstance(order, list) or any(not isinstance(item, str) for item in order)
            or len(order) != len(facts) or set(order) != facts.keys()):
        raise ValueError("原子终稿事实编号与记录内容不一致。")
    return [facts[key] for key in order]


def _source_ids(fact: dict, patients: dict, chart: dict) -> list[str]:
    evidence = fact.get("evidence_refs")
    if not isinstance(evidence, list) or not evidence:
        raise ValueError("原子终稿事实缺少证据。")
    identifiers = []
    for ref in evidence:
        if not isinstance(ref, dict) or ref.keys() != EVIDENCE_KEYS:
            raise ValueError("原子终稿引文格式无效。")
        identifier, quote = ref["source_id"], ref["quote"]
        if not isinstance(identifier, str) or not isinstance(quote, str) or not quote.strip() or len(quote) > 400:
            raise ValueError("原子终稿引文无效。")
        if ref["source_type"] == "patient_turn":
            visible = patients.get(identifier)
        elif ref["source_type"] == "chart":
            item = chart.get(identifier, {})
            visible = item.get("value") if item.get("field") == fact["concept_id"] else None
        else:
            visible = None
        if not isinstance(visible, str) or quote not in visible:
            raise ValueError("原子终稿引文与冻结可见证据不符。")
        if identifier not in identifiers:
            identifiers.append(identifier)
    event_time = fact.get("event_time")
    if event_time is not None and (not isinstance(event_time, str) or not event_time.strip()
            or not any(event_time in ref["quote"] for ref in evidence)):
        raise ValueError("原子终稿事件时间缺少定位证据。")
    return identifiers


def _project_fact(fact: dict, scopes: dict, patients: dict, chart: dict) -> tuple[dict, dict, list[str]]:
    kind, identifier = fact.get("subject_type"), fact.get("subject_id")
    field, state, period = fact.get("concept_id"), fact.get("assertion"), fact.get("temporal_status")
    if (kind not in SUBJECT_TYPES or (identifier is not None and not isinstance(identifier, str))
            or (kind == "unknown" and identifier is not None) or (kind != "unknown" and not identifier)
            or not isinstance(field, str) or not field.strip() or state not in ASSERTIONS
            or not isinstance(period, str) or period not in TEMPORAL_STATES):
        raise ValueError("原子终稿字段、对象、断言或时态无效。")
    subfield, value = fact.get("subfield_id"), fact.get("value")
    if any(item is not None and not isinstance(item, str) for item in (subfield, value)):
        raise ValueError("原子终稿子项或值无效。")
    scope = scopes.get(kind, {}).get(identifier, "uncertain")
    reasons = []
    if scope == "uncertain":
        reasons.append("subject_scope_unresolved")
    if period == "unspecified":
        reasons.append("temporal_status_unspecified")
    if fact.get("conflict_fact_ids") or fact.get("pending_correction_fact_ids") or (
            fact.get("corrects_fact_id") and fact["verification_status"] != "semantically_verified"):
        state = "conflicting"
        reasons.append("unresolved_fact_conflict")
    # Legacy judge schema has no subfield or event-time keys. Preserve both in a
    # tagged value without inventing a value, period, subject, or evidence link.
    segments = [value] if value else []
    if subfield:
        segments.append(f"子项：{subfield}")
    if kind != "unknown":
        segments.append(f"对象：{kind} {identifier}")
    if fact.get("event_time") is not None:
        segments.append(f"事件时间：{fact['event_time']}")
    if state != fact["assertion"]:
        segments.append(f"原始断言：{fact['assertion']}")
    entry = {"field": field, "state": state, "value": "；".join(segments), "scope": scope,
             "temporal_status": period, "turn_ids": _source_ids(fact, patients, chart)}
    metadata = {key: deepcopy(fact.get(key)) for key in ("fact_id", "concept_id", "subfield_id", "subject_type",
                "subject_id", "event_time", "temporal_status", "assertion", "verification_status", "record_status", "evidence_refs")}
    return entry, metadata, reasons


def project_record(method: str, generation: dict, *, dialogue: dict, subject_scopes: dict | None = None) -> dict:
    """Build the common analysis representation. The native notes stay unchanged."""
    if method not in METHODS or generation.get("method") != method or not isinstance(generation.get("record"), dict):
        raise ValueError("须提供已生成的 G0、G1 或 G2 终稿。")
    scopes = _scope_map(subject_scopes)
    native = generation["record"]
    warnings = []
    record_id_map = {}
    if method == "G0":
        if any(not isinstance(native.get(key), list) for key in ("entries", "handoff")):
            raise ValueError("历史结构化终稿缺少记录数组。")
        scoring_record = {"summary": "", "entries": deepcopy(native["entries"]), "handoff": deepcopy(native["handoff"])}
        verification_counts = {"unrecorded_review_status": len(native["entries"]) + len(native["handoff"])}
    else:
        patients, chart = _visible_sources(dialogue)
        facts = _ordered_facts(generation)
        entries = []
        for index, fact in enumerate(facts, 1):
            entry, metadata, reasons = _project_fact(fact, scopes, patients, chart)
            key = f"entry_{index:02d}"
            record_id_map[key] = metadata
            warnings.extend({"record_id": key, "code": reason} for reason in reasons)
            entries.append(entry)
        scoring_record = {"summary": "", "entries": entries, "handoff": []}
        verification_counts = dict(Counter(item["record_status"] for item in facts))
    return {"schema": PROJECTION_SCHEMA, "method": method, "native_record_sha256": _digest(native),
            "scoring_record_sha256": _digest(scoring_record), "scoring_record": scoring_record,
            "narrative_summary_in_scope": False, "record_id_map": record_id_map,
            "verification_counts": verification_counts, "subject_scopes": scopes, "projection_warnings": warnings}


def _metadata_checks(row: dict, fact: dict, records: dict) -> dict:
    cited = [records[pointer["record_id"]] for pointer in row.get("record_evidence", [])]
    expected_time = fact.get("temporal_status", "unspecified")
    expected_scope = fact.get("scope", "uncertain")
    temporal_error = expected_time in KNOWN_TIMES and any(
        item.get("temporal_status") in KNOWN_TIMES and item["temporal_status"] != expected_time for item in cited)
    temporal_missing = expected_time in KNOWN_TIMES and any(item.get("temporal_status") not in KNOWN_TIMES for item in cited)
    scope_error = expected_scope in KNOWN_SCOPES and any(
        item.get("scope") in KNOWN_SCOPES and item["scope"] != expected_scope for item in cited)
    scope_missing = expected_scope in KNOWN_SCOPES and any(item.get("scope") not in KNOWN_SCOPES for item in cited)
    return {"temporal_error": temporal_error, "temporal_missing": temporal_missing,
            "subject_scope_error": scope_error, "subject_scope_missing": scope_missing}


def evaluate_record(case: dict, dialogue: dict, generation: dict, capture: dict, judge_chat, *,
                    judge_model: str, subject_scopes: dict | None = None, judge_configuration: dict | None = None) -> dict:
    """Evaluate any method against the same frozen capture and common structured score."""
    projection = project_record(generation["method"], generation, dialogue=dialogue, subject_scopes=subject_scopes)
    record = projection["scoring_record"]
    raw = score_record(case, dialogue, record, capture, judge_chat, judge_model=judge_model,
                       judge_configuration=judge_configuration)
    _, items = _dialogue_inputs({"doctor_record": record}, {row["chart_id"] for row in dialogue.get("initial_chart") or []})
    by_id = {item["record_id"]: item for item in items}
    refs = {fact["id"]: fact for fact in case["facts"]}
    rows = deepcopy(raw["fact_ratings"])
    metadata_counts = Counter()
    missing_count = 0
    for row in rows:
        if row["rating_status"] != "complete":
            row["common_metadata_checks"] = None
            continue
        checks = _metadata_checks(row, refs[row["fact_id"]], by_id)
        row["common_metadata_checks"] = checks
        metadata_counts.update(key for key, present in checks.items() if present)
        missing_count += row["record"]["status"] == "missing"
        # Known reference qualifiers require the cited record to identify them.
        # This stricter requirement applies to all three methods in the new experiment.
        if row["supported_record_status"] in {"correct", "partial"} and any(checks.values()):
            row.update(supported_record_status="unsupported", counted_from_chart=False)
            row["support_warnings"].append("common_record_required_metadata_unresolved")

    complete_support = raw["record_support_complete"]
    complete_facts = raw["record_fact_rating_status"] == "complete"
    eligible = raw["eligible"]
    correct = [row for row in rows if row.get("supported_record_status") == "correct"]
    correct_ids = {row["fact_id"] for row in correct}
    captured = {row["fact_id"] for row in capture["fact_ratings"] if (row.get("dialogue") or {}).get("status") == "correct"}
    retained = captured & {row["fact_id"] for row in correct if not row["counted_from_chart"]}
    retention_available = capture["capture_fact_rating_status"] == "complete" and complete_support
    unsupported = raw["unsupported_claims"]
    unsupported_items = None if unsupported is None else len({item["record_id"] for item in unsupported})
    adapter_sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    result = {**raw, "schema": EVALUATION_SCHEMA, "scoring_protocol_version": EVALUATION_SCHEMA,
              "scoring_protocol_sha256": _digest({"schema": EVALUATION_SCHEMA, "projection": PROJECTION_SCHEMA,
                  "adapter_sha256": adapter_sha, "underlying_score": raw["scoring_protocol_sha256"]}),
              "projection": projection, "raw_independent_score": raw,
              "fact_ratings": rows, "common_scoring_version_sha256": adapter_sha,
              "correct_record": len(correct) if complete_support else None,
              "record_rate": len(correct) / eligible if complete_support and eligible else None,
              "evidence_supported_record_coverage": len(correct) / eligible if complete_support and eligible else None,
              "semantic_record_coverage": raw["semantically_correct_record"] / eligible if complete_facts and eligible else None,
              "chart_supported_record": sum(row["counted_from_chart"] for row in correct) if complete_support else None,
              "documentation_loss": sorted(captured - correct_ids) if retention_available else None,
              "retained_fact_ids": sorted(retained) if retention_available else None,
              "evidence_retention": len(retained) / len(captured) if retention_available and captured else None,
              "unsupported_claim_count": len(unsupported) if unsupported is not None else None,
              "unsupported_record_item_count": unsupported_items, "record_item_count": len(items),
              "unsupported_claim_rate": unsupported_items / len(items) if unsupported_items is not None and items else None,
              "missing_fact_count": missing_count if complete_facts else None,
              "missing_fact_rate": missing_count / eligible if complete_facts and eligible else None,
              "metadata_observed_count": {key: metadata_counts[key] for key in ("temporal_error", "temporal_missing",
                                          "subject_scope_error", "subject_scope_missing")},
              "metadata_assessment_denominator": eligible if complete_facts else None,
              "fact_rating_missing_count": sum(row["rating_status"] != "complete" for row in rows)}
    for key, count in result["metadata_observed_count"].items():
        result[key + "_count"] = count if complete_facts else None
        result[key + "_rate"] = count / eligible if complete_facts and eligible else None
    return deepcopy(result)
