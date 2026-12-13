"""Prepare standardized patient material independently of transcript extraction."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from scripts.interviews.sop_evaluation import KNOWN, load_cases


PACKET_SCHEMA = "sop-transcript-dialogue-cases/v1"
SCOPES = {"current", "other_wound", "uncertain"}
TIMES = {"past", "current", "planned", "unspecified"}


def _revision(value: dict) -> str:
    canonical = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _response(raw: dict, field: str) -> dict:
    scope = raw.get("scope", "current")
    period = raw.get("temporal_status", "unspecified")
    if scope == "prior_time":
        scope = "current"
        period = "past"
    if scope not in SCOPES or period not in TIMES:
        raise ValueError(f"标准化病例的伤口范围或时段无效（{field}）。")

    snippets = [raw.get("value"), *raw.get("details", {}).values()]
    values = [str(item).strip().rstrip("。") for item in snippets if item is not None and str(item).strip()]
    if not values:
        raise ValueError(f"标准化病例的回复缺少实际内容（{field}）。")
    return {
        "state": raw["state"],
        "value": "。".join(values),
        "scope": scope,
        "temporal_status": period,
    }


def _dialogue_case(case: dict, required: set[str]) -> dict:
    case_id = case["id"]
    opening = {}
    chart = []
    for initial in case.get("initial", []):
        field = initial["field"]
        response = _response(initial, field)
        if initial["source"] == "spontaneous":
            if field in opening:
                raise ValueError(f"标准化病例 {case_id} 的开场事实重复（{field}）。")
            opening[field] = response
        else:
            chart.append({
                "field": field, **response,
                "applicable_to_current_visit": initial.get("scope", "current") == "current",
            })

    facts = []
    for field, source in case["facts"].items():
        expected = _response(source["expected"], field)
        responses = {
            phase: _response(source[key], field)
            for key, phase in (("collect", "first"), ("detail", "detail"), ("clarify", "clarify"))
            if key in source
        }
        if field in opening:
            responses["opening"] = opening[field]
        scorable = (field in required and expected["state"] in KNOWN
                    and expected["scope"] != "uncertain" and source["expected"].get("complete", True))
        fact = {
            "id": f"{case_id}_{field}",
            "field": field,
            **expected,
            "disclosure": "opening" if field == "visit.purpose" or field in opening else "on_request",
            "scorable": scorable,
            "evidence": [],
            "provenance": {"kind": "standardized_fixture", "case_id": case_id, "field": field},
        }
        if responses:
            fact["responses"] = responses
        facts.append(fact)

    return {
        "case_id": case_id,
        "demo_id": None,
        "group_id": case["pair_id"],
        "reference_kind": "standardized",
        "source_revision": _revision(case),
        "label": case["label"],
        "facts": facts,
        "initial_chart": chart,
        "followups": case.get("followups", []),
        "prerequisites": case.get("prerequisites", []),
        "review_notes": case.get("review_notes", []),
        "summary": {
            "accepted_facts": len(facts),
            "scorable_facts": sum(fact["scorable"] for fact in facts),
        },
    }


def prepare_standardized_packet(cases_path: Path, source: dict, input_hash: str) -> dict:
    """Freeze a standardized-case deck using its fixed facts and disclosure scripts."""
    cases, digest = load_cases(cases_path, source)
    required = set(source["required_fields"])
    return {
        "schema": PACKET_SCHEMA,
        "reference_kind": "standardized",
        "batch_id": None,
        "comparison_input_sha256": input_hash,
        "generation_batch": source.get("source", {}).get("batch_id"),
        "review_status": "standardized_pending_clinical_review",
        "standardized_fixture_sha256": digest,
        "cases": [_dialogue_case(case, required) for case in cases],
        "errors": [],
    }
