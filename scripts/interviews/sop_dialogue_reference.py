"""Export and apply an expert review of transcript-based reference facts."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

from scripts.interviews.offline_sop_pipeline import secure_write


SOURCE_COLUMNS = (
    "case_id", "source_revision", "fact_id", "field", "state", "scope",
    "temporal_status", "disclosure", "reference_value", "evidence",
    "source_question", "source_question_segment_id", "candidate_scorable", "unscorable_reason",
)
REVIEW_COLUMNS = ("decision", "reviewer", "note")
DECISIONS = {"core", "context", "remove"}


def _csv_text(value: object) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text.lstrip().startswith(("=", "+", "-", "@")) else text


def _source_row(case: dict, fact: dict) -> dict[str, str]:
    source = {
        "case_id": case["case_id"],
        "source_revision": case["source_revision"],
        "fact_id": fact["id"],
        "reference_value": fact["value"],
        "evidence": json.dumps(fact["evidence"], ensure_ascii=False, sort_keys=True),
        "source_question": fact.get("question"),
        "source_question_segment_id": fact.get("question_segment_id"),
        "candidate_scorable": int(fact["scorable"] is True),
        **{name: fact.get(name) for name in ("field", "state", "scope", "temporal_status",
                                            "disclosure", "unscorable_reason")},
    }
    return {key: _csv_text(value) for key, value in source.items()}


def export_reference_review(path: Path, cases: list[dict]) -> None:
    """Write a private CSV of unchanged source facts with blank review decisions."""
    if path.exists():
        raise ValueError("参考事实审核表已存在，请使用新的输出路径。")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, [*SOURCE_COLUMNS, *REVIEW_COLUMNS])
    writer.writeheader()
    for case in cases:
        for fact in case["facts"]:
            writer.writerow(_source_row(case, fact))
    secure_write(path, "\ufeff" + buffer.getvalue())


def apply_reference_review(path: Path, cases: list[dict]) -> list[dict]:
    """Apply reviewer scope decisions to each fact; case source data cannot be edited here."""
    expected = {(case["case_id"], fact["id"]): _source_row(case, fact)
                for case in cases for fact in case["facts"]}
    selected_cases = {case["case_id"] for case in cases}
    reviews = {}
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(SOURCE_COLUMNS + REVIEW_COLUMNS) <= set(reader.fieldnames or ()):
            raise ValueError("参考事实审核表缺少原始字段、决定或审核人。")
        for row in reader:
            case_id, fact_id = row["case_id"], row["fact_id"]
            if case_id not in selected_cases:
                continue
            key = (case_id, fact_id)
            if key not in expected or key in reviews:
                raise ValueError(f"参考事实审核表有未知或重复项目 {case_id} / {fact_id}。")
            if any(row[column] != expected[key][column] for column in SOURCE_COLUMNS):
                raise ValueError(f"参考事实审核表的原始列已改动 {case_id} / {fact_id}。")
            decision, reviewer = (str(row[name] or "").strip() for name in ("decision", "reviewer"))
            if decision not in DECISIONS or not reviewer:
                raise ValueError(f"参考事实须填写有效决定和审核人 {case_id} / {fact_id}。")
            if decision == "core" and row["candidate_scorable"] != "1":
                raise ValueError(f"证据不足或有冲突的事实不能作为核心评分项 {case_id} / {fact_id}。")
            review = {"fact_id": fact_id, "decision": decision, "reviewer": reviewer}
            if str(row["note"] or "").strip():
                review["note"] = str(row["note"]).strip()
            reviews[key] = review

    if len(reviews) != len(expected):
        raise ValueError(f"参考事实审核表缺少 {len(expected) - len(reviews)} 条选中病例的决定。")
    reviewed = []
    for case in cases:
        result = deepcopy(case)
        decisions = []
        included = []
        for fact in result["facts"]:
            review = reviews[(case["case_id"], fact["id"])]
            decisions.append(review)
            if review["decision"] == "remove":
                continue
            fact["scorable"] = review["decision"] == "core" and fact["scorable"] is True
            included.append(fact)
        counts = Counter(review["decision"] for review in decisions)
        result["facts"] = included
        result["reference_review"] = {
            "status": "expert_reviewed",
            "core": counts["core"],
            "context": counts["context"],
            "removed": counts["remove"],
            "decisions": decisions,
        }
        reviewed.append(result)
    return reviewed
