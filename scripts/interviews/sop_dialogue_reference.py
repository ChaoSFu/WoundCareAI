"""Export and apply an expert review of transcript-based reference facts."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path

from scripts.interviews.offline_sop_pipeline import secure_write
from src.perception.segmentation.interview_simulation_state import session_write_lock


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
    rows = [_source_row(case, fact) for case in cases for fact in case["facts"]]
    secure_write(path, _review_csv([*SOURCE_COLUMNS, *REVIEW_COLUMNS], rows))


def _review_csv(columns: list[str], rows: list[dict]) -> str:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, columns)
    writer.writeheader()
    writer.writerows(rows)
    return "\ufeff" + buffer.getvalue()


def _validated_rows(content: str, cases: list[dict]) -> tuple[list[str], list[dict], dict[tuple[str, str], dict]]:
    expected = {(case["case_id"], fact["id"]): _source_row(case, fact)
                for case in cases for fact in case["facts"]}
    selected_cases = {case["case_id"] for case in cases}
    reader = csv.DictReader(io.StringIO(content, newline=""))
    columns = reader.fieldnames or []
    if not set(SOURCE_COLUMNS + REVIEW_COLUMNS) <= set(columns):
        raise ValueError("参考事实审核表缺少原始字段、决定或审核人。")
    rows = list(reader)
    selected = {}
    for row in rows:
        case_id, fact_id = row["case_id"], row["fact_id"]
        if case_id not in selected_cases:
            continue
        key = (case_id, fact_id)
        if key not in expected or key in selected:
            raise ValueError(f"参考事实审核表有未知或重复项目 {case_id} / {fact_id}。")
        if any(row[column] != expected[key][column] for column in SOURCE_COLUMNS):
            raise ValueError(f"参考事实审核表的原始列已改动 {case_id} / {fact_id}。")
        selected[key] = row
    if len(selected) != len(expected):
        raise ValueError(f"参考事实审核表缺少 {len(expected) - len(selected)} 条选中病例的审核行。")
    return columns, rows, selected


def _allowed_decisions(row: dict) -> set[str]:
    return DECISIONS if row["candidate_scorable"] == "1" else DECISIONS - {"core"}


def complete_reference_review(path: Path, cases: list[dict], reviewer: str) -> bool:
    """Ask only for missing or invalid decisions and save each answer immediately."""
    reviewer = reviewer.strip()
    if not reviewer:
        raise ValueError("请用 --reviewer 提供实际审核人代号。")
    path = path.resolve()
    content = path.read_bytes()
    columns, rows, selected = _validated_rows(content.decode("utf-8-sig"), cases)
    pending = [row for row in selected.values()
               if str(row["decision"] or "").strip() not in _allowed_decisions(row)
               or not str(row["reviewer"] or "").strip()]
    print(f"待审核 {len(pending)} 条 · {path}", flush=True)
    for row in pending:
        allowed = _allowed_decisions(row)
        print(f"\n{row['case_id']} · {row['fact_id']} · {row['field']}")
        print("原问句", row["source_question"])
        print("候选事实", row["reference_value"], row["state"], row["scope"], row["temporal_status"])
        print("原文证据", " / ".join(item["quote"] for item in json.loads(row["evidence"])))
        prompt = f"{' / '.join(sorted(allowed))}，或 q 暂停 > "
        while True:
            try:
                decision = input(prompt).strip().lower()
            except (EOFError, KeyboardInterrupt):
                return False
            if decision == "q":
                return False
            if decision in allowed:
                break
            print("请输入此条允许的审核决定。")
        with session_write_lock(path):
            if path.read_bytes() != content:
                raise ValueError("审核表已被另一处修改。请重新启动审核，载入已保存的决定。")
            row.update(decision=decision, reviewer=reviewer)
            updated = _review_csv(columns, rows)
            secure_write(path, updated)
            content = updated.encode("utf-8")
    return True


def apply_reference_review(path: Path, cases: list[dict]) -> list[dict]:
    """Apply reviewer scope decisions to each fact; case source data cannot be edited here."""
    _, _, selected = _validated_rows(path.read_bytes().decode("utf-8-sig"), cases)
    reviews = {}
    for (case_id, fact_id), row in selected.items():
        decision, reviewer = (str(row[name] or "").strip() for name in ("decision", "reviewer"))
        if decision not in DECISIONS or not reviewer:
            raise ValueError(f"参考事实须填写有效决定和审核人 {case_id} / {fact_id}。")
        if decision not in _allowed_decisions(row):
            raise ValueError(f"证据不足或有冲突的事实不能作为核心评分项 {case_id} / {fact_id}。")
        review = {"fact_id": fact_id, "decision": decision, "reviewer": reviewer}
        if str(row["note"] or "").strip():
            review["note"] = str(row["note"]).strip()
        reviews[(case_id, fact_id)] = review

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
