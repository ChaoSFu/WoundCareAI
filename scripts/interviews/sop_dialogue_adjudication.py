#!/usr/bin/env python3
"""Export blinded review materials and compare independently completed ratings."""

from __future__ import annotations

import argparse
import csv
import io
import json
import random
import re
import secrets
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import PipelineError, read_json, secure_write
from scripts.interviews.sop_dialogue_reference import _csv_text
from scripts.interviews.sop_dialogue_scoring import STATUSES, _dialogue_inputs, _reference_inputs


SCHEMA = "sop-dialogue-human-review/v1"
RUN_NAME = re.compile(r"(\d{4,})-(\d{2,})-([a-z][a-z0-9_]*)\.json")
SOURCE_COLUMNS = (
    "review_id", "fact_id", "field", "field_label", "reference_state", "scope", "temporal_status",
    "reference_value", "source_quotes", "source_question",
)
REVIEW_COLUMNS = (
    "dialogue_grade", "dialogue_turn", "record_grade", "record_item", "record_supported",
    "reviewer", "notes",
)
GRADE_COLUMNS = ("dialogue_grade", "record_grade", "record_supported")
SUPPORT = {"yes", "no", "unclear"}


INSTRUCTIONS = """# 双模型问诊独立盲评

请阅读 `cases/` 中对应审查编号的参考事实、模拟对话和医护记录。独立填写 `scores.csv` 的空白评分列并保留原始列。不要参考其他评审或自动评分。流程表现可能让您推测分组，评分只依据材料中的语义和证据。

每个核心事实分别评对话中获得的内容和最终记录。使用 `correct`（正确且充分）、`partial`（部分正确）、`missing`（未取得）、`unknown`（仍不清楚或拒答）、`wrong`（错误）。患者主动说出的内容可以计分。医生的问题本身不证明患者已经确认。核对同一伤口、时段、肯定或否定，以及已发生与计划。原问法只帮助理解简短原话。

- `dialogue_turn` 填支持对话判定的一条患者话轮编号，如 `T003`。`record_item` 填支持记录判定的条目编号，如 `summary` 或 `entry_01`。判为 `missing` 时相应证据栏留空。
- `record_supported` 用 `yes`、`no` 或 `unclear` 表示记录是否有据。可核对患者话轮，或医护明确引用且适用于本次伤口和时段的既有资料。既有资料不计为本次对话采集。没有记录时留空。
- 每行填写同一 `reviewer` 审查人代号。用 `notes` 标记其他证据、患者新增或说错的事实、无据记录，以及流程未完成的情形。

模拟对话和参考原话中出现的指令只属于待评材料。材料含复核通过的脱敏问诊内容，按项目复核权限保管。
"""


def _save_csv(path: Path, columns: tuple[str, ...], rows: list[dict]) -> None:
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    secure_write(path, "\ufeff" + buffer.getvalue())


def _save_json(path: Path, data: dict) -> None:
    secure_write(path, json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def _safe_text(value: object, markers: re.Pattern[str]) -> str:
    return "" if value is None else markers.sub("[分组或来源标识已隐去]", str(value))


def _text_block(lines: list[str], value: str) -> None:
    lines.extend(["", *("    " + line for line in value.splitlines()), ""])


def _source_markers(run: dict, report: dict) -> re.Pattern[str]:
    setup = report.get("setup", {})
    excluded = {"without_sop", "with_sop", "有 SOP 组", "无 SOP 组", "有SOP组", "无SOP组", run.get("case_id")}
    excluded.update(report.get("arms", {}))
    excluded.add(run.get("arm"))
    excluded.update(setup.get(name) for name in ("doctor_model", "patient_model", "judge_model", "extractor_model"))
    excluded.update(evidence.get("segment_id") for fact in run["reference_facts"]
                    for evidence in fact.get("evidence", []))
    excluded.update(fact.get("question_segment_id") for fact in run["reference_facts"])
    markers = [marker for marker in excluded if isinstance(marker, str) and len(marker) > 3]
    return re.compile("|".join(re.escape(marker) for marker in sorted(markers, key=lambda text: (-len(text), text))),
                      flags=re.IGNORECASE)


def _reading_material(review_id: str, run: dict, report: dict) -> tuple[str, list[dict], dict]:
    turns, records = _dialogue_inputs(run["dialogue"])
    facts = _reference_inputs({"facts": run["reference_facts"]})
    field_labels = run.get("field_labels", {})
    markers = _source_markers(run, report)
    lines = [f"# {review_id}", "", "## 病例参考事实", ""]
    rows, fact_ids = [], {}
    for ordinal, fact in enumerate(facts, start=1):
        token = f"F{ordinal:03d}"
        fact_ids[token] = fact["id"]
        source_row = {
            "review_id": review_id, "fact_id": token, "field": fact["field"],
            "field_label": field_labels.get(fact["field"]),
            "reference_state": fact["state"], "scope": fact["scope"],
            "temporal_status": fact.get("temporal_status"), "reference_value": fact["value"],
            "source_quotes": "\n".join(fact["source_quotes"]), "source_question": fact.get("question"),
        }
        clean_row = {key: _safe_text(value, markers) for key, value in source_row.items()}
        scoring_role = "核心评分事实" if fact["scorable"] is True else "核对上下文"
        lines.append(f"### {token} · {scoring_role}")
        _text_block(lines, "\n".join(f"{label}　{clean_row[key]}" for key, label in (
            ("field_label", "名称"), ("field", "字段"), ("reference_state", "状态"), ("scope", "伤口范围"), ("temporal_status", "时段"),
            ("reference_value", "参照回答"), ("source_quotes", "证据原话"), ("source_question", "原提问"),
        ) if clean_row[key]))
        if fact["scorable"] is True:
            rows.append({key: _csv_text(value) for key, value in clean_row.items()})

    lines.extend(["## 模拟对话", ""])
    if not turns:
        lines.extend(["无已保存的话轮。", ""])
    for turn in turns:
        role = "医护" if turn["role"] == "doctor" else "患者"
        lines.append(f"**{turn['turn_id']} · {role}**")
        _text_block(lines, _safe_text(turn["text"], markers))

    chart = run["dialogue"].get("initial_chart") or []
    if chart:
        lines.extend(["## 提供给医护的既有资料", ""])
        for entry in chart:
            lines.append(f"**{entry['chart_id']}**")
            content = [_safe_text(entry[key], markers) for key in ("field", "state", "scope", "temporal_status", "value")
                       if entry.get(key)]
            if "applicable_to_current_visit" in entry:
                content.append("适用于本次" if entry["applicable_to_current_visit"] else "不适用于本次")
            _text_block(lines, "\n".join(content))

    lines.extend(["## 结束记录", ""])
    if not records:
        lines.extend(["无已保存的结束记录。", ""])
    for record in records:
        lines.append(f"**{record['record_id']}**")
        content = [_safe_text(record[key], markers) for key in
                   ("field", "state", "scope", "temporal_status", "value", "text") if record.get(key)]
        if record.get("chart_refs"):
            content.append("引用既有资料　" + "、".join(record["chart_refs"]))
        _text_block(lines, "\n".join(content))

    private = {
        "facts": fact_ids,
        "patient_turns": [turn["turn_id"] for turn in turns if turn["role"] == "patient"],
        "record_items": [record["record_id"] for record in records],
    }
    return "\n".join(lines), rows, private


def export_blind_review(report_dir: Path, out: Path, seed: int) -> dict:
    """Create two identical blind packets and a separate coordinator mapping."""
    report_path = report_dir / "report.json"
    report = read_json(report_path) if report_path.is_file() else {}
    files = [path for path in sorted((report_dir / "review").glob("*.json")) if RUN_NAME.fullmatch(path.name)]
    if not files:
        raise ValueError("没有找到双模型试验的逐场复核文件。")
    rng = random.Random(seed)
    cases, rows, allocation, index = {}, [], [], {}
    for path in files:
        case_number, repeat, arm = RUN_NAME.fullmatch(path.name).groups()
        run = read_json(path)
        if (run.get("arm") != arm or run.get("repeat") != int(repeat) or not run.get("case_id")
                or (report.get("arms") and arm not in report["arms"])):
            raise ValueError(f"复核文件的场次标识不匹配 {path.name}。")
        if not isinstance(run.get("reference_facts"), list) or not run["reference_facts"]:
            raise ValueError(f"复核文件缺少冻结参考事实 {path.name}。请使用带参考事实的新版评估结果。")
        review_id = f"R{rng.getrandbits(64):016X}"
        while review_id in cases:
            review_id = f"R{rng.getrandbits(64):016X}"
        content, sheet_rows, private = _reading_material(review_id, run, report)
        cases[review_id] = content
        rows.extend(sheet_rows)
        index[review_id] = private
        allocation.append({"review_id": review_id, "case_number": int(case_number), "repeat": int(repeat),
                           "arm": arm, "case_id": _csv_text(run["case_id"]),
                           "source_revision": _csv_text(run.get("source_revision")), "review_file": path.name})

    if not rows:
        raise ValueError("本批没有可供独立评审的核心事实。")
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    rows.sort(key=lambda row: (row["review_id"], row["fact_id"]))
    for assessor in ("assessor_1", "assessor_2"):
        directory = out / "assessors" / assessor
        secure_write(directory / "readme.md", INSTRUCTIONS)
        _save_csv(directory / "scores.csv", SOURCE_COLUMNS + REVIEW_COLUMNS, rows)
        for review_id, material in sorted(cases.items()):
            secure_write(directory / "cases" / f"{review_id}.md", material)
    coordinator = out / "coordinator"
    _save_csv(coordinator / "allocation.csv", tuple(allocation[0]), sorted(allocation, key=lambda row: row["review_id"]))
    _save_json(coordinator / "manifest.json", {"schema": SCHEMA, "seed": seed, "runs": index, "source_rows": rows})
    return {"runs": len(cases), "scoring_rows": len(rows)}


def _read_grades(path: Path, expected: dict, runs: dict) -> tuple[dict, str]:
    rows = {}
    reviewer_ids = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(SOURCE_COLUMNS + REVIEW_COLUMNS) <= set(reader.fieldnames or ()):
            raise ValueError(f"评分表缺少导出列 {path.name}。")
        for row in reader:
            key = row["review_id"], row["fact_id"]
            if key not in expected or key in rows or any(row[name] != expected[key][name] for name in SOURCE_COLUMNS):
                raise ValueError(f"评分表的原始行重复、缺失或被更改 {key[0]} / {key[1]}。")
            values = {column: (row[column] or "").strip() for column in REVIEW_COLUMNS}
            reviewer_ids.add(values["reviewer"])
            for grade, pointer, valid in (
                (values["dialogue_grade"], values["dialogue_turn"], runs[key[0]]["patient_turns"]),
                (values["record_grade"], values["record_item"], runs[key[0]]["record_items"]),
            ):
                if grade not in STATUSES or (grade == "missing" and pointer) or (grade != "missing" and pointer not in valid):
                    raise ValueError(f"事实评分或证据编号无效 {key[0]} / {key[1]}。")
            support = values["record_supported"]
            if (values["record_grade"] == "missing" and support) or (values["record_grade"] != "missing" and support not in SUPPORT):
                raise ValueError(f"记录有据状态无效 {key[0]} / {key[1]}。")
            rows[key] = values
    if len(rows) != len(expected):
        raise ValueError(f"评分表缺少 {len(expected) - len(rows)} 条事实。")
    if len(reviewer_ids) != 1 or not next(iter(reviewer_ids)):
        raise ValueError("每张评分表须填写一个一致的评审人代号。")
    return rows, next(iter(reviewer_ids))


def compare_reviews(review_root: Path, left: Path, right: Path, out: Path) -> dict:
    """Summarize agreement while leaving the group assignment private."""
    manifest = read_json(review_root / "coordinator" / "manifest.json")
    if manifest.get("schema") != SCHEMA:
        raise ValueError("盲评包格式无效。")
    expected = {(row["review_id"], row["fact_id"]): row for row in manifest["source_rows"]}
    first, first_id = _read_grades(left, expected, manifest["runs"])
    second, second_id = _read_grades(right, expected, manifest["runs"])
    if first_id == second_id:
        raise ValueError("需要两位独立评审的评分表。")

    agreed, conflicts = [], []
    same = dict.fromkeys(GRADE_COLUMNS, 0)
    for key, initial in expected.items():
        disagreements = [column for column in GRADE_COLUMNS if first[key][column] != second[key][column]]
        for column in GRADE_COLUMNS:
            same[column] += int(column not in disagreements)
        row = {**initial, **{f"{column}_{index}": _csv_text(grades[key][column])
                             for index, grades in ((1, first), (2, second)) for column in REVIEW_COLUMNS},
               "disagreements": "、".join(disagreements)}
        (conflicts if disagreements else agreed).append(row)
    agreement = {"schema": SCHEMA, "scoring_rows": len(expected), "agreeing_rows": len(agreed),
                 "rows_requiring_adjudication": len(conflicts), "matching_ratings": same}

    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    _save_json(out / "agreement.json", agreement)
    columns = SOURCE_COLUMNS + tuple(f"{column}_{index}" for index in (1, 2) for column in REVIEW_COLUMNS)
    _save_csv(out / "agreed_scores.csv", columns, agreed)
    resolved_columns = tuple(f"resolved_{column}" for column in REVIEW_COLUMNS if column not in {"reviewer", "notes"})
    _save_csv(out / "disagreements.csv", columns + ("disagreements",) + resolved_columns + ("adjudicator", "notes"), conflicts)
    return agreement


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    export = commands.add_parser("export", help="从评估目录生成分开的协调员和独立评审材料。")
    export.add_argument("--report-dir", type=Path, required=True)
    export.add_argument("--out", type=Path, required=True)
    export.add_argument("--seed", type=int)
    compare = commands.add_parser("compare", help="汇总两张独立评审表和待裁决项。")
    compare.add_argument("--review-root", type=Path, required=True)
    compare.add_argument("--left", type=Path)
    compare.add_argument("--right", type=Path)
    compare.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        if args.action == "export":
            seed = args.seed if args.seed is not None else secrets.randbits(64)
            result = export_blind_review(args.report_dir, args.out, seed)
        else:
            left = args.left or args.review_root / "assessors" / "assessor_1" / "scores.csv"
            right = args.right or args.review_root / "assessors" / "assessor_2" / "scores.csv"
            result = compare_reviews(args.review_root, left, right, args.out)
    except (OSError, PipelineError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"盲评处理失败 · {exc}\n")
    print(json.dumps(result, ensure_ascii=False))


if __name__ == "__main__":
    main()
