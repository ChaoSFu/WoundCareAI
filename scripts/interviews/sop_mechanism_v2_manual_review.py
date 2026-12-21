#!/usr/bin/env python3
"""Close the frozen demo_006 M0 claim audit using two signed local reviews."""

from __future__ import annotations

import argparse
import re
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import write_json_once
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest
from scripts.interviews.sop_dialogue_scoring import _check_quote, _dialogue_inputs, _indexed
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_expression_study import verified_checkpoint
from scripts.interviews.sop_mechanism_v2 import _destination
from scripts.interviews.sop_mechanism_v2_auxiliary_repair import METRICS, _identity, load_bundle
from scripts.interviews.sop_mechanism_v2_complete_report import outcome_measures
from scripts.interviews.sop_mechanism_v2_finalize import SCHEMA as V1_SCHEMA, TARGET, load_repaired
from scripts.interviews.sop_mechanism_v2_report import write_report
from src.perception.segmentation.interview_simulation_state import session_write_lock

ENTRY_IDS = ("entry_01", "entry_13")
SUMMARY_INDICES = {2, 3, 4}
SCHEMA = "wound-sop-manual-entry-review/v1"
SUMMARY_RECONCILIATION_SCHEMA = "wound-sop-manual-summary-reconciliation/v1"
SUMMARY_RECONCILIATION_SCOPE = "摘要旧有效陈述"
CORE = ("cqcr", *METRICS, "end_to_end_retention", "retention_numerator")
CLAIM_FIELDS = {"status", "record_claim_issue_status", "unsupported_claims", "verified_unsupported_claims",
                "record_claim_adjudication", "errors"}
PLACEHOLDER_REVIEWERS = {"todo", "pending", "reviewer", "unknown", "n/a", "null", "未填写", "待填写", "待审核"}


def _write_or_verify(path, value):
    if path.exists():
        if read_frozen(path)[0] != value:
            raise ValueError(f"已有不同的签核或验收文件 · {path}")
    else:
        write_json_once(path, value)


def _signature(review):
    name = review.get("reviewer")
    if (not isinstance(name, str) or not 1 <= len(name.strip()) <= 100
            or not any(char.isalnum() for char in name)
            or name.strip().casefold() in PLACEHOLDER_REVIEWERS or not name.strip().isprintable()):
        raise ValueError("须填写实际审核人姓名或项目编号。")
    value = review.get("reviewed_at")
    if not isinstance(value, str):
        raise ValueError("须填写带时区的审核时间。")
    when = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if when.utcoffset() is None:
        raise ValueError("审核时间须带时区。")
    return {"reviewer": name.strip(), "reviewed_at": when.isoformat()}


def _same_scope(review, pending_sha, scope):
    if ((review.get("case_id"), review.get("arm")) != TARGET[:2]
            or review.get("source_sha256") != pending_sha or review.get("scope") != scope):
        raise ValueError("签核病例、组别、审核范围或证据哈希不一致。")
    return _signature(review)


def _core_score(score):
    return {**{key: value for key, value in score.items() if key not in CLAIM_FIELDS},
            "fact_errors": score["errors"]["facts"]}


def read_v1(path, items, original_identity, restored):
    report, report_sha = read_frozen(path / "report.json")
    identity, identity_sha = read_frozen(path / "finalization_plan.json")
    expected = {**{k: v for k, v in original_identity.items() if k not in {"schema", "repair_provenance"}},
                **restored}
    if identity["schema"] != V1_SCHEMA or any(identity.get(k) != v for k, v in expected.items()):
        raise ValueError("v1 报告登记的冻结来源不一致。")
    row_index = {_identity(row): row for row in report["runs"]}
    if len(row_index) != 66 or len(report["runs"]) != 66 or set(row_index) != {_identity(item["row"]) for item in items}:
        raise ValueError("v1 报告不是已冻结的66场。")
    target, = [item for item in items if _identity(item["row"]) == TARGET]
    plan = report["plan"]["evaluation_finalization"]
    stamp, audited, audit_sha = verified_checkpoint(path / "private" / "demo_006_M0_claim_review.json")
    repaired_score = target["record"]["record_score"]
    if (audit_sha != plan["scoped_review_sha256"] or plan["status"] != "pending_human_review"
            or (plan["case_id"], plan["arm"], plan["repeat"]) != TARGET
            or stamp != {"finalization_plan_sha256": _digest(identity), "record_score_sha256": _digest(repaired_score)}
            or audited["status"] != "pending_human_review" or audited["calls"]
            or audited["score"]["verified_unsupported_claims"] != repaired_score["verified_unsupported_claims"]
            or _core_score(audited["score"]) != _core_score(repaired_score)):
        raise ValueError("v1 审核检查点不匹配，或已有其他审核结论。")
    pending, pending_sha = read_frozen(path / "private" / "pending_claim_review.json")
    expected_pending = {"case_id": TARGET[0], "arm": TARGET[1], **audited["manual_evidence"],
                        "unresolved_items": [item for item in audited["items"] if "reason" in item]}
    if (pending != expected_pending or pending["terminal_record"] != target["record"]["doctor_record"]
            or {item.get("item_index") for item in pending["unresolved_items"]} != SUMMARY_INDICES
            or any(item.get("record_id") != "summary" or item.get("reason") != "cannot_isolate_claim_within_summary"
                   for item in pending["unresolved_items"])):
        raise ValueError("待核证据未对应旧摘要三项。")
    for item in items:
        source = item["row"]
        archived = row_index[_identity(source)]
        measures = outcome_measures(source, item["record"])
        if (item["dialogue_sha256"] != _digest(item["record"]["dialogue"])
                or any(archived.get(key) != value for key, value in source.items())
                or archived["end_to_end_retention"] != measures["end_to_end_retention"]["value"]
                or archived["retention_numerator"] != measures["end_to_end_retention"]["numerator"]):
            raise ValueError(f"冻结对话或核心分数与 v1 不符 · {source['scene_key']}")
    return report, target, audited["score"], pending, {
        "final_v1_report_sha256": report_sha, "final_v1_plan_sha256": identity_sha,
        "pending_claim_evidence_sha256": pending_sha, "v1_audit_checkpoint_sha256": audit_sha,
    }


def _entries(pending, score):
    _, rows = _dialogue_inputs({"doctor_record": pending["terminal_record"]},
                               {item["chart_id"] for item in pending["applicable_chart"]})
    entries = _indexed(rows, "record_id", "终稿")
    issues = score["verified_unsupported_claims"]
    targeted = {key: [item for item in issues if item["record_id"] == key and item["kind"] == "contradiction"]
                for key in ENTRY_IDS}
    if any(len(targeted[key]) != 1 for key in ENTRY_IDS):
        raise ValueError("须在两个结构化条目中分别找到一项已登记的旧矛盾。")
    result = {key: matches[0] for key, matches in targeted.items()}
    for issue in result.values():
        _check_quote(issue, "record_id", entries)
    return entries, result


def _summary_issues(score):
    return [issue for issue in score["verified_unsupported_claims"] if issue["record_id"] == "summary"]


def _reconciliation_path(path):
    return path.with_name(f"{path.stem}-summary-reconciliation.json")


def prepare(path, pending, pending_sha, score):
    entries, prior = _entries(pending, score)
    suggestions = [{"record_id": key, "record_quote": issue["quote"], "verdict": "", "sources": [], "reason": ""}
                   for key, issue in prior.items()]
    template = {"schema": SCHEMA, "case_id": TARGET[0], "arm": TARGET[1], "repeat": TARGET[2],
                "scope": list(ENTRY_IDS), "source_sha256": pending_sha, "source_record_score_sha256": _digest(score),
                "reviewer": "", "reviewed_at": "", "decisions": suggestions}
    evidence_path = path.with_name(f"{path.stem}-evidence.json")
    evidence = {"old_claims": list(prior.values()), "record_entries": [entries[key] for key in ENTRY_IDS],
                "patient_dialogue": pending["patient_dialogue"], "applicable_chart": pending["applicable_chart"]}
    _write_or_verify(evidence_path, evidence)
    if not path.exists():
        write_json_once(path, template)
    print(f"待签核表 {path}\n引用证据 {evidence_path}")
    legacy_summary = _summary_issues(score)
    if legacy_summary:
        document = _reconciliation_path(path)
        if not document.exists():
            write_json_once(document, {
                "schema": SUMMARY_RECONCILIATION_SCHEMA, "case_id": TARGET[0], "arm": TARGET[1], "repeat": TARGET[2],
                "scope": SUMMARY_RECONCILIATION_SCOPE, "source_sha256": pending_sha,
                "source_record_score_sha256": _digest(score), "summary": pending["terminal_record"]["summary"],
                "reviewer": "", "reviewed_at": "",
                "decisions": [{"old_issue": issue, "verdict": "", "sources": [], "reason": ""} for issue in legacy_summary],
            })
        print(f"摘要旧有效判定签核表 {document}")


def _review_summary(review, pending, pending_sha):
    signature = _same_scope(review, pending_sha, "整段终稿摘要")
    counts = [review.get(key) for key in ("unsupported_count", "contradiction_count")]
    old = review.get("original_items")
    if (not all(type(count) is int and count == 0 for count in counts) or not isinstance(old, dict)
            or sorted(old.get("indices", [])) != sorted(SUMMARY_INDICES)
            or old.get("status") != "原引文缺失，无法逐项对应"):
        raise ValueError("只接受本病例已批准的整段摘要签核及旧三项的不可定位说明。")
    findings = review.get("findings")
    order = {turn["turn_id"]: index for index, turn in enumerate(pending["patient_dialogue"])}
    if not isinstance(findings, list) or len(findings) != 5:
        raise ValueError("摘要签核须包含五项结论和话轮范围。")
    spans = set()
    for item in findings:
        if not isinstance(item, dict) or not isinstance(item.get("conclusion"), str) or not item["conclusion"].strip():
            raise ValueError("摘要签核缺少逐项结论。")
        span = item.get("evidence")
        match = re.fullmatch(r"(T[0-9]+)[–-](T[0-9]+)(?: 全部问答)?", span) if isinstance(span, str) else None
        if (not match or any(key not in order for key in match.groups())
                or order[match[1]] > order[match[2]] or match.groups() in spans):
            raise ValueError("摘要签核引用无法核验或重复。")
        spans.add(match.groups())
    expected = {("T002", "T003"), ("T004", "T009"), ("T015", "T045"),
                ("T014", "T033"), (next(iter(order)), next(reversed(order)))}
    if spans != expected:
        raise ValueError("摘要签核的证据范围与已核对的五项摘要内容不一致。")
    return signature


def _validate_decision(decision, patients, chart, label):
    verdict = decision.get("verdict")
    sources = decision.get("sources")
    if (not isinstance(verdict, str) or verdict not in {"supported", "unsupported", "contradiction"}
            or not isinstance(decision.get("reason"), str) or not decision["reason"].strip()
            or not isinstance(sources, list) or len(sources) > 3):
        raise ValueError(f"审核结论不完整 · {label}")
    for ref in sources:
        if isinstance(ref, dict) and set(ref) == {"turn_id", "quote"}:
            _check_quote(ref, "turn_id", patients)
        elif isinstance(ref, dict) and set(ref) == {"chart_id", "quote"}:
            _check_quote(ref, "chart_id", chart)
        else:
            raise ValueError(f"证据须为带逐字引文的患者话轮或适用病历 · {label}")
    if verdict != "unsupported" and not sources:
        raise ValueError(f"有依据或矛盾结论须附直接来源 · {label}")
    return verdict


def _reconcile_summary(review, pending, pending_sha, score, patients, chart):
    original = _summary_issues(score)
    if not original:
        if review is not None:
            raise ValueError("当前检查点没有需要逐项签核的旧摘要判定。")
        return None, []
    if review is None:
        raise ValueError("摘要含旧有效判定。请执行 prepare 导出并签核 *-summary-reconciliation.json。")
    signature = _same_scope(review, pending_sha, SUMMARY_RECONCILIATION_SCOPE)
    summary = pending["terminal_record"]["summary"]
    if (review.get("schema") != SUMMARY_RECONCILIATION_SCHEMA
            or type(review.get("repeat")) is not int or review["repeat"] != TARGET[2]
            or review.get("source_record_score_sha256") != _digest(score) or review.get("summary") != summary):
        raise ValueError("旧摘要判定签核未对应冻结摘要和评分检查点。")
    decisions = review.get("decisions")
    if not isinstance(decisions, list) or len(decisions) != len(original):
        raise ValueError("须逐项复核全部旧有效摘要判定。")
    differences = []
    for number, (decision, before) in enumerate(zip(decisions, original), 1):
        label = f"摘要旧判定 {number}"
        if (not isinstance(decision, dict) or set(decision) != {"old_issue", "verdict", "sources", "reason"}
                or decision["old_issue"] != before):
            raise ValueError(f"旧判定编号或引文已变化 · {label}")
        _check_quote(before, "record_id", {"summary": {"text": summary}})
        verdict = _validate_decision(decision, patients, chart, label)
        after = None if verdict == "supported" else {**before, "kind": verdict}
        differences.append({"number": number, "old": before, "new": after, "decision": decision})
    return signature, differences


def merge_reviews(summary, review, pending, pending_sha, score, reconciliation=None):
    summary_signature = _review_summary(summary, pending, pending_sha)
    entry_signature = _same_scope(review, pending_sha, list(ENTRY_IDS))
    if (review.get("schema") != SCHEMA or type(review.get("repeat")) is not int or review["repeat"] != TARGET[2]
            or review.get("source_record_score_sha256") != _digest(score)):
        raise ValueError("结构化签核未对应当前旧审核检查点。")
    entries, prior = _entries(pending, score)
    decisions = review.get("decisions")
    if not isinstance(decisions, list):
        raise ValueError("结构化签核须提供两项不同的审核记录。")
    by_id = _indexed(decisions, "record_id", "人工签核")
    if set(by_id) != set(ENTRY_IDS):
        raise ValueError("结构化签核应恰好覆盖 entry_01 和 entry_13。")
    patients = _indexed([turn for turn in pending["patient_dialogue"] if turn["role"] == "patient"], "turn_id", "患者")
    chart = _indexed(pending["applicable_chart"], "chart_id", "适用病历")
    original = score["verified_unsupported_claims"]
    legacy_signature, legacy_differences = _reconcile_summary(reconciliation, pending, pending_sha, score, patients, chart)
    preserved = [item for item in original if item["record_id"] != "summary" and item not in prior.values()]
    merged = list(preserved)
    for item in legacy_differences:
        if item["new"] is not None and item["new"] not in merged:
            merged.append(item["new"])
    differences = []
    for key in ENTRY_IDS:
        decision, before = by_id[key], prior[key]
        if (set(decision) != {"record_id", "record_quote", "verdict", "sources", "reason"}
                or decision["record_quote"] != before["quote"]):
            raise ValueError(f"审核结论不完整，或变更了待核引文 · {key}")
        allowed_chart = {code: chart[code] for code in entries[key].get("chart_refs", [])
                         if chart[code].get("field") == entries[key].get("field")}
        verdict = _validate_decision(decision, patients, allowed_chart, key)
        after = None if verdict == "supported" else {**before, "kind": verdict}
        if after is not None and after not in merged:
            merged.append(after)
        differences.append({"record_id": key, "old": before, "new": after, "decision": decision})
    result = {**score, "status": "complete", "record_claim_issue_status": "complete",
              "unsupported_claims": merged, "verified_unsupported_claims": merged,
              "errors": {**score["errors"], "claims": []},
              "record_claim_adjudication": {"status": "complete", "method": "manual_summary_and_entries",
                                            "summary": summary_signature, "entries": entry_signature,
                                            **({"summary_reconciliation": legacy_signature} if legacy_signature else {})}}
    if _core_score(result) != _core_score(score):
        raise ValueError("导入不应改变冻结事实评分。")
    summary_outcomes = {kind: sum(item["record_id"] == "summary" and item["kind"] == kind for item in merged)
                        for kind in ("unsupported", "contradiction")}
    return result, {"summary": {"legacy_indices": sorted(SUMMARY_INDICES), "legacy_items_recoverable": False,
                                "status": "manual_full_summary_complete", **summary_outcomes,
                                "reconciled_legacy_issues": legacy_differences},
                    "entries": differences, "preserved": preserved}


def publish(out, report, items, score, updated, delta, identity):
    reports = {_identity(row): row for row in report["runs"]}
    rows, checkpoints = [], {}
    verification = []
    before_count = after_count = 0
    for item in items:
        key = _identity(item["row"])
        row, record = dict(reports[key]), dict(item["record"])
        if key == TARGET:
            record["record_score"] = score
        original = outcome_measures(row, record)
        before_count += original["unsupported_record"]["status"] == "valid"
        if original["unsupported_record"]["status"] != row["evaluation_status"]["unsupported_record"]:
            raise ValueError(f"v1 终稿审核状态与检查点不一致 · {row['scene_key']}")
        if key == TARGET:
            record["record_score"] = updated
        new = outcome_measures(row, record)
        after_count += new["unsupported_record"]["status"] == "valid"
        if (any(original[name] != new[name] for name in (*METRICS, "end_to_end_retention"))
                or row["cqcr"] != item["evaluation"]["coverage"]["cqcr"]
                or item["dialogue_sha256"] != _digest(record["dialogue"])
                or record["doctor_record"] != item["record"]["doctor_record"]):
            raise ValueError(f"导入影响了核心分数、终稿或对话 · {row['scene_key']}")
        verification.append({"scene_key": row["scene_key"], "dialogue_sha256": item["dialogue_sha256"],
                             "record_sha256": _digest(record["doctor_record"]), **{name: row[name] for name in CORE}})
        row["evaluation_status"] = {**row["evaluation_status"], "unsupported_record": new["unsupported_record"]["status"]}
        rows.append(row)
        checkpoints[row["scene_key"]] = {**record, "evaluation": item["evaluation"], "targets": item["target"]["targets"]}
    if (len(rows), before_count, after_count) != (66, 65, 66):
        raise ValueError(f"终稿审核完成数与验收目标不一致 · {before_count}/{len(rows)} → {after_count}/{len(rows)}")
    details = {"case_id": TARGET[0], "arm": TARGET[1], "repeat": TARGET[2], "status": "complete",
               "method": "manual_summary_and_entries", "added_cost": {"calls": 0, "tokens": 0, "call_seconds": 0},
               "complete_before": before_count, "complete_after": after_count, "total": len(rows),
               "preserved_count": len(delta["preserved"]),
               "summary": {kind: delta["summary"][kind] for kind in ("unsupported", "contradiction")},
               "summary_reconciliation": [{"number": item["number"], "old": item["old"]["kind"],
                                           "new": item["decision"]["verdict"]}
                                          for item in delta["summary"]["reconciled_legacy_issues"]],
               "entries": [{"record_id": item["record_id"], "old": item["old"]["kind"],
                            "new": item["decision"]["verdict"]} for item in delta["entries"]]}
    acceptance = {"scenes_verified": len(verification), "core_fields_checked": list(CORE),
                  "protected_scenes_sha256": _digest(verification), "verified_scenes": verification,
                  "record_claim_review": details}
    result = write_report(out, rows, checkpoints, {**report["plan"], "evaluation_finalization": details,
                                                    "prior_finalization_sha256": identity["final_v1_report_sha256"]})
    if (result["cohort_analysis"]["overall"]["unsupported_record"]["valid"] != after_count
            or result["cohort_analysis"]["core_evaluation"]["completed_scenes"] != len(rows)):
        raise ValueError("生成报告的核心评价或终稿审核汇总与逐场验收不符。")
    _write_or_verify(out / "acceptance.json", acceptance)
    print(f"终稿陈述审核 {before_count}/{len(rows)} → {after_count}/{len(rows)} · LLM 调用 0 次")
    print(out / "report.md")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("prepare", "import"))
    for key in ("project-root", "source", "repair", "final-v1", "comparison-dir", "key-questions", "entries"):
        parser.add_argument(f"--{key}", type=Path, required=True)
    parser.add_argument("--summary", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    try:
        inputs = (args.source, args.repair, args.final_v1)
        if args.action == "prepare":
            for path in inputs:
                _destination(args.entries, path, args.project_root)
        else:
            if args.out is None or args.summary is None:
                raise ValueError("import 须提供 --summary 和 --out。")
            out = _destination(args.out, args.final_v1, args.project_root)
            for path in (*inputs, args.entries, args.summary):
                _destination(out, path, args.project_root)
                if out in path.resolve().parents:
                    raise ValueError("新输出目录不能包含原报告或签核文件。")
        _, _, original, origin = load_bundle(args.source, args.key_questions, args.comparison_dir)
        items, restored = load_repaired(args.repair, original, origin)
        v1, _, score, pending, lineage = read_v1(args.final_v1, items, origin, restored)
        pending_sha = lineage["pending_claim_evidence_sha256"]
        if args.action == "prepare":
            prepare(args.entries, pending, pending_sha, score)
            return
        summary, summary_sha = read_frozen(args.summary)
        review, entry_sha = read_frozen(args.entries)
        reconciliation_path = _reconciliation_path(args.entries)
        reconciliation, reconciliation_sha = (read_frozen(reconciliation_path)
                                               if reconciliation_path.is_file() else (None, None))
        result, delta = merge_reviews(summary, review, pending, pending_sha, score, reconciliation)
        stamp = {**lineage, "signed_summary_sha256": summary_sha, "signed_entry_review_sha256": entry_sha}
        if reconciliation_sha:
            stamp["signed_summary_reconciliation_sha256"] = reconciliation_sha
        path = out / "manual_review_plan.json"
        with session_write_lock(path):
            if not path.exists() and any(file != path.with_suffix(".lock") for file in out.iterdir()):
                raise ValueError("v2 报告须使用空目录。")
            _write_or_verify(path, stamp)
            _write_or_verify(out / "private" / "manual_claim_review.json",
                             {"lineage": stamp, "summary_review": summary, "entry_review": review, "merged_score": result,
                              **({"summary_reconciliation": reconciliation} if reconciliation is not None else {})})
            _write_or_verify(out / "private" / "claim_review_diff.json",
                             {"old_verified_issues": score["verified_unsupported_claims"], "old_errors": score["errors"]["claims"],
                              "new_verified_issues": result["verified_unsupported_claims"], **delta})
            publish(out, v1, items, score, result, delta, stamp)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"人工签核失败 · {exc}\n")


if __name__ == "__main__":
    main()
