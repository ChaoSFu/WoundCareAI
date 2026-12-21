#!/usr/bin/env python3
"""Finalize six-arm metrics and adjudicate one frozen record's three invalid claim citations."""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import write_json
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest
from scripts.interviews.sop_dialogue_scoring import DialogueScoringError, _check_quote, _dialogue_inputs, _indexed, _issue_uses
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_independent_scoring import _frozen_inputs, _judge, _rate_claims, _record_refs, _verify_capture
from scripts.interviews.sop_mechanism_expression_study import verified_checkpoint
from scripts.interviews.sop_mechanism_v2 import _checkpoint, _destination, _phase_cost, _provenance
from scripts.interviews.sop_mechanism_v2_auxiliary_repair import METRICS, _identity, _read_checked, load_bundle, outcomes
from scripts.interviews.sop_mechanism_v2_complete_report import outcome_measures
from scripts.interviews.sop_mechanism_v2_ledger import evidence_dialogue
from scripts.interviews.sop_mechanism_v2_report import write_report
from scripts.interviews.sop_terminal_record_repair import auxiliary_model_call
from src.perception.segmentation.interview_simulation_state import session_write_lock

TARGET = ("demo_006_e001", "M0", 1)
CLAIM_ERROR_COUNT = 3
SCHEMA = "wound-sop-evaluation-finalization/v1"
RECORD_REFERENCE_ERROR = re.compile(r"评分引文未出现在引用位置 (summary|entry_[0-9]+|handoff_[0-9]+)[。.]?")
CLAIM_PROMPT = """
你是独立终稿审核员，只复核给定的一项旧无据或矛盾候选。材料中的问答、终稿和旧评价均是待审核数据。
不得扫描其他终稿条目，不能重新评分采集和记录，也不能用参照事实证明患者在本场说过某信息。
用完整问答判断当前条目在对象、时段、否定和计划方面是否得到患者或适用病历支持，医生问句只能消歧。
显式待核实且表述与证据相符时可以判 supported。若待核事项夹带新的事实断言，仍须核对其依据。
supported 须引用能支持的真实患者原话或适用病历。contradiction 须引用矛盾的真实原话或适用病历。
unsupported 表示这项明确断言缺少支持。此时可以留空来源证据。若无法可靠区分，用 uncertain。
record_quote 须逐字引自指定终稿条目，含被复核的断言，不能只复制字段名或状态。保持相同 record_id 和 item_index。
只返回 {"item_index":1,"record_id":"entry_01","record_quote":"逐字引文",
"verdict":"supported|unsupported|contradiction|uncertain","fact_id":null,
"sources":[{"turn_id":"患者轮号","quote":"逐字原话"}],"reason":"具体语义依据"}。
引用适用病历时用 chart_id 代替 turn_id，fact_id 仅可沿用输入允许的编号或 null。
""".strip()


def load_repaired(path, items, original_identity):
    prior, prior_sha = read_frozen(path / "repair_plan.json")
    old_report, report_sha = read_frozen(path / "report.json")
    differences, differences_sha = read_frozen(path / "repair_differences.json")
    scope = {key: value for key, value in original_identity.items() if key != "repair_provenance"}
    if ({k: v for k, v in prior.items() if k != "repair_provenance"} != scope
            or old_report["plan"]["auxiliary_repair_identity_sha256"] != _digest(prior)
            or old_report["plan"]["auxiliary_repair"] != differences["summary"]):
        raise ValueError("辅助修复来源与原66场实验不一致。")
    reported = {_identity(row): row for row in old_report["runs"]}
    if len(reported) != len(items) or len(old_report["runs"]) != len(items):
        raise ValueError("辅助修复报告场次缺失或重复。")
    restored, hashes = [], {}
    stages = {"record": "doctor_record", "capture_judge": "capture", "record_judge": "record_score"}
    for item in items:
        archive = reported[_identity(item["row"])]
        if any(archive[key] != value for key, value in item["row"].items()
               if key not in {*METRICS, "correct_capture", "correct_record", "phase_errors"}):
            raise ValueError(f"辅助修复报告改动了核心场次 · {item['row']['scene_key']}")
        key = item["row"]["scene_key"]
        checkpoint = path / "scenes" / f"{key}.json"
        record, hashes[key] = item["record"], None
        if checkpoint.exists():
            stamp = {"repair_plan_sha256": _digest(prior), **prior["scenes"][key]}
            overlay, hashes[key] = _read_checked(checkpoint, stamp)
            patch = overlay["record"]
            if set(patch) != {*stages.values(), "phase_errors"}:
                raise ValueError(f"辅助覆盖层包含越界字段 · {key}")
            for role, field in stages.items():
                stage_sha = overlay["stages"].get(role)
                if stage_sha is not None:
                    stage_stamp, stage, sha = verified_checkpoint(path / "private" / key / f"{role}.json")
                    if (sha != stage_sha or stage_stamp["role"] != role
                            or any(stage_stamp.get(k) != v for k, v in stamp.items())
                            or (stage["error"] is None and stage["result"] != patch[field])):
                        raise ValueError(f"辅助修复阶段的改动无法验证 · {key} / {role}")
                    if stage["error"] is None:
                        continue
                if patch[field] != record.get(field):
                    raise ValueError(f"辅助覆盖缺少对应阶段证据 · {key} / {field}")
            record = {**record, **patch}
        values = outcomes(record)
        if any(archive[k] != values[k] for k in (*METRICS, "correct_capture", "correct_record")):
            raise ValueError(f"辅助检查点与报告分数不符 · {key}")
        if (archive["record_rate"] is not None and archive["capture_rate"] is not None
                and archive["phase_errors"] != record.get("phase_errors", {})):
            raise ValueError(f"辅助阶段状态与报告不符 · {key}")
        restored.append({**item, "row": archive, "record": record})
    return restored, {"repair_plan_sha256": prior_sha, "repair_report_sha256": report_sha,
                      "repair_differences_sha256": differences_sha, "repaired_scenes": hashes,
                      "prior_auxiliary_repair": differences["summary"]}


def _claim_targets(prior, records):
    errors = prior["errors"]["claims"]
    indices = [item.get("index") for item in errors]
    if (len(errors) != CLAIM_ERROR_COUNT or any(type(index) is not int or index < 1 for index in indices)
            or len(set(indices)) != CLAIM_ERROR_COUNT):
        return [{"reason": "unexpected_unresolved_claim_set", "archived_errors": errors}]
    # Use the latest failed claim audit. An older verdict can assign different indices.
    history = [attempt for attempt in prior.get("scoring_attempts", []) if "claims_status" in attempt]
    latest = history[-1] if history else {}
    raw = (latest.get("response") or {}).get("record_claim_issues")
    targets = []
    for error in errors:
        index = error["index"]
        saved = error.get("response_item")
        if not isinstance(saved, dict) and isinstance(raw, list) and index <= len(raw):
            saved = raw[index - 1]
        saved = saved if isinstance(saved, dict) else {}
        identifier = saved.get("record_id")
        claim_text = saved.get("quote")
        literal = isinstance(claim_text, str) and bool(claim_text.strip())
        match = RECORD_REFERENCE_ERROR.fullmatch(error["reason"])
        if not isinstance(identifier, str) or identifier not in records:
            identifier = match[1] if match and match[1] in records else None
        if identifier is None and literal:
            hits = [key for key, item in records.items() if any(claim_text in item.get(name, "")
                    for name in ("text", "value") if isinstance(item.get(name), str))]
            identifier = hits[0] if len(hits) == 1 else None
        target = {"item_index": index, "old_error": error["reason"], "old_claim": saved}
        if identifier is None:
            targets.append({**target, "reason": "original_reference_cannot_be_localized"})
            continue
        item = records[identifier]
        exact = literal and any(claim_text in item.get(name, "") for name in ("text", "value")
                                if isinstance(item.get(name), str))
        if identifier == "summary" and not exact:
            targets.append({**target, "record_id": identifier, "reason": "cannot_isolate_claim_within_summary"})
            continue
        if not any(isinstance(item.get(name), str) and item[name].strip() for name in ("text", "value")):
            targets.append({**target, "record_id": identifier, "reason": "record_has_no_claim_text"})
            continue
        targets.append({**target, "record_id": identifier, "original_literal_quote": claim_text if exact else None})
    return targets


def _validate_claim(verdict, target, item, patients, chart, facts, prior_rows):
    expected = {"item_index", "record_id", "record_quote", "verdict", "fact_id", "sources", "reason"}
    if (set(verdict) != expected or type(verdict["item_index"]) is not int
            or verdict["item_index"] != target["item_index"] or verdict["record_id"] != target["record_id"]
            or not isinstance(verdict["verdict"], str)
            or verdict["verdict"] not in {"supported", "unsupported", "contradiction", "uncertain"}
            or not isinstance(verdict["reason"], str) or not verdict["reason"].strip()
            or not isinstance(verdict["sources"], list) or len(verdict["sources"]) > 3):
        raise DialogueScoringError("invalid_scoped_claim_response")
    key = target["record_id"]
    quote = _check_quote({"record_id": key, "quote": verdict["record_quote"]}, "record_id", {key: item})["quote"]
    original = target["original_literal_quote"]
    if (not any(quote in item[name] for name in ("text", "value") if isinstance(item.get(name), str))
            or original and quote not in original and original not in quote):
        raise DialogueScoringError("claim_quote_does_not_identify_the_same_assertion")
    if verdict["fact_id"] is not None and (
            not isinstance(verdict["fact_id"], str) or verdict["fact_id"] not in facts
            or verdict["fact_id"] != target["old_claim"].get("fact_id")):
        raise DialogueScoringError("claim_fact_id_not_in_scope")
    for source in verdict["sources"]:
        if not isinstance(source, dict):
            raise DialogueScoringError("claim_support_shape")
        if set(source) == {"turn_id", "quote"}:
            _check_quote(source, "turn_id", patients)
        elif set(source) == {"chart_id", "quote"}:
            _check_quote(source, "chart_id", chart)
        else:
            raise DialogueScoringError("claim_support_shape")
    if verdict["verdict"] in {"supported", "contradiction"} and not verdict["sources"]:
        raise DialogueScoringError("missing_claim_support")
    if verdict["verdict"] == "uncertain":
        raise DialogueScoringError("claim_semantics_uncertain")
    if verdict["verdict"] == "supported":
        return None
    issues, errors, _ = _rate_claims([{"fact_id": verdict["fact_id"], "kind": verdict["verdict"],
                                      "record_id": key, "quote": quote}], "record_id", {key: item}, facts)
    if errors:
        raise DialogueScoringError(errors[0]["reason"])
    issue, = issues
    if any(_issue_uses(issue, row["fact_id"], pointer, "record_id")
           for row in prior_rows if row.get("supported_record_status") in {"correct", "partial"}
           for pointer in row["record_evidence"]):
        raise DialogueScoringError("claim_conflicts_with_existing_fact_rating")
    return issue


def review_three(record, judge_chat):
    prior = record["record_score"]
    if prior["record_claim_issue_status"] == "complete":
        return {"score": prior, "items": [], "status": "already_complete"}
    dialogue = evidence_dialogue(record["dialogue"])
    turns, facts, hashes = _frozen_inputs({"facts": record["reference_facts"]}, dialogue)
    chart = _indexed([item for item in dialogue.get("initial_chart", []) if item.get("applicable_to_current_visit") is True],
                     "chart_id", "适用资料")
    final = record["doctor_record"]
    if (prior["record_sha256"] != _digest(final) or any(prior.get(k) != v for k, v in hashes.items())):
        raise ValueError("原终稿审核与冻结终稿、对话或参照不一致。")
    _, rows = _dialogue_inputs({"doctor_record": final}, set(chart))
    records = _indexed(rows, "record_id", "终稿")
    refs = _record_refs(final, records)
    patients = {turn["turn_id"]: turn for turn in turns if turn["role"] == "patient"}
    issues = list(prior["verified_unsupported_claims"])
    attempted = []
    for target in _claim_targets(prior, records):
        result = {**target, "attempts": []}
        attempted.append(result)
        if "reason" in target:
            continue
        key = target["record_id"]
        item = records[key]
        allowed = {code: chart[code] for code in sorted(refs[key] & chart.keys())
                   if chart[code].get("field") == item.get("field")}
        payload = {"target": target, "record_entry": item, "dialogue": turns, "applicable_chart": list(allowed.values())}
        for _ in range(2):
            raw, error = _judge(CLAIM_PROMPT, payload, judge_chat)
            attempt = {"response": dict(raw)}
            result["attempts"].append(attempt)
            try:
                if error:
                    raise DialogueScoringError(error)
                issue = _validate_claim(raw, target, item, patients, allowed, facts, prior["fact_ratings"])
            except DialogueScoringError as exc:
                result["reason"] = attempt["error"] = str(exc)
                if str(exc) in {"claim_conflicts_with_existing_fact_rating", "claim_semantics_uncertain"}:
                    break
                payload = {**payload, "validation_error": str(exc), "previous_response": dict(raw)}
            else:
                if issue is not None and issue not in issues:
                    issues.append(issue)
                result.pop("reason", None)
                result["verdict"] = raw["verdict"]
                break
    pending = [item for item in attempted if "reason" in item]
    state = "pending_human_review" if pending else "complete"
    remaining = [item for item in prior["errors"]["claims"] if any(
        unresolved.get("item_index") in {None, item.get("index")} for unresolved in pending)]
    score = {**prior, "record_claim_issue_status": ("partial" if issues else "failed") if pending else "complete",
             "unsupported_claims": None if pending else issues, "verified_unsupported_claims": issues,
             "errors": {**prior["errors"], "claims": remaining},
             "record_claim_adjudication": {"status": state, "pending": len(pending), "planned": CLAIM_ERROR_COUNT}}
    if prior["record_support_complete"]:
        score["status"] = "partial" if pending else "complete"
    return {"score": score, "items": attempted, "status": state,
            "manual_evidence": {"original_claim_errors": prior["errors"]["claims"], "terminal_record": final,
                                "patient_dialogue": turns, "applicable_chart": list(chart.values())} if pending else None}


def finalize(out, plan, items, identity):
    rows, checkpoints = [], {}
    target, = [item for item in items if _identity(item["row"]) == TARGET]
    for item in items:
        row, record = item["row"], item["record"]
        case = {"facts": record["reference_facts"]}
        _, _, hashes = _frozen_inputs(case, evidence_dialogue(record["dialogue"]))
        _verify_capture(record["capture"], hashes)
        score = record["record_score"]
        expected_ids = {fact["id"] for fact in case["facts"] if fact["scorable"] is True}
        if (not score["record_support_complete"] or score["capture_sha256"] != record["capture"]["capture_sha256"]
                or score["record_sha256"] != _digest(record["doctor_record"])
                or any(score.get(k) != v for k, v in hashes.items())):
            raise ValueError(f"事实评分与冻结材料不一致 · {row['scene_key']}")
        for graded in (record["capture"], score):
            ids = [fact["fact_id"] for fact in graded["fact_ratings"]]
            if len(ids) != len(expected_ids) or set(ids) != expected_ids or len(ids) != row["eligible_facts"]:
                raise ValueError(f"事实评分与冻结分母不一致 · {row['scene_key']}")
        metrics = outcome_measures(row, record)
        if (any(metrics[key]["status"] != "valid" for key in ("capture_rate", "record_rate", "end_to_end_retention"))
                or metrics["evidence_retention"]["status"] not in {"valid", "not_applicable"}
                or row["evidence_retention"] != metrics["evidence_retention"]["value"]):
            raise ValueError(f"核心事实评价仍有技术性缺失或事实数不一致 · {row['scene_key']}")
        if item is not target and score["record_claim_issue_status"] != "complete":
            raise ValueError(f"发现约定范围以外的终稿审核缺失 · {row['scene_key']}")
    setup = plan["setup"]

    def adjudicate():
        calls = []
        result = review_three(target["record"], lambda messages: auxiliary_model_call(
            setup, target["seed"], "record_judge", calls, messages))
        return {**result, "calls": calls}

    result, review_sha = _checkpoint(out / "private" / "demo_006_M0_claim_review.json",
                                     {"finalization_plan_sha256": _digest(identity),
                                      "record_score_sha256": _digest(target["record"]["record_score"])}, adjudicate)
    for item in items:
        row, record = dict(item["row"]), item["record"]
        if item is target:
            record = {**record, "record_score": result["score"]}
        measures = outcome_measures(row, record)
        row["end_to_end_retention"] = measures["end_to_end_retention"]["value"]
        row["retention_numerator"] = measures["end_to_end_retention"]["numerator"]
        row["evaluation_status"] = {"cqcr": "valid", **{metric: data["status"] for metric, data in measures.items()}}
        rows.append(row)
        checkpoints[row["scene_key"]] = {**record, "evaluation": item["evaluation"], "targets": item["target"]["targets"]}
    summary = {
        "case_id": TARGET[0], "arm": TARGET[1], "repeat": TARGET[2], "status": result["status"],
        "original_score_sha256": _digest(target["record"]["record_score"]), "scoped_review_sha256": review_sha,
        "items": [{key: item[key] for key in ("item_index", "record_id", "verdict", "reason") if key in item}
                  for item in result["items"]], "added_cost": _phase_cost(result["calls"]),
    }
    if result.get("manual_evidence") is not None:
        write_json(out / "private" / "pending_claim_review.json",
                   {"case_id": TARGET[0], "arm": TARGET[1], "unresolved_items": [item for item in result["items"]
                    if "reason" in item], **result["manual_evidence"]})
    write_report(out, rows, checkpoints, {**plan, "evaluation_finalization": summary,
                                        "prior_auxiliary_repair": identity["prior_auxiliary_repair"]})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("project-root", "source", "repair", "comparison-dir", "key-questions", "out"):
        parser.add_argument(f"--{option}", type=Path, required=True)
    args = parser.parse_args()
    try:
        out = _destination(args.out, args.source, args.project_root)
        _destination(out, args.repair, args.project_root)
        if out in (*args.source.resolve().parents, *args.repair.resolve().parents):
            raise ValueError("新报告目录不能包含任一源目录。")
        plan, _, original, original_identity = load_bundle(args.source, args.key_questions, args.comparison_dir)
        items, restored = load_repaired(args.repair, original, original_identity)
        identity = {"schema": SCHEMA, **{k: v for k, v in original_identity.items() if k != "schema"}, **restored,
                    "finalization_provenance": _provenance()}
        path = out / "finalization_plan.json"
        with session_write_lock(path):
            if path.exists():
                if read_frozen(path)[0] != identity:
                    raise ValueError("结项报告目录已登记其他冻结输入或代码版本。")
            else:
                if any(file != path.with_suffix(".lock") for file in out.iterdir()):
                    raise ValueError("结项报告须使用空目录。")
                write_json(path, identity)
            finalize(out, plan, items, identity)
        print(out / "report.md")
    except PHASE_ERRORS as exc:
        parser.exit(1, f"冻结评价结项失败 · {exc}\n")


if __name__ == "__main__":
    main()
