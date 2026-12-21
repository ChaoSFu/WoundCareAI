#!/usr/bin/env python3
"""Scan and restore auxiliary scores from a completed six-arm experiment."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import secure_write, write_json
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest, _judge_config, generate_terminal_record, load_source
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_independent_scoring import _frozen_inputs, _verify_capture, score_capture, score_record
from scripts.interviews.sop_mechanism_expression_study import verified_checkpoint
from scripts.interviews.sop_mechanism_v2 import SCHEMA, _checkpoint, _destination, _phase_cost, _provenance
from scripts.interviews.sop_mechanism_v2_coverage import ATTRIBUTE_UNION_PROTOCOL, validate_key_questions
from scripts.interviews.sop_mechanism_v2_ledger import evidence_dialogue
from scripts.interviews.sop_mechanism_v2_policy import ARMS, INTEGRATED_REVISION
from scripts.interviews.sop_mechanism_v2_report import _csv, write_report
from scripts.interviews.sop_terminal_record_repair import auxiliary_model_call
from src.perception.segmentation.interview_simulation_state import session_write_lock

PRIORITY = {
    "capture": (("008", "M2-R"), ("010", "M2-R")),
    "terminal": (("002", "M0"), ("012", "M0"), ("002", "M2-R"), ("005", "M2-P"), ("012", "M2-P"),
                 ("008", "M3_static"), ("008", "M3")),
    "record": (("011", "M0"), ("001", "M3_static"), ("001", "M3")),
}
PRIMARY_KEYS = ("case_id", "arm", "repeat")
METRICS = ("capture_rate", "record_rate", "evidence_retention")
REPAIR_SCHEMA = "wound-sop-auxiliary-repair/v1"


def _identity(row):
    return tuple(row[key] for key in PRIMARY_KEYS)


def _read_checked(path, expected):
    stamp, value, sha = verified_checkpoint(path)
    if stamp != expected:
        raise ValueError(f"冻结检查点来源不符 · {path.name}")
    return value, sha


def load_bundle(directory, key_file, comparison):
    plan, plan_sha = read_frozen(directory / "experiment_plan.json")
    targets, target_sha = read_frozen(directory / "case_evaluation_targets.json")
    report, report_sha = read_frozen(directory / "report.json")
    manifest, manifest_sha = read_frozen(directory / "evaluation_manifest.json")
    source, _, sop_provenance = load_source(comparison)
    setup = plan["setup"]
    if (report["plan"] != plan or plan["schema"] != SCHEMA or plan["phase"] != "full"
            or setup["mechanism_revision"] != INTEGRATED_REVISION or setup["max_questions"] != 32
            or plan["coverage_protocol"] != ATTRIBUTE_UNION_PROTOCOL or plan["arms"] != list(ARMS)
            or not plan.get("validated_integrated_repairs") or setup["repeats"] != 1
            or plan["targets_sha256"] != target_sha or manifest["experiment_plan_sha256"] != plan_sha
            or manifest["frozen_targets_sha256"] != target_sha
            or any(plan["provenance"].get(key) != value for key, value in sop_provenance.items())):
        raise ValueError("原报告、冻结 SOP、核心配置或完整评价计划不一致。")
    key_spec, key_sha = read_frozen(key_file)
    if (plan["key_questions"]["sha256"] != key_sha
            or plan["key_questions"]["cases"] != validate_key_questions(key_spec, targets, target_sha)):
        raise ValueError("关键问题目录与原实验冻结目录不一致。")
    ledger, ledger_sha = _read_checked(directory / "reference_fact_ledger.json",
                                       {"plan_sha256": plan_sha, "targets_sha256": target_sha})
    scenes = plan["scenes"]
    case_ids = {scene["case_id"] for scene in scenes}
    found = {_identity(row): row for row in report["runs"]}
    expected = {(case, arm, 1) for case in case_ids for arm in ARMS}
    if (len(case_ids) != 11 or len(scenes) != 11 or len(report["runs"]) != 66 or found.keys() != expected
            or case_ids != set(ledger) or ledger_sha != manifest["reference_fact_ledger_sha256"]
            or len({scene["case"] for scene in scenes}) != 11):
        raise ValueError("原实验的66场不完整，或存在重复、错配或计划外场次。")
    labels = {field["id"]: field["label"] for field in source["fields"]}
    manifest_openings = {item["case_id"]: item["opening_sha256"] for item in manifest["shared_openings"]}
    items = []
    for scene in scenes:
        case = scene["case_id"]
        target = targets["cases"][case]
        if (scene["repeat"] != 1 or len(scene["order"]) != len(ARMS) or set(scene["order"]) != set(ARMS)
                or target["target_sha256"] != _digest(target["targets"])):
            raise ValueError(f"病例计划、配对轮次或冻结属性不一致 · {case}")
        prefix = f"{scene['case']:04d}-{scene['repeat']:02d}"
        opening, opening_sha = _read_checked(directory / "openings" / f"{prefix}.json",
                                             {"plan_sha256": plan_sha, "case_id": case, "seed": scene["seed"]})
        if manifest_openings.get(case) != opening_sha:
            raise ValueError(f"共享开场不一致 · {case}")
        for arm in scene["order"]:
            key = f"{prefix}-{arm}"
            row = found[(case, arm, 1)]
            record, review_sha = _read_checked(directory / "review" / f"{key}.json",
                                              {"plan_sha256": plan_sha, "opening_sha256": opening_sha, "scene_key": key})
            evaluation, eval_sha = _read_checked(directory / "evaluation" / f"{key}.json", {
                "source_sha256": review_sha, "plan_sha256": plan_sha, "target_sha256": target["target_sha256"]})
            coverage = evaluation["coverage"]
            dialogue = record["dialogue"]
            first = dialogue["turns"][0]
            if (row["scene_key"] != key or (record["case_id"], record["arm"]) != (case, arm)
                    or dialogue["status"] != row["status"] or row["status"] != "completed"
                    or coverage["cqcr"] != row["cqcr"] or row["cqcr"] is None or not 0 <= row["cqcr"] <= 1
                    or coverage["protocol"] != ATTRIBUTE_UNION_PROTOCOL or coverage["unknown_components"]
                    or first["action"] != "opening" or any(first.get(k) != v for k, v in opening["opening"].items())
                    or target["reference_sha256"] != _digest(record["reference_facts"])
                    or ledger[case] != {"facts": record["reference_facts"], **target}):
                raise ValueError(f"问诊、原 CQCR 或冻结病例参照不一致 · {key}")
            original_outcomes = outcomes(record)
            if any(row[metric] != original_outcomes[metric] for metric in METRICS):
                raise ValueError(f"原报告辅助分数与检查点不一致 · {key}")
            _, _, hashes = _frozen_inputs({"facts": record["reference_facts"]}, evidence_dialogue(dialogue))
            if record.get("capture") is not None:
                _verify_capture(record["capture"], hashes)
            if record.get("record_score") is not None:
                score = record["record_score"]
                expected_score = {**hashes, "record_sha256": _digest(record["doctor_record"]),
                                  "capture_sha256": record["capture"]["capture_sha256"]}
                if any(score.get(k) != v for k, v in expected_score.items()):
                    raise ValueError(f"原终稿评分与问诊、参照或采集评分不匹配 · {key}")
            items.append({"row": row, "record": record, "evaluation": evaluation, "target": target,
                          "seed": scene["seed"], "review_sha256": review_sha, "evaluation_sha256": eval_sha,
                          "dialogue_sha256": _digest(dialogue), "cqcr_evidence_sha256": _digest(coverage)})
    identity = {"schema": REPAIR_SCHEMA, "source_directory": str(directory.resolve()),
                "source_report_sha256": report_sha, "source_plan_sha256": plan_sha,
                "source_targets_sha256": target_sha, "source_manifest_sha256": manifest_sha,
                "source_reference_fact_ledger_sha256": ledger_sha, "key_questions_sha256": key_sha,
                "source_setup_sha256": _digest(setup), "source_sop": sop_provenance,
                "scenes": {item["row"]["scene_key"]: {field: item[field] for field in (
                    "review_sha256", "evaluation_sha256", "dialogue_sha256", "cqcr_evidence_sha256")} for item in items},
                "repair_provenance": _provenance()}
    return plan, labels, items, identity


def outcomes(record):
    capture, final = record.get("capture") or {}, record.get("record_score") or {}
    eligible = sum(item["scorable"] is True for item in record["reference_facts"])
    correct_capture = capture.get("correct_capture")
    retained = final.get("retained_fact_ids")
    values = {"capture_rate": capture.get("capture_rate"), "record_rate": final.get("record_rate"),
              "evidence_retention": final.get("evidence_retention")}
    phases = record.get("phase_errors", {})

    def classify(metric, artifact, not_applicable=False):
        if not_applicable:
            return "not_applicable"
        if values[metric] is not None:
            return "valid"
        if metric != "capture_rate" and record.get("doctor_record") is None:
            return "generation_failed"
        if any(row.get("rating_status") == "complete" for row in artifact.get("fact_ratings", [])):
            return "partial_evaluation"
        return "evaluation_failed"

    return {
        **values, "eligible_facts": eligible, "correct_capture": correct_capture,
        "correct_record": final.get("correct_record"), "retained_facts": len(retained) if retained is not None else None,
        "status": {
            "capture_rate": classify("capture_rate", capture, eligible == 0),
            "record_rate": classify("record_rate", final, eligible == 0),
            "evidence_retention": classify("evidence_retention", final or capture, eligible == 0 or correct_capture == 0),
        },
        "phase_errors": phases,
        "capture_fact_status": capture.get("capture_fact_rating_status"),
        "record_fact_status": final.get("record_fact_rating_status"),
        "patient_claim_audit_status": capture.get("patient_claim_issue_status"),
        "record_claim_audit_status": final.get("record_claim_issue_status"),
    }


def _priority(item):
    case, arm, _ = _identity(item["row"])
    for stage, cases in PRIORITY.items():
        if (case.removeprefix("demo_").removesuffix("_e001"), arm) in cases:
            return stage
    return None


def _needs(record):
    capture, final = record.get("capture") or {}, record.get("record_score") or {}
    checked = outcomes(record)
    return {
        "capture": checked["status"]["capture_rate"] in {"partial_evaluation", "evaluation_failed"}
                   or bool(capture and capture.get("patient_claim_issue_status") != "complete"),
        "terminal": record.get("doctor_record") is None,
        "record": checked["status"]["record_rate"] in {"partial_evaluation", "evaluation_failed"}
                  or bool(final and final.get("record_claim_issue_status") != "complete"),
    }


def _errors(record):
    found = {}
    for key in ("capture", "record_score"):
        artifact = record.get(key) or {}
        found[key] = {
            "errors": artifact.get("errors", {}),
            "judge_error": artifact.get("judge_error"),
            "facts": [{"fact_id": row["fact_id"], "field": row["field"],
                       "reason": row.get("error") or row.get("support_warnings")}
                      for row in artifact.get("fact_ratings", []) if row["rating_status"] != "complete"
                      or ("supported_record_status" in row and row["supported_record_status"] is None)],
        }
    return found


def _original_terminal_trace(record):
    saved = record.get("terminal_record_attempts", [])
    if not saved:
        saved = [{"transport": call.get("private_transport") or {}}
                 for call in record.get("runtime_metrics", {}).get("model_calls_detail", []) if call["role"] == "record"]
    return {
        "saved_attempts": len(saved),
        "raw_available": any("raw_assistant_text" in item["transport"] or "parsed_response" in item for item in saved),
        "finish_reasons": [item["transport"].get("finish_reason") for item in saved],
        "validation_codes": [error["code"] for item in saved for error in item.get("validation_errors", [])],
    }


def _stage(out, stamp, key, role, setup, seed, work):
    filename = out / "private" / key / f"{role}.json"

    def run():
        calls, attempts = [], []

        def invoke(messages, transport=None, increase=False):
            return auxiliary_model_call(setup, seed, role, calls, messages, transport, increase)

        error, result = None, None
        try:
            result = work(invoke, attempts)
        except PHASE_ERRORS as exc:
            error = {"type": type(exc).__name__, "reason": str(exc)}
        return {"result": result, "error": error, "calls": calls, "attempts": attempts}

    return _checkpoint(filename, {**stamp, "role": role}, run)


def _fact_changes(old, new):
    changes = []
    for stage in ("capture", "record_score"):
        before = {row["fact_id"]: row for row in (old.get(stage) or {}).get("fact_ratings", [])}
        for row in (new.get(stage) or {}).get("fact_ratings", []):
            previous = before.get(row["fact_id"])
            if previous != row:
                if previous is None or previous["rating_status"] != "complete":
                    reason = "previously_unavailable"
                elif stage == "capture":
                    reason = "verified_patient_claim_conflicts_with_capture"
                elif "record_uses_flagged_claim" in row.get("support_warnings", []):
                    reason = "verified_record_claim_conflicts_with_support"
                else:
                    reason = "capture_dependency_revalidated"
                changes.append({"stage": stage, "fact_id": row["fact_id"], "reason": reason, "old": previous, "new": row})
    return changes


def repair_scene(out, item, labels, setup, stamp):
    old = item["record"]
    record = dict(old)
    phase_errors = dict(record.get("phase_errors", {}))
    dialogue = evidence_dialogue(old["dialogue"])
    case = {"facts": old["reference_facts"]}
    needs = _needs(old)
    traces = {}
    key = item["row"]["scene_key"]

    def stage(role, field, phase, work, depends_on=()):
        prior_hashes = {dep: traces[dep] for dep in depends_on if dep in traces}
        value, sha = _stage(out, {**stamp, "dependencies": prior_hashes}, key, role, setup, item["seed"], work)
        traces[role] = sha
        if value["error"]:
            phase_errors[phase] = value["error"]["type"]
        else:
            record[field] = value["result"]
            phase_errors.pop(phase, None)

    def rating(role, scorer, *args, **kwargs):
        return lambda invoke, _: scorer(*args, invoke, judge_model=setup["models"]["judge"],
                                         judge_configuration=_judge_config(setup, role), **kwargs)

    if needs["capture"]:
        role = "capture_judge"
        stage(role, "capture", "capture_scoring",
              rating(role, score_capture, case, dialogue, prior=old.get("capture")))
    if needs["terminal"]:
        stage("record", "doctor_record", "record_generation", lambda invoke, attempts:
              generate_terminal_record(dialogue, labels, invoke, attempts=attempts, traced_chat=invoke)[0])
    if record.get("doctor_record") is not None and record.get("capture") is not None and (
            needs["record"] or record.get("record_score") is None or record["capture"] != old.get("capture")):
        role = "record_judge"
        stage(role, "record_score", "record_scoring",
              rating(role, score_record, case, dialogue, record["doctor_record"], record["capture"],
                     prior=old.get("record_score"), prior_capture=old.get("capture")),
              ("capture_judge", "record"))
    record["phase_errors"] = phase_errors
    return {"record": {field: record.get(field) for field in ("capture", "doctor_record", "record_score", "phase_errors")},
            "stages": traces, "fact_changes": _fact_changes(old, record)}


def _review_material(record, metric_values, attempts):
    if (all(status in {"valid", "not_applicable"} for status in metric_values["status"].values())
            and metric_values["patient_claim_audit_status"] in {None, "complete"}
            and metric_values["record_claim_audit_status"] in {None, "complete"}):
        return None
    return {"review_status": "pending_human_review", "metric_states": metric_values["status"],
            "phase_errors": metric_values["phase_errors"], "rating_errors": _errors(record),
            "terminal_validation": attempts, "reference_facts": record["reference_facts"],
            "dialogue": record["dialogue"]["turns"], "doctor_record": record.get("doctor_record")}


def publish(out, plan, items, identity):
    rows, checkpoints, differences, pending = [], {}, [], []
    for item in items:
        original = item["record"]
        row = dict(item["row"])
        key = row["scene_key"]
        stamp = {"repair_plan_sha256": _digest(identity), **identity["scenes"][key]}
        saved = out / "scenes" / f"{key}.json"
        value, _ = _read_checked(saved, stamp) if saved.exists() else ({}, None)
        record = {**original, **value.get("record", {})}
        old, new = outcomes(original), outcomes(record)
        calls, terminal_results, stage_issues = [], [], {}
        for role, expected_sha in value.get("stages", {}).items():
            stage_stamp, stage, sha = verified_checkpoint(out / "private" / key / f"{role}.json")
            if sha != expected_sha or any(stage_stamp.get(field) != expected for field, expected in stamp.items()):
                raise ValueError(f"辅助恢复检查点与场次不匹配 · {key} / {role}")
            calls.extend(stage["calls"])
            if role == "record":
                terminal_results = stage["attempts"]
            if stage["error"]:
                stage_issues[role] = stage["error"]
        review = _review_material(record, new, terminal_results)
        if review is not None:
            pending.append({"scene_key": key, **review})
        row.update({name: new[name] for name in (*METRICS, "correct_capture", "correct_record")})
        row.update(phase_errors=new["phase_errors"], auxiliary_metric_status=new["status"])
        rows.append(row)
        checkpoints[key] = {**record, "evaluation": item["evaluation"], "targets": item["target"]["targets"]}
        cost = _phase_cost(calls)
        cost["tokens_reported_calls"] = sum(type((call.get("usage") or {}).get("total_tokens")) is int for call in calls)
        cost["known_tokens"] = sum((call.get("usage") or {}).get("total_tokens") or 0 for call in calls)
        differences.append({**dict(zip(PRIMARY_KEYS, _identity(row))), "scene_key": key, "cqcr": row["cqcr"],
                            "priority": _priority(item), "attempted": bool(value), "old": old, "new": new,
                            "extra_cost": cost, "failed_repair_stages": stage_issues,
                            "original_terminal_trace": _original_terminal_trace(original),
                            "changed_fact_ratings": len(value.get("fact_changes", [])),
                            "review_status": "pending_human_review" if review is not None else None})
    summary = {
        "scenes": len(rows), "unchanged_cqcr_with_score": sum(row["cqcr"] is not None for row in rows),
        "targeted_scenes_with_checkpoint": sum(row["attempted"] for row in differences),
        "metric_status": {metric: {period: dict(Counter(row[period]["status"][metric] for row in differences))
                                  for period in ("old", "new")} for metric in METRICS},
        "extra_calls": sum(row["extra_cost"]["calls"] for row in differences),
        "known_tokens": sum(row["extra_cost"]["known_tokens"] for row in differences),
        "calls_with_token_counts": sum(row["extra_cost"]["tokens_reported_calls"] for row in differences),
        "extra_call_seconds": round(sum(row["extra_cost"]["call_seconds"] for row in differences), 3),
        "pending_human_review": len(pending),
    }
    write_report(out, rows, checkpoints, {**plan, "auxiliary_repair": summary, "auxiliary_repair_identity_sha256": _digest(identity)})
    write_json(out / "repair_differences.json", {"summary": summary, "scenes": differences})
    write_json(out / "private" / "pending_review.json", {"scenes": pending})
    csv_rows = [
        {**{key: item[key] for key in (*PRIMARY_KEYS, "scene_key", "attempted", "cqcr", "review_status")},
         **{f"{metric}_{name}": item[period]["status"][metric] if name.endswith("status") else item[period][metric]
            for metric in METRICS for period in ("old", "new") for name in (period, f"{period}_status")},
         **item["extra_cost"]} for item in differences]
    _csv(out / "repair_differences.csv", csv_rows, tuple(csv_rows[0]))
    report_path = out / "report.md"
    details = ["", "## 辅助评价恢复", "",
               f"原始 CQCR 保留 {summary['unchanged_cqcr_with_score']}/{len(rows)} 场。"
               f"已保存 {summary['targeted_scenes_with_checkpoint']}/12 个定点检查点。", "",
               "| 指标 | 修复前有效场次 | 修复后有效场次 | 分母为零 |",
               "| --- | ---: | ---: | ---: |"]
    for metric, label in zip(METRICS, ("正确事实采集", "正确终稿覆盖", "正确事实留存")):
        counts = summary["metric_status"][metric]
        details.append(f"| {label} | {counts['old'].get('valid', 0)} | {counts['new'].get('valid', 0)}"
                       f" | {counts['new'].get('not_applicable', 0)} |")
    details.extend(["", f"新增模型调用 {summary['extra_calls']} 次，已报告 {summary['known_tokens']} tokens"
                    f"（{summary['calls_with_token_counts']} 次返回用量）。"
                    f"剩余 {summary['pending_human_review']} 场有待核项。逐场差异和原因见 `repair_differences.json`。", ""])
    secure_write(report_path, report_path.read_text(encoding="utf-8") + "\n".join(details))
    print(f"采集、终稿、留存有效场数 · " + " · ".join(
        f"{entry['old'].get('valid', 0)} → {entry['new'].get('valid', 0)} / {len(rows)}"
        for entry in summary["metric_status"].values()))
    print(f"{out / 'report.md'} · 待核 {len(pending)} 场")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("scan", "repair", "resume", "report"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--key-questions", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        out = _destination(args.out, args.source, args.project_root)
        if out in args.source.resolve().parents:
            raise ValueError("恢复目录不能是原实验目录的上级。")
        plan, labels, items, identity = load_bundle(args.source, args.key_questions, args.comparison_dir)
        priority = [item for item in items if _priority(item) is not None]
        if len(priority) != 12:
            raise ValueError("源实验没有包含全部12个预登记定点场次。")
        path = out / "repair_plan.json"
        with session_write_lock(path):
            if path.exists() and read_frozen(path)[0] != identity:
                raise ValueError("原始数据、运行配置或恢复程序与该修订目录的登记不一致。")
            if not path.exists():
                if args.action in {"resume", "report"}:
                    raise ValueError("修订目录尚未登记，先执行 scan 或 repair。")
                if any(file != path.with_suffix(".lock") for file in out.iterdir()):
                    raise ValueError("修订目录须为空或已有匹配的修订计划。")
                write_json(path, identity)
            if args.action == "scan":
                scan = []
                for item in items:
                    record = item["record"]
                    scan.append({**dict(zip(PRIMARY_KEYS, _identity(item["row"]))), "scene_key": item["row"]["scene_key"],
                                 "priority": _priority(item), "metrics": outcomes(record), "needs": _needs(record),
                                 "scoring_errors": _errors(record), "original_terminal_trace": _original_terminal_trace(record)})
                write_json(out / "scan.json", {"planned": 66, "priority": 12, "scenes": scan})
                print(out / "scan.json")
                return
            if args.action in {"repair", "resume"}:
                for index, item in enumerate(priority, 1):
                    key = item["row"]["scene_key"]
                    stamp = {"repair_plan_sha256": _digest(identity), **identity["scenes"][key]}
                    _checkpoint(out / "scenes" / f"{key}.json", stamp,
                                lambda: repair_scene(out, item, labels, plan["setup"], stamp))
                    print(f"{index}/12 · {item['row']['case_id']} · {item['row']['arm']} · 已保存恢复检查点", flush=True)
            publish(out, plan, items, identity)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"辅助评分恢复失败 · {exc}\n")


if __name__ == "__main__":
    main()
