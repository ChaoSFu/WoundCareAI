#!/usr/bin/env python3
"""Inventory local wound-interview research artifacts without running models."""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import PipelineError, batch_root, digest_file, manifest_for, read_jsonl, secure_write
from scripts.interviews.sop_dialogue_analysis import compare_arms
from scripts.interviews.sop_dialogue_cases import APPROVALS, DEMO_ID
from scripts.interviews.sop_dialogue_evaluation import CASE_SCHEMA, REPORT_SCHEMA, summarize
from scripts.interviews.sop_evaluation import DEFAULT_COMPARISON, load_comparison, read_frozen
from src.perception.segmentation.interview_encounters import group_encounters
from src.perception.segmentation.interview_observations import get_observations


SOURCE_FIELDS = ("encounter_id", "source_type", "assertion_status", "effective_time", "temporal_status")
PAIR_LABELS = {(True, True): "both_correct", (False, False): "neither_correct",
               (True, False): "left_only_correct", (False, True): "right_only_correct"}
FACT_FLOW = {(True, True): "captured_and_recorded", (True, False): "captured_not_correctly_recorded",
             (False, True): "recorded_without_correct_capture", (False, False): "neither_correct"}
GRADES = {"correct", "partial", "missing", "unknown", "wrong", "unsupported"}
SETUP_FIELDS = ("suite", "sop", "doctor_model", "patient_model", "judge_model", "extractor_model", "max_turns",
                "repeats", "order_seed", "max_tokens", "request_timeout_seconds", "input_sha256",
                "code_sha256", "endpoint_sha256", "reference_review_status", "speaker_role_status",
                "source_independence", "reference_kind")
AUDIT_ERRORS = (OSError, ValueError, TypeError, KeyError, AttributeError, PipelineError)


def audit_corpus(project_root: Path, batch_id: str) -> dict:
    root = batch_root(batch_id, project_root)
    manifest = root / "corpus_manifest.csv"
    if not manifest.is_file():
        return {"batch_id": batch_id, "status": "manifest_unavailable"}
    _, rows = manifest_for(root)
    identifiers = [row.get("demo_id", "") for row in rows]
    if len(set(identifiers)) != len(identifiers) or not all(DEMO_ID.fullmatch(i) for i in identifiers):
        return {"batch_id": batch_id, "status": "invalid_manifest_identifiers"}
    counts, roles, kinds, missing = Counter(), Counter(), Counter(), Counter()
    file_issues = Counter()
    for row in rows:
        demo = row["demo_id"]
        counts["approved_recordings"] += all(row.get(field) == "approved" for field in APPROVALS)
        transcript_path = root / "redaction" / f"{demo}.jsonl"
        try:
            segments = read_jsonl(transcript_path)
            groups = group_encounters(demo, segments, stored=True)
            counts.update(deidentified_files=1, text_segments=len(segments), encounters=len(groups))
            counts["recordings_using_legacy_encounter_default"] += bool(segments) and all(
                "encounter_id" not in item for item in segments
            )
            roles.update(
                role if role in ("clinician", "patient", "caregiver") else "unknown_or_unrecognized"
                for role in (segment.get("speaker_role") for segment in segments)
            )
        except AUDIT_ERRORS:
            state = "invalid_or_unreadable" if transcript_path.is_file() else "missing"
            file_issues[f"deidentified_transcript_{state}"] += 1

        try:
            annotations, _ = read_frozen(root / "annotations" / f"{demo}.json")
            items = annotations["items"]
            if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
                raise ValueError("invalid annotation list")
        except AUDIT_ERRORS as exc:
            state = "missing" if isinstance(exc, FileNotFoundError) else "invalid_or_unreadable"
            file_issues[f"annotation_{state}"] += 1
            continue
        counts.update(annotation_files=1, candidate_annotations=len(items))
        counts["annotation_files_with_encounter_metadata"] += any(item.get("encounter_id") for item in items)
        for item in items:
            kind = item.get("kind")
            if not isinstance(kind, str) or not re.fullmatch(r"[a-z_]{1,40}", kind):
                kind = "missing_or_unrecognized"
            kinds[kind] += 1
            for field in SOURCE_FIELDS:
                if item.get(field) in (None, ""):
                    missing[field] += 1
    review = {"status": "unavailable"}
    if counts["annotation_files"]:
        try:
            state = get_observations(project_root, batch_id)
            review = {**state["summary"], "status": "computed", "stale_reviews": state["stale_reviews"],
                      "valid_evidence": sum(item["evidence_valid"] for item in state["items"]),
                      "catalog_revision": state["catalog_revision"]}
        except AUDIT_ERRORS:
            review = {"status": "source_or_review_invalid"}
    return {
        "batch_id": batch_id, "status": "partial" if file_issues else "computed",
        "manifest_sha256": digest_file(manifest), "recordings": len(rows), "unique_patients": None,
        "counts": {key: counts[key] for key in ("approved_recordings", "deidentified_files", "text_segments",
                    "encounters", "recordings_using_legacy_encounter_default", "annotation_files",
                    "candidate_annotations", "annotation_files_with_encounter_metadata")},
        "segment_roles": dict(roles), "annotation_kinds": dict(kinds),
        "raw_missing_annotation_fields": {field: missing[field] for field in SOURCE_FIELDS},
        "file_issues": dict(file_issues), "observation_review": review,
    }


def audit_comparison(directory: Path) -> dict:
    try:
        source, drafts, hashes = load_comparison(directory)
        return {"status": "verified", "files_sha256": hashes, "source_batch": source.get("source", {}).get("batch_id"),
                "source_sop_revision": source.get("source", {}).get("sop_revision"), "fields": len(source["fields"]),
                "approved_knowledge": len(source.get("approved_knowledge", [])),
                "drafts": {arm: {"steps": len(drafts[arm]["steps"]),
                                "kinds": dict(Counter(step["kind"] for step in drafts[arm]["steps"])),
                                "explicit_conditions": sum(bool(s.get("when")) for s in drafts[arm]["steps"])}
                           for arm in ("qwen", "codex")}}
    except AUDIT_ERRORS as exc:
        return {"status": "unavailable" if isinstance(exc, FileNotFoundError) else "invalid"}


def fact_ratings(directory: Path, row: dict, case: dict) -> tuple[dict, dict]:
    arm = row["arm"]
    if not isinstance(arm, str) or not re.fullmatch(r"[A-Za-z0-9_]+", arm):
        raise ValueError("invalid arm")
    checkpoint, _ = read_frozen(directory / "review" / f"{row['case']:04d}-{row['repeat']:02d}-{arm}.json")
    if (checkpoint["metrics"] != row or checkpoint["case_id"] != case["id"]
            or checkpoint["source_revision"] != case["revision"]
            or checkpoint["arm"] != arm or checkpoint["repeat"] != row["repeat"]):
        raise ValueError("checkpoint mismatch")
    reference = checkpoint["reference_facts"]
    facts = {fact["id"]: fact for fact in reference}
    eligible = {fact_id for fact_id, fact in facts.items() if fact["scorable"] is True}
    scores = checkpoint["scoring"]["fact_scores"]
    ratings = {item["fact_id"]: item for item in scores}
    if (len(facts) != len(reference) or len(ratings) != len(scores) or set(ratings) != eligible
            or len(eligible) != row["measures"]["eligible"]
            or any(item["field"] != facts[fact_id]["field"] for fact_id, item in ratings.items())
            or sum(item["dialogue"]["status"] == "correct" for item in ratings.values()) != row["measures"]["correct_capture"]
            or sum(item["supported_record_status"] == "correct" for item in ratings.values()) != row["measures"]["correct_record"]):
        raise ValueError("fact ratings inconsistent with reference or metrics")
    if any(item["dialogue"]["status"] not in GRADES or item["supported_record_status"] not in GRADES
           for item in ratings.values()):
        raise ValueError("unrecognized fact grade")
    return facts, ratings


def audit_fact_pairs(directory: Path, plan: dict, rows: list[dict], pair: tuple[str, str],
                     focus: frozenset[str] = frozenset()) -> dict:
    left, right = pair
    by_arm = {(row["case"], row["repeat"], row["arm"]): row for row in rows}
    capture, recording, issues = Counter(), Counter(), Counter()
    flow = {arm: Counter() for arm in pair}
    chart_support = Counter()
    selected = []
    pairs = 0
    for (number, repeat, arm), row in by_arm.items():
        if arm != left:
            continue
        other = by_arm[(number, repeat, right)]
        case = plan["cases"][number - 1]
        detail = None
        if case["id"] in focus:
            detail = {"case_id": case["id"], "repeat": repeat, "left_status": row["status"],
                      "right_status": other["status"], "fact_status": "score_unavailable"}
            selected.append(detail)
        if not row["measures"] or not other["measures"]:
            continue
        try:
            refs, ratings = fact_ratings(directory, row, case)
            other_refs, other_ratings = fact_ratings(directory, other, case)
            if refs != other_refs:
                raise ValueError("different references")
        except AUDIT_ERRORS as exc:
            code = "checkpoint_missing" if isinstance(exc, FileNotFoundError) else "checkpoint_or_reference_mismatch"
            issues[code] += 1
            if detail is not None:
                detail["fact_status"] = code
            continue
        pairs += 1
        if detail is not None:
            detail.update(fact_status="verified", facts=[])
        for fact_id, item in ratings.items():
            comparison = other_ratings[fact_id]
            capture_statuses = item["dialogue"]["status"], comparison["dialogue"]["status"]
            record_statuses = item["supported_record_status"], comparison["supported_record_status"]
            capture_outcome = tuple(status == "correct" for status in capture_statuses)
            record_outcome = tuple(status == "correct" for status in record_statuses)
            capture[PAIR_LABELS[capture_outcome]] += 1
            recording[PAIR_LABELS[record_outcome]] += 1
            for side, got, wrote, rating in zip(pair, capture_outcome, record_outcome, (item, comparison)):
                flow[side][FACT_FLOW[got, wrote]] += 1
                chart_support[side] += rating.get("counted_from_chart") is True
            if detail is not None:
                field = item["field"]
                if not isinstance(field, str) or not re.fullmatch(r"[a-z][a-z0-9_.]{0,79}", field):
                    field = "unrecognized_field"
                detail["facts"].append({
                    "number": len(detail["facts"]) + 1,
                    "field": field,
                    left: {"capture": capture_statuses[0], "record": record_statuses[0]},
                    right: {"capture": capture_statuses[1], "record": record_statuses[1]},
                })
    return {"verified_case_repeat_pairs": pairs, "issues": dict(issues), "left": left, "right": right,
            "capture": {key: capture[key] for key in PAIR_LABELS.values()},
            "recording": {key: recording[key] for key in PAIR_LABELS.values()},
            "fact_flow": {arm: {key: flow[arm][key] for key in FACT_FLOW.values()} for arm in pair},
            "record_credit_from_initial_chart": dict(chart_support),
            "selected_cases": selected}


def audit_dialogue_report(path: Path, report: dict, plan: dict | None, focus: frozenset[str]) -> dict:
    setup = report["setup"]
    result = {"phase": report["phase"], "setup": {k: setup[k] for k in SETUP_FIELDS if k in setup}}
    rows = report["runs"]
    summaries = {arm: summarize([row for row in rows if row["arm"] == arm]) for arm in report["arms"]}
    result["arm_counts"] = summaries
    result["arms_differing_from_report"] = [
        arm for arm, summary in summaries.items()
        if any(summary.get(key) != value for key, value in report["arms"][arm].items() if key in summary)
    ]
    if plan is None:
        return {**result, "reproduction": "plan_unavailable"}
    if (setup != plan["setup"] or set(report["arms"]) != set(plan["arm_order"])
            or report.get("phase") not in {"running", "finished"}):
        return {**result, "reproduction": "plan_mismatch"}
    expected = {(number, repeat, arm) for number in range(1, len(plan["cases"]) + 1)
                for repeat in range(1, setup["repeats"] + 1) for arm in plan["arm_order"]}
    indexed = {(r["case"], r["repeat"], r["arm"]): r for r in rows}
    if set(indexed) != expected or len(indexed) != len(rows):
        return {**result, "reproduction": "run_index_mismatch"}
    contrasts = {key: tuple(value) for key, value in plan["contrasts"].items()}
    groups = {i: case["group"] for i, case in enumerate(plan["cases"], 1)}
    seed = setup.get("order_seed", 20261213)
    paired = compare_arms(rows, contrasts, groups, bootstrap_samples=2000 if report["phase"] == "finished" else 0,
                          seed=seed)
    # Preserve uncompleted rows as missing in this diagnostic, including runs scored on partial dialogue.
    completed = [{**row, "measures": None} if row["status"] != "completed" else row for row in rows]
    result.update(reproduction="computed", paired=paired,
                  completed_only=compare_arms(completed, contrasts, groups, bootstrap_samples=0, seed=seed))
    differences = []
    for label, measures in paired.items():
        saved = report.get("contrasts", {}).get(label, {})
        if any(measures[name] != saved.get(name) for name in measures):
            differences.append(label)
    result["contrasts_differing_from_report"] = differences
    if "sop" in contrasts:
        result["fact_pair_audit"] = audit_fact_pairs(path.parent, plan, rows, contrasts["sop"], focus)
    return result


def audit_experiments(root: Path, focus: frozenset[str] = frozenset()) -> dict:
    reports, packets, preparation, issues, plan_by_hash, report_by_hash = [], [], [], [], {}, {}
    if not root.is_dir():
        return {"status": "unavailable", "reports": reports, "case_packets": packets,
                "preparation": preparation, "issues": issues}
    for name in ("run_plan.json", "case_packet.json", "batch_status.json", "report.json"):
        for path in sorted(root.rglob(name)):
            relative = path.relative_to(root).as_posix()
            try:
                value, digest = read_frozen(path)
                if name == "run_plan.json":
                    plan_by_hash[digest] = (relative, value)
                elif name == "case_packet.json":
                    if value.get("schema") != CASE_SCHEMA:
                        continue
                    packets.append({"path": relative, "sha256": digest, "batch_id": value["batch_id"],
                                    "reference_kind": value.get("reference_kind", "transcript"),
                                    "comparison_input_sha256": value["comparison_input_sha256"],
                                    "review_status": value.get("review_status"),
                                    "prepared_cases": len(value["cases"]), "preparation_errors": len(value["errors"])})
                elif name == "batch_status.json":
                    prepared = {key: value[key] for key in ("recording_count", "encounter_count", "processed", "ready")}
                    statuses = Counter(case["status"] for case in value["cases"])
                    rejections = Counter()
                    for case in value["cases"]:
                        rejections.update(case.get("rejected_model_candidate_reasons", {}))
                    preparation.append({"path": relative, "sha256": digest, **prepared,
                                        "case_statuses": dict(statuses), "candidate_rejections": dict(rejections)})
                else:
                    report_by_hash.setdefault(digest, []).append(relative)
                    reports.append((path, relative, value, digest))
            except AUDIT_ERRORS:
                issues.append({"path": relative, "status": "unreadable_or_invalid"})
    results = []
    for path, relative, report, digest in reports:
        schema = report.get("schema")
        result = {"path": relative, "sha256": digest, "schema": schema}
        if schema == REPORT_SCHEMA:
            lineage = report.get("rescore")
            result["kind"] = "rescore" if lineage is not None else "dialogue_run"
            try:
                own_plan = path.with_name("run_plan.json")
                if lineage is not None:
                    origin = plan_by_hash.get(lineage.get("source_run_plan_sha256"))
                    plan = origin[1] if origin else None
                    result["lineage"] = {
                        **{key: lineage[key] for key in ("source_report_sha256", "source_run_plan_sha256",
                                                        "scoring_code_sha256", "reference_review") if key in lineage},
                        "source_reports": report_by_hash.get(lineage.get("source_report_sha256"), []),
                        "source_run_plan": origin[0] if origin else None,
                    }
                else:
                    plan, plan_hash = read_frozen(own_plan) if own_plan.is_file() else (None, None)
                    result["run_plan_sha256"] = plan_hash
                result.update(audit_dialogue_report(path, report, plan, focus))
                packet_hash = result.get("setup", {}).get("input_sha256", {}).get("case_packet.json")
                result["case_packet_paths"] = [packet["path"] for packet in packets if packet["sha256"] == packet_hash]
            except AUDIT_ERRORS:
                result["reproduction"] = "invalid_report_or_plan"
        elif schema == "sop-evaluation-report/v1":
            result.update(kind="synthetic_rule_replay", input_sha256=report.get("input_sha256", {}),
                          arms=list(report.get("arms", {})))
        else:
            result["kind"] = "unrecognized_schema"
        if len(report_by_hash[digest]) > 1:
            result["identical_report_paths"] = [name for name in report_by_hash[digest] if name != relative]
        results.append(result)
    return {"status": "computed" if results or packets or preparation else "no_artifacts",
            "reports": results, "case_packets": packets, "preparation": preparation, "issues": issues}


def write_audit(args: argparse.Namespace) -> None:
    project_root = args.project_root.resolve()
    sessions = args.evaluation_root or project_root / "data/processed/interviews/sop_evaluation"
    comparison = args.comparison_dir or project_root / DEFAULT_COMPARISON.relative_to(ROOT)
    corpus = [audit_corpus(project_root, batch) for batch in args.batch_id]
    frozen = audit_comparison(comparison)
    experiments = audit_experiments(sessions, frozenset(args.case_id or ()))
    git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, capture_output=True)
    tree = subprocess.run(["git", "status", "--porcelain"], cwd=ROOT, text=True, capture_output=True)
    data_git = subprocess.run(["git", "rev-parse", "HEAD"], cwd=project_root, text=True, capture_output=True)
    inventory = {
        "audit_schema": "wound-sop-research-audit/v1",
        "git_commit": git.stdout.strip() if git.returncode == 0 else None,
        "git_dirty": bool(tree.stdout.strip()) if tree.returncode == 0 else None,
        "source_project_git_commit": data_git.stdout.strip() if data_git.returncode == 0 else None,
        "audit_code_sha256": digest_file(Path(__file__)),
        "frozen_comparison": frozen,
        "corpus_batches": [{"batch_id": item["batch_id"], "status": item["status"]} for item in corpus],
        "experiment_status": experiments["status"],
    }
    lines = ["# 伤口问诊 SOP 研究审计", "",
             f"审计代码版本为 `{inventory['git_commit'] or '未获取'}`，"
             f"数据目录所在项目版本为 `{inventory['source_project_git_commit'] or '未获取'}`。",
             "冻结 SOP 状态为 " + frozen["status"] + "。", "",
             "审计仅读取指定磁盘范围。缺少服务端源文件时，相应指标仍待核实。复评报告与原问诊运行使用哈希关联。", "",
             "## 语料清单", ""]
    for batch in corpus:
        if "recordings" in batch:
            counts = batch["counts"]
            lines.append(f"- {batch['batch_id']} · 清单 {batch['recordings']} 份 · "
                         f"读到 {counts['deidentified_files']} 份脱敏转写、{counts['encounters']} 个问诊段、"
                         f"{counts['candidate_annotations']} 条候选标注 · {batch['status']}")
            for code, count in batch["file_issues"].items():
                lines.append(f"  - {code} · {count} 份")
        else:
            lines.append(f"- {batch['batch_id']} · {batch['status']}")
    if experiments["preparation"]:
        lines.extend(["", "## 模拟病例准备", ""])
        for item in experiments["preparation"]:
            lines.append(f"- `{item['path']}` · 处理 {item['processed']}/{item['encounter_count']} 个问诊段 · "
                         f"{item['ready']} 例达到病例包要求")
    lines.extend(["", "## 实验与复评", ""])
    for item in experiments["reports"]:
        lines.append(f"- `{item['path']}` · {item['kind']} · {item.get('reproduction', '已登记')}")
        if item.get("contrasts_differing_from_report"):
            lines.append("  - 重算与原报告不一致的对比 · " + "、".join(item["contrasts_differing_from_report"]))
        if item.get("arms_differing_from_report"):
            lines.append("  - 重算与原报告不一致的组别 · " + "、".join(item["arms_differing_from_report"]))
        for label, measures in item.get("paired", {}).items():
            counts = measures["record_rate"]
            diff = counts["difference_pp"]
            value = "缺失" if diff is None else f"{diff:+.2f} 个百分点"
            lines.append(f"  - {label} · 终稿覆盖差 {value} · {counts['paired_runs']}/{counts['planned_pairs']} 对")
        facts = item.get("fact_pair_audit", {})
        if facts.get("verified_case_repeat_pairs"):
            capture = facts["capture"]
            lines.append(f"  - 逐事实核验 · {facts['verified_case_repeat_pairs']} 个病例轮次配对 · "
                         f"{sum(capture.values())} 条事实 · 双方正确 {capture['both_correct']} · "
                         f"仅 {facts['left']} 正确 {capture['left_only_correct']} · "
                         f"仅 {facts['right']} 正确 {capture['right_only_correct']} · 双方未判为正确 {capture['neither_correct']}")
        for code, count in facts.get("issues", {}).items():
            lines.append(f"  - 未通过逐事实核验 · {code} · {count} 个病例轮次配对")
        for case in facts.get("selected_cases", []):
            left, right = facts["left"], facts["right"]
            lines.append(f"  - {case['case_id']} · 第 {case['repeat']} 轮 · {case['left_status']} / {case['right_status']} · {case['fact_status']}")
            for fact in case.get("facts", []):
                a, b = fact[left], fact[right]
                lines.append(f"    - {fact['number']} {fact['field']} · "
                             f"{left} {a['capture']}/{a['record']} · {right} {b['capture']}/{b['record']}")
    if not experiments["reports"]:
        lines.append("指定范围内未找到评估报告。")
    if args.case_id:
        found = {case["case_id"] for report in experiments["reports"]
                 for case in report.get("fact_pair_audit", {}).get("selected_cases", [])}
        lines.extend(["", "病例明细中每组两项依次为对话采集和终稿记录的自动判定。"])
        if missing := set(args.case_id) - found:
            lines.append("指定范围内未定位到病例 · " + "、".join(sorted(missing)))
    lines.extend(["", "录音、问诊、病例、事实和场次按各自单位统计。缺失评分保留为空。"
                  "事实配对须通过两组参照一致性和逐场记录校验，原始引用与患者身份不导出。", ""])
    args.out.mkdir(mode=0o700, parents=True, exist_ok=False)
    for filename, payload in (("research_inventory.json", inventory), ("data_quality_report.json", {"batches": corpus}),
                              ("experiment_lineage.json", experiments)):
        secure_write(args.out / filename, json.dumps(payload, ensure_ascii=False, indent=2) + "\n")
    secure_write(args.out / "research_audit.md", "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--batch-id", action="append", help="可重复指定开发批次和验证批次。")
    parser.add_argument("--comparison-dir", type=Path)
    parser.add_argument("--evaluation-root", type=Path)
    parser.add_argument("--case-id", action="append", help="可重复。为指定的病例编号列出逐事实自动评分状态。")
    parser.add_argument("--out", type=Path, required=True, help="新的审计输出目录。")
    args = parser.parse_args()
    if any(not re.fullmatch(r"(?:demo_\d{3}_e\d{3}|SP\d{2,4})", case_id) for case_id in args.case_id or ()):
        parser.error("--case-id 须为项目脱敏病例编号，例如 demo_003_e001 或 SP02。")
    if not args.batch_id:
        args.batch_id = ["demo_2026_11_17_all", "20261210"]
    try:
        write_audit(args)
    except AUDIT_ERRORS as exc:
        parser.exit(1, f"审计失败 · {exc}\n")
    print(args.out / "research_audit.md")


if __name__ == "__main__":
    main()
