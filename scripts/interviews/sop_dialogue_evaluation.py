#!/usr/bin/env python3
"""Evaluate one doctor model across controlled interview SOP conditions."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import PipelineError, batch_root, local_chat, secure_write
from scripts.interviews.sop_dialogue_analysis import DIAGNOSTIC_COLUMNS, compare_arms, write_run_metrics_csv
from scripts.interviews.sop_dialogue_cases import compile_case, load_approved_encounters
from scripts.interviews.sop_dialogue_reference import (
    apply_reference_review,
    complete_reference_review,
    export_reference_review,
)
from scripts.interviews.sop_dialogue_runtime import (
    InvalidModelOutput,
    prepare_recovery_handoff,
    recover_doctor_record,
    run_dialogue,
)
from scripts.interviews.sop_dialogue_scoring import score_dialogue
from scripts.interviews.sop_dialogue_standardized import prepare_standardized_packet
from scripts.interviews.sop_evaluation import DEFAULT_CASES, DEFAULT_COMPARISON, load_comparison, read_frozen
from src.perception.segmentation.interview_simulation_state import session_write_lock


CASE_SCHEMA = "sop-transcript-dialogue-cases/v1"
REPORT_SCHEMA = "sop-transcript-dialogue-report/v1"
ARM_LABELS = {"without_sop": "无 SOP", "with_sop": "有 SOP", "fixed_checklist": "固定清单",
              "qwen": "Qwen SOP", "codex": "Codex SOP", "qwen_without_conditions": "Qwen SOP 去条件提示",
              "codex_without_conditions": "Codex SOP 去条件提示"}
DEFAULT_URL = "http://127.0.0.1:8001/v1"
CODE_FILES = ("sop_dialogue_evaluation.py", "sop_dialogue_analysis.py", "sop_dialogue_cases.py",
              "sop_dialogue_reference.py", "sop_dialogue_runtime.py", "sop_dialogue_scoring.py",
              "sop_dialogue_standardized.py", "sop_evaluation_runtime.py", "offline_sop_pipeline.py")


def save_json(path: Path, value: dict) -> None:
    secure_write(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def prepare_packet(encounters: list[dict], source: dict, batch_id: str, input_hash: str, chat) -> dict:
    cases = []
    errors = []
    for index, encounter in enumerate(encounters, start=1):
        try:
            case = compile_case(encounter, source, chat)
            if not any(fact["scorable"] for fact in case["facts"]):
                raise ValueError("参考病例没有可评分的原录音事实。")
            cases.append(case)
        except (PipelineError, ValueError, TypeError, KeyError) as exc:
            errors.append({"case_id": encounter["case_id"], "error": str(exc)})
        print(f"参考病例 {index}/{len(encounters)} · 已冻结 {len(cases)} 个 · 失败 {len(errors)} 个", flush=True)
    return {
        "schema": CASE_SCHEMA, "batch_id": batch_id, "comparison_input_sha256": input_hash,
        "reference_kind": "transcript",
        "generation_batch": source.get("source", {}).get("batch_id"), "review_status": "model_extracted_pending_review",
        "cases": cases, "errors": errors,
    }


def summarize(rows: list[dict]) -> dict:
    attempted = [row for row in rows if row["status"] != "planned"]
    scored = [row for row in attempted if row.get("measures") is not None]
    capture = [row["measures"]["capture_rate"] for row in scored if row["measures"]["capture_rate"] is not None]
    record = [row["measures"]["record_rate"] for row in scored if row["measures"]["record_rate"] is not None]
    return {
        "planned": len(rows), "attempts": len(attempted),
        "dialogues_completed": sum(row["status"] == "completed" for row in attempted),
        "natural_finishes": sum(row.get("stop_reason") == "doctor_finished" for row in attempted),
        "budget_finishes": sum(row.get("stop_reason") == "budget_forced_close" for row in attempted),
        "repeat_guard_finishes": sum(row.get("stop_reason") == "repeat_guard_close" for row in attempted),
        "completed_and_scored": sum(row["status"] == "completed" and row["measures"]["capture_rate"] is not None
                                    for row in scored),
        "scored": len(capture), "capture_rate": mean(capture) if capture else None,
        "record_rate": mean(record) if record else None,
        "patient_unsupported": sum(row["measures"]["patient_unsupported"] for row in scored),
        "summary_unsupported": sum(row["measures"]["summary_unsupported"] for row in scored),
        "patient_deviation_runs": sum(row["measures"]["patient_unsupported"] > 0 for row in scored),
        "chart_supported_record": sum(row["measures"].get("chart_supported_record", 0) for row in scored),
        "scoring_failures": sum(row["scoring_failure"] for row in attempted),
        **{column: sum(row.get(column, 0) for row in attempted) for column in DIAGNOSTIC_COLUMNS},
        "median_questions": median(row["questions"] for row in attempted) if attempted else None,
    }


def study_arms(drafts: dict, sop: str, suite: str) -> tuple[dict, dict]:
    if suite == "pair":
        return {"without_sop": None, "with_sop": drafts[sop]}, {"sop": ("with_sop", "without_sop")}
    if sop not in {"qwen", "codex"}:
        raise ValueError("论文测评须指定 qwen 或 codex 作为条件消融的草案。")
    target = drafts[sop]
    ablation = {**target, "steps": [{name: value for name, value in step.items() if name != "when"}
                                    for step in target["steps"]]}
    without_conditions = f"{sop}_without_conditions"
    arms = {"without_sop": None, "fixed_checklist": drafts["fixed_checklist"],
            "qwen": drafts["qwen"], "codex": drafts["codex"], without_conditions: ablation}
    return arms, {
        "sop": (sop, "without_sop"), "checklist": ("fixed_checklist", "without_sop"),
        "sop_over_checklist": (sop, "fixed_checklist"), "draft": ("codex", "qwen"),
        "conditions": (sop, without_conditions),
    }


def public_report(rows: list[dict], setup: dict, arms: dict, contrasts: dict, groups: dict, *, final: bool) -> dict:
    differences = compare_arms(rows, contrasts, groups, bootstrap_samples=2000 if final else 0,
                               seed=setup.get("order_seed", 20261213))
    return {
        "schema": REPORT_SCHEMA, "setup": setup,
        "arms": {arm: summarize([row for row in rows if row["arm"] == arm]) for arm in arms},
        "paired": differences["sop"],
        "contrasts": {label: {"left": left, "right": right, **differences[label]}
                      for label, (left, right) in contrasts.items()},
        "phase": "finished" if final else "running",
        "runs": rows,
    }


def rate(value: float | None) -> str:
    return "—" if value is None else f"{value:.1%}"


def save_report(output: Path, report: dict) -> None:
    save_json(output / "report.json", report)
    write_run_metrics_csv(output / "run_metrics.csv", report["runs"])
    setup = report["setup"]
    overlap = setup["source_independence"]
    note = {
        "same_generation_batch": "病例来自生成该 SOP 的同一批次，只用于开发测评。",
        "standardized_fixture": "标准化模拟病例使用预设答案和适用字段，结果适用于这批病例。",
    }.get(overlap, "批次标识不同或来源未确认，论文评估仍需核实患者和来源录音与 SOP 开发材料的独立性。")
    rescore = report.get("rescore", {})
    reviewed_reference = rescore.get("reference_review")
    reference_note = ("本次评分的核心事实取自项目提供的审核表，自动评分仍需独立复核。"
                      if reviewed_reference or setup.get("reference_review_status") == "review_decisions_supplied"
                      else "病例参照和自动评分均待医护复核。")
    if setup.get("speaker_role_status") == "model_inferred_unreviewed":
        reference_note += " 说话人角色由模型推断，结果仅用于工程试跑。"
    denominator = ("覆盖率分母为适用且可获取的标准化病例核心事实。" if overlap == "standardized_fixture"
                   else "覆盖率分母为录音中可核实且纳入评分的事实。录音未涉及的事项不参加评分。")
    state = "全部场次已记录" if report["phase"] == "finished" else "试验进行中或尚有场次未运行"
    lines = ["# 双模型问诊对照评估", "", state, note, reference_note,
             denominator + " 对话采集、医生最终记录和患者模拟偏差分别记录。", "",
             "| 条件 | 计划 | 已尝试 | 自然收尾 | 到限收尾 | 循环收尾 | 可评分 | 完成且可评分 | 对话覆盖 | 记录覆盖 | 提问中位数 | 患者偏离场次 | 总结无据陈述 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    if rescore:
        rescore_notes = [f"已保存对话复评 · 尝试 {rescore['attempted']} 场 · 产生覆盖率 {rescore['scored']} 场。"]
        if rescore.get("repair_dialogue_evidence"):
            rescore_notes.append(f"已启用对话引文单项复评 · 通过校验 {rescore['repaired_dialogue_ratings']} 项。")
        if reviewed_reference:
            rescore_notes.append("医生和患者话轮来自原病例包运行。"
                                 f"无核心事实的病例数为 {reviewed_reference['cases_without_core']}。")
        lines[3:3] = rescore_notes
    for arm, metrics in report["arms"].items():
        questions = "—" if metrics["median_questions"] is None else str(metrics["median_questions"])
        lines.append(f"| {ARM_LABELS[arm]} | {metrics['planned']} | {metrics['attempts']} | "
                     f"{metrics['natural_finishes']} | {metrics['budget_finishes']} | "
                     f"{metrics['repeat_guard_finishes']} | {metrics['scored']} | "
                     f"{metrics['completed_and_scored']} | "
                     f"{rate(metrics['capture_rate'])} | {rate(metrics['record_rate'])} | "
                     f"{questions} | {metrics['patient_deviation_runs']} | {metrics['summary_unsupported']} |")
    lines.extend(["", "## 同病例配对差", "",
                  "差值为左组减右组。同病例重复运行先取均值，95% 区间按原录音或标准病例族重采样。", ""])
    for comparison in report["contrasts"].values():
        left, right = ARM_LABELS[comparison["left"]], ARM_LABELS[comparison["right"]]
        for measure, label in (("capture_rate", "对话覆盖"), ("record_rate", "记录覆盖")):
            result = comparison[measure]
            delta = result["difference_pp"]
            value = f"{delta:+.1f} 个百分点" if delta is not None else "暂无可评分配对"
            interval = result["ci95_pp"]
            ci = f"，95% 区间 {interval[0]:+.1f} 至 {interval[1]:+.1f}" if interval else ""
            bounds = result["bounded_difference_pp"]
            missing = f"，缺失敏感性范围 {bounds[0]:+.1f} 至 {bounds[1]:+.1f}" if bounds else ""
            lines.append(f"- {left} 对 {right} · {label} · {value}{ci} · "
                         f"{result['paired_runs']}/{result['planned_pairs']} 对，{result['group_count']} 个病例组{missing}。")
    lines.extend(["", "`run_metrics.csv` 提供逐场结果，`report.json` 保留运行配置和完整统计口径。"
                  "`review/` 含对话和评分证据，供本机复核。", ""])
    secure_write(output / "report.md", "\n".join(lines))


def assess_dialogue(case: dict, dialogue: dict, judge_chat, *, repair_dialogue_evidence: bool = False) -> tuple:
    scoring, error, retries = None, None, 0
    if dialogue["turns"]:
        try:
            scoring = score_dialogue(case, dialogue, judge_chat, repair_dialogue_evidence=repair_dialogue_evidence)
            retries = scoring.get("judge_validation_retries", 0)
        except (PipelineError, ValueError, TypeError, KeyError) as exc:
            error = str(exc)
            retries = getattr(exc, "validation_retries", 0)
    measures = None if scoring is None else {
        **{name: scoring[name] for name in ("eligible", "capture_rate", "record_rate", "correct_capture",
                                           "partial_capture", "correct_record")},
        "chart_supported_record": scoring.get("chart_supported_record", 0),
        "patient_unsupported": len(scoring["patient_unsupported_claims"]),
        "summary_unsupported": len(scoring["summary_unsupported_claims"]),
    }
    return scoring, error, {"measures": measures, "scoring_failure": error is not None,
                            "judge_validation_retries": retries,
                            "judge_record_repairs": (scoring or {}).get("judge_record_repairs", 0),
                            "judge_shared_evidence_warnings": sum(
                                warning["kind"] in {"shared_dialogue_evidence", "shared_record_evidence"}
                                for warning in (scoring or {}).get("scoring_warnings", [])
                            )}


def run_experiment(cases: list[dict], source: dict, arms: dict, contrasts: dict, chats: dict, output: Path,
                   setup: dict, *, resume: bool = False, preflight=None) -> dict:
    labels = {entry["id"]: entry["label"] for entry in source["fields"]}
    groups = {index: case.get("group_id") or case.get("demo_id") or case["case_id"]
              for index, case in enumerate(cases, start=1)}
    order = list(arms)
    random.Random(setup.get("order_seed", 20261213)).shuffle(order)
    rows = []
    for number in range(1, len(cases) + 1):
        for repeat in range(1, setup["repeats"] + 1):
            offset = (number + repeat - 2) % len(order)
            rows.extend({"case": number, "repeat": repeat, "arm": arm, "status": "planned", "measures": None}
                        for arm in order[offset:] + order[:offset])

    plan = {"setup": setup, "arm_order": order, "contrasts": {key: list(pair) for key, pair in contrasts.items()},
            "cases": [{"id": case["case_id"], "revision": case["source_revision"], "group": groups[index]}
                      for index, case in enumerate(cases, start=1)]}
    plan_path = output / "run_plan.json"
    opening_responses = {}
    with session_write_lock(plan_path):
        if resume:
            saved, _ = read_frozen(plan_path)
            if saved != plan:
                raise ValueError("续跑须使用原来的代码、病例、模型和试验参数。")
        elif plan_path.exists():
            raise ValueError("输出目录已有试验计划，请使用新目录或 --resume。")
        else:
            save_json(plan_path, plan)

        for index, row in enumerate(rows):
            private = output / "review" / f"{row['case']:04d}-{row['repeat']:02d}-{row['arm']}.json"
            if private.exists():
                checkpoint, _ = read_frozen(private)
                saved_row = checkpoint["metrics"]
                if any(saved_row[key] != row[key] for key in ("case", "repeat", "arm")):
                    raise ValueError("已保存场次与试验计划不符。")
                rows[index] = saved_row
                turns = checkpoint["dialogue"]["turns"]
                if turns and turns[0]["action"] == "opening":
                    opening_responses.setdefault((row["case"], row["repeat"]),
                                                 {key: turns[0][key] for key in ("text", "disclosures")})

        save_report(output, public_report(rows, setup, arms, contrasts, groups, final=False))
        if preflight is not None and any(row["status"] == "planned" for row in rows):
            preflight()
        for index, row in enumerate(rows):
            if row["status"] == "planned":
                case_number, repeat, arm = row["case"], row["repeat"], row["arm"]
                case = cases[case_number - 1]
                started = monotonic()
                dialogue = run_dialogue(case, labels, arms[arm], chats["doctor"], chats["patient"],
                                        max_doctor_turns=setup["max_turns"],
                                        opening_response=opening_responses.get((case_number, repeat)))
                turns = dialogue["turns"]
                if turns and turns[0]["action"] == "opening":
                    opening_responses.setdefault((case_number, repeat),
                                                 {key: turns[0][key] for key in ("text", "disclosures")})
                scoring, scoring_error, assessment = assess_dialogue(case, dialogue, chats["judge"])
                actor_codes = Counter(flag["code"] for flag in dialogue["actor_flags"])
                doctor_flags = dialogue.get("doctor_flags", [])
                doctor_retries = [flag for flag in doctor_flags if flag["code"] == "doctor_response_retried"]
                row = {
                    "case": case_number, "repeat": repeat, "arm": arm, "status": dialogue["status"],
                    "stop_reason": dialogue["stop_reason"], "failure_stage": dialogue["failure_stage"],
                    "patient_validation_retries": actor_codes["patient_response_retried"],
                    "patient_disclosures_discarded": actor_codes["patient_disclosure_discarded"],
                    "patient_repeat_retries": actor_codes["patient_repeat_retried"],
                    "patient_repeat_persisted": actor_codes["patient_repeat_persisted"],
                    "doctor_validation_retries": len(doctor_retries),
                    "doctor_finish_question_retries": sum(flag["reason"] == "doctor_finish_contains_question"
                                                          for flag in doctor_retries),
                    "doctor_repeat_question_retries": sum(flag["reason"] == "doctor_repeated_question"
                                                          for flag in doctor_retries),
                    "doctor_repeat_replan_questions": sum(flag["code"] == "doctor_repeat_replanned"
                                                           for flag in doctor_flags),
                    "doctor_repeat_close_attempts": sum(flag["code"] == "doctor_repeat_close_requested"
                                                         for flag in doctor_flags),
                    "doctor_record_flags_count": len(dialogue.get("doctor_record_flags", [])),
                    **assessment,
                    "questions": dialogue["doctor_questions"],
                    "run_seconds": round(monotonic() - started, 3),
                }
                suffix = f"{case_number:04d}-{repeat:02d}-{arm}.json"
                save_json(output / "review" / suffix, {
                    "case_id": case["case_id"], "source_revision": case["source_revision"],
                    "arm": arm, "repeat": repeat, "reference_facts": case["facts"], "field_labels": labels,
                    "dialogue": dialogue,
                    "scoring": scoring, "scoring_error": scoring_error, "metrics": row,
                })
                rows[index] = row
                save_report(output, public_report(rows, setup, arms, contrasts, groups, final=False))
                print(f"病例 {case_number}/{len(cases)} · 第 {repeat} 轮 · {arm} · {row['status']}", flush=True)
        report = public_report(rows, setup, arms, contrasts, groups, final=True)
        save_report(output, report)
        return report


def rescore_saved_dialogues(source: Path, output: Path, judge_chat, *, all_dialogues: bool = False,
                            reference_review: Path | None = None, repair_dialogue_evidence: bool = False) -> dict:
    """Reassess saved dialogues as a separate report."""
    if reference_review is not None and not all_dialogues:
        raise ValueError("使用复核后的核心事实须加 --all，统一复评各组。")
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError("复评须使用原结果目录以外的新目录。")
    original, report_digest = read_frozen(source / "report.json")
    plan, plan_digest = read_frozen(source / "run_plan.json")
    setup = original["setup"]
    if original["schema"] != REPORT_SCHEMA or original["phase"] != "finished" or setup != plan["setup"]:
        raise ValueError("复评需要已结束且与试验计划一致的原报告。")
    arms = original["arms"]
    if not set(arms) <= ARM_LABELS.keys() or set(arms) != set(plan["arm_order"]):
        raise ValueError("报告组别与试验计划不符。")
    cases = {number: case for number, case in enumerate(plan["cases"], 1)}
    pending = {(case, repeat, arm) for case in cases for repeat in range(1, setup["repeats"] + 1)
               for arm in arms}
    checkpoints = {}
    checkpoint_hashes = {}
    reference_cases = {}
    for row in original["runs"]:
        case_number, repeat, arm = row["case"], row["repeat"], row["arm"]
        key = case_number, repeat, arm
        if key not in pending or row["status"] == "planned":
            raise ValueError("报告场次缺失、重复或与试验计划不符。")
        pending.remove(key)
        name = f"{case_number:04d}-{repeat:02d}-{arm}.json"
        review, checkpoint_hashes[name] = read_frozen(source / "review" / name)
        case = cases[case_number]
        if (review["metrics"] != row or review["arm"] != arm or review["case_id"] != case["id"]
                or review["source_revision"] != case["revision"] or review["dialogue"]["case_id"] != case["id"]):
            raise ValueError(f"场次记录与报告不符 · {name}")
        if reference_review is not None:
            stored_facts = review["reference_facts"]
            reference = reference_cases.setdefault(case["id"], {
                "case_id": case["id"], "source_revision": case["revision"], "facts": stored_facts,
            })
            if reference["facts"] != stored_facts:
                raise ValueError(f"同一病例各场的原参考事实不一致 · {name}")
        checkpoints[name] = review
    if pending:
        raise ValueError("报告缺少试验计划中的场次。")

    reviewed_by_case = {}
    if reference_review is not None:
        review_digest = hashlib.sha256(reference_review.read_bytes()).hexdigest()
        reviewed = apply_reference_review(reference_review, list(reference_cases.values()))
        if review_digest != hashlib.sha256(reference_review.read_bytes()).hexdigest():
            raise ValueError("参考事实审核表在载入期间发生改动。")
        reviewed_by_case = {case["case_id"]: case for case in reviewed}

    with session_write_lock(output):
        if output.exists():
            raise FileExistsError(f"复评目录已存在 · {output}")
        attempted = rescored = recovered = 0
        repaired_dialogue_ratings = 0
        with TemporaryDirectory(prefix=".rescore-", dir=output.parent) as scratch:
            staging = Path(scratch)
            for name, review in checkpoints.items():
                row = review["metrics"]
                missing = row["measures"] is None
                if reviewed_by_case:
                    reviewed_case = reviewed_by_case[review["case_id"]]
                    review["reference_facts"] = reviewed_case["facts"]
                    review["reference_review"] = reviewed_case["reference_review"]
                if (all_dialogues or (row["scoring_failure"] and missing)) and review["dialogue"]["turns"]:
                    attempted += 1
                    score, error, assessment = assess_dialogue(
                        {"facts": review["reference_facts"]}, review["dialogue"], judge_chat,
                        repair_dialogue_evidence=repair_dialogue_evidence,
                    )
                    review["original_scoring_error"] = review["scoring_error"]
                    review.update(scoring=score, scoring_error=error)
                    row.update(assessment)
                    measures = row["measures"] or {}
                    scored = measures.get("capture_rate") is not None
                    rescored += scored
                    recovered += missing and scored
                    repaired_dialogue_ratings += (score or {}).get("judge_dialogue_repairs", 0)
                    outcome = "已复评" if error is None else f"评分仍失败 · {error}"
                    print(f"{review['arm']} · {outcome}", flush=True)
                save_json(staging / "review" / name, review)
            contrasts = {key: tuple(pair) for key, pair in plan["contrasts"].items()}
            groups = {number: case["group"] for number, case in cases.items()}
            report = public_report([review["metrics"] for review in checkpoints.values()],
                                   setup, arms, contrasts, groups, final=True)
            report["rescore"] = {
                "scope": "all" if all_dialogues else "failed", "attempted": attempted, "scored": rescored,
                "recovered": recovered, "source_report_sha256": report_digest,
                "source_run_plan_sha256": plan_digest, "source_checkpoint_sha256": checkpoint_hashes,
                "scoring_code_sha256": hashlib.sha256(Path(__file__).with_name("sop_dialogue_scoring.py").read_bytes()).hexdigest(),
                "model_client_sha256": hashlib.sha256(Path(__file__).with_name("offline_sop_pipeline.py").read_bytes()).hexdigest(),
                "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            }
            if repair_dialogue_evidence:
                report["rescore"].update(repair_dialogue_evidence=True, repaired_dialogue_ratings=repaired_dialogue_ratings)
            if reference_review is not None:
                report["rescore"]["reference_review"] = {
                    "sha256": review_digest,
                    "cases_without_core": sum(not any(fact["scorable"] for fact in case["facts"])
                                              for case in reviewed_by_case.values()),
                }
            save_report(staging, report)
            staging.rename(output)
    return report


def run_paired(cases: list[dict], source: dict, draft: dict, chats: dict, output: Path, setup: dict) -> dict:
    arms, contrasts = study_arms({"qwen": draft}, "qwen", "pair")
    return run_experiment(cases, source, arms, contrasts, chats, output, setup)


def load_saved_dialogue_run(source: Path, case_id: str, arm: str, repeat: int) -> tuple[dict, dict, dict]:
    """Load one checkpoint and verify its match with the original run."""
    report, report_digest = read_frozen(source / "report.json")
    plan, plan_digest = read_frozen(source / "run_plan.json")
    setup = report["setup"]
    if report["schema"] != REPORT_SCHEMA or report["phase"] != "finished" or setup != plan["setup"]:
        raise ValueError("需要已结束且与试验计划一致的原报告。")
    cases = [(number, case) for number, case in enumerate(plan["cases"], 1) if case["id"] == case_id]
    if len(cases) != 1 or arm not in plan["arm_order"] or not 1 <= repeat <= setup["repeats"]:
        raise ValueError("指定病例、组别或轮次与原计划不符。")
    number, case = cases[0]
    checkpoint, digest = read_frozen(source / "review" / f"{number:04d}-{repeat:02d}-{arm}.json")
    dialogue = checkpoint["dialogue"]
    rows = [row for row in report["runs"] if (row["case"], row["repeat"], row["arm"]) == (number, repeat, arm)]
    if (rows != [checkpoint["metrics"]] or checkpoint["arm"] != arm or checkpoint["repeat"] != repeat
            or checkpoint["case_id"] != case_id or checkpoint["source_revision"] != case["revision"]
            or dialogue["case_id"] != case_id
            or any(dialogue[key] != rows[0][key] for key in ("status", "stop_reason", "failure_stage"))):
        raise ValueError("场次检查点与报告不一致。")
    hashes = {"source_report_sha256": report_digest, "source_run_plan_sha256": plan_digest,
              "source_checkpoint_sha256": digest}
    return checkpoint, setup, hashes


def recover_saved_closing(source: Path, output: Path, case_id: str, arm: str, repeat: int, base_url: str, *,
                          from_recovery: Path | None = None) -> dict:
    """Diagnose one failed close without changing the historical run or its scores."""
    source, output = source.resolve(), output.resolve()
    if source == output or source in output.parents:
        raise ValueError("收尾恢复须写入原结果目录以外的新文件。")
    checkpoint, setup, hashes = load_saved_dialogue_run(source, case_id, arm, repeat)
    if from_recovery is None and setup["endpoint_sha256"]["doctor"] != hashlib.sha256(base_url.encode()).hexdigest():
        raise ValueError("收尾恢复须使用原医生模型地址，请用 --llm-base-url 指定。")
    dialogue = checkpoint["dialogue"]
    if (dialogue["status"] != "failed" or dialogue["stop_reason"] != "doctor_finish_contains_question"
            or dialogue["failure_stage"] != "doctor" or dialogue["doctor_record"] is not None
            or not dialogue["turns"] or dialogue["turns"][-1]["role"] != "patient"):
        raise ValueError("该场次没有可恢复的含问句收尾失败。")

    model = setup["doctor_model"]
    result = {
        "schema": "sop-closing-recovery/v1", "case_id": case_id, "arm": arm, "repeat": repeat,
        **hashes, "doctor_model": model,
        "recovery_code_sha256": {
            name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
            for name in ("sop_dialogue_evaluation.py", "sop_dialogue_runtime.py", "offline_sop_pipeline.py")
        },
        "original": {key: checkpoint["metrics"][key] for key in ("status", "stop_reason", "questions")},
    }

    def doctor_chat(messages: list[dict[str, str]]) -> object:
        return local_chat(base_url, model, messages, setup["request_timeout_seconds"], setup["max_tokens"]["doctor"])

    with session_write_lock(output):
        if output.exists():
            raise FileExistsError(f"恢复文件已存在 · {output}")
        if from_recovery is not None:
            saved, recovery_digest = read_frozen(from_recovery)
            keys = ("schema", "case_id", "arm", "repeat", "source_report_sha256", "source_run_plan_sha256",
                    "source_checkpoint_sha256")
            if any(saved.get(key) != result[key] for key in keys) or saved["recovery"]["status"] != "record_validated":
                raise ValueError("恢复记录与原场次或输入校验值不一致。")
            record, flags, moved = prepare_recovery_handoff(
                saved["recovery"]["doctor_record"], dialogue, checkpoint["field_labels"],
            )
            result.update(source_recovery_sha256=recovery_digest, unresolved_entries_moved=moved)
            result["recovery"] = {"status": "record_validated", "doctor_record": record, "record_flags": flags}
        else:
            try:
                record, flags = recover_doctor_record(dialogue, checkpoint["field_labels"], doctor_chat)
            except (InvalidModelOutput, PipelineError, OSError) as exc:
                reason = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
                result["recovery"] = {"status": "failed", "reason": reason}
            else:
                result["recovery"] = {"status": "record_validated", "doctor_record": record, "record_flags": flags}
        save_json(output, result)
    return result


def add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--case-id", action="append", help="可重复。使用问诊编号以限定到单次问诊。")
    parser.add_argument("--limit", type=int, help="只取前 N 个已选病例，用于工程试跑。")
    parser.add_argument("--llm-base-url", default=os.environ.get("WOUNDCARE_LLM_BASE_URL") or DEFAULT_URL)
    parser.add_argument("--timeout", type=int, default=90)
    parser.add_argument("--out", required=True, type=Path, help="新的输出目录。")


def _select_cases(cases: list[dict], case_ids: list[str] | None) -> list[dict]:
    if not case_ids:
        return cases
    requested = set(case_ids)
    invalid = requested - {case["case_id"] for case in cases}
    if invalid:
        raise ValueError(f"病例包缺少 {len(invalid)} 个指定病例。")
    return [case for case in cases if case["case_id"] in requested]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    prepare = subparsers.add_parser("prepare", help="从已审核脱敏稿冻结参考病例。")
    add_common(prepare)
    prepare.add_argument("--batch-id", default="demo_2026_11_17_all")
    prepare.add_argument("--project-root", type=Path, default=ROOT)
    prepare.add_argument("--extractor-model", default="qwen-vl-wound")
    standardized = subparsers.add_parser("prepare-standardized", help="冻结预设标准化患者病例，无需调用模型。")
    standardized.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
    standardized.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    standardized.add_argument("--out", type=Path, required=True)
    run = subparsers.add_parser("run", help="运行同一医生模型的问诊对照。")
    add_common(run)
    run.add_argument("--case-packet", type=Path, required=True)
    run.add_argument("--reference-review", type=Path, help="已填写的事实复核表，用于冻结核心评分事实。")
    run.add_argument("--doctor-model", default="qwen-vl-wound")
    run.add_argument("--patient-model", required=True)
    run.add_argument("--judge-model", required=True)
    run.add_argument("--patient-llm-base-url", help="患者模型所在的本机服务，默认同医生模型。")
    run.add_argument("--judge-llm-base-url", help="评分模型所在的本机服务，默认同医生模型。")
    run.add_argument("--sop", choices=("qwen", "codex", "fixed_checklist"), default="qwen")
    run.add_argument("--suite", choices=("pair", "study"), default="pair")
    run.add_argument("--repeats", type=int, default=1)
    run.add_argument("--max-turns", type=int, default=22, help="医生动作上限，最后一次保留给收尾。")
    run.add_argument("--order-seed", type=int, default=20261213)
    run.add_argument("--resume", action="store_true", help="按原计划续跑，保留已完成和失败场次。")
    review = subparsers.add_parser("review-reference", help="逐条填写已有事实审核表，无需调用模型。")
    review.add_argument("--case-packet", type=Path, required=True)
    review.add_argument("--reference-review", type=Path, required=True, help="已有参考事实审核表。")
    review.add_argument("--reviewer", required=True, help="实际审核人代号。")
    review.add_argument("--case-id", action="append", help="可重复。只填写选中的问诊病例。")
    rescore = subparsers.add_parser("rescore", help="复评已保存的对话。")
    rescore.add_argument("--report-dir", type=Path, required=True)
    rescore.add_argument("--out", type=Path, required=True)
    rescore.add_argument("--all", action="store_true", dest="all_dialogues", help="用当前评分协议统一复评所有已有对话。")
    rescore.add_argument("--repair-dialogue-evidence", action="store_true",
                         help="启用对单条事实的无效患者引文复评。默认只复评原来评分失败的场次。")
    rescore.add_argument("--reference-review", type=Path,
                         help="已审参考事实表，配合 --all 统一复评各组的已有话轮。")
    rescore.add_argument("--llm-base-url", default=os.environ.get("WOUNDCARE_LLM_BASE_URL") or DEFAULT_URL)
    recover = subparsers.add_parser("recover-closing", help="仅用原话轮生成一份独立待复核记录。")
    recover.add_argument("--report-dir", type=Path, required=True, help="包含运行计划的原问诊结果目录。")
    recover.add_argument("--case-id", required=True)
    recover.add_argument("--arm", choices=ARM_LABELS, required=True)
    recover.add_argument("--repeat", type=int, default=1)
    recover.add_argument("--llm-base-url", default=os.environ.get("WOUNDCARE_LLM_BASE_URL") or DEFAULT_URL)
    recover.add_argument("--from-recovery", type=Path,
                         help="读取已有恢复记录，将缺少有效来源的待核对项转入交接。无需调用模型。")
    recover.add_argument("--out", type=Path, required=True, help="用于保存诊断的全新 JSON 文件。")
    args = parser.parse_args()
    if args.command in {"prepare", "run"} and (args.timeout < 1 or (args.limit is not None and args.limit < 1)):
        parser.error("超时和病例上限须为正数。")
    if args.command == "run" and args.max_turns < 1:
        parser.error("医生动作上限须为正数。")

    def chat(model: str, max_tokens: int, base_url: str):
        return lambda messages: local_chat(base_url, model, messages, args.timeout, max_tokens)

    def probe(base_url: str, model: str) -> None:
        chat(model, 128, base_url)([{"role": "user", "content": '仅返回 JSON 对象 {"ready":true}。'}])

    try:
        if args.command == "recover-closing":
            result = recover_saved_closing(args.report_dir, args.out, args.case_id, args.arm, args.repeat,
                                           args.llm_base_url, from_recovery=args.from_recovery)
            recovery = result["recovery"]
            if recovery["status"] == "failed":
                parser.exit(1, f"收尾恢复失败 · {recovery['reason']} · {args.out}\n")
            record = recovery["doctor_record"]
            print(f"收尾记录通过格式校验 · {len(record['entries'])} 条记录 · "
                  f"{len(record['handoff'])} 条交接 · {len(recovery['record_flags'])} 条证据警告")
            for move in result.get("unresolved_entries_moved", []):
                print(f"转入待核对交接 · 原记录 {move['entry']} · {move['field']} · {move['previous_state']}")
            print(args.out)
            return
        if args.command == "review-reference":
            packet, _ = read_frozen(args.case_packet)
            if packet.get("schema") != CASE_SCHEMA:
                raise ValueError("参考病例包格式不匹配。")
            cases = _select_cases(packet["cases"], args.case_id)
            if not cases:
                raise ValueError("参考病例包没有选中的病例。")
            if not complete_reference_review(args.reference_review, cases, args.reviewer):
                print("审核已暂停，先前填写的决定已保存。", flush=True)
                sys.exit(1)
            apply_reference_review(args.reference_review, cases)
            print("所选病例的审核表已通过复评校验。", flush=True)
            return
        if args.command == "rescore":
            plan, _ = read_frozen(args.report_dir / "run_plan.json")
            setup = plan["setup"]
            if not args.all_dialogues:
                code_files = ["offline_sop_pipeline.py"]
                if not args.repair_dialogue_evidence:
                    code_files.append("sop_dialogue_scoring.py")
                for name in code_files:
                    digest = hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                    if setup["code_sha256"].get(name) != digest:
                        raise ValueError(f"复评版本不同 · {name}。更新了评分协议时可用 --all 统一复评。")
            if setup["endpoint_sha256"]["judge"] != hashlib.sha256(args.llm_base_url.encode()).hexdigest():
                raise ValueError("复评须使用原评分模型地址，请用 --llm-base-url 指定。")
            rescore_saved_dialogues(
                args.report_dir, args.out, lambda messages: local_chat(
                    args.llm_base_url, setup["judge_model"], messages,
                    setup["request_timeout_seconds"], setup["max_tokens"]["judge"],
                ),
                all_dialogues=args.all_dialogues, reference_review=args.reference_review,
                repair_dialogue_evidence=args.repair_dialogue_evidence,
            )
            print(args.out / "report.md")
            return
        source, drafts, hashes = load_comparison(args.comparison_dir)
        input_hash = hashes["sop_input.json"]
        if args.command != "run":
            if args.command == "prepare-standardized":
                packet = prepare_standardized_packet(args.cases, source, input_hash)
            else:
                encounters = load_approved_encounters(batch_root(args.batch_id, args.project_root), args.case_id)
                probe(args.llm_base_url, args.extractor_model)
                packet = prepare_packet(encounters[:args.limit], source, args.batch_id, input_hash,
                                        chat(args.extractor_model, 6000, args.llm_base_url))
                packet["extractor_model"] = args.extractor_model
                extractor = Path(__file__).with_name("sop_dialogue_cases.py")
                packet["extractor_code_sha256"] = hashlib.sha256(extractor.read_bytes()).hexdigest()
            args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
            save_json(args.out / "case_packet.json", packet)
            export_reference_review(args.out / "reference_review.csv", packet["cases"])
            if not packet["cases"]:
                raise ValueError("没有成功冻结病例。请在本机核对病例包中的失败清单。")
            print(args.out / "case_packet.json")
            return

        if args.repeats < 1 or args.max_turns < 1:
            raise ValueError("重复次数和轮数上限须为正数。")
        packet, hashes["case_packet.json"] = read_frozen(args.case_packet)
        if packet.get("schema") != CASE_SCHEMA or packet.get("comparison_input_sha256") != input_hash:
            raise ValueError("参考病例包与当前比较材料不匹配。")
        cases = _select_cases(packet["cases"], args.case_id)[:args.limit]
        status = packet.get("review_status")
        speaker_role_status = packet.get("speaker_role_status")
        if status == "model_inferred_speakers_engineering_trial":
            speaker_role_status = "model_inferred_unreviewed"
        cases_without_core = 0
        if args.reference_review:
            reviewed = apply_reference_review(args.reference_review, cases)
            cases = [case for case in reviewed if any(fact["scorable"] for fact in case["facts"])]
            cases_without_core = len(reviewed) - len(cases)
            hashes["reference_review.csv"] = hashlib.sha256(args.reference_review.read_bytes()).hexdigest()
            status = "review_decisions_supplied"
        if not cases:
            raise ValueError("病例包没有可运行的核心评分病例。")
        arms, contrasts = study_arms(drafts, args.sop, args.suite)
        reference_kind = packet.get("reference_kind", "transcript")
        same_batch = packet.get("batch_id") and packet["batch_id"] == packet.get("generation_batch")
        independence = "same_generation_batch" if same_batch else "unverified"
        if reference_kind == "standardized":
            independence = "standardized_fixture"
        endpoints = {
            "doctor": (args.llm_base_url, args.doctor_model),
            "patient": (args.patient_llm_base_url or args.llm_base_url, args.patient_model),
            "judge": (args.judge_llm_base_url or args.llm_base_url, args.judge_model),
        }

        def preflight() -> None:
            for base_url, model in dict.fromkeys(endpoints.values()):
                probe(base_url, model)

        if args.resume:
            if not (args.out / "run_plan.json").is_file():
                raise ValueError("未找到可续跑的试验计划。")
        else:
            args.out.mkdir(parents=True, mode=0o700, exist_ok=False)
        max_tokens = {"doctor": 1800, "patient": 900, "judge": 9000}
        setup = {
            "source_independence": independence, "reference_kind": reference_kind,
            "reference_review_status": status, "sop": args.sop, "suite": args.suite,
            "doctor_model": args.doctor_model, "patient_model": args.patient_model, "judge_model": args.judge_model,
            "extractor_model": packet.get("extractor_model"), "input_sha256": hashes,
            "code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in CODE_FILES},
            "repeats": args.repeats, "max_turns": args.max_turns, "planned_cases": len(cases),
            "order_seed": args.order_seed, "request_timeout_seconds": args.timeout, "max_tokens": max_tokens,
            "endpoint_sha256": {role: hashlib.sha256(url.encode()).hexdigest() for role, (url, _) in endpoints.items()},
            "prepared_cases": len(packet["cases"]), "failed_preparation": len(packet["errors"]),
            "reviewed_cases_without_core": cases_without_core,
        }
        if speaker_role_status:
            setup["speaker_role_status"] = speaker_role_status
        chats = {role: chat(model, max_tokens[role], url) for role, (url, model) in endpoints.items()}
        report = run_experiment(cases, source, arms, contrasts, chats, args.out, setup,
                                resume=args.resume, preflight=preflight)
    except (OSError, PipelineError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"双模型评估失败 · {exc}\n")
    print(args.out / "report.md")
    if not report["paired"]["capture_rate"]["cases"]:
        parser.exit(1, "未获得可评分配对。请核对失败场次。\n")


if __name__ == "__main__":
    main()
