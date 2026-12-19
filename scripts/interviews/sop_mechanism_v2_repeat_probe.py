#!/usr/bin/env python3
"""Diagnose saved pilot failures and probe only the blocked doctor decision."""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import PipelineError, write_json_once
from scripts.interviews.sop_core_dialogue import doctor_decision_payload
from scripts.interviews.sop_core_study import _digest, load_source
from scripts.interviews.sop_dialogue_runtime import _comparison_text
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_v2 import SCHEMA, Calls, _destination
from scripts.interviews.sop_mechanism_v2_policy import (
    ALTERNATE_RECOVERY, ARMS, PROMPT_ARMS, RepeatGuard, StepProgress, recover_ordered_alternatives,
)


SCENE_KEY = re.compile(r"\d{4}-\d{2}-(?:M0|M1|M2-R|M2-P|M3_static|M3)")


def load_pilot(directory: Path) -> tuple[dict, str, list[tuple[dict, dict, str]]]:
    report, report_sha = read_frozen(directory / "report.json")
    plan, plan_sha = read_frozen(directory / "experiment_plan.json")
    if report["plan"] != plan or plan["schema"] != SCHEMA or plan["phase"] != "pilot":
        raise ValueError("请输入完整保存的六组试跑目录。")
    expected = {f"{scene['case']:04d}-{scene['repeat']:02d}-{arm}": (scene, arm)
                for scene in plan["scenes"] for arm in scene["order"]}
    checkpoints = []
    for row in report["runs"]:
        key = row["scene_key"]
        if not SCENE_KEY.fullmatch(key) or key not in expected:
            raise ValueError("试跑报告含未知或重复场次。")
        scene, arm = expected.pop(key)
        saved, revision = read_frozen(directory / "review" / f"{key}.json")
        record = saved["value"]
        dialogue = record["dialogue"]
        if (saved["identity"].get("plan_sha256") != plan_sha or saved["identity"].get("scene_key") != key
                or saved["value_sha256"] != _digest(record)
                or (record["case_id"], record["arm"], dialogue["status"], dialogue["stop_reason"])
                != (scene["case_id"], arm, row["status"], row["stop_reason"])):
            raise ValueError(f"试跑检查点和报告不一致 · {key}")
        checkpoints.append((row, record, revision))
    if expected:
        raise ValueError("报告缺少计划内场次。")
    return plan, report_sha, checkpoints


def _terminal_rejections(dialogue: dict) -> list[dict]:
    return [item for item in dialogue.get("doctor_diagnostics", [])
            if item["questions_sent"] == dialogue.get("doctor_questions") and item["status"] != "accepted"]


def diagnose(checkpoints: list[tuple[dict, dict, str]]) -> dict:
    causes = Counter()
    details = []
    for row, record, _ in checkpoints:
        dialogue = record["dialogue"]
        status = dialogue["status"]
        stop = dialogue["stop_reason"]
        stage = dialogue.get("failure_stage")
        causes[(row["arm"], status, stop, stage)] += 1
        if status != "failed" and stop != "loop_guard":
            continue
        rejected = _terminal_rejections(dialogue)
        distinct = {_comparison_text(item["model_output"]["text"]) for item in rejected
                    if isinstance(item.get("model_output"), dict) and isinstance(item["model_output"].get("text"), str)}
        semantic = [(item.get("semantic_check") or {}) for item in rejected]
        details.append({"case_id": row["case_id"], "arm": row["arm"], "failure_stage": stage, "stop_reason": stop,
                        "questions_sent": row["questions"], "cqcr": row["cqcr"], "prefix_cqcr": row["prefix_cqcr"],
                        "behavior_status": row["behavior_status"], "patient_diagnostics_status": row["patient_diagnostics_status"],
                        "final_rejection_reasons": [item["reason"] for item in rejected], "distinct_proposed_texts": len(distinct),
                        "semantic_reasons": [item.get("reason") for item in semantic],
                        "related_doctor_turn_ids": [item.get("related_turn_ids", []) for item in semantic]})
    return {"scenes": len(checkpoints), "failed": sum(row["status"] == "failed" for row, _, _ in checkpoints),
            "stop_counts": [{"arm": arm, "status": status, "stop_reason": stop, "stage": stage, "scenes": count}
                            for (arm, status, stop, stage), count in causes.items()],
            "failures": details}


def _restore_decision(record: dict, knowledge: dict, labels: dict, max_questions: int, repeat_judge):
    arm, dialogue = record["arm"], record["dialogue"]
    turns = dialogue["turns"]
    asks = [turn for turn in turns if turn.get("action") == "ask"]
    accepted = {entry["questions_sent"]: entry["semantic_check"] for entry in dialogue["doctor_diagnostics"]
                if entry["status"] == "accepted" and entry.get("semantic_check") is not None}
    if len(asks) != dialogue["doctor_questions"] or set(accepted) != set(range(len(asks))) or len(asks) >= max_questions:
        raise ValueError("保存的医生决策、话轮或剩余预算不匹配。")
    guard = RepeatGuard(repeat_judge)
    for number, turn in enumerate(asks):
        guard.accept(turn["turn_id"], accepted[number])
    shared = doctor_decision_payload(PROMPT_ARMS[arm], labels, knowledge, dialogue["initial_chart"],
                                      turns, max_questions - len(asks))
    progress = StepProgress(knowledge) if arm == "M2-P" else None
    if progress is not None:
        saved = dialogue["sop_progress_events"]
        for event in saved:
            deferred = set(event["deferred_node_ids"]) - progress.deferred
            progress.apply(event["chosen_node_id"], sorted(deferred))
        if not saved or any(saved[-1][key] != value for key, value in progress.snapshot().items()):
            raise ValueError("保存的 M2-P 节点轨迹无法复现。")
        shared["sop_progress"] = progress.snapshot()
    return shared, progress, guard


def run_probe(plan: dict, checkpoints: list, mapping: dict, labels: dict, case_ids: list[str], arms: list[str],
              timing: str = "late") -> list[dict]:
    setup = plan["setup"]
    if setup.get("repeat_recovery"):
        raise ValueError("此探针用于尚未启用排序候选恢复的原试跑。")
    seeds = {(scene["case_id"], scene["repeat"]): scene["seed"] for scene in plan["scenes"]}
    selected = [(row, record, revision) for row, record, revision in checkpoints
                if row["stop_reason"] == "loop_guard" and row["arm"] in PROMPT_ARMS
                and (not case_ids or row["case_id"] in case_ids) and (not arms or row["arm"] in arms)]
    if not selected:
        raise ValueError("未选择到可重放的循环中断。")
    results = []
    for row, record, revision in selected:
        dialogue = record["dialogue"]
        terminal = _terminal_rejections(dialogue)
        first_repeat = next(index for index, entry in enumerate(terminal) if entry["reason"] == "doctor_repeated_question")
        conditions = ("early", "late") if timing == "paired" else (timing,)
        for condition in conditions:
            calls = Calls(setup, seeds[row["case_id"], row["repeat"]])
            shared, progress, guard = _restore_decision(record, mapping["knowledge"], labels, setup["max_questions"],
                                                         calls.chat("repeat_guard"))
            trace_prefix = terminal[:first_repeat + 1] if condition == "early" else terminal
            action, trace = recover_ordered_alternatives(shared, dialogue["turns"], trace_prefix, progress, guard,
                                                          calls.chat("doctor"), independent_review=True)
            outcome = {"case_id": row["case_id"], "arm": row["arm"], "source_sha256": revision, "timing": condition,
                       "question_budget_left": shared["remaining_questions"],
                       "saved_prior_doctor_attempts": len(trace_prefix),
                       "preceding_exchange_turn_ids": [turn["turn_id"] for turn in dialogue["turns"][-2:]],
                       "candidate_action": action[0] if action else None, "trace": trace, "calls": calls.rows}
            results.append(outcome)
            print(f"{row['case_id']} · {row['arm']} · {condition} · {outcome['candidate_action'] or trace['status']}", flush=True)
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("audit", "probe"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--case-id", action="append", default=[])
    parser.add_argument("--arm", action="append", choices=ARMS, default=[])
    parser.add_argument("--timing", choices=("early", "late", "paired"), default="late")
    args = parser.parse_args()
    try:
        plan, source_sha, checkpoints = load_pilot(args.source)
        if args.command == "audit":
            print(json.dumps(diagnose(checkpoints), ensure_ascii=False, indent=2))
            return
        if args.out is None or args.comparison_dir is None:
            raise ValueError("探针需要 --out 和 --comparison-dir。")
        out = _destination(args.out, args.source, args.project_root)
        if out.exists():
            raise ValueError("探针输出已存在。")
        source, mapping, provenance = load_source(args.comparison_dir)
        if any(plan["provenance"].get(key) != value for key, value in provenance.items()):
            raise ValueError("冻结 SOP 与原试跑不一致。")
        labels = {item["id"]: item["label"] for item in source["fields"]}
        results = run_probe(plan, checkpoints, mapping, labels, args.case_id, args.arm, args.timing)
        counts = {condition: dict(Counter(item["candidate_action"] or "no_accepted_action" for item in results
                                         if item["timing"] == condition))
                  for condition in sorted({item["timing"] for item in results})}
        paired = {}
        for item in results:
            paired.setdefault((item["case_id"], item["arm"]), {})[item["timing"]] = item["candidate_action"] or "no_accepted_action"
        paired_outcomes = dict(Counter(f"{item['early']} -> {item['late']}" for item in paired.values()
                                       if "early" in item and "late" in item))
        write_json_once(out, {"strategy": ALTERNATE_RECOVERY, "pilot_report_sha256": source_sha,
                              "counts": counts, "paired_early_to_late": paired_outcomes,
                              "results": results, "clinical_review_status": "pending"})
        print(json.dumps({"candidate_decisions": counts, "paired_early_to_late": paired_outcomes,
                          "out": str(out)}, ensure_ascii=False))
    except (OSError, PipelineError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"六组循环诊断失败 · {exc}\n")


if __name__ == "__main__":
    main()
