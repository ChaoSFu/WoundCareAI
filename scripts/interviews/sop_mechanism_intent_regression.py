#!/usr/bin/env python3
"""Recheck the archived v2.6 first-question failures and one coverage error."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import _loopback_llm, digest_file, secure_write, write_json
from scripts.interviews.sop_core_dialogue import normalize_doctor_action, prepare_patient
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest, load_source
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_expression_study import verified_checkpoint
from scripts.interviews.sop_mechanism_v2 import Calls, SCHEMA as PILOT_SCHEMA, _checkpoint, _destination, _provenance
from scripts.interviews.sop_mechanism_v2_coverage import score_questions
from scripts.interviews.sop_mechanism_v2_ledger import evidence_dialogue
from scripts.interviews.sop_mechanism_v2_policy import (
    INTENT_REVISION, grounded_intent, project_intent_doctor_action, run_autonomous,
)
from src.perception.segmentation.interview_simulation_state import session_write_lock


SCHEMA = "wound-sop-intent-protocol-regression/v1"
DOCTOR_CASES = ("demo_004_e001", "demo_010_e001")
SCORING_CASE = DOCTOR_CASES[0]
SCORING_TURN = "T018"


def source_scene(pilot: Path, plan: dict, plan_sha: str, case: str, arm: str) -> tuple:
    scene = next((row for row in plan["scenes"] if row["case_id"] == case and row["repeat"] == 1), None)
    if scene is None or arm not in scene["order"]:
        raise ValueError("原计划缺少登记的定点病例和组别。")
    key = f"{scene['case']:04d}-{scene['repeat']:02d}-{arm}"
    identity, record, revision = verified_checkpoint(pilot / "review" / f"{key}.json")
    if (identity["plan_sha256"], identity["scene_key"], record["case_id"], record["arm"]) != (plan_sha, key, case, arm):
        raise ValueError("原问诊检查点与试跑计划不一致。")
    return key, record, revision, scene["seed"]


def parse_archived_doctor(record: dict) -> list[tuple]:
    dialogue = record["dialogue"]
    if (dialogue["stop_reason"] != "doctor_output_unavailable" or dialogue["doctor_questions"] != 0
            or len(dialogue["turns"]) != 1 or dialogue["turns"][0]["action"] != "opening"):
        raise ValueError("定点修复只接收冻结于首问前且符合登记原因的场次。")
    calls = [item for item in record["runtime_metrics"]["model_calls_detail"] if item["role"] == "doctor"]
    archived = []
    for row, call in zip(dialogue["doctor_diagnostics"], calls, strict=True):
        trace = call["private_transport"]
        original = row["model_output"]
        if (row["questions_sent"] != 0 or row["reason"] != "doctor_response_shape" or original != trace["parsed_output"]
                or hashlib.sha256(trace["request_body"].encode("utf-8")).hexdigest() != trace["wire"]["request_sha256"]):
            raise ValueError("冻结原始医生动作或请求校验失败。")
        archived.append((row["attempt"], original, json.loads(trace["request_body"])))
    if [attempt for attempt, _, _ in archived] != [0, 1]:
        raise ValueError("源病例应包含首问及一次原格式纠错。")
    return archived


def doctor_regression(record: dict, setup: dict, seed: int, labels: dict, knowledge: dict) -> dict:
    saved = parse_archived_doctor(record)
    history = record["dialogue"]["turns"]
    opening = {key: value for key, value in history[0].items() if key not in {"turn_id", "role", "action"}}
    chart = record["dialogue"]["initial_chart"]
    actor_calls = Calls(setup, seed)
    actor = prepare_patient({"facts": record["reference_facts"]}, actor_calls.chat("patient"))
    outcomes = []
    for attempt, original, _ in saved:
        outcome = {}
        try:
            action, text = normalize_doctor_action(project_intent_doctor_action(original, outcome), outcome)
        except InvalidModelOutput as error:
            outcome["reason"] = str(error)
        else:
            _, outcome["intent_alignment"] = grounded_intent(original, text, action)
        outcomes.append({"attempt": attempt, "old": "doctor_response_shape", "new": outcome["normalized_action"],
                         "ignored_metadata_count": outcome.get("ignored_doctor_metadata_count"),
                         "intent_alignment": outcome.get("intent_alignment"), "error": outcome.get("reason")})

    if outcomes[0]["new"] != "ask":
        return {"summary": {"case_id": record["case_id"], "passed": False, "candidates": outcomes},
                "dialogue": None, "patient_calls": actor_calls.rows}

    _, original, body = saved[0]
    checked = []

    def doctor(messages):
        if messages != body["messages"]:
            return None
        checked.append(True)
        return original

    dialogue = run_autonomous("M2-R", labels, knowledge, chart, opening, doctor, actor.reply,
                              max_questions=32, corrections=0, normalize_finish=True, intent_planning=True,
                              project_intent_action=True, replay_question_limit=1, resume_turns=history)
    suffix = dialogue["turns"][len(history):]
    checks = {"frozen_input_matches": bool(checked), "opening_preserved": dialogue["turns"][:len(history)] == history,
              "first_question_sent": bool(suffix and suffix[0]["action"] == "ask" and suffix[0]["text"] == original["text"].strip()),
              "real_patient_reply": len(suffix) == 2 and suffix[1]["action"] == "reply",
              "stopped_after_one_question": dialogue["doctor_questions"] == 1 and dialogue["stop_reason"] == "short_replay_budget"}
    return {"summary": {"case_id": record["case_id"], "passed": all(checks.values()),
                        "checks": checks, "candidates": outcomes, "stop_reason": dialogue["stop_reason"]},
            "dialogue": dialogue, "patient_calls": actor_calls.rows}


def recheck_coverage(record: dict, original: dict, targets: list[dict], calls: Calls,
                     *, individual_attributes: bool = False) -> dict:
    previous = original["failure_details_by_turn"].get(SCORING_TURN, {})
    if record["dialogue"]["status"] != "completed" or "unknown_component" not in previous.get("error_codes", []):
        raise ValueError("源场次不包含登记的覆盖评分失败。")
    review = calls.chat("coverage_judge")

    def anchored_review(messages):
        messages = [{**messages[0], "content": messages[0]["content"]
                     + "\ncomponent 必须逐字复制 options 的键。clause 必须逐字复制 question.clauses 的键。"
                       "只有当前问题明确覆盖的属性才加入 matches。"}, *messages[1:]]
        return review(messages)

    coverage = score_questions(evidence_dialogue(record["dialogue"])["turns"], targets,
                               review if individual_attributes else anchored_review,
                               use_prior_context=True, suppress_semantic_repeats=False,
                               repeat_turn_ids={row["turn_id"] for row in original["questions"] if row["audited_semantic_repeat"]},
                               archived_coverage=original, recheck_turn_ids={SCORING_TURN},
                               recheck_individual_attributes=individual_attributes)
    return {"summary": {"case_id": record["case_id"], "arm": record["arm"], "turn_id": SCORING_TURN,
                        "old_cqcr": original["cqcr"], "old_bounds": original["coverage_bounds"],
                        "new_cqcr": coverage["cqcr"], "new_bounds": coverage["coverage_bounds"],
                        "remaining_unknown_attributes": len(coverage["unknown_components"]),
                        "remaining_errors": coverage["scoring_failed_turns"],
                        "review_error_codes": coverage["attempt_errors_by_turn"].get(SCORING_TURN, []),
                        "review_method": "attribute_bound_v1" if individual_attributes else "question_options_v1",
                        "calls": len(calls.rows)}, "coverage": coverage, "calls": calls.rows}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--attribute-recheck-only", action="store_true",
                        help="只对 T018 按属性复评，跳过已完成的两场首问回归。")
    args = parser.parse_args()
    try:
        pilot = _destination(args.pilot, None, args.project_root)
        out = _destination(args.out, pilot, args.project_root)
        plan, plan_sha = read_frozen(pilot / "experiment_plan.json")
        if (plan["schema"], plan["phase"], plan["setup"]["mechanism_revision"], plan["setup"]["max_questions"]) != (
                PILOT_SCHEMA, "pilot", INTENT_REVISION, 32):
            raise ValueError("请选择 controlled-v2.6-intent 的原 32 问试跑目录。")
        source, mapping, provenance = load_source(args.comparison_dir)
        if any(plan["provenance"].get(key) != value for key, value in provenance.items()):
            raise ValueError("原试跑与冻结 SOP 来源不一致。")
        frozen, targets_sha = read_frozen(pilot / "case_evaluation_targets.json")
        if targets_sha != plan["targets_sha256"]:
            raise ValueError("冻结评价目标校验失败。")
        setup = plan["setup"]
        for role in (("judge",) if args.attribute_recheck_only else ("patient", "judge")):
            _loopback_llm(setup["endpoints"][role])
        identity = {"schema": SCHEMA, "source_plan_sha256": plan_sha, "targets_sha256": targets_sha,
                    "attribute_recheck_only": args.attribute_recheck_only,
                    "regression_code_sha256": digest_file(Path(__file__)), "code": _provenance()}
        labels = {field["id"]: field["label"] for field in source["fields"]}
        rows = []
        planfile = out / "regression-plan.json"
        with session_write_lock(planfile):
            if planfile.is_file() and read_frozen(planfile)[0] != identity:
                raise ValueError("复用输出目录要求冻结来源及修复代码一致。")
            if not planfile.is_file():
                if any(path != planfile.with_suffix(".lock") for path in out.iterdir()):
                    raise ValueError("请选择新的回归输出目录。")
                write_json(planfile, identity)
            for case in (() if args.attribute_recheck_only else DOCTOR_CASES):
                _, record, revision, seed = source_scene(pilot, plan, plan_sha, case, "M2-R")
                result, _ = _checkpoint(out / "private" / f"{case}-M2-R.json",
                                        {**identity, "source_review_sha256": revision},
                                        lambda: doctor_regression(record, setup, seed, labels, mapping["knowledge"]))
                rows.append(result["summary"])
            key, record, revision, seed = source_scene(pilot, plan, plan_sha, SCORING_CASE, "M2-P")
            target = frozen["cases"][SCORING_CASE]
            stamp, original, score_sha = verified_checkpoint(pilot / "evaluation" / f"{key}.json")
            if (stamp["source_sha256"], stamp["plan_sha256"], stamp["target_sha256"]) != (
                    revision, plan_sha, target["target_sha256"]) or target["target_sha256"] != _digest(target["targets"]):
                raise ValueError("原覆盖评分与冻结对话或目标不一致。")
            result, _ = _checkpoint(out / "private" / f"{key}-coverage.json",
                                    {**identity, "source_evaluation_sha256": score_sha},
                                    lambda: recheck_coverage(record, original["coverage"], target["targets"], Calls(setup, seed),
                                                             individual_attributes=args.attribute_recheck_only))
            report = {"doctor_first_question": rows, "coverage_recheck": result["summary"]}
            write_json(out / "report.json", {**identity, **report})
            secure_write(out / "report.md", "# 意图规划协议定点回归\n\n"
                         + "\n".join(f"- {row['case_id']} M2-R 首问及患者应答通过 {row['passed']}。 {row.get('checks', {})}"
                                     for row in rows)
                         + f"\n- {SCORING_CASE} M2-P {SCORING_TURN} 评分复评 {result['summary']}\n"
                         + ("\n本轮仅复评冻结问句的属性。\n" if args.attribute_recheck_only
                            else "\n两场分别沿用原医生响应，各发送一问。\n")
                         + "原试跑仅用于读取。\n")
        print(out / "report.md")
    except PHASE_ERRORS as exc:
        parser.exit(1, f"问诊定点回归失败 · {exc}\n")


if __name__ == "__main__":
    main()
