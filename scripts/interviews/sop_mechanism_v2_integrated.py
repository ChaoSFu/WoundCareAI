#!/usr/bin/env python3
"""Run the integrated pilot or its verified 11-case extension."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest, load_source
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_expression_study import verified_checkpoint
from scripts.interviews.sop_mechanism_intent_regression import (
    DOCTOR_CASES, SCORING_CASE, SCORING_TURN, SCHEMA as REGRESSION_SCHEMA, parse_archived_doctor, source_scene,
)
from scripts.interviews.sop_mechanism_intent_study import _validate_promotion
from scripts.interviews.sop_mechanism_v2 import SCHEMA, execute
from scripts.interviews.sop_mechanism_v2_coverage import ATTRIBUTE_UNION_PROTOCOL
from scripts.interviews.sop_mechanism_v2_policy import INTEGRATED_REVISION, INTENT_REVISION


# These digests identify the code that produced the archived acceptance evidence.
INTENT_COMMIT = "d88755c09e5cdd7951a9791e846772dfdfaf1291"
INTENT_POLICY_SHA = "407e6b384b2bc9746fe491e125efc46640492f6540121da7ca170a0fce1774b3"
INTENT_STUDY_SHA = "1535d180b8762b9a4a1ee88e7afcdca907eba1b20dae9e4b96398fcf48aafd23"
PROOFS = {
    False: ("fe6bc2df69e1d8246724f292f57a4906bf51db88",
            "e77225acf3fac26793445823a551f5f47a3ebc16200d3d266c60144e19fb373d",
            "sop_mechanism_v2_policy.py", "38d31a60b9d61095c07b3651ac4d221ce485404bc586a215ca531f3e4564a699"),
    True: ("aa2a0f46b1ac8f8d76bd1679c39c4f48abe6acb5",
           "0e3cc2f8c6ef5f3d2bfaf6df8ae95845c5855e1cda043504af5f6823c9042b3f",
           "sop_mechanism_v2_coverage.py", "accf72ce5e31217a53c5a10d9fe526cf57c51bf6a43cdeb6c3c58ab4bab277ea"),
}
DOCTOR_CHECKS = {"frozen_input_matches", "opening_preserved", "first_question_sent", "real_patient_reply",
                 "stopped_after_one_question"}


def read_proof(directory: Path, parent_sha: str, targets_sha: str, *, attribute_only: bool) -> tuple[dict, dict, str]:
    plan, _ = read_frozen(directory / "regression-plan.json")
    report, report_sha = read_frozen(directory / "report.json")
    commit, script_sha, path, code_sha = PROOFS[attribute_only]
    code = plan["code"]
    if (plan["schema"] != REGRESSION_SCHEMA or plan["source_plan_sha256"] != parent_sha
            or plan["targets_sha256"] != targets_sha or plan["regression_code_sha256"] != script_sha
            or code["git_commit"] != commit or code["working_tree_dirty"] is not False
            or code["code_sha256"].get(path) != code_sha
            or plan.get("attribute_recheck_only", False) != attribute_only
            or any(report.get(key) != value for key, value in plan.items())):
        raise ValueError("定点回归报告与冻结试跑、目标或已验收代码不一致。")
    return plan, report, report_sha


def verify_doctor_proof(directory: Path, pilot: Path, parent: dict, parent_sha: str, targets: dict,
                        evidence: dict, report: dict) -> dict:
    rows = {row["case_id"]: row for row in report["doctor_first_question"]}
    if set(rows) != set(DOCTOR_CASES) or len(report["doctor_first_question"]) != len(rows):
        raise ValueError("缺少两场独立的首问定点回归。")
    accepted = {}
    for case in DOCTOR_CASES:
        _, original, review_sha, _ = source_scene(pilot, parent, parent_sha, case, "M2-R")
        identity, saved, sha = verified_checkpoint(directory / "private" / f"{case}-M2-R.json")
        checks = rows[case]["checks"]
        expected = {**evidence, "source_review_sha256": review_sha}
        _, first_action, _ = parse_archived_doctor(original)[0]
        old_turns = original["dialogue"]["turns"]
        new_turns = saved["dialogue"]["turns"]
        if (identity != expected or saved["summary"] != rows[case] or rows[case]["passed"] is not True
                or checks != dict.fromkeys(DOCTOR_CHECKS, True)
                or _digest(original["reference_facts"]) != targets["cases"][case]["reference_sha256"]
                or new_turns[:len(old_turns)] != old_turns or len(new_turns) != len(old_turns) + 2
                or new_turns[-2]["text"] != first_action["text"].strip() or new_turns[-2]["action"] != "ask"
                or new_turns[-1]["role"] != "patient" or new_turns[-1]["action"] != "reply"
                or not any(call["role"] == "patient" and call["status"] == "returned" for call in saved["patient_calls"])):
            raise ValueError(f"首问回归证据未通过 · {case}")
        accepted[case] = sha
    return accepted


def verify_attribute_proof(directory: Path, pilot: Path, parent: dict, parent_sha: str, targets: dict,
                           evidence: dict, report: dict) -> str:
    key, original, review_sha, _ = source_scene(pilot, parent, parent_sha, SCORING_CASE, "M2-P")
    stamp, score, score_sha = verified_checkpoint(pilot / "evaluation" / f"{key}.json")
    identity, saved, sha = verified_checkpoint(directory / "private" / f"{key}-coverage.json")
    target = targets["cases"][SCORING_CASE]
    historical, recovered = score["coverage"], saved["coverage"]
    summary = report["coverage_recheck"]
    value = recovered["cqcr"]
    if (stamp["source_sha256"] != review_sha or stamp["plan_sha256"] != parent_sha
            or stamp["target_sha256"] != target["target_sha256"]
            or _digest(original["reference_facts"]) != target["reference_sha256"]
            or identity != {**evidence, "source_evaluation_sha256": score_sha}
            or summary != saved["summary"] or summary["review_method"] != "attribute_bound_v1"
            or (summary["case_id"], summary["arm"], summary["turn_id"]) != (SCORING_CASE, "M2-P", SCORING_TURN)
            or "unknown_component" not in historical["attempt_errors_by_turn"].get(SCORING_TURN, [])
            or summary["old_bounds"] != historical["coverage_bounds"]
            or recovered["protocol"] != ATTRIBUTE_UNION_PROTOCOL or recovered["target_count"] != historical["target_count"]
            or value is None or summary["new_cqcr"] != value or recovered["coverage_bounds"] != [value, value]
            or not historical["coverage_bounds"][0] <= value <= historical["coverage_bounds"][1]
            or recovered["scoring_failed_turns"] or recovered["unknown_components"]):
        raise ValueError("T018 单属性定点评分未通过或与源检查点不一致。")
    return sha


def validate_integrated_promotion(args, setup: dict, targets: dict, targets_sha: str, provenance: dict) -> tuple[tuple, dict]:
    pilot = args.protocol_source
    parent, parent_sha = read_frozen(pilot / "experiment_plan.json")
    source_code = parent["provenance"]
    if (parent["schema"] != SCHEMA or parent["phase"] != "pilot" or parent["targets_sha256"] != targets_sha
            or parent["setup"] != {**setup, "mechanism_revision": INTENT_REVISION}
            or source_code["git_commit"] != INTENT_COMMIT or source_code["working_tree_dirty"] is not False
            or source_code["code_sha256"].get("sop_mechanism_v2_policy.py") != INTENT_POLICY_SHA
            or any(source_code.get(key) != value for key, value in provenance.items())
            or parent["coverage_protocol"] != ATTRIBUTE_UNION_PROTOCOL):
        raise ValueError("集成版运行配置或冻结输入与原 v2.6 试跑不一致。")
    intent = _validate_promotion(args.intent_study, args.reuse_openings, setup, targets_sha, provenance,
                                 policy_sha=INTENT_POLICY_SHA, study_code_sha=INTENT_STUDY_SHA)
    if parent.get("validated_intent_study") != intent:
        raise ValueError("原试跑登记的意图验证与当前证据不一致。")
    doctor_plan, doctor_report, doctor_sha = read_proof(args.protocol_regression, parent_sha, targets_sha, attribute_only=False)
    attribute_plan, attribute_report, attribute_sha = read_proof(args.attribute_regression, parent_sha, targets_sha, attribute_only=True)
    accepted_doctors = verify_doctor_proof(args.protocol_regression, pilot, parent, parent_sha, targets, doctor_plan, doctor_report)
    accepted_attribute = verify_attribute_proof(args.attribute_regression, pilot, parent, parent_sha, targets,
                                                attribute_plan, attribute_report)
    return ((parent, {"v26_plan_sha256": parent_sha, "doctor_regression_report_sha256": doctor_sha,
                      "doctor_regression_checkpoints_sha256": accepted_doctors, "attribute_regression_report_sha256": attribute_sha,
                      "attribute_regression_checkpoint_sha256": accepted_attribute}), intent)


def find_frozen_openings(project: Path, intent_study: Path) -> Path:
    frozen, _ = read_frozen(intent_study / "intent-study.json")
    expected = frozen["pilot_report_sha256"]
    from scripts.interviews.offline_sop_pipeline import digest_file

    paths = (project / "data/processed/interviews/sop_evaluation").rglob("report.json")
    for path in sorted(paths):
        if digest_file(path) == expected:
            return path.parent
    raise ValueError("未找到冻结意图对照所用的原开场试跑。")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "comparison-dir", "original-run-dir", "protocol-source", "intent-study",
                 "protocol-regression", "attribute-regression", "out"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    for name in ("case-packet", "key-questions", "reuse-openings", "accepted-pilot", "pilot-auxiliary"):
        parser.add_argument(f"--{name}", type=Path)
    parser.add_argument("--phase", choices=("pilot", "full"), default="pilot")
    parser.add_argument("--independent-cohort-reason")
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        parent = read_frozen(args.protocol_source / "experiment_plan.json")[0]
        setup = parent["setup"]
        endpoints = set(setup["endpoints"].values())
        if len(endpoints) != 1:
            raise ValueError("原试跑应使用同一个本机模型服务。")
        args.command, args.mechanism_revision = "run", INTEGRATED_REVISION
        args.model_revision, args.timeout = setup["model_revision"], setup["timeout_seconds"]
        args.max_questions, args.llm_base_url = setup["max_questions"], next(iter(endpoints))
        for role in ("doctor", "patient", "judge"):
            setattr(args, f"{role}_model", setup["models"][role])
        args.targets = args.protocol_source / "case_evaluation_targets.json"
        if args.reuse_openings is None:
            args.reuse_openings = find_frozen_openings(args.project_root, args.intent_study)
        source, mapping, provenance = load_source(args.comparison_dir)
        labels = {field["id"]: field["label"] for field in source["fields"]}
        execute(args, source, mapping, provenance, labels)
        print(args.out / "report.md")
    except PHASE_ERRORS as exc:
        parser.exit(1, f"集成六组开发试跑失败 · {exc}\n")


if __name__ == "__main__":
    main()
