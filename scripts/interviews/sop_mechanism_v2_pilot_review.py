#!/usr/bin/env python3
"""Patch only incomplete auxiliary evaluations of the frozen integrated pilot."""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import digest_file, write_json
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest, _judge_config, generate_terminal_record, load_source, select_cases
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_independent_scoring import score_record
from scripts.interviews.sop_mechanism_v2 import Calls, _checkpoint, _destination, _execution_summary, _phase_cost, _provenance, _shape_row
from scripts.interviews.sop_mechanism_v2_coverage import validate_key_questions
from scripts.interviews.sop_mechanism_v2_extension import pilot_bundle
from scripts.interviews.sop_mechanism_v2_key_catalog import freeze_catalog, validate_frozen_catalog
from scripts.interviews.sop_mechanism_v2_ledger import evidence_dialogue
from scripts.interviews.sop_mechanism_v2_report import write_report
from scripts.interviews.sop_mechanism_v2_review import audit_behavior_attributes, audit_disclosure
from src.perception.segmentation.interview_simulation_state import session_write_lock


def review_scene(source: dict, target: dict, labels: dict, calls: Calls) -> dict:
    original, audited = source["record"], source["evaluation"]
    record, evaluation = dict(original), dict(audited)
    dialogue = evidence_dialogue(original["dialogue"])
    case = {"case_id": original["case_id"], "facts": original["reference_facts"]}
    phase_errors = dict(original.get("phase_errors", {}))
    actions, parsed_records = [], []
    if original["doctor_record"] is None and "record_generation" in phase_errors:
        generate = calls.chat("record")

        def track_record(messages):
            parsed = generate(messages)
            parsed_records.append(parsed)
            return parsed

        actions.append({"metric": "doctor_record", "reason": phase_errors["record_generation"],
                        "original_raw": "not_saved" if not any(item.get("private_transport") for item in
                            original["runtime_metrics"]["model_calls_detail"] if item["role"] == "record") else "source_review"})
        try:
            record["doctor_record"], warnings = generate_terminal_record(dialogue, labels, track_record)
        except PHASE_ERRORS as exc:
            phase_errors["record_generation"] = str(exc) if type(exc).__name__ == "InvalidModelOutput" else type(exc).__name__
        else:
            phase_errors.pop("record_generation", None)
            actions[-1]["repair_warnings"] = len(warnings)
            if record["capture"] is not None:
                try:
                    record["record_score"] = score_record(case, dialogue, record["doctor_record"], record["capture"],
                                                           calls.chat("record_judge"), judge_model=calls.setup["models"]["judge"],
                                                           judge_configuration=_judge_config(calls.setup, "record_judge"))
                except PHASE_ERRORS as exc:
                    phase_errors["record_scoring"] = type(exc).__name__
                else:
                    phase_errors.pop("record_scoring", None)
    record["phase_errors"] = phase_errors
    behavior = audited["behavior"]
    tasks = behavior.get("tasks", {})
    if any(task in tasks and tasks[task]["validated"] < tasks[task]["planned"] for task in ("followups", "fulfillment")):
        actions.append({"metric": "necessary_followup_recall", "reason": "failed_items_only",
                        "original_errors": {task: tasks[task]["errors"] for task in ("followups", "fulfillment")}})
        evaluation["behavior"] = audit_behavior_attributes(dialogue, audited["coverage"], target["targets"],
                                                           calls.chat("behavior_judge"), prior=behavior)
    patient = audited["patient"]
    if record["arm"] == "M1" and patient["validated_turns"] < patient["planned_turns"]:
        actions.append({"metric": "patient_diagnostics", "reason": "failed_turns_only",
                        "original_errors": patient["errors"]})
        recovered = audit_disclosure(dialogue, case["facts"], calls.chat("patient_judge"), prior=patient)
        failures = [row for row in patient["turns"] if "response_unavailable" in row["codes"]]
        if failures:
            recovered["turns"].extend(failures)
            recovered["planned_turns"] += len(failures)
            recovered["code_counts"]["response_unavailable"] = len(failures)
            recovered["status"] = "partial_candidate"
        evaluation["patient"] = recovered
    progress = original["dialogue"].get("sop_progress_events", [])
    progress_outputs = []
    for decision, event in zip((row for row in original["dialogue"].get("doctor_diagnostics", [])
                                if row["status"] == "accepted"), progress):
        if not event.get("update_diagnostics"):
            continue
        raw = decision.get("model_output") or {}
        progress_outputs.append({"decision_index": decision["questions_sent"] + 1,
                                 "action_id_supplied": raw.get("action_id") is not None,
                                 "dispositions_type": type(raw.get("dispositions")).__name__,
                                 "diagnostic_codes": [item["reason"] for item in event["update_diagnostics"]]})
    diagn = {
        "progress_update_reasons": dict(Counter(item["reason"] for event in progress
                                                for item in event.get("update_diagnostics", []))),
        "progress_output_shapes": progress_outputs,
        "original_termination": behavior.get("termination"), "original_sufficiency": behavior.get("sufficiency"),
        "condition_observability": source["row"].get("execution_summary", {}).get("conditional_observability_risks", []),
        "original_record_phase_errors": original.get("phase_errors", {}),
        "remaining_record_phase_errors": phase_errors,
        "changes": actions,
        "extra_cost": _phase_cost(calls.rows),
    }
    values = lambda r, e: {
        "cqcr": e["coverage"]["cqcr"], "record_rate": (r["record_score"] or {}).get("record_rate"),
        "record_available": r["doctor_record"] is not None,
        "capture_rate": (r["capture"] or {}).get("capture_rate"),
        "evidence_retention": (r["record_score"] or {}).get("evidence_retention"),
        "necessary_followup_recall": e["behavior"]["measures"].get("necessary_followup_recall"),
        "followup_counts": e["behavior"].get("followup_counts"),
        "patient_reviews": [e["patient"].get("validated_turns"), e["patient"].get("planned_turns")],
    }
    diagn.update(old=values(original, audited), new=values(record, evaluation))
    ranking = evaluation["behavior"].get("tasks", {})
    diagn["remaining_followup_errors"] = {task: ranking.get(task, {}).get("errors", {}) for task in ("followups", "fulfillment")}
    diagn["remaining_patient_errors"] = evaluation["patient"].get("errors", {})
    return {"record": record, "evaluation": evaluation, "auxiliary_diagnostics": diagn,
            "private_retry": {"calls": calls.rows, "parsed_record_outputs": parsed_records}}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("project-root", "comparison-dir", "original-run-dir", "pilot", "out", "key-questions"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--case-packet", type=Path)
    parser.add_argument("--freeze-only", action="store_true")
    args = parser.parse_args()
    try:
        out = _destination(args.out, args.pilot, args.project_root)
        source, mapping, provenance = load_source(args.comparison_dir)
        cases, _ = select_cases(args.case_packet, args.original_run_dir, provenance["sop_input_sha256"], None, True, [])
        ids = {case["case_id"] for case in cases}
        frozen_file = args.pilot / "case_evaluation_targets.json"
        targets, targets_sha = read_frozen(frozen_file)
        if (len(ids) != 11 or any(targets.get(key) != value for key, value in provenance.items())
                or any(targets["cases"][case["case_id"]]["reference_sha256"] != _digest(case["facts"]) for case in cases)):
            raise ValueError("冻结病例集合或冻结 SOP 来源不一致。")
        key_file = _destination(args.key_questions, args.pilot, args.project_root)
        freeze_catalog(frozen_file, key_file, ids)
        spec, key_sha = read_frozen(key_file)
        validate_frozen_catalog(spec, ids)
        key_cases = validate_key_questions(spec, targets, targets_sha)
        if args.freeze_only:
            print(f"{key_file} · SHA256 {key_sha}")
            return
        bundle = pilot_bundle(args.pilot, targets, targets_sha)
        identity = {"pilot_report_sha256": bundle["report_sha256"], "core_sha256": bundle["core_sha256"],
                    "targets_sha256": targets_sha, "key_questions_sha256": key_sha, "code": _provenance()}
        labels = {field["id"]: field["label"] for field in source["fields"]}
        plan = bundle["plan"]
        index = {scene["case_id"]: scene for scene in plan["scenes"]}
        rows, checkpoints = [], {}
        with session_write_lock(out / "review_plan.json"):
            path = out / "review_plan.json"
            if path.exists() and read_frozen(path)[0] != identity:
                raise ValueError("原复评目录的来源或程序版本不一致。")
            if not path.exists():
                write_json(path, identity)
            for (case, arm, _), archived in bundle["scenes"].items():
                key = archived["row"]["scene_key"]
                result, _ = _checkpoint(out / "scenes" / f"{key}.json", {
                    "plan_sha256": digest_file(path), "review_sha256": archived["review_sha256"],
                    "evaluation_sha256": archived["evaluation_sha256"]},
                    lambda: review_scene(archived, targets["cases"][case], labels, Calls(plan["setup"], index[case]["seed"])))
                record, evaluation = result["record"], result["evaluation"]
                row = _shape_row(record, index[case], arm, key, targets["cases"][case], evaluation, key_cases[case])
                row["cohort"] = "pilot_retrospective"
                row["execution_summary"] = _execution_summary(record, mapping, evaluation)
                row["auxiliary_diagnostics"] = result["auxiliary_diagnostics"]
                rows.append(row)
                checkpoints[key] = {**record, "evaluation": evaluation, "targets": targets["cases"][case]["targets"]}
                print(f"{len(rows)}/24 · {case} · {arm} · 辅助复评检查点", flush=True)
            report_plan = {**plan, "phase": "pilot-auxiliary-review", "auxiliary_review": identity,
                           "cohorts": {"pilot_retrospective": sorted(index)},
                           "key_questions": {"sha256": key_sha, "cases": key_cases,
                                             "review_status": spec["review_status"]}}
            write_report(out, rows, checkpoints, report_plan)
        print(out / "report.md")
    except PHASE_ERRORS as exc:
        parser.exit(1, f"冻结试跑辅助复评失败 · {exc}\n")


if __name__ == "__main__":
    main()
