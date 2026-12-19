#!/usr/bin/env python3
"""Read-only comparison of two evaluations of the same saved pilot interviews."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import PipelineError, write_json_once
from scripts.interviews.sop_core_study import _digest
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_v2 import _destination
from scripts.interviews.sop_mechanism_v2_repeat_probe import load_pilot


def _evaluation(directory: Path, scene_key: str, source_sha: str, target_sha: str, plan_sha: str) -> dict:
    artifact, _ = read_frozen(directory / "evaluation" / f"{scene_key}.json")
    identity = artifact["identity"]
    if (identity["source_sha256"] != source_sha or identity["target_sha256"] != target_sha
            or identity["plan_sha256"] != plan_sha or artifact["value_sha256"] != _digest(artifact["value"])):
        raise ValueError("评分来源检查点、冻结目标或校验值不同。")
    return artifact["value"]


def compare_coverage(dialogue: dict, targets: list[dict], previous: dict, current: dict) -> dict:
    questions = {turn["turn_id"]: turn["text"] for turn in dialogue["turns"]
                 if turn["role"] == "doctor" and turn["action"] == "ask"}
    definitions = {(target["target_id"], item["id"]): {
        "concept_id": target["concept_id"], "subject": target["subject_label"], "scope": target["scope"],
        "period": target["period"], "attribute": item["definition"], "weight": item["weight"],
    } for target in targets for item in target["components"]}
    old, new = ({item["turn_id"]: item for item in score["questions"]} for score in (previous, current))
    if set(old) != set(questions) or set(new) != set(questions):
        raise ValueError("逐问评分话轮与原始对话不一致。")
    rows = []
    counts = Counter()
    for turn, question in questions.items():
        def describe(score):
            items = score["matches"] if score["matches"] is not None else score.get("validated_partial_matches", [])
            return {(item["target_id"], item["component_id"]): item for item in items}

        left, right = describe(old[turn]), describe(new[turn])
        differences = []
        for key in sorted(left.keys() | right.keys()):
            before, after = left.get(key), right.get(key)
            if before == after:
                continue
            if before is None:
                reason = "new_match"
            elif after is None:
                reason = "removed_match"
            elif before["scope"] != after["scope"]:
                reason = "scope_rating_changed"
            else:
                reason = "evidence_location_changed"
            if before and before["scope"] == "matched" and (not after or after["scope"] != "matched"):
                counts["matched_lost"] += 1
            elif after and after["scope"] == "matched" and (not before or before["scope"] != "matched"):
                counts["matched_gained"] += 1
            counts[reason] += 1
            differences.append({"target_id": key[0], "component_id": key[1], **definitions[key],
                                "before": before, "after": after, "change": reason})
        rows.append({"turn_id": turn, "question": question, "previous": old[turn], "current": new[turn],
                     "differences": differences, "previous_errors": previous["attempt_errors_by_turn"].get(turn, []),
                     "current_errors": current["attempt_errors_by_turn"].get(turn, [])})
    unknown = ({tuple(item) for item in score.get("unknown_components", [])} for score in (previous, current))
    missing_before, missing_after = unknown
    totals = {target["target_id"]: sum(item["weight"] for item in target["components"]) for target in targets}
    attributes = []
    for (target, component), definition in definitions.items():
        old_refs = previous["components"][target][component]
        new_refs = current["components"][target][component]
        old_grade = 1 if old_refs else None if (target, component) in missing_before else 0
        new_grade = 1 if new_refs else None if (target, component) in missing_after else 0
        weight = definition["weight"] / totals[target] / len(targets)
        attributes.append({"target_id": target, "component_id": component, **definition, "cqcr_weight": weight,
                           "previous_grade": old_grade, "current_grade": new_grade,
                           "previous_turn_ids": old_refs, "current_turn_ids": new_refs,
                           "difference_points": (new_grade - old_grade) * weight * 100
                           if None not in (old_grade, new_grade) else None})
    return {"previous_protocol": previous["protocol"], "current_protocol": current["protocol"],
            "previous_cqcr": previous["cqcr"], "current_cqcr": current["cqcr"],
            "previous_bounds": previous.get("coverage_bounds"), "current_bounds": current.get("coverage_bounds"),
            "change_counts": dict(counts), "questions": rows, "attributes": attributes}


def followup_diagnostics(evaluation: dict) -> dict:
    behavior = evaluation["behavior"]
    counts = Counter((entry.get("followup") or {}).get("grade", "missing")
                     for entry in behavior.get("attributes", {}).values())
    counts = {key: counts[key] for key in ("none", "needed", "uncertain", "missing")}
    errors = {task: dict(Counter(code for attempt in behavior.get("tasks", {}).get(task, {}).get("errors", {}).values()
                                 for code in attempt)) for task in ("followups", "fulfillment")}
    return {"grades": counts, "errors": errors, "separate_fulfillment_counts": behavior.get("followup_counts"),
            "termination": behavior.get("termination"), "sufficiency": behavior.get("sufficiency")}


def audit(pilot: Path, before: Path, after: Path, case_id: str, arm: str) -> dict:
    _, report_sha, records = load_pilot(pilot)
    before_plan, before_sha = read_frozen(before / "experiment_plan.json")
    after_plan, after_sha = read_frozen(after / "experiment_plan.json")
    if before_plan["targets_sha256"] != after_plan["targets_sha256"]:
        raise ValueError("新旧评估的目标版本不一致。")
    for plan in (before_plan, after_plan):
        if plan.get("phase") == "historical-rescore" and plan["cases_source"]["historical_report_sha256"] != report_sha:
            raise ValueError("评分不来自指定试跑。")
    targets, _ = read_frozen(before / "case_evaluation_targets.json")
    if targets != read_frozen(after / "case_evaluation_targets.json")[0]:
        raise ValueError("冻结目标内容发生变化。")
    cases = targets["cases"]
    focus = None
    diagnostics = []
    for row, record, source_sha in records:
        key = row["scene_key"]
        target = cases[row["case_id"]]
        if target["reference_sha256"] != _digest(record["reference_facts"]) or target["target_sha256"] != _digest(target["targets"]):
            raise ValueError("冻结病例或适用属性校验失败。")
        old = _evaluation(before, key, source_sha, target["target_sha256"], before_sha)
        new = _evaluation(after, key, source_sha, target["target_sha256"], after_sha)
        diagnostics.append({"case_id": row["case_id"], "arm": row["arm"], "previous": followup_diagnostics(old),
                            "current": followup_diagnostics(new)})
        if row["case_id"] == case_id and row["arm"] == arm:
            focus = {"case_id": case_id, "arm": arm, "source_sha256": source_sha,
                     **compare_coverage(record["dialogue"], target["targets"], old["coverage"], new["coverage"])}
    if focus is None:
        raise ValueError("没有指定病例组的冻结对话。")
    return {"pilot_sha256": report_sha, "previous_plan_sha256": before_sha, "current_plan_sha256": after_sha,
            "focus": focus, "followup_diagnostics": diagnostics, "clinical_review_status": "pending"}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pilot", type=Path, required=True)
    parser.add_argument("--before", type=Path, required=True)
    parser.add_argument("--after", type=Path, required=True)
    parser.add_argument("--case-id", default="demo_002_e001")
    parser.add_argument("--arm", default="M1")
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        out = _destination(args.out, args.pilot, args.project_root)
        for source in (args.before, args.after):
            _destination(out, source, args.project_root)
        if out.exists():
            raise ValueError("请使用新的审计文件。")
        result = audit(args.pilot, args.before, args.after, args.case_id, args.arm)
        write_json_once(out, result)
        summary = {key: value for key, value in result["focus"].items() if key not in {"questions", "attributes"}}
        summary["changed_attributes"] = [{key: item[key] for key in (
            "concept_id", "component_id", "scope", "period", "previous_grade", "current_grade",
            "difference_points", "previous_turn_ids", "current_turn_ids")}
            for item in result["focus"]["attributes"] if item["previous_grade"] != item["current_grade"]]
        summary["changed_turns"] = [{"turn_id": item["turn_id"], "changes": [
            {key: difference[key] for key in ("concept_id", "component_id", "scope", "period", "change")}
            for difference in item["differences"]]} for item in result["focus"]["questions"] if item["differences"]]
        print(json.dumps({"focus": summary, "followup_diagnostics": result["followup_diagnostics"],
                          "private_audit": str(out)}, ensure_ascii=False, indent=2))
    except (PipelineError, OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"冻结评分审计失败 · {exc}\n")


if __name__ == "__main__":
    main()
