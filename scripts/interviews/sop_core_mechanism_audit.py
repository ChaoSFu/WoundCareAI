#!/usr/bin/env python3
"""Audit saved core-study dialogue mechanisms without calling a model."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import secure_write
from scripts.interviews.sop_dialogue_evaluation import save_json
from scripts.interviews.sop_dialogue_runtime import _comparison_text
from scripts.interviews.sop_dialogue_scoring import _dialogue_inputs, _same_time
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_independent_scoring import _digest, _frozen_inputs, _verify_capture


BUDGET_POINTS = (0, 2, 5, 10, 15, 17, 20, 25)
ARMS = ("M0", "M1", "M2", "M3")
COST_KEYS = ("model_calls", "doctor_model_calls", "state_extraction_calls", "total_tokens",
             "prompt_tokens", "completion_tokens", "elapsed_seconds", "elapsed_question_phase",
             "elapsed_through_record_scoring", "doctor_correction_calls", "doctor_correction_seconds",
             "doctor_correction_total_tokens", "doctor_correction_prompt_tokens", "doctor_correction_completion_tokens")


def _key(row: dict) -> tuple[int, int, str]:
    key = row["case"], row["repeat"], row["arm"]
    if any(type(value) is not int or value < 1 for value in key[:2]) or key[2] not in (*ARMS, "M3_static"):
        raise ValueError("场次编号无效。")
    return key


def _index(rows: list[dict]) -> dict:
    result = {}
    for row in rows:
        key = _key(row)
        if key in result:
            raise ValueError("存在重复场次。")
        result[key] = row
    return result


def _load(source: Path, replay: Path | None) -> tuple[dict, dict, list, dict]:
    report, report_sha = read_frozen(source / "report.json")
    plan, plan_sha = read_frozen(source / "run_plan.json")
    mapping, mapping_sha = read_frozen(source / "sop_mapping.json")
    consistency, consistency_sha = read_frozen(source / "knowledge_consistency.json")
    if report["plan"] != plan or "record_replay" in report:
        raise ValueError("须提供匹配运行计划的原始报告。")
    expected = {(scene["case"], scene["repeat"], arm): scene
                for scene in plan["scenes"] for arm in scene["order"]}
    rows = _index(report["runs"])
    if rows.keys() != expected.keys():
        raise ValueError("报告场次与原计划不一致。")
    if (consistency["source_sop_sha256"] != mapping["source_sop_sha256"]
            or consistency["m2_m3_shared_knowledge_sha256"] != _digest(mapping["knowledge"])):
        raise ValueError("SOP 映射与知识一致性登记不符。")
    replay_rows = {}
    lineage = {"source_report_sha256": report_sha, "source_run_plan_sha256": plan_sha,
               "mapping_sha256": mapping_sha, "knowledge_consistency_sha256": consistency_sha}
    if replay:
        other, replay_sha = read_frozen(replay / "report.json")
        identity = other["record_replay"]
        if (other["plan"] != plan or identity["source_report_sha256"] != report_sha
                or identity["source_run_plan_sha256"] != plan_sha):
            raise ValueError("终稿复评与原报告不一致。")
        replay_rows = _index(other["runs"])
        if replay_rows.keys() != expected.keys():
            raise ValueError("终稿复评缺少计划场次。")
        lineage["record_replay_report_sha256"] = replay_sha
    runs = []
    for key, row in rows.items():
        name = f"{key[0]:04d}-{key[1]:02d}-{key[2]}.json"
        checkpoint, sha = read_frozen(source / "review" / name)
        if (_key(checkpoint) != key or checkpoint["case_id"] != plan["cases"][key[0] - 1]["case_id"]
                or checkpoint["seed"] != expected[key]["seed"]
                or row["status"] != checkpoint["dialogue"]["status"]
                or row["stop_reason"] != checkpoint["dialogue"]["stop_reason"]):
            raise ValueError(f"原检查点和运行计划不一致 · {name}")
        capture = checkpoint.get("capture")
        if capture:
            _, _, hashes = _frozen_inputs({"facts": checkpoint["reference_facts"]}, checkpoint["dialogue"])
            _verify_capture(capture, hashes)
            if (capture["correct_capture"] != row["measures"].get("correct_capture")
                    or row["reference_sha256"] != _digest(checkpoint["reference_facts"])):
                raise ValueError(f"原采集评价和报告不一致 · {name}")
        record_checkpoint = checkpoint
        if replay:
            saved, _ = read_frozen(replay / "review" / name)
            if (saved["record_replay"]["source_checkpoint_sha256"] != sha
                    or any(saved.get(field) != checkpoint.get(field)
                           for field in ("dialogue", "reference_facts", "capture"))
                    or (checkpoint.get("doctor_record") is not None and
                        checkpoint["doctor_record"] != saved.get("doctor_record"))):
                raise ValueError(f"终稿复评修改了冻结内容 · {name}")
            record_checkpoint = saved
        scoring = record_checkpoint.get("record_score") or {}
        if scoring.get("record_sha256") is not None and scoring["record_sha256"] != _digest(
                record_checkpoint.get("doctor_record")):
            raise ValueError(f"终稿评分与记录校验值不一致 · {name}")
        if scoring.get("capture_sha256") is not None and scoring["capture_sha256"] != (
                capture or {}).get("capture_sha256"):
            raise ValueError(f"终稿评分的采集校验值不一致 · {name}")
        runs.append((row, checkpoint, record_checkpoint, sha))
    return plan, mapping, runs, lineage


def _rule_candidates(text: str, mapping: dict) -> list[dict]:
    rules = [*mapping["rules"], mapping["closing_rule"]]
    return [{"source_step_id": rule["source_step_id"], "rule_id": rule["executable_rule_id"],
             "kind": rule.get("kind", "closing"), "field": rule.get("field")}
            for rule in rules if _comparison_text(rule["original_prompt"]) == _comparison_text(text)]


def loop_detail(row: dict, run: dict, mapping: dict, max_questions: int) -> dict:
    dialogue = run["dialogue"]
    turns = dialogue["turns"]
    labels = {item["turn_id"]: item.get("annotation") for item in row.get("questions", [])}
    candidates = {item["turn_id"]: item for item in row.get("questions", [])}
    questions = []
    for index, turn in enumerate(turns):
        if (turn["role"], turn["action"]) != ("doctor", "ask"):
            continue
        answer = turns[index + 1] if index + 1 < len(turns) and turns[index + 1]["role"] == "patient" else None
        annotation = labels.get(turn["turn_id"])
        questions.append({
            "turn_id": turn["turn_id"], "text": turn["text"], "answer_turn_id": answer["turn_id"] if answer else None,
            "answer_text": answer["text"] if answer else None,
            "source_template_exact_matches": _rule_candidates(turn["text"], mapping) if row["arm"] == "M2" else [],
            "source_template_field_candidates": [
                {"source_step_id": rule["source_step_id"], "kind": rule["kind"], "field": rule["field"]}
                for rule in mapping["rules"] if annotation and rule["field"] in annotation.get("fields", [])
            ] if row["arm"] == "M2" else [],
            "saved_annotation": annotation, "first_cited_correct_fact_numbers":
                candidates.get(turn["turn_id"], {}).get("first_cited_correct_facts"),
        })
    final = questions[-2:]
    same = len(final) == 2 and _comparison_text(final[0]["text"]) == _comparison_text(final[1]["text"])
    flags = dialogue.get("doctor_flags", [])
    diagnostics = dialogue.get("doctor_attempts")
    if diagnostics is None:
        diagnostics = dialogue.get("doctor_diagnostics")
    facts = row.get("facts", [])
    final_answer_ids = {item["answer_turn_id"] for item in final}
    confirmed_before_stop = [item["number"] for item in facts if item.get("automatic_capture_grade") == "correct"]
    evidenced_last_topic = [item["number"] for item in facts if item.get("automatic_capture_grade") == "correct"
                            and final_answer_ids.intersection(item.get("scorer_evidence_turns", []))]
    return {
        "case_id": run["case_id"], "case": row["case"], "repeat": row["repeat"], "arm": row["arm"],
        "status": row["status"], "stop_reason": row["stop_reason"], "failure_stage": dialogue.get("failure_stage"),
        "questions_used": len(questions), "remaining_questions": max_questions - len(questions),
        "loop_detected": row["stop_reason"] in {"loop_guard", "repeat_recovery_failed"}
        or any(flag.get("reason") == "doctor_repeated_question" for flag in flags),
        "last_two_accepted_exact_repeat": same,
        "doctor_flags": flags, "patient_actor_flags": dialogue.get("actor_flags", []),
        "rejected_output_availability": "saved_attempt_log" if diagnostics is not None else "not_saved_in_checkpoint",
        "attempts": diagnostics,
        "legacy_response_correction_reconstructed_from_flags": [
            {"reason": flag["reason"]} for flag in flags if flag.get("code") == "doctor_response_retried"
            and flag.get("reason")
        ],
        "questions": questions,
        "opening": next((turn["text"] for turn in turns if turn["action"] == "opening"), None),
        "capture_correct_fact_numbers": confirmed_before_stop,
        "last_two_answers_cited_correct_fact_numbers": evidenced_last_topic,
        "unaddressed_reference_fields_candidate": row.get("review", {}).get("unaddressed_reference_fields"),
        "reference_fact_candidates": facts,
        "semantic_repeat_and_sufficiency_review": "pending_review",
    }


def _resolved(state: dict) -> bool:
    return (state["applicability"] == "not_applicable"
            or (state["applicability"] == "applicable" and state["assertion"] in {"present", "absent"}
                and state["completeness"] == "complete"))


def _field_confirmed(states: list[dict], field: str) -> bool:
    states = [state for state in states if state["concept_id"] == field
              and state["wound_scope"] == "current" and state["evidence_refs"]]
    return any(_resolved(state) for state in states) and not any(
        state["assertion"] in {"uncertain", "conflicting", "unknown", "declined"} and not _resolved(state)
        for state in states
    )


def execution_detail(row: dict, run: dict, mapping: dict) -> dict:
    dialogue = run["dialogue"]
    rules = {rule["executable_rule_id"]: rule for rule in [*mapping["rules"], mapping["closing_rule"]]}
    turns = {turn["turn_id"]: turn for turn in dialogue["turns"]}
    qrows = {item["question_number"]: item for item in row.get("questions", [])}
    trace = dialogue.get("trace", [])
    final_states = dialogue.get("states") or []
    state_assessed = dialogue.get("states") is not None
    events, contribution, confirmed_asks, proactive = [], Counter(), [], []
    asked, seen = Counter(), set()
    for event in trace:
        rule = rules.get(event.get("executable_rule_id"))
        if rule:
            seen.add(rule["executable_rule_id"])
        kind = rule.get("kind", "closing") if rule else event["action"]
        if event["action"] == "ask":
            asked[kind] += 1
            field = event.get("target_field")
            if field and _field_confirmed(event.get("state_before") or [], field):
                confirmed_asks.append({"rule_id": event["executable_rule_id"], "field": field,
                                       "turn_id": event["turn_id"], "kind": kind,
                                       "source_reuse_confirmed": rule.get("reuse_confirmed") if rule else None})
        for update in event.get("state_update", {}).get("accepted", []):
            if event.get("target_field") != update["target"]["concept_id"]:
                proactive.append({"turn_id": update["proposal"]["turn_id"], "field": update["target"]["concept_id"],
                                  "question_rule": event.get("executable_rule_id"),
                                  "candidate": update["proposal"]})
        events.append({**event, "kind": kind,
                       "original_condition": rule.get("original_condition") if rule else None})
    for fact in row.get("facts", []):
        if fact.get("automatic_capture_grade") != "correct":
            continue
        position = fact.get("first_cited_at_question")
        if position == 0:
            category = "opening"
        elif position in qrows:
            turn = turns[qrows[position]["turn_id"]]
            rule = rules.get(turn.get("executable_rule_id"))
            category = rule.get("kind", "closing") if rule else "unlocated"
        else:
            category = "unlocated"
        contribution[category] += 1
    handoffs = []
    captures = Counter(fact["field"] for fact in row.get("facts", []) if fact.get("automatic_capture_grade") == "correct")
    for handoff in dialogue.get("handoff") or []:
        field = handoff["field"]
        scoped = [state for state in final_states if state["concept_id"] == field]
        handoffs.append({**handoff, "field_states": scoped, "correct_capture_fact_count": captures[field],
                         "captured_but_handed_off_candidate": bool(captures[field])})
    return {
        "case_id": run["case_id"], "repeat": row["repeat"], "arm": row["arm"],
        "asked_by_kind": dict(asked), "action_counts": dict(Counter(event["action"] for event in trace)),
        "rules_not_reached": sorted(set(rules) - seen), "events": events,
        "confirmed_field_questions": confirmed_asks, "other_field_observation_candidates": proactive,
        "first_cited_correct_facts_by_question_kind": dict(contribution),
        "handoff": handoffs if state_assessed else None, "final_states": final_states if state_assessed else None,
        "state_assessed": state_assessed,
        "initial_chart_items": len(dialogue.get("initial_chart", [])),
    }


def budget_curves(runs: list, budgets: list[int]) -> list[dict]:
    result = []
    for arm in dict.fromkeys(row["arm"] for row, *_ in runs):
        rows = [row for row, *_ in runs if row["arm"] == arm]
        openings = {(row["case"], row["repeat"]) for row, run, *_ in runs if row["arm"] == arm
                    and any(turn["action"] == "opening" for turn in run["dialogue"]["turns"])}
        usable = [row for row in rows if row.get("cumulative_capture")]
        for budget in budgets:
            observed = [row for row in rows if (row.get("measures", {}).get("questions") or 0) >= budget
                        and (row["case"], row["repeat"]) in openings]
            scored = [row for row in usable if len(row["cumulative_capture"]) > budget]
            carried = [row for row in usable if len(row["cumulative_capture"]) <= budget]
            carry_values = [row["cumulative_capture"][min(budget, len(row["cumulative_capture"]) - 1)]
                            for row in usable]
            observed_values = [row["cumulative_capture"][budget] for row in scored]
            result.append({
                "arm": arm, "budget": budget, "planned_runs": len(rows),
                "scored_runs": len(usable), "reached_budget_runs": len(observed),
                "observed_scored_runs": len(scored), "carried_scored_runs": len(carried),
                "carry_forward_mean_correct": mean(carry_values) if carry_values else None,
                "observed_conditional_mean_correct": mean(observed_values) if observed_values else None,
            })
    return result


def _record_loss(run: dict, record_run: dict) -> list[dict]:
    capture = run.get("capture") or {}
    scored = record_run.get("record_score") or {}
    cap = {item["fact_id"]: item for item in capture.get("fact_ratings", [])}
    ratings = {item["fact_id"]: item for item in scored.get("fact_ratings", [])}
    record = record_run.get("doctor_record") or {}
    chart_ids = {item["chart_id"] for item in run["dialogue"].get("initial_chart", [])}
    _, items = _dialogue_inputs({"doctor_record": record}, chart_ids)
    records = {item["record_id"]: item for item in items}
    references = {f"{prefix}_{i:02d}": item.get("turn_ids", [])
                  for section, prefix in (("entries", "entry"), ("handoff", "handoff"))
                  for i, item in enumerate(record.get(section, []), 1)}
    patients = {turn["turn_id"]: turn for turn in run["dialogue"]["turns"] if turn["role"] == "patient"}
    out = []
    for index, fact in enumerate((fact for fact in run["reference_facts"] if fact["scorable"]), 1):
        captured = cap.get(fact["id"], {})
        rating = ratings.get(fact["id"], {})
        dialogue_status = (captured.get("dialogue") or {}).get("status")
        grade = (rating.get("record") or {}).get("status")
        supported = rating.get("supported_record_status")
        evidence = (rating.get("record") or {}).get("evidence", [])
        candidates = [item for item in items if item.get("field") == fact["field"]]
        cited = [records[item["record_id"]] for item in evidence if item["record_id"] in records
                 and item["record_id"] != "summary"]
        codes = []
        if dialogue_status == "correct" and (supported != "correct" or rating.get("counted_from_chart")):
            if not record:
                codes.append("unresolved_requires_review")
            elif rating.get("rating_status") == "failed":
                codes.append("evaluator_error")
            elif grade == "missing":
                codes.append("omitted_from_record")
            else:
                if any(item.get("field", fact["field"]) != fact["field"] for item in cited):
                    codes.append("wrong_field")
                if any(item.get("scope", fact.get("scope")) != fact.get("scope") for item in cited):
                    codes.append("wrong_scope")
                if any(not _same_time(item, fact) for item in cited):
                    codes.append("wrong_temporal_status")
                if fact.get("state") in {"present", "absent"} and any(
                        "state" in item and item["state"] != fact["state"] for item in cited):
                    codes.append("reference_state_mismatch")
                if grade == "wrong" and not codes:
                    codes.append("wrong_value")
                if grade in {"correct", "partial"} and not rating.get("dialogue_support"):
                    codes.append("missing_evidence_reference")
                if any(ref not in patients and ref not in chart_ids for item in cited
                       for ref in references.get(item["record_id"], [])):
                    codes.append("invalid_evidence_reference")
                if not codes:
                    codes.append("unresolved_requires_review")
        pointers = (captured.get("dialogue") or {}).get("evidence", [])
        capture_turn_ids = {pointer["turn_id"] for pointer in pointers if pointer["turn_id"] in patients}
        cited_turn_ids = {turn_id for item in cited for turn_id in references.get(item["record_id"], [])}
        # Compare the saved capture anchors to cited structured entries only. Another patient turn may support the fact.
        capture_turn_not_linked = (capture_turn_ids.isdisjoint(cited_turn_ids)
                                   if dialogue_status == "correct" and capture_turn_ids and cited else None)
        out.append({
            "case_id": run["case_id"], "case": run["case"], "repeat": run["repeat"], "arm": run["arm"],
            "fact_number": index, "field": fact["field"], "reference_fact": fact,
            "capture_status": dialogue_status, "record_grade": grade, "supported_record_status": supported,
            "record_rating_status": rating.get("rating_status"), "counted_from_chart": rating.get("counted_from_chart"),
            "retained": (supported == "correct" and not rating.get("counted_from_chart"))
            if dialogue_status == "correct" and supported is not None else None,
            "capture_turn_not_linked_in_cited_record": capture_turn_not_linked,
            "record_present": bool(record_run.get("doctor_record")), "stored_capture_evidence": pointers,
            "patient_turns": [patients[pointer["turn_id"]] for pointer in pointers if pointer["turn_id"] in patients],
            "summary": record.get("summary"), "candidate_records": [
                {**item, "turn_ids": references.get(item["record_id"], [])} for item in candidates],
            "rating": rating, "candidate_loss_codes": codes, "review_status": "pending_review",
        })
    return out


def record_summary(runs: list) -> dict:
    groups = defaultdict(dict)
    for row, original, record, _ in runs:
        groups[(row["case"], row["repeat"])][row["arm"]] = record.get("record_score") or {}
    arms = dict.fromkeys(row["arm"] for row, *_ in runs)
    common = [key for key, group in groups.items() if all(
        group.get(arm, {}).get("record_rate") is not None for arm in arms)]
    output = {"all_arm_common_scored_cases": [list(key) for key in common], "arms": {}}
    for arm in arms:
        selected = [(row, cp) for row, _, cp, _ in runs if row["arm"] == arm]
        scores = [cp.get("record_score") or {} for _, cp in selected]
        eligible = sum(row["measures"].get("eligible", 0) for row, _ in selected)
        valid_ratings = sum(item.get("rating_status") == "complete" for score in scores
                            for item in score.get("fact_ratings", []))
        def values(key):
            return [score[key] for score in scores if score.get(key) is not None]
        supported = values("record_rate")
        semantic = [score["semantically_correct_record"] / score["eligible"] for score in scores
                    if score.get("semantically_correct_record") is not None and score["eligible"]]
        retention = values("evidence_retention")
        count = len(selected)
        missing = count - len(supported)
        output["arms"][arm] = {
            "planned_runs": count, "record_generated": sum(cp.get("doctor_record") is not None for _, cp in selected),
            "complete_supported_scoring_runs": len(supported),
            "partial_fact_scoring_runs": sum(score.get("record_fact_rating_status") == "partial" for score in scores),
            "complete_claim_audit_runs": sum(score.get("record_claim_issue_status") == "complete" for score in scores),
            "valid_fact_ratings": valid_ratings, "eligible_facts": eligible,
            "semantic_coverage_macro": mean(semantic) if semantic else None, "semantic_scored_runs": len(semantic),
            "supported_coverage_macro": mean(supported) if supported else None,
            "evidence_retention_macro": mean(retention) if retention else None, "retention_scored_runs": len(retention),
            "common_case_supported_coverage_macro": mean(groups[key][arm]["record_rate"] for key in common)
            if common else None,
            "supported_coverage_worst_best_all_plan": [sum(supported) / count, (sum(supported) + missing) / count],
        }
    return output


def _csv(path: Path, rows: list[dict], keys: list[str]):
    stream = io.StringIO()
    writer = csv.DictWriter(stream, fieldnames=keys, extrasaction="ignore")
    writer.writeheader()
    writer.writerows({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (dict, list)) else value
                      for key, value in row.items()} for row in rows)
    secure_write(path, stream.getvalue())


def _format(value):
    return "—" if value is None else f"{value:.3f}" if isinstance(value, float) else str(value)


def audit(source: Path, out: Path, replay: Path | None = None) -> dict:
    source, out = source.resolve(), out.resolve()
    replay = replay.resolve() if replay else None
    if any(out == path or path in out.parents for path in (source, replay) if path):
        raise ValueError("审计输出须位于原运行及复评目录之外。")
    plan, mapping, runs, lineage = _load(source, replay)
    max_questions = plan["setup"]["max_questions"]
    loops, execution, losses, fields, costs = [], [], [], [], []
    for row, run, record, sha in runs:
        if row["arm"] in ARMS[:3]:
            loops.append(loop_detail(row, run, mapping, max_questions))
        if row["arm"] in ("M3", "M3_static"):
            execution.append(execution_detail(row, run, mapping))
        losses.extend(_record_loss(run, record))
        fields.extend({"case_id": run["case_id"], "repeat": row["repeat"], "arm": row["arm"],
                       "field": fact["field"], "fact_number": fact["number"],
                       "first_cited_at_question": fact.get("first_cited_at_question"),
                       "capture_grade": fact.get("automatic_capture_grade")} for fact in row.get("facts", []))
        costs.append({"case_id": run["case_id"], "repeat": row["repeat"], "arm": row["arm"],
                      **{key: row.get("measures", {}).get(key) for key in COST_KEYS},
                      "elapsed_record_replay_cost": (record.get("record_replay") or {}).get("cost"),
                      "source_checkpoint_sha256": sha})
    budget_points = list(range(max_questions + 1))
    points = budget_curves(runs, budget_points)
    requested = [point for point in points if point["budget"] in BUDGET_POINTS]
    areas = {}
    for arm in dict.fromkeys(row["arm"] for row, *_ in runs):
        values = [point["carry_forward_mean_correct"] for point in points if point["arm"] == arm]
        areas[arm] = (sum((left + right) / 2 for left, right in zip(values, values[1:]))
                      if all(value is not None for value in values) else None)
    record = record_summary(runs)
    peers = defaultdict(dict)
    for row, *_ in runs:
        peers[(row["case"], row["repeat"])][row["arm"]] = row
    matched_horizons = []
    for (case, repeat), items in peers.items():
        textual, executable = items.get("M2"), items.get("M3")
        if not textual or not executable or not textual.get("cumulative_capture") or not executable.get("cumulative_capture"):
            continue
        limit = min(len(textual["cumulative_capture"]), len(executable["cumulative_capture"])) - 1
        first, second = textual["cumulative_capture"], executable["cumulative_capture"]
        matched_horizons.append({
            "case_id": plan["cases"][case - 1]["case_id"], "repeat": repeat, "shared_actual_questions": limit,
            "M2_at_shared_horizon": first[limit], "M3_at_shared_horizon": second[limit],
            "M2_later_correct": first[-1] - first[limit], "M3_later_correct": second[-1] - second[limit],
        })
    stop_counts = {arm: dict(Counter(row["stop_reason"] for row, *_ in runs if row["arm"] == arm))
                   for arm in dict.fromkeys(row["arm"] for row, *_ in runs)}
    out.mkdir(mode=0o700, parents=True, exist_ok=False)
    save_json(out / "loop_failure_analysis.json", {"runs": loops, "lineage": lineage})
    _csv(out / "loop_failure_summary.csv", loops, ["case_id", "repeat", "arm", "status", "stop_reason",
         "questions_used", "remaining_questions", "loop_detected", "last_two_accepted_exact_repeat",
         "rejected_output_availability", "last_two_answers_cited_correct_fact_numbers",
         "unaddressed_reference_fields_candidate"])
    loop_lines = ["# 循环停止审计", "", "仅复用已保存问答和自动判定。历史检查点缺少被拒绝输出时列为缺失。"
                  "末两问重复和候选字段无法单独证实合理澄清或模型理解。", "",
                  "| 病例 | 组别 | 停止原因 | 已问 | 剩余 | 末两问重复 | 保存拒绝日志 |",
                  "| --- | --- | --- | ---: | ---: | --- | --- |"]
    for item in loops:
        loop_lines.append("| " + " | ".join(map(str, (item["case_id"], item["arm"], item["stop_reason"],
                          item["questions_used"], item["remaining_questions"],
                          item["last_two_accepted_exact_repeat"], item["rejected_output_availability"]))) + " |")
    loop_totals = {}
    for arm in ARMS[:3]:
        items = [item for item in loops if item["arm"] == arm and item["loop_detected"]]
        loop_totals[arm] = {
            "loop_affected": len(items),
            "last_two_accepted_exact_repeat": sum(item["last_two_accepted_exact_repeat"] for item in items),
            "missing_rejected_logs": sum(item["attempts"] is None for item in items),
            "mean_unused_budget": mean(item["remaining_questions"] for item in items) if items else None,
            "patient_actor_flag_counts": dict(Counter(flag["code"] for item in items
                                                     for flag in item["patient_actor_flags"])),
        }
    loop_lines.extend(["", "## 各组循环统计", "",
                       "| 组别 | 循环涉及场次 | 末两问完全重复 | 缺拒绝日志 | 平均剩余预算 |",
                       "| --- | ---: | ---: | ---: | ---: |"])
    for arm, item in loop_totals.items():
        loop_lines.append("| " + " | ".join(map(_format, [arm, item["loop_affected"],
            item["last_two_accepted_exact_repeat"], item["missing_rejected_logs"], item["mean_unused_budget"]])) + " |")
    secure_write(out / "loop_failure_analysis.md", "\n".join(loop_lines) + "\n")
    save_json(out / "execution_analysis.json", {"runs": execution, "lineage": lineage})
    handoffs = [{"case_id": run["case_id"], "repeat": run["repeat"], "arm": run["arm"], **item}
                for run in execution for item in run["handoff"] or []]
    _csv(out / "state_handoff.csv", handoffs, ["case_id", "repeat", "arm", "field", "reason",
         "correct_capture_fact_count", "captured_but_handed_off_candidate", "field_states"])
    _csv(out / "budget_curves.csv", points, ["arm", "budget", "planned_runs", "scored_runs", "reached_budget_runs",
         "observed_scored_runs", "carried_scored_runs", "carry_forward_mean_correct", "observed_conditional_mean_correct"])
    _csv(out / "first_fact_evidence.csv", fields, ["case_id", "repeat", "arm", "field", "fact_number",
         "first_cited_at_question", "capture_grade"])
    _csv(out / "runtime_costs.csv", costs, ["case_id", "repeat", "arm", *COST_KEYS,
         "elapsed_record_replay_cost", "source_checkpoint_sha256"])
    save_json(out / "record_loss_detail.json", {"facts": losses, "lineage": lineage})
    _csv(out / "record_loss.csv", losses, ["case_id", "repeat", "arm", "fact_number", "field", "capture_status",
         "record_grade", "record_rating_status", "supported_record_status", "counted_from_chart",
         "retained", "capture_turn_not_linked_in_cited_record", "candidate_loss_codes", "review_status"])
    cost_summary = {}
    for arm in dict.fromkeys(row["arm"] for row, *_ in runs):
        arm_costs = [row for row in costs if row["arm"] == arm]
        cost_summary[arm] = {}
        for key in COST_KEYS:
            values = [row[key] for row in arm_costs if row[key] is not None]
            cost_summary[arm][key] = {"available_runs": len(values), "total": sum(values) if values else None,
                                      "mean": mean(values) if values else None}
    overview = {"schema": "sop-core-mechanism-audit/v1", "lineage": lineage,
                "scenes": len(runs), "stop_reason_counts": stop_counts, "loop_summary": loop_totals, "budget_points": requested,
                "m2_m3_matched_actual_horizons": matched_horizons,
                "carry_forward_auc_facts_times_questions": areas, "record": record, "runtime_cost_summary": cost_summary,
                "record_loss_candidate_counts": {arm: dict(Counter(
                    code for fact in losses if fact["arm"] == arm for code in fact["candidate_loss_codes"]))
                    for arm in stop_counts},
                "execution_summary": [{
                    "case_id": run["case_id"], "arm": run["arm"], "asked_by_kind": run["asked_by_kind"],
                    "action_counts": run["action_counts"],
                    "confirmed_field_asks": len(run["confirmed_field_questions"]) if run["state_assessed"] else None,
                    "other_field_observation_candidates": len(run["other_field_observation_candidates"])
                    if run["state_assessed"] else None,
                    "first_cited_correct_facts_by_question_kind": run["first_cited_correct_facts_by_question_kind"],
                    "handoff_count": len(run["handoff"]) if run["state_assessed"] else None,
                    "captured_but_handed_off_candidates": sum(item["captured_but_handed_off_candidate"]
                                                               for item in run["handoff"]) if run["state_assessed"] else None
                } for run in execution]}
    save_json(out / "mechanism_audit.json", overview)
    lines = ["# 冻结问诊机制审计", "",
             f"共读取 {len(runs)} 场原问诊。未调用模型。终稿损失分类与状态充分性均为待审核候选。", "",
             "累计正确事实采用最终正确评分的首条有效引用位置。条件到达统计有选择效应。"
             "提前停止后的计数延用至共同上限。未定位的采集评分保持缺失。", "",
             "## 终稿覆盖", "",
             "| 组别 | 生成 | 有分 | 语义覆盖 | 证据支持覆盖 | 留存 | 共同有分 | 全计划最差 | 全计划最好 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, item in record["arms"].items():
        lines.append("| " + " | ".join(map(_format, [arm, item["record_generated"],
                     item["complete_supported_scoring_runs"], item["semantic_coverage_macro"],
                     item["supported_coverage_macro"], item["evidence_retention_macro"],
                     item["common_case_supported_coverage_macro"], *item["supported_coverage_worst_best_all_plan"]])) + " |")
    lines.extend(["", f"各组共同有终稿覆盖评分的配对病例轮次 {len(record['all_arm_common_scored_cases'])}。",
                  "", "| 组别 | 部分事实评分场次 | 事实评分通过/计划事实 | 无据审查完整场次 | 留存有分场次 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for arm, item in record["arms"].items():
        lines.append("| " + " | ".join(map(_format, [arm, item["partial_fact_scoring_runs"],
            f"{item['valid_fact_ratings']}/{item['eligible_facts']}", item["complete_claim_audit_runs"],
            item["retention_scored_runs"]])) + " |")
    lines.extend(["", "## 停止原因", "", "| 组别 | 各结束原因计数 | 循环涉及场次 | 循环缺拒绝日志 |",
                  "| --- | --- | ---: | ---: |"])
    for arm, counts in stop_counts.items():
        loops_for_arm = loop_totals.get(arm, {})
        lines.append("| " + " | ".join(map(_format, [arm,
            ", ".join(f"{reason} {count}" for reason, count in counts.items()),
            loops_for_arm.get("loop_affected"), loops_for_arm.get("missing_rejected_logs")])) + " |")
    lines.extend(["", "## 等预算累计采集", "",
                  "| 组别 | 问数 | 延用均值 | 实际到达 | 条件均值 | 有分延用场次 | 有分总场次 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for point in requested:
        lines.append("| " + " | ".join(map(_format, [point["arm"], point["budget"],
            point["carry_forward_mean_correct"], point["reached_budget_runs"],
            point["observed_conditional_mean_correct"], point["carried_scored_runs"], point["scored_runs"]])) + " |")
    if matched_horizons:
        lines.extend(["", "## M2 与 M3 实际共同问数", "",
                      "| 病例 | 共同问数 | M2 此时采集 | M3 此时采集 | M2 后续新增 | M3 后续新增 |",
                      "| --- | ---: | ---: | ---: | ---: | ---: |"])
        for item in matched_horizons:
            lines.append("| " + " | ".join(map(str, [item["case_id"], item["shared_actual_questions"],
                item["M2_at_shared_horizon"], item["M3_at_shared_horizon"],
                item["M2_later_correct"], item["M3_later_correct"]])) + " |")
    lines.extend(["", "全共同预算范围内的延用曲线面积（事实数 × 提问次数）", "",
                  "| 组别 | 面积 | 模型调用总数 | 总 token（有分场次） | 纠错模型调用总数 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for arm, area in areas.items():
        cost = cost_summary[arm]
        lines.append("| " + " | ".join(map(_format, [arm, area, cost["model_calls"]["total"],
            f"{_format(cost['total_tokens']['total'])} ({cost['total_tokens']['available_runs']})",
            cost["doctor_correction_calls"]["total"]])) + " |")
    lines.extend(["", "## 执行机制", "",
                  "采集归属按照首次获正确评分的患者话轮之前实际执行的问题类别。"
                  "同一问题可能引出多个字段的事实，条件分支、状态追踪和问答持续性各自的因果贡献仍待消融。", "",
                  "| 病例 | 组别 | 基础采集 | 条件澄清 | 确认 | 复用 | 交接字段 | 交接但有已采集事实候选 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for item in overview["execution_summary"]:
        lines.append("| " + " | ".join(map(str, [item["case_id"], item["arm"],
                     item["asked_by_kind"].get("collect", 0), item["asked_by_kind"].get("clarify", 0),
                     item["asked_by_kind"].get("closing", 0), item["action_counts"].get("reuse", 0),
                     item["handoff_count"], item["captured_but_handed_off_candidates"]])) + " |")
    lines.extend(["", "| 组别 | 开场正确事实 | 基础采集后 | 条件澄清后 | 确认后 | 位置缺失 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm in ("M3", "M3_static"):
        items = [item for item in overview["execution_summary"] if item["arm"] == arm]
        if items:
            contribution = Counter()
            for item in items:
                contribution.update(item["first_cited_correct_facts_by_question_kind"])
            lines.append("| " + " | ".join(map(str, [arm, *[contribution[kind]
                         for kind in ("opening", "collect", "clarify", "closing", "unlocated")]])) + " |")
    lines.extend(["", "## 记录损失候选", "", "| 组别 | 类型和计数（同一事实可有多个原因） |",
                  "| --- | --- |"])
    for arm, counts in overview["record_loss_candidate_counts"].items():
        lines.append(f"| {arm} | " + ", ".join(f"{code} {count}" for code, count in counts.items()) + " |")
    lines.extend(["", "逐事实及逐问诊的细节保存在本机 JSON 和 CSV 中，语义归因需医护核对。"])
    secure_write(out / "mechanism_audit.md", "\n".join(lines) + "\n")
    return overview


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--record-replay", type=Path)
    args = parser.parse_args()
    try:
        result = audit(args.source, args.out, args.record_replay)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"机制审计失败 · {exc}\n")
    print(f"原问诊 {result['scenes']} 场 · {args.out / 'mechanism_audit.md'}")


if __name__ == "__main__":
    main()
