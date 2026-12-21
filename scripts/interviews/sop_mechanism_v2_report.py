"""Paired development statistics and text-free exports for mechanism V2."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from statistics import mean

from scripts.interviews.offline_sop_pipeline import secure_write, write_json, write_jsonl
from scripts.interviews.sop_core_analysis import _percentile_ci
from scripts.interviews.sop_mechanism_v2_ledger import fact_turn_rows


CONTRASTS = (("M1", "M0"), ("M2-R", "M1"), ("M2-P", "M2-R"), ("M3_static", "M2-P"),
             ("M3", "M3_static"), ("M3", "M0"))
HISTORICAL_CONTRASTS = (("M2", "M1"), ("M3", "M2"), ("M3_static", "M2"))
RATES = (
    "cqcr", "complete_coverage", "appropriate_handling_rate", "necessary_followup_recall", "useful_question_rate",
    "literal_repeat_rate", "semantic_repeat_rate", "capture_rate", "record_rate", "evidence_retention", "appropriate_termination",
    "program_success_rate", "abnormal_termination_rate", "candidate_repeat_rate", "repeat_recovery_rate", "prefix_cqcr",
    "key_question_coverage",
)
COUNTS = (
    "questions", "coverage_gain_per_question", "model_calls", "doctor_calls", "patient_calls",
    "state_extraction_calls", "repeat_guard_calls", "total_tokens", "elapsed_seconds",
    "evaluation_model_calls", "evaluation_tokens", "repeat_recovery_attempts", "repeat_recovery_accepts",
    "repeat_recovery_new_asks", "repeat_recovery_finishes", "progress_review_calls",
    "candidate_review_errors", "recovery_exhaustions", "review_retry_recoveries",
    "elapsed_question_phase", "elapsed_evaluation_seconds", "progress_update_issues",
)
METRIC_NAMES = (*RATES, *COUNTS)


def _avg(values) -> float | None:
    numbers = [value for value in values if value is not None]
    return mean(numbers) if numbers else None


def _case_average(rows: list[dict], metric: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        score = row.get(metric)
        if score is not None:
            groups[row["case_id"]].append(score)
    return {case: mean(values) for case, values in groups.items()}


def _micro(rows: list[dict], numerator: str, denominator: str, condition: str) -> dict:
    usable = [row for row in rows if row.get(condition) is not None and row.get(numerator) is not None]
    total = sum(row[denominator] for row in usable)
    count = sum(row[numerator] for row in usable)
    return {"value": count / total if total else None, "numerator": count if total else None,
            "denominator": total, "scored": len(usable)}


def _curve(rows: list[dict], checkpoints: dict, budget: int) -> list[dict]:
    curves = []
    for row in rows:
        score = checkpoints[row["scene_key"]]["evaluation"]["coverage"]
        if not score["target_count"] or row["questions"] is None:
            continue
        curves.append(([None if point.get("incomplete_to_here") else point["coverage_points"] / score["target_count"]
                        for point in score["snapshots"]], row["case_id"], row["cqcr"] is not None))
    results = []
    for index in range(budget + 1):
        observed = defaultdict(list)
        carried = defaultdict(list)
        extended = 0
        for curve, case, carry in curves:
            if index < len(curve) and curve[index] is not None:
                observed[case].append(curve[index])
                carried[case].append(curve[index])
            elif index >= len(curve) and carry and curve[-1] is not None:
                carried[case].append(curve[-1])
                extended += 1
        results.append({
            "question_budget": index, "observed_scenes": sum(map(len, observed.values())),
            "carried_forward_scenes": extended, "planned_scenes": len(rows),
            "observed_only_macro": _avg(mean(values) for values in observed.values()),
            "fixed_budget_macro_with_terminal_carry": _avg(mean(values) for values in carried.values()),
        })
    return results


def _matched_budget(rows: list[dict], checkpoints: dict, pairs: tuple) -> list[dict]:
    scenes = defaultdict(dict)
    for row in rows:
        scenes[(row["case_id"], row["repeat"])][row["arm"]] = row
    comparisons = []
    for left, right in pairs:
        for (case, repeat), by_arm in scenes.items():
            if left not in by_arm or right not in by_arm:
                continue
            lhs, rhs = by_arm[left], by_arm[right]
            if lhs["target_sha256"] != rhs["target_sha256"]:
                raise ValueError("等预算对照的指标目标不一致。")
            cut = min(lhs["questions"], rhs["questions"]) if None not in (lhs["questions"], rhs["questions"]) else None
            value = []
            for row in (lhs, rhs):
                score = checkpoints[row["scene_key"]]["evaluation"]["coverage"]
                point = score["snapshots"][cut] if cut is not None else {}
                denom = score["target_count"]
                value.append(point["coverage_points"] / denom if point and denom and not point.get("incomplete_to_here") else None)
            comparisons.append({"case_id": case, "repeat": repeat, "left": left, "right": right,
                                "common_observed_questions": cut, "left_coverage": value[0], "right_coverage": value[1],
                                "difference_pp": (value[0] - value[1]) * 100 if None not in value else None})
    return comparisons


def _pair(rows: list[dict], left: str, right: str, metric: str, seed: int) -> dict:
    scenes = defaultdict(dict)
    for row in rows:
        scenes[(row["case_id"], row["repeat"])][row["arm"]] = row
    paired = 0
    by_case = defaultdict(list)
    scope = {}
    l_points = r_points = targets = 0
    for (case, _), scene in scenes.items():
        lhs, rhs = scene.get(left, {}), scene.get(right, {})
        if lhs.get(metric) is None or rhs.get(metric) is None:
            continue
        if lhs["target_sha256"] != rhs["target_sha256"] or lhs["reference_sha256"] != rhs["reference_sha256"]:
            raise ValueError("配对场次参照或目标版本不一致。")
        paired += 1
        by_case[case].append(lhs[metric] - rhs[metric])
        scope[case] = lhs["group"]
        if metric == "cqcr":
            l_points += lhs["coverage_points"]
            r_points += rhs["coverage_points"]
            targets += lhs["target_count"]
    deltas = {case: mean(values) for case, values in by_case.items()}
    groups = defaultdict(list)
    for case, delta in deltas.items():
        groups[scope[case]].append(delta)
    scale = 100 if metric in RATES else 1
    ci = _percentile_ci(groups, mean, 2000, seed)
    return {
        "paired_runs": paired, "planned_pairs": len(scenes), "paired_cases": len(deltas),
        "difference": scale * mean(deltas.values()) if deltas else None,
        "unit": "percentage_points" if scale == 100 else "original",
        "micro_paired_difference_pp": 100 * (l_points - r_points) / targets if targets else None,
        "ci95_group_bootstrap": [scale * value for value in ci] if ci else None,
        "by_case": {case: scale * value for case, value in deltas.items()},
        "leave_one_case_out": {case: scale * mean(other for key, other in deltas.items() if key != case)
                               for case in deltas} if len(deltas) >= 2 else {},
    }


def _csv(path, rows: list[dict], columns) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns, extrasaction="ignore")
    writer.writeheader()
    writer.writerows(rows)
    secure_write(path, "\ufeff" + stream.getvalue())


def _write_tables(out, rows: list[dict], checkpoints: dict, comparisons: dict) -> None:
    identity = ("case_id", "repeat", "arm")
    questions, components, facts, patients, snapshots, candidates = [], [], [], [], [], []
    fields = defaultdict(Counter)
    question_ledger, observed_ledger, repeat_ledger, fact_ledger = [], [], [], []
    for row in rows:
        record = checkpoints[row["scene_key"]]
        labels = {key: row[key] for key in identity}
        evaluation = record["evaluation"]
        coverage = evaluation["coverage"]
        behavior = {item["turn_id"]: item["grade"] for item in evaluation["behavior"].get("questions", [])}
        for question in coverage["questions"]:
            codes = coverage["attempt_errors_by_turn"].get(question["turn_id"], [])
            item = {"turn_id": question["turn_id"], "new_coverage_points": question["new_coverage_points"],
                    "question_number": question["question_number"], "behavior": behavior.get(question["turn_id"]),
                    "audited_semantic_repeat": question.get("audited_semantic_repeat"),
                    "score_attempt_errors": "|".join(codes),
                    "matched_candidates": (sum(match["scope"] == "matched" for match in question["matches"])
                                           if question["matches"] is not None else None)}
            questions.append({**labels, **item})
            question_ledger.append({**labels, **question,
                                    "scoring_failure": coverage.get("failure_details_by_turn", {}).get(question["turn_id"])})
            if (question["matches"] is None or behavior.get(question["turn_id"]) in {"semantic_repeat", "uncertain"}
                    or any(match["scope"] != "matched" for match in question["matches"] or [])):
                candidates.append({**labels, "turn_id": question["turn_id"],
                                   "reason": codes[-1] if question["matches"] is None and codes else "question_or_scope_review"})
        for turn in evaluation["patient"]["turns"]:
            patients.append({**labels, "turn_id": turn["turn_id"], "codes": "|".join(turn["codes"]),
                             "doctor_turn_id": turn.get("doctor_turn_id"),
                             "disclosure_rule_flags": "|".join(turn.get("disclosure_rule_flags", []))})
            if turn["codes"] != ["ok"]:
                candidates.append({**labels, "turn_id": turn["turn_id"], "reason": "patient_disclosure_review"})
        reviewed_patients = {turn["turn_id"] for turn in evaluation["patient"]["turns"]}
        for key, flags in evaluation["patient"].get("disclosure_rule_violations", {}).items():
            if key not in reviewed_patients:
                patients.append({**labels, "turn_id": key, "disclosure_rule_flags": "|".join(flags)})
        if row["cqcr"] is None or row["stop_reason"] == "loop_guard":
            candidates.append({**labels, "turn_id": None, "reason": "missing_primary_score_or_loop"})
        for kind, review in evaluation["behavior"].get("tasks", {}).items():
            for key, errors in review["errors"].items():
                candidates.append({**labels, "turn_id": key, "reason": f"{kind}/{errors[-1]}"})
        for key, errors in evaluation["patient"].get("errors", {}).items():
            candidates.append({**labels, "turn_id": key, "reason": f"patient/{errors[-1]}"})
        if row["cqcr"] is not None and row["capture_rate"] is not None and abs(row["cqcr"] - row["capture_rate"]) >= .25:
            candidates.append({**labels, "turn_id": None, "reason": "question_and_capture_disagree_by_25pp"})
        for target in record["targets"]:
            target_id = target["target_id"]
            seen = coverage["components"].get(target_id, {})
            for component in target["components"]:
                key = component["id"]
                refs = seen.get(key, [])
                unknown = [target_id, key] in coverage.get("unknown_components", [])
                verified = bool(record["dialogue"]["turns"]) and (bool(refs) or not unknown)
                handled = evaluation["behavior"].get("attributes", {}).get(f"{target_id}/{key}", {})
                components.append({**labels, "concept_id": target["concept_id"], "target_id": target_id, "component_id": key,
                                   "scope": target["scope"], "period": target["period"], "weight": component["weight"],
                                   "covered": int(bool(refs)) if verified else None, "first_turn": refs[0] if refs else None,
                                   "score_status": "covered" if refs else "unverified" if not verified else "not_asked",
                                   "attribute_handling": handled.get("effective_handling"),
                                   "clarification_review": (handled.get("followup") or {}).get("grade"),
                                   "clarification_fulfillment": ((handled.get("followup") or {}).get("fulfillment") or {}).get("grade")})
                counts = fields[(row["arm"], target["concept_id"], key)]
                counts["planned"] += 1
                counts["scored"] += int(verified)
                counts["covered"] += int(verified and bool(refs))
        capture_ratings = {item["fact_id"]: item for item in (record.get("capture") or {}).get("fact_ratings", [])}
        record_ratings = {item["fact_id"]: item for item in (record.get("record_score") or {}).get("fact_ratings", [])}
        linked = list(fact_turn_rows(record, labels))
        fact_ledger.extend(linked)
        last = {item["fact_id"]: item for item in linked if item["turn_id"] == record["dialogue"]["turns"][-1]["turn_id"]} if linked else {}
        for reference in record["reference_facts"]:
            if not reference["scorable"]:
                continue
            rating = capture_ratings.get(reference["id"], {})
            final = record_ratings.get(reference["id"], {})
            final_link = last.get(reference["id"], {})
            facts.append({**labels, "fact_id": reference["id"], "field": reference.get("field"),
                          "target_id": final_link.get("target_id"), "applicability": final_link.get("applicability"),
                          "question_coverage_score": final_link.get("question_coverage_score"),
                          "covered_dimensions": "|".join(final_link.get("covered_dimensions", [])),
                          "missing_dimensions": "|".join(final_link.get("missing_dimensions", [])),
                          "unscored_dimensions": "|".join(final_link.get("unscored_dimensions", [])),
                          "scope": reference.get("scope"), "temporal_status": reference.get("temporal_status"),
                          "capture": (rating.get("dialogue") or {}).get("status"),
                          "record": final.get("supported_record_status"), "score_status": rating.get("rating_status")})
        by_turn = {item["turn_id"]: item for item in coverage["snapshots"] if item.get("turn_id")}
        current = coverage["snapshots"][0]
        observed = {item["turn_id"]: item for item in evaluation["observed"]}
        observed_ledger.extend({**labels, **item} for item in observed.values())
        dialogue = record["dialogue"]
        by_patient = {item["turn_id"]: item["codes"] for item in evaluation["patient"]["turns"]}
        last_exchange = dialogue["turns"][-2:] if dialogue["status"] == "failed" or dialogue["stop_reason"] in {
            "loop_guard", "semantic_repeat_guard_invalid", "semantic_repeat_guard_unavailable"} else []
        repeat_ledger.append({**labels, "stop_reason": row["stop_reason"], "failure_stage": row["failure_stage"],
                              "decision_attempts": dialogue.get("doctor_diagnostics", []),
                              "recovery": dialogue.get("recovery_events", []),
                              "preceding_exchange": [{**turn, "patient_audit_codes": by_patient.get(turn["turn_id"])}
                                                     for turn in last_exchange],
                              "progress": dialogue.get("sop_progress_events", []),
                              "execution_trace": dialogue.get("trace", [])})
        for turn in record["dialogue"]["turns"]:
            current = by_turn.get(turn["turn_id"], current)
            snapshots.append({**labels, "turn_id": turn["turn_id"], "role": turn["role"],
                              "coverage": current, "observed": observed.get(turn["turn_id"])})
    _csv(out / "question_level_scores.csv", questions, (*identity, "turn_id", "question_number", "new_coverage_points",
                                                       "matched_candidates", "behavior", "audited_semantic_repeat",
                                                       "score_attempt_errors"))
    _csv(out / "component_level_scores.csv", components, (*identity, "concept_id", "target_id", "component_id",
                                                           "scope", "period", "weight", "covered", "first_turn",
                                                           "score_status", "attribute_handling", "clarification_review",
                                                           "clarification_fulfillment"))
    _csv(out / "fact_coverage_scores.csv", facts, (*identity, "fact_id", "field", "scope", "temporal_status",
                                                   "target_id", "applicability", "question_coverage_score",
                                                   "covered_dimensions", "missing_dimensions", "unscored_dimensions",
                                                   "capture", "record", "score_status"))
    _csv(out / "patient_diagnostics.csv", patients, (*identity, "turn_id", "doctor_turn_id", "codes", "disclosure_rule_flags"))
    _csv(out / "old_vs_new_scores.csv", rows, (*identity, "old_capture_rate", "capture_rate", "record_rate",
                                               "prior_cqcr", "cqcr", "complete_coverage", "prefix_cqcr", "stop_reason"))
    if rows and all("evaluation_status" in row for row in rows):
        completion = [
            {**{key: row[key] for key in (*identity, "scene_key", "eligible_facts", "correct_capture", "correct_record",
                                          "retention_numerator", "cqcr", "capture_rate", "record_rate",
                                          "evidence_retention", "end_to_end_retention")},
             **{f"{metric}_status": status for metric, status in row["evaluation_status"].items()}}
            for row in rows]
        _csv(out / "evaluation_completion.csv", completion, tuple(completion[0]))
    _csv(out / "case_comparison.csv", [
        {"contrast": pair, "metric": metric, "case_id": case, "difference": delta}
        for pair, measures in comparisons.items() for metric, result in measures.items()
        for case, delta in result["by_case"].items()
    ], ("contrast", "metric", "case_id", "difference"))
    _csv(out / "field_statistics.csv", [{"arm": arm, "concept_id": concept, "component_id": component, **counts}
                                       for (arm, concept, component), counts in sorted(fields.items())],
         ("arm", "concept_id", "component_id", "planned", "scored", "covered"))
    _csv(out / "scoring_review_candidates.csv", candidates, (*identity, "turn_id", "reason"))
    write_jsonl(out / "turn_state_snapshots.jsonl", snapshots)
    write_jsonl(out / "question_coverage_ledger.jsonl", question_ledger)
    write_jsonl(out / "observed_clinical_fact_ledger.jsonl", observed_ledger)
    write_jsonl(out / "repeat_and_execution_diagnostics.jsonl", repeat_ledger)
    write_jsonl(out / "fact_question_turn_ledger.jsonl", fact_ledger)


def write_report(out, rows: list[dict], checkpoints: dict, plan: dict) -> dict:
    arms = plan["arms"]
    pairs = CONTRASTS + HISTORICAL_CONTRASTS if plan["phase"] == "historical-rescore" else CONTRASTS
    comparisons = {f"{left}_minus_{right}": {metric: _pair(rows, left, right, metric, plan["setup"]["seed"])
                                              for metric in (*RATES, *COUNTS)}
                   for left, right in pairs if left in arms and right in arms}
    summaries = {}
    for arm in arms:
        group = [row for row in rows if row["arm"] == arm]
        bounds = [row for row in group if row["handling_bounds"] is not None]
        planned_attributes = sum(row["evaluation_denominators"]["planned_attributes"] for row in bounds)
        macro_bounds = []
        micro_bounds = []
        for side in (0, 1):
            macro_bounds.append(_avg(_case_average([{**row, "bound": row["handling_bounds"][side]} for row in bounds],
                                                    "bound").values()))
            micro_bounds.append(sum(row["handling_bounds"][side] * row["evaluation_denominators"]["planned_attributes"]
                                    for row in bounds) / planned_attributes if planned_attributes else None)
        summaries[arm] = {
            "planned": sum(arm in scene["order"] for scene in plan["scenes"]), "reported": len(group),
            "macro": {metric: {"mean": _avg(_case_average(group, metric).values()),
                               "scored_runs": sum(row.get(metric) is not None for row in group)}
                      for metric in METRIC_NAMES},
            "micro_cqcr": _micro(group, "coverage_points", "target_count", "cqcr"),
            "micro_complete": _micro(group, "complete_target_count", "target_count", "complete_coverage"),
            "micro_capture": _micro(group, "correct_capture", "eligible_facts", "capture_rate"),
            "micro_record": _micro(group, "correct_record", "eligible_facts", "record_rate"),
            "stop_reasons": dict(Counter(row["stop_reason"] for row in group)),
            "question_review_completeness": {"validated": sum(row["scored_questions"] for row in group),
                                             "planned": sum(row["planned_question_reviews"] for row in group)},
            "completion_classes": dict(Counter(row["completion_class"] for row in group)),
            "failure_stages": dict(Counter(row["failure_stage"] for row in group if row["failure_stage"])),
            "completion_detail": {
                "program_completed": sum(row["program_success_rate"] for row in group),
                "budget_exhausted": sum(row["budget_exhausted"] for row in group),
                "patient_visible_finish": sum(row["patient_visible_finish"] for row in group),
                "internal_close_prepared": sum(row["internal_close_prepared"] for row in group),
                "internal_handoff_scenes": sum((row["internal_handoff_fields"] or 0) > 0 for row in group),
                "information_sufficiency": dict(Counter(row["information_sufficiency"] or "unavailable" for row in group)),
                "termination_review": dict(Counter(row["termination_review"] or "unavailable" for row in group)),
            },
            "followup_opportunity_grades": dict(sum((Counter(row["followup_counts"].get("opportunity_grades", {}))
                                                        for row in group), Counter())),
            "followup_outcomes": {key: sum(row["followup_counts"].get(key, 0) for row in group)
                                  for key in ("opportunities", "fulfilled", "unfulfilled", "pending",
                                              "unknown_opportunity_attributes")},
            "followup_error_codes": dict(Counter(
                error for row in group for task in ("followups", "fulfillment")
                for codes in checkpoints[row["scene_key"]]["evaluation"]["behavior"].get("tasks", {}).get(task, {})
                .get("errors", {}).values() for error in codes)),
            "handling_bounds_macro": macro_bounds, "handling_bounds_micro": micro_bounds,
            "recovery_cost_mean": {key: _avg(row["recovery_cost"][key] for row in group)
                                   for key in ("calls", "tokens", "call_seconds")},
            "evaluation_denominators": {key: sum(row["evaluation_denominators"].get(key, 0) for row in group)
                                        for key in ("doctor_questions", "planned_questions", "attributes",
                                                    "planned_attributes", "validated_followup_opportunities")},
            "failed_question_reasons": dict(Counter(row["coverage_attempt_errors"][key][-1]
                for row in group for key in row["scoring_failed_turns"])),
            "coverage_curve": _curve(group, checkpoints, plan["setup"]["max_questions"]),
            "patient_diagnostics": {"codes": dict(sum((Counter(row["patient_diagnostic_counts"]) for row in group), Counter())),
                                    "validated_turns": sum(row["patient_judged_turns"] or 0 for row in group),
                                    "planned_turns": sum(row["patient_planned_turns"] or 0 for row in group)},
            "phase_cost": {phase: {metric: _avg(row["cost_by_phase"][phase][metric] for row in group)
                                  for metric in ("calls", "tokens", "call_seconds")}
                           for phase in ("interview", "record_generation", "outcome_judging", "independent_evaluation")},
        }
    matched_budget = _matched_budget(rows, checkpoints, pairs)
    _csv(out / "matched_question_budget.csv", matched_budget, ("case_id", "repeat", "left", "right", "common_observed_questions",
                                                               "left_coverage", "right_coverage", "difference_pp"))
    dynamic = {(row["case_id"], row["repeat"], row["arm"]): row["execution_summary"] for row in rows}
    state_effects = []
    for row in rows:
        left = row["execution_summary"]
        right = dynamic.get((row["case_id"], row["repeat"], "M3_static"))
        if row["arm"] == "M3" and left and right:
            state_effects.append({"case_id": row["case_id"], "repeat": row["repeat"], "dynamic": left, "static": right,
                                  "asked_route_changed": left["asked_rule_ids"] != right["asked_rule_ids"]})
    risk_cases = {(row["case_id"], row["repeat"]) for row in rows if
                  (row.get("execution_summary") or {}).get("conditional_observability_risks")}
    sensitivity = {
        "cases_flagged": [{"case_id": case, "repeat": repeat} for case, repeat in sorted(risk_cases)],
        "diagnostic_only": True,
        "cqcr_pairs_with_flagged_m3_case_runs_excluded": {
            f"{left}_minus_{right}": _pair(
                [row for row in rows if (row["case_id"], row["repeat"]) not in risk_cases],
                left, right, "cqcr", plan["setup"]["seed"])
            for left, right in pairs if "M3" in (left, right) and left in arms and right in arms
        },
    }
    key_spec = plan.get("key_questions")
    report = {"plan": plan, "arms": summaries, "contrasts": comparisons, "runs": rows,
              "matched_question_budgets": matched_budget, "m3_static_route_comparison": state_effects,
              "conditional_observability_sensitivity": sensitivity,
              "key_question_coverage": {"status": ("prespecified" if key_spec else
                                                   "unavailable_no_predeclared_independent_key_targets"),
                                        "sha256": key_spec["sha256"] if key_spec else None,
                                        "scored_runs": sum(row.get("key_question_coverage") is not None for row in rows)},
              "review_status": "pending_clinical_review"}
    cohort_lines = []
    if plan.get("cohorts"):
        from scripts.interviews.sop_mechanism_v2_complete_report import complete_report
        report["cohort_analysis"], cohort_lines = complete_report(out, rows, checkpoints, plan)
    _write_tables(out, rows, checkpoints, comparisons)
    _csv(out / "coverage_curve.csv",
         [{"arm": arm, **point} for arm, summary in summaries.items() for point in summary["coverage_curve"]],
         ("arm", "question_budget", "observed_scenes", "carried_forward_scenes", "planned_scenes",
          "observed_only_macro", "fixed_budget_macro_with_terminal_carry"))
    write_json(out / "report.json", report)
    autonomous = plan["setup"].get("repeat_review") == "after_interview"
    lines = ["# 伤口问诊机制 V2 开发对照", "",
             f"覆盖协议 `{plan.get('coverage_protocol', 'unavailable')}`。"
             f"机制版本 `{plan['setup'].get('mechanism_revision', 'original-v2')}`。",
             "覆盖率以预冻结的病例适用目标为分母。各字段内部属性权重归一。",
             ("医生问句评分允许此前可见患者话轮用于指代消歧，患者披露另行审核。缺分保留为空。"
              if plan["setup"].get("mechanism_revision") in {
                  "controlled-v2.1", "controlled-v2.2", "controlled-v2.3", "controlled-v2.4", "controlled-v2.5-p0",
                  "controlled-v2.6-intent", "controlled-v2.6.1-integrated"}
              else "医生问句评分使用仅含医生问题的输入，患者披露另行审核。缺分保留为空。"), "",
             ""]
    if plan.get("evaluation_finalization") and "cohort_analysis" in report:
        completion = report["cohort_analysis"]["core_evaluation"]
        conditional = report["cohort_analysis"]["overall"]["evidence_retention"]
        end_to_end = report["cohort_analysis"]["overall"]["end_to_end_retention"]
        lines.extend([f"**核心指标评价完成 {completion['completed_scenes']}/{completion['planned_scenes']} 场。** "
                      f"条件留存率 {conditional['valid']} 场有数值、{conditional['not_applicable']} 场为 N/A。"
                      f"端到端事实留存率 {end_to_end['valid']}/{end_to_end['planned_scenes']} 场有数值。", ""])
    metrics = (
        ("关键问题覆盖", "key_question_coverage"), ("必要追问召回", "necessary_followup_recall"),
        ("字面重复率", "literal_repeat_rate"), ("语义重复率", "semantic_repeat_rate"),
        ("提问", "questions"), ("每问新增", "coverage_gain_per_question"), ("合理结束率", "appropriate_termination"),
    )
    names = ["组别", "已记录 / 计划", "CQCR 及有分场次", *(name for name, _ in metrics)]
    lines.extend(["| " + " | ".join(names) + " |", "| " + " | ".join(["---", *(["---:"] * (len(names) - 1))]) + " |"])
    for arm, summary in summaries.items():
        def fmt(metric):
            value = summary["macro"][metric]["mean"]
            return "—" if value is None else f"{value:.1%}" if metric in RATES else f"{value:.1f}"
        cells = [arm, f"{summary['reported']} / {summary['planned']}",
                 f"{fmt('cqcr')} ({summary['macro']['cqcr']['scored_runs']})", *(fmt(metric) for _, metric in metrics)]
        lines.append("| " + " | ".join(cells) + " |")
    lines.extend(["", "## CQCR 病例配对差", ""])
    for name, metrics in comparisons.items():
        result = metrics["cqcr"]
        diff = result["difference"]
        effect = "缺失" if diff is None else f"{diff:+.2f} 个百分点"
        lines.append(f"- {name} · {effect} · {result['paired_runs']}/{result['planned_pairs']} 对。")
    lines.extend(["", "## 问诊终止", "",
                  "| 组别 | 主动结束 | 预算耗尽 | 确定性调度结束 | 技术失败 | 历史重复拦截 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: |"])
    for arm, summary in summaries.items():
        counts = summary["completion_classes"]
        lines.append(f"| {arm} | " + " | ".join(str(counts.get(category, 0)) for category in
                     ("doctor_finished", "budget_exhaustion", "deterministic_schedule_finished",
                      "technical_failure", "historical_repeat_guard")) + " |")
    lines.append("主动结束、预算耗尽和确定性调度结束均可纳入整场覆盖评价。技术中断保留实际前缀覆盖。临床合理结束另行评审。")
    prefixes = [row for row in rows if row.get("evaluation_scope") == "observed_prefix"]
    if prefixes:
        lines.extend(["", "| 病例 | 组别 | 已发问句 | 前缀 CQCR | 前缀上下界 |", "| --- | --- | ---: | ---: | --- |"])
        for row in prefixes:
            value = row["prefix_cqcr"]
            bounds = " 至 ".join(f"{item:.1%}" for item in row["prefix_cqcr_bounds"] or []) or "—"
            lines.append(f"| {row['case_id']} | {row['arm']} | {row['questions']} | "
                         f"{'—' if value is None else format(value, '.1%')} | {bounds} |")
    for arm, summary in summaries.items():
        reasons = "，".join(f"{code} {count} 场" for code, count in sorted(summary["stop_reasons"].items()))
        checks = summary["question_review_completeness"]
        lines.append(f"- {arm} · {reasons} · 问句评分通过 {checks['validated']}/{checks['planned']} 问。")
    lines.extend(["", "## 条件可观察性和关键问题", "",
                  f"M3 有 {len(risk_cases)} 个病例轮次的条件字段在前序对应答话中被标记为可能受模拟异常影响。"
                  "成对排除的敏感性结果见 report.json。主分析仍保留所有计划场次。",
                  ("关键问题覆盖率只使用预登记的独立维度清单，病例和有效分母见 report.json。" if key_spec
                   else "冻结独立评价目录尚未预登记关键问题，关键问题覆盖率保留为缺失。")])
    lines.extend(["", "## CQCR 缺分诊断", ""])
    failed = Counter(reason for row in rows for turn in row["scoring_failed_turns"]
                     for reason in row["coverage_attempt_errors"][turn][-1:])
    lines.append(f"CQCR 有分 {sum(row['cqcr'] is not None for row in rows)}/{len(rows)} 场。"
                 "未通过校验的问题在逐问表中附诊断码。")
    for reason, count in sorted(failed.items()):
        lines.append(f"- {reason} · {count} 问")
    if "validated_integrated_repairs" in plan:
        lines.extend(["", "## 逐场结果与剩余异常", "",
                      "| 病例 | 组别 | 终止原因 | 问句 | CQCR | 前缀或待核区间 | 单属性复评调用 | 剩余异常 |",
                      "| --- | --- | --- | ---: | ---: | --- | ---: | --- |"])
        for row in rows:
            reasons = [f"{turn} / {'、'.join(row['coverage_attempt_errors'][turn])}"
                       for turn in row["scoring_failed_turns"]]
            reasons.extend(f"{phase} / {error}" for phase, error in sorted(row["phase_errors"].items()))
            if row["status"] == "failed":
                record = checkpoints[row["scene_key"]]
                dialogue = record["dialogue"]
                codes = [item["reason"] for item in dialogue.get("doctor_diagnostics", [])
                         if item["questions_sent"] == dialogue["doctor_questions"] and item["status"] != "accepted"]
                reasons.append(" / ".join([row["failure_stage"] or "未知阶段", *codes]))
            estimate = "—" if row["cqcr"] is None else f"{row['cqcr']:.1%}"
            bounds = "—"
            if row["cqcr"] is None and row["prefix_cqcr_bounds"] is not None:
                bounds = " 至 ".join(f"{point:.1%}" for point in row["prefix_cqcr_bounds"])
            recovery = row["coverage_recovery"] or {}
            lines.append(f"| {row['case_id']} | {row['arm']} | {row['stop_reason']} | "
                         f"{row['questions'] if row['questions'] is not None else '—'} | {estimate} | {bounds} | "
                         f"{recovery.get('model_calls', 0)} | {'、'.join(reasons) or '—'} |")
    lines.extend(["", "## 阶段成本与重复判定", "",
                  "| 组别 | 问诊调用 / token / 秒 | 终稿生成调用 / token / 秒 | 终点评审调用 / token / 秒 | 独立评价调用 / token / 秒 | 问诊墙钟秒 / 独立评价墙钟秒 |",
                  "| --- | --- | --- | --- | --- | --- |"])
    for arm, summary in summaries.items():
        def cost_text(phase):
            cost = summary["phase_cost"][phase]
            return " / ".join("—" if cost[key] is None else f"{cost[key]:.1f}" for key in ("calls", "tokens", "call_seconds"))
        wall = [summary["macro"][key]["mean"] for key in ("elapsed_question_phase", "elapsed_evaluation_seconds")]
        wall_times = " / ".join("—" if value is None else f"{value:.1f}" for value in wall)
        lines.append(f"| {arm} | " + " | ".join(cost_text(key) for key in
                     ("interview", "record_generation", "outcome_judging", "independent_evaluation")) + f" | {wall_times} |")
    lines.extend(["", "## 有效评价分母与终止原因", ""])
    for arm, summary in summaries.items():
        denom = summary["evaluation_denominators"]
        patient = summary["patient_diagnostics"]
        stops = "、".join(f"{key} {count}" for key, count in sorted(summary["stop_reasons"].items()))
        lines.append(f"- {arm} · 终止 {stops} · 独立评审有效提问 {denom['doctor_questions']}/{denom['planned_questions']}，"
                     f"属性 {denom['attributes']}/{denom['planned_attributes']}，"
                     f"患者话轮 {patient['validated_turns']}/{patient['planned_turns']}。")
    lines.extend(["", "## 追问机会、合理处理和实际收尾", "",
                  "| 组别 | 机会 | 已履行 | 未履行 | 待核 | 机会未明属性 | 合理处理下界–上界 | 可见收尾 | 内部交接 | 信息充分 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: | ---: |"])
    for arm, summary in summaries.items():
        opportunities, close = summary["followup_outcomes"], summary["completion_detail"]
        bounds = summary["handling_bounds_macro"]
        display = "–".join(f"{value:.1%}" if value is not None else "—" for value in bounds)
        lines.append(f"| {arm} | " + " | ".join(str(opportunities[key]) for key in
                     ("opportunities", "fulfilled", "unfulfilled", "pending", "unknown_opportunity_attributes"))
                     + f" | {display} | {close['patient_visible_finish']} | {close['internal_handoff_scenes']} | "
                     f"{close['information_sufficiency'].get('sufficient', 0)} |")
    lines.extend(["", "追问机会判定与评分异常（含已纠正的重试）"])
    for arm, summary in summaries.items():
        lines.append(f"- {arm} · {summary['followup_opportunity_grades']} · {summary['followup_error_codes']}")
    if autonomous:
        issues = sum(row["progress_update_issues"] for row in rows)
        lines.append(f"\n问诊阶段未执行重复拦截。记录了 {issues} 项 M2-P 进度更新诊断，详见执行轨迹。")
    else:
        lines.extend(["", "## 恢复额外成本", "",
                      "| 组别 | 额外调用均值 | token 均值 | 恢复失败次数 | 候选审查失败次数 |",
                      "| --- | ---: | ---: | ---: | ---: |"])
        for arm, summary in summaries.items():
            cost = summary["recovery_cost_mean"]
            calls = "—" if cost["calls"] is None else f"{cost['calls']:.1f}"
            tokens = "—" if cost["tokens"] is None else f"{cost['tokens']:.1f}"
            group = [row for row in rows if row["arm"] == arm]
            lines.append(f"| {arm} | {calls} | {tokens} | {sum(row['recovery_exhaustions'] for row in group)} | "
                         f"{sum(row['candidate_review_errors'] for row in group)} |")
    if state_effects:
        lines.append(f"\nM3 与 M3-static 有 {sum(row['asked_route_changed'] for row in state_effects)}/{len(state_effects)} "
                     "对的实际提问规则序列不同。触发、复用和交接细目见 JSON。")
    lines.extend(["", "置信区间、配对分母、等预算曲线、逐病例数据和调试码见 JSON 及表格。"
                  "历史复评分别报告，不与新六组并作独立临床样本。", ""])
    if plan.get("auxiliary_review"):
        lines.extend(["", "## 原24场辅助异常复评", "",
                      "终止合理性和信息充分性沿用有效判定。患者披露和属性引用只补评校验失败条目。"
                      "程序进度诊断与 M3 条件可观察性单列，原问诊轨迹及 CQCR 保留。"])
        for row in rows:
            info = row.get("auxiliary_diagnostics", {})
            if info.get("changes") or info.get("progress_update_reasons") or info.get("condition_observability"):
                actions = ", ".join(change["metric"] for change in info["changes"]) or "—"
                lines.append(f"- {row['case_id']} · {row['arm']} · 复评 {actions} · 额外调用 {info['extra_cost']['calls']} · "
                             f"进度诊断 {info['progress_update_reasons']} · 条件风险 {len(info['condition_observability'])} · "
                             f"终稿异常 {info['remaining_record_phase_errors']}。")
    secure_write(out / "report.md", "\n".join([*lines, *cohort_lines]))
    return report
