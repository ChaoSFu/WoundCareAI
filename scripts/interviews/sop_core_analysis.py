"""Paired statistics and text-free case diagnostics for the four SOP arms."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from math import isfinite
from statistics import mean, quantiles

from scripts.interviews.sop_case_011_audit import analyze_run
from scripts.interviews.sop_dialogue_analysis import compare_arms
from scripts.interviews.sop_independent_scoring import _digest


ARMS = ("M0", "M1", "M2", "M3")
CONTRASTS = {
    "M1_minus_M0": ("M1", "M0"),
    "M2_minus_M1": ("M2", "M1"),
    "M3_minus_M2": ("M3", "M2"),
    "M3_minus_M0": ("M3", "M0"),
}
MECHANISM_ARMS = (*ARMS, "M3_static")
MECHANISM_CONTRASTS = {
    **CONTRASTS,
    "M3_static_minus_M2": ("M3_static", "M2"),
    "M3_minus_M3_static": ("M3", "M3_static"),
}
RATE_METRICS = (
    "capture_rate", "record_rate", "evidence_retention", "semantic_repeat_rate", "patient_turn_unflagged_rate",
    "unsupported_record_item_rate", "completion_rate",
)
COUNT_METRICS = (
    "correct_capture", "questions", "new_facts_per_question", "model_calls", "doctor_model_calls",
    "state_extraction_calls", "prompt_tokens", "completion_tokens", "total_tokens", "elapsed_seconds",
    "elapsed_question_phase", "elapsed_through_record_scoring",
    "correct_record", "chart_supported_record", "patient_claim_issues", "unsupported_claims",
    "doctor_correction_calls", "doctor_correction_prompt_tokens", "doctor_correction_completion_tokens",
    "doctor_correction_total_tokens", "doctor_correction_seconds",
)
METRICS = (*RATE_METRICS, *COUNT_METRICS)


def _ratio(count: int | None, total: int | None) -> float | None:
    return count / total if count is not None and total else None


def _turn_positions(question_rows: list[dict], turns: list[dict]) -> dict[str, int]:
    by_turn = {row["turn_id"]: row["question_number"] for row in question_rows}
    positions = {}
    last_question = 0
    for turn in turns:
        if turn["turn_id"] in by_turn:
            last_question = by_turn[turn["turn_id"]]
        if turn["role"] == "patient":
            positions[turn["turn_id"]] = last_question
    return positions


def analyze_core_run(checkpoint: dict, judge=None, *, max_questions: int | None = None) -> dict:
    """Reuse the case analyzer with independent capture and record ratings."""
    capture = checkpoint.get("capture") or {}
    record_score = checkpoint.get("record_score") or {}
    capture_ratings = [row for row in capture.get("fact_ratings", [])
                       if row.get("rating_status") == "complete"]
    summary, questions, facts = analyze_run(
        {**checkpoint, "scoring": {"fact_scores": capture_ratings}}, judge, max_turns=max_questions,
    )
    dialogue = checkpoint["dialogue"]
    turns = dialogue["turns"]
    positions = _turn_positions(questions, turns)
    references = [fact for fact in checkpoint["reference_facts"] if fact["scorable"] is True]
    records = {item["fact_id"]: item for item in record_score.get("fact_ratings", [])
               if item.get("rating_status") == "complete"}
    new_at = defaultdict(list)
    for fact, reference in zip(facts, references, strict=True):
        index = positions.get(fact["first_cited_correct_turn"])
        fact["first_cited_at_question"] = index
        if index is not None:
            new_at[index].append(fact["number"])
        record = records.get(reference["id"], {})
        fact.update(record_grade=(record.get("record") or {}).get("status"),
                    supported_record_grade=record.get("supported_record_status"),
                    chart_supported=record.get("counted_from_chart"))

    known_capture = capture.get("correct_capture")
    all_located = known_capture is not None and sum(map(len, new_at.values())) == known_capture
    doctor_turns = {turn["turn_id"]: turn for turn in turns if turn["role"] == "doctor"}
    for row in questions:
        row["first_cited_correct_facts"] = new_at[row["question_number"]]
        turn = doctor_turns[row["turn_id"]]
        if turn.get("source_step_id"):
            row["source_step_id"] = turn["source_step_id"]
            row["mapped_field"] = turn.get("target_field")
    curve = None
    if all_located:
        running = 0
        curve = []
        for index in range(summary["questions"] + 1):
            running += len(new_at[index])
            curve.append(running)

    patient_issues = capture.get("patient_claim_issues")
    affected_patient_turns = {issue["turn_id"] for issue in patient_issues or []} & positions.keys()
    unsupported = record_score.get("unsupported_claims")
    record = checkpoint.get("doctor_record") or dialogue.get("doctor_record") or {}
    record_items = (len(record.get("entries", [])) + len(record.get("handoff", []))
                    + int(bool((record.get("summary") or "").strip())))
    eligible = len(references)
    measures = {
        "eligible": eligible,
        "correct_capture": known_capture,
        "capture_rate": _ratio(known_capture, eligible),
        "questions": summary["questions"],
        "new_facts_per_question": _ratio(known_capture - curve[0] if curve is not None else None, summary["questions"]),
        "correct_record": record_score.get("correct_record"),
        "record_rate": record_score.get("record_rate"),
        "evidence_retention": record_score.get("evidence_retention"),
        "chart_supported_record": record_score.get("chart_supported_record"),
        "semantic_repeat_rate": _ratio(summary["semantic_repeats"], summary["questions"]),
        "patient_turn_unflagged_rate": _ratio(len(positions) - len(affected_patient_turns), len(positions))
        if patient_issues is not None else None,
        "unsupported_record_item_rate": _ratio(len({issue["record_id"] for issue in unsupported}), record_items)
        if unsupported is not None else None,
        "patient_claim_issues": len(patient_issues) if patient_issues is not None else None,
        "unsupported_claims": len(unsupported) if unsupported is not None else None,
        "completion_rate": float(dialogue["status"] == "completed"),
    }
    return {
        "measures": measures, "questions": questions, "facts": facts,
        "reference_sha256": _digest(checkpoint["reference_facts"]),
        "fact_outcomes": [fact["automatic_capture_grade"] for fact in facts],
        "cumulative_capture": curve,
        "opening_first_cited_correct_facts": new_at[0],
        "cumulative_capture_basis": "first_valid_cited_patient_turn",
        "review": summary,
    }


def _metric(row: dict, name: str) -> float | int | None:
    measures = row.get("measures") or {}
    value = measures.get(name, row.get(name))
    if value is None and name == "completion_rate" and row["status"] != "planned":
        return int(row["status"] == "completed")
    if value is None and name in {"prompt_tokens", "completion_tokens", "total_tokens"}:
        value = (measures.get("token_usage") or {}).get(name)
    role_calls = measures.get("model_calls_by_role")
    if value is None and role_calls is not None:
        if name == "doctor_model_calls":
            value = role_calls.get("doctor", 0)
        elif name == "state_extraction_calls":
            value = role_calls.get("extractor", 0)
    if value is not None and (type(value) not in {float, int} or not isfinite(value)):
        raise ValueError(f"指标 {name} 须为有限数值或空值。")
    return value


def _percentile_ci(clusters: dict, estimate, samples: int, seed: int) -> list[float] | None:
    if len(clusters) < 2 or samples < 2:
        return None
    rng = random.Random(seed)
    blocks = list(clusters.values())
    results = [
        estimate([datum for block in rng.choices(blocks, k=len(blocks)) for datum in block])
        for _ in range(samples)
    ]
    percentiles = quantiles(results, n=40, method="inclusive")
    return [percentiles[0], percentiles[-1]]


def _group(case: int, groups: dict[int, str]) -> tuple[str, str | int]:
    return ("recording", groups[case]) if groups.get(case) else ("case", case)


def _case_means(rows: list[dict], metric: str) -> dict:
    cases = defaultdict(list)
    for row in rows:
        value = _metric(row, metric)
        if value is not None:
            cases[row["case"]].append(value)
    return {case: mean(values) for case, values in sorted(cases.items())}


def _macro_effect(pairs: list[tuple[dict, dict]], metric: str, groups: dict[int, str], samples: int, seed: int) -> dict:
    values = defaultdict(list)
    for left, right in pairs:
        lhs, rhs = _metric(left, metric), _metric(right, metric)
        if lhs is not None and rhs is not None:
            values[left["case"]].append(lhs - rhs)
    scale = 100 if metric in RATE_METRICS else 1
    by_case = {case: scale * mean(differences) for case, differences in sorted(values.items())}
    clusters = defaultdict(list)
    for case, delta in by_case.items():
        clusters[_group(case, groups)].append(delta)
    return {
        "difference": mean(by_case.values()) if by_case else None,
        "unit": "percentage_points" if scale == 100 else "native_units",
        "paired_runs": sum(map(len, values.values())), "planned_pairs": len(pairs),
        "cases": len(by_case), "group_count": len(clusters),
        "ci95": _percentile_ci(clusters, mean, samples, seed),
        "case_differences": by_case,
        "leave_one_case_out": {case: mean(value for other, value in by_case.items() if other != case)
                               for case in by_case} if len(by_case) > 1 else {},
    }


def _capture_counts(row: dict) -> tuple[int, int] | None:
    correct, eligible = _metric(row, "correct_capture"), _metric(row, "eligible")
    if correct is None or eligible is None or eligible == 0:
        return None
    if type(correct) is not int or type(eligible) is not int or not 0 <= correct <= eligible:
        raise ValueError("正确采集计数须在可评事实数的范围内。")
    return correct, eligible


def _micro_effect(pairs: list[tuple[dict, dict]], groups: dict[int, str], samples: int, seed: int) -> dict:
    counts = defaultdict(list)
    transitions = []
    for left, right in pairs:
        lhs, rhs = _capture_counts(left), _capture_counts(right)
        if lhs is None or rhs is None:
            continue
        if lhs[1] != rhs[1]:
            raise ValueError("同病例轮次的两组参照事实数不一致。")
        case = left["case"]
        counts[case].append((lhs[0], rhs[0], lhs[1]))
        left_ref, right_ref = left.get("reference_sha256"), right.get("reference_sha256")
        a, b = left.get("fact_outcomes"), right.get("fact_outcomes")
        if left_ref and left_ref == right_ref and a is not None and b is not None:
            if len(a) != lhs[1] or len(b) != rhs[1]:
                raise ValueError("逐事实评分与可评事实数不符。")
            # Invalid or absent fact ratings do not imply an incorrect answer.
            if any(item is None for item in (*a, *b)):
                continue
            if a.count("correct") != lhs[0] or b.count("correct") != rhs[0]:
                raise ValueError("逐事实评分与正确采集数不符。")
            gain = [index for index, (l_grade, r_grade) in enumerate(zip(a, b), 1)
                    if l_grade == "correct" and r_grade != "correct"]
            loss = [index for index, (l_grade, r_grade) in enumerate(zip(a, b), 1)
                    if r_grade == "correct" and l_grade != "correct"]
            transitions.append({"case": case, "repeat": left["repeat"], "gained_fact_numbers": gain,
                                "lost_fact_numbers": loss})
    included = [item for rows in counts.values() for item in rows]
    left_count, right_count, denominator = map(sum, zip(*included)) if included else (0, 0, 0)
    clusters = defaultdict(list)
    for case, records in counts.items():
        clusters[_group(case, groups)].extend(records)

    def estimate(data):
        lhs, rhs, total = map(sum, zip(*data))
        return 100 * (lhs - rhs) / total

    return {
        "left_correct": left_count if denominator else None, "right_correct": right_count if denominator else None,
        "eligible_per_arm": denominator, "paired_runs": len(included), "planned_pairs": len(pairs),
        "difference_pp": estimate(included) if included else None,
        "ci95_pp": _percentile_ci(clusters, estimate, samples, seed),
        "leave_one_case_out_pp": {
            case: estimate([item for other, rows in counts.items() if other != case for item in rows])
            for case in counts
        } if len(counts) > 1 else {},
        "fact_transition_pairs": len(transitions),
        "gained_facts": sum(len(row["gained_fact_numbers"]) for row in transitions) if transitions else None,
        "lost_facts": sum(len(row["lost_fact_numbers"]) for row in transitions) if transitions else None,
        "fact_transitions": transitions,
    }


def _arm_curve(rows: list[dict]) -> list[dict]:
    usable = [(row["case"], row["cumulative_capture"]) for row in rows if row.get("cumulative_capture")]
    points = []
    for index in range(max((len(curve) for _, curve in usable), default=0)):
        by_case = defaultdict(list)
        for case, curve in usable:
            by_case[case].append(curve[min(index, len(curve) - 1)])
        points.append({
            "questions": index,
            "mean_correct_facts": mean(mean(values) for values in by_case.values()),
            "scored_runs": len(usable), "cases": len(by_case),
            "runs_observed_at_question": sum(len(curve) > index for _, curve in usable),
        })
    return points


def summarize_core_runs(runs: list[dict], groups: dict[int, str], *, seed: int = 20261216,
                        bootstrap_samples: int = 2000, arm_names: tuple[str, ...] = ARMS,
                        contrast_pairs: dict[str, tuple[str, str]] | None = None) -> dict:
    """Compute planned and observed denominators without replacing unavailable scores."""
    if type(bootstrap_samples) is not int or bootstrap_samples < 0 or bootstrap_samples == 1:
        raise ValueError("重采样次数须为 0 或至少 2 次。")
    if contrast_pairs is None:
        contrast_pairs = CONTRASTS
    if any(left not in arm_names or right not in arm_names for left, right in contrast_pairs.values()):
        raise ValueError("对比组须包含在运行计划中。")
    indexed = defaultdict(dict)
    for row in runs:
        key = row["case"], row["repeat"]
        arm = row["arm"]
        if any(type(item) is not int or item < 1 for item in key) or arm not in arm_names or arm in indexed[key]:
            raise ValueError("运行行的病例、轮次或组别无效或重复。")
        indexed[key][arm] = row
    planned = {
        key: {arm: rows.get(arm, {"case": key[0], "repeat": key[1], "arm": arm, "status": "planned",
                                "measures": None}) for arm in arm_names}
        for key, rows in sorted(indexed.items())
    }
    arms = {}
    for arm in arm_names:
        rows = [items[arm] for items in planned.values()]
        macros = {}
        for metric in METRICS:
            values = _case_means(rows, metric)
            macros[metric] = {"mean": mean(values.values()) if values else None, "cases": len(values),
                              "available_runs": sum(_metric(row, metric) is not None for row in rows)}
        counts = [value for row in rows if (value := _capture_counts(row)) is not None]
        correct, eligible = map(sum, zip(*counts)) if counts else (0, 0)
        arms[arm] = {
            "planned_runs": len(rows), "attempted_runs": sum(row["status"] != "planned" for row in rows),
            "status_counts": dict(Counter(row["status"] for row in rows)),
            "stop_reason_counts": dict(Counter(row["stop_reason"] for row in rows if row.get("stop_reason"))),
            "macro": macros, "micro_capture": {"correct": correct if eligible else None, "eligible": eligible,
                                             "rate": _ratio(correct, eligible), "scored_runs": len(counts)},
            "cumulative_capture": _arm_curve(rows),
        }
    contrasts = {}
    for label, (lhs, rhs) in contrast_pairs.items():
        pairs = []
        unmatched_references = []
        for key, rows in planned.items():
            left, right = rows[lhs], rows[rhs]
            refs = left.get("reference_sha256"), right.get("reference_sha256")
            if all(refs) and refs[0] != refs[1]:
                unmatched_references.append({"case": key[0], "repeat": key[1]})
                left, right = ({"case": key[0], "repeat": key[1], "arm": arm, "status": "planned"}
                               for arm in (lhs, rhs))
            pairs.append((left, right))
        existing = compare_arms([row for pair in pairs for row in pair], {label: (lhs, rhs)}, groups,
                                bootstrap_samples=bootstrap_samples, seed=seed)[label]
        contrasts[label] = {
            "left": lhs, "right": rhs,
            **existing,
            "paired_macro": {metric: _macro_effect(pairs, metric, groups, bootstrap_samples, seed)
                             for metric in METRICS},
            "paired_micro_capture": _micro_effect(pairs, groups, bootstrap_samples, seed),
            "reference_mismatch_pairs": unmatched_references,
        }
    return {
        "schema": "sop-core-study-summary/v1", "arms": arms, "contrasts": contrasts,
        "bootstrap": {"unit": "recording_or_case", "samples": bootstrap_samples, "seed": seed},
        "cumulative_capture_basis": "first_valid_cited_patient_turn_carry_forward_after_stop",
    }
