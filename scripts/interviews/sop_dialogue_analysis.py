"""Describe paired interview runs while preserving case and recording boundaries."""

from __future__ import annotations

import csv
import io
import random
import re
from collections import defaultdict
from pathlib import Path
from statistics import mean, quantiles

from scripts.interviews.offline_sop_pipeline import secure_write


MEASURES = ("capture_rate", "record_rate")
DIAGNOSTIC_COLUMNS = (
    "patient_validation_retries", "judge_validation_retries", "judge_record_repairs",
    "patient_disclosures_discarded", "doctor_validation_retries", "patient_repeat_retries",
    "patient_repeat_persisted", "doctor_finish_question_retries", "doctor_record_flags_count",
    "doctor_repeat_question_retries", "doctor_repeat_replan_questions", "doctor_repeat_close_attempts",
    "judge_shared_evidence_warnings",
)
RUN_NUMBERS = ("case", "repeat", "scoring_failure", "questions", "run_seconds", *DIAGNOSTIC_COLUMNS)
RUN_CODES = ("arm", "status", "stop_reason", "failure_stage")
RUN_COLUMNS = ("case", "repeat", "arm", "status", "scoring_failure", "questions", "run_seconds")
MEASURE_COLUMNS = (
    "eligible", "correct_capture", "partial_capture", "correct_record", *MEASURES,
    "chart_supported_record", "patient_unsupported", "summary_unsupported",
)


def _eligible_rate(row: dict, measure: str) -> float | None:
    measures = row.get("measures")
    value = measures.get(measure) if measures is not None else None
    if value is None:
        return None
    if type(value) not in {int, float} or not 0 <= value <= 1:
        raise ValueError(f"指标 {measure} 须为 0 至 1 的数值或空值。")
    return float(value)


def _paired_measure(
    pairs: dict[tuple[int, int], dict[str, dict]],
    left: str,
    right: str,
    measure: str,
    groups: dict[int, str],
    bootstrap_samples: int,
    seed: int,
) -> dict:
    complete = defaultdict(list)
    bounds = defaultdict(list)
    missing_left = missing_right = missing_pairs = 0
    for (case, _), rows in pairs.items():
        left_rate = _eligible_rate(rows.get(left, {}), measure)
        right_rate = _eligible_rate(rows.get(right, {}), measure)
        missing_left += left_rate is None
        missing_right += right_rate is None
        if left_rate is not None and right_rate is not None:
            complete[case].append(left_rate - right_rate)
        else:
            missing_pairs += 1

        lower = (0 if left_rate is None else left_rate) - (1 if right_rate is None else right_rate)
        upper = (1 if left_rate is None else left_rate) - (0 if right_rate is None else right_rate)
        bounds[case].append((lower, upper))

    effects = {case: mean(repeat_deltas) for case, repeat_deltas in complete.items()}
    clustered_effects = defaultdict(list)
    for case, delta in effects.items():
        group = ("recording", groups[case]) if groups.get(case) else ("case", case)
        clustered_effects[group].append(delta)

    ci = None
    clusters = list(clustered_effects.values())
    if len(clusters) >= 2 and bootstrap_samples >= 2:
        rng = random.Random(seed)
        resampled = [
            100 * mean(delta for cluster in rng.choices(clusters, k=len(clusters)) for delta in cluster)
            for _ in range(bootstrap_samples)
        ]
        percentiles = quantiles(resampled, n=40, method="inclusive")
        ci = [percentiles[0], percentiles[-1]]

    missing_bounds = None
    if missing_pairs:
        missing_bounds = [100 * mean(mean(interval[side] for interval in repeats) for repeats in bounds.values())
                          for side in (0, 1)]
    return {
        "cases": len(effects),
        "paired_runs": len(pairs) - missing_pairs,
        "difference_pp": 100 * mean(effects.values()) if effects else None,
        "group_count": len(clusters),
        "ci95_pp": ci,
        "planned_cases": len(bounds),
        "planned_pairs": len(pairs),
        "missing_pairs": missing_pairs,
        "missing_left": missing_left,
        "missing_right": missing_right,
        "bounded_difference_pp": missing_bounds,
    }


def compare_arms(
    rows: list[dict],
    contrasts: dict[str, tuple[str, str]],
    groups: dict[int, str] | None = None,
    *,
    bootstrap_samples: int = 2000,
    seed: int = 20261213,
) -> dict:
    """Compare left minus right, averaging paired repeat differences within cases first.

    Pass planned or failed rows with null ``measures`` to preserve denominators.
    A plan with both arms unrun is visible only if at least one placeholder row
    exists. Without groups, the case is the bootstrap unit. Missing-score bounds
    address the full plan under rates in [0, 1], separately from the paired CI.
    """
    if type(bootstrap_samples) is not int or bootstrap_samples < 0 or bootstrap_samples == 1:
        raise ValueError("重采样次数须为 0 或至少 2 次。")
    indexed = defaultdict(dict)
    for row in rows:
        case, repeat, arm = row["case"], row["repeat"], row["arm"]
        if type(case) is not int or type(repeat) is not int or not isinstance(arm, str) or not arm:
            raise ValueError("运行行须有数字病例编号、重复编号和组别。")
        pair = indexed[case, repeat]
        if arm in pair:
            raise ValueError("同一病例、重复轮次和组别有多条运行行。")
        pair[arm] = row

    results = {}
    for label, (left, right) in contrasts.items():
        if left == right:
            raise ValueError("配对差须指定两个不同组别。")
        pairs = {key: indexed[key] for key in sorted(indexed) if left in indexed[key] or right in indexed[key]}
        results[label] = {
            measure: _paired_measure(pairs, left, right, measure, groups or {}, bootstrap_samples, seed)
            for measure in MEASURES
        }
    return results


def write_run_metrics_csv(path: Path, rows: list[dict]) -> None:
    """Export codes and compiled metrics with no dialogue or source identifiers."""
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, fieldnames=[
        *RUN_COLUMNS, *MEASURE_COLUMNS, "stop_reason", "failure_stage",
        *DIAGNOSTIC_COLUMNS,
    ])
    writer.writeheader()
    for row in rows:
        metrics = row.get("measures") or {}
        safe_row = {
            key: row[key] for key in RUN_NUMBERS if type(row.get(key)) in {int, float, bool}
        }
        safe_row.update({key: row[key] for key in RUN_CODES
                         if isinstance(row.get(key), str) and re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]*", row[key])})
        safe_row.update({key: metrics[key] for key in MEASURE_COLUMNS if type(metrics.get(key)) in {int, float}})
        writer.writerow(safe_row)
    secure_write(path, "\ufeff" + buffer.getvalue())
