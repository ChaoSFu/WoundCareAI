"""Paired development statistics and text-free exports for mechanism V2."""

from __future__ import annotations

import csv
import io
import json
from collections import Counter, defaultdict
from statistics import mean

from scripts.interviews.offline_sop_pipeline import secure_write, write_json, write_jsonl
from scripts.interviews.sop_core_analysis import _percentile_ci


CONTRASTS = (("M1", "M0"), ("M2-R", "M1"), ("M2-P", "M2-R"), ("M3_static", "M2-P"),
             ("M3", "M3_static"), ("M3", "M0"))
HISTORICAL_CONTRASTS = (("M2", "M1"), ("M3", "M2"), ("M3_static", "M2"))
RATES = (
    "cqcr", "complete_coverage", "appropriate_handling_rate", "necessary_followup_recall", "useful_question_rate",
    "semantic_repeat_rate", "capture_rate", "record_rate", "evidence_retention", "appropriate_termination",
    "program_success_rate", "abnormal_termination_rate",
)
COUNTS = (
    "questions", "coverage_gain_per_question", "model_calls", "doctor_calls", "patient_calls",
    "state_extraction_calls", "repeat_guard_calls", "total_tokens", "elapsed_seconds",
    "evaluation_model_calls", "evaluation_tokens", "repeat_recovery_attempts", "repeat_recovery_accepts",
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
        if row["cqcr"] is None:
            continue
        score = checkpoints[row["scene_key"]]["evaluation"]["coverage"]
        curves.append(([point["coverage_points"] / score["target_count"] for point in score["snapshots"]],
                       checkpoints[row["scene_key"]]["case_id"]))
    results = []
    for index in range(budget + 1):
        observed = defaultdict(list)
        carried = defaultdict(list)
        for curve, case in curves:
            if index < len(curve):
                observed[case].append(curve[index])
            carried[case].append(curve[min(index, len(curve) - 1)])
        results.append({
            "question_budget": index, "observed_scenes": sum(map(len, observed.values())),
            "carried_forward_scenes": len(curves) - sum(map(len, observed.values())),
            "observed_only_macro": _avg(mean(values) for values in observed.values()),
            "fixed_budget_macro_with_terminal_carry": _avg(mean(values) for values in carried.values()),
        })
    return results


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
                    "score_attempt_errors": "|".join(codes),
                    "matched_candidates": (sum(match["scope"] == "matched" for match in question["matches"])
                                           if question["matches"] is not None else None)}
            questions.append({**labels, **item})
            if (question["matches"] is None or behavior.get(question["turn_id"]) in {"semantic_repeat", "uncertain"}
                    or any(match["scope"] != "matched" for match in question["matches"] or [])):
                candidates.append({**labels, "turn_id": question["turn_id"],
                                   "reason": codes[-1] if question["matches"] is None and codes else "question_or_scope_review"})
        for turn in evaluation["patient"]["turns"]:
            patients.append({**labels, "turn_id": turn["turn_id"], "codes": "|".join(turn["codes"])})
            if turn["codes"] != ["ok"]:
                candidates.append({**labels, "turn_id": turn["turn_id"], "reason": "patient_disclosure_review"})
        if row["cqcr"] is None or row["stop_reason"] == "loop_guard":
            candidates.append({**labels, "turn_id": None, "reason": "missing_primary_score_or_loop"})
        if row["cqcr"] is not None and row["capture_rate"] is not None and abs(row["cqcr"] - row["capture_rate"]) >= .25:
            candidates.append({**labels, "turn_id": None, "reason": "question_and_capture_disagree_by_25pp"})
        for target in record["targets"]:
            target_id = target["target_id"]
            seen = coverage["components"].get(target_id, {})
            for component in target["components"]:
                key = component["id"]
                refs = seen.get(key, [])
                verified = not coverage["scoring_failed_turns"] and bool(record["dialogue"]["turns"])
                components.append({**labels, "concept_id": target["concept_id"], "target_id": target_id, "component_id": key,
                                   "scope": target["scope"], "period": target["period"], "weight": component["weight"],
                                   "covered": int(bool(refs)) if verified else None, "first_turn": refs[0] if refs else None})
                counts = fields[(row["arm"], target["concept_id"], key)]
                counts["planned"] += 1
                counts["scored"] += int(verified)
                counts["covered"] += int(verified and bool(refs))
        for fact in (record.get("capture") or {}).get("fact_ratings", []):
            final = next((entry for entry in (record.get("record_score") or {}).get("fact_ratings", [])
                          if entry["fact_id"] == fact["fact_id"]), {})
            facts.append({**labels, "fact_id": fact["fact_id"], "capture": (fact.get("dialogue") or {}).get("status"),
                          "record": final.get("supported_record_status"), "score_status": fact.get("rating_status")})
        by_turn = {item["turn_id"]: item for item in coverage["snapshots"] if item.get("turn_id")}
        current = coverage["snapshots"][0]
        observed = {item["turn_id"]: item for item in evaluation["observed"]}
        for turn in record["dialogue"]["turns"]:
            current = by_turn.get(turn["turn_id"], current)
            snapshots.append({**labels, "turn_id": turn["turn_id"], "role": turn["role"],
                              "coverage": current, "observed": observed.get(turn["turn_id"])})
    _csv(out / "question_level_scores.csv", questions, (*identity, "turn_id", "question_number", "new_coverage_points",
                                                       "matched_candidates", "behavior", "score_attempt_errors"))
    _csv(out / "component_level_scores.csv", components, (*identity, "concept_id", "target_id", "component_id",
                                                           "scope", "period", "weight", "covered", "first_turn"))
    _csv(out / "fact_coverage_scores.csv", facts, (*identity, "fact_id", "capture", "record", "score_status"))
    _csv(out / "patient_diagnostics.csv", patients, (*identity, "turn_id", "codes"))
    _csv(out / "old_vs_new_scores.csv", rows, (*identity, "old_capture_rate", "capture_rate", "record_rate",
                                               "prior_cqcr", "cqcr", "complete_coverage", "prefix_cqcr", "stop_reason"))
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


def write_report(out, rows: list[dict], checkpoints: dict, plan: dict) -> dict:
    arms = plan["arms"]
    pairs = CONTRASTS + HISTORICAL_CONTRASTS if plan["phase"] == "historical-rescore" else CONTRASTS
    comparisons = {f"{left}_minus_{right}": {metric: _pair(rows, left, right, metric, plan["setup"]["seed"])
                                              for metric in (*RATES, *COUNTS)}
                   for left, right in pairs if left in arms and right in arms}
    summaries = {}
    for arm in arms:
        group = [row for row in rows if row["arm"] == arm]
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
            "failed_question_reasons": dict(Counter(row["coverage_attempt_errors"][key][-1]
                for row in group for key in row["scoring_failed_turns"])),
            "coverage_curve": _curve(group, checkpoints, plan["setup"]["max_questions"]),
        }
    report = {"plan": plan, "arms": summaries, "contrasts": comparisons, "runs": rows,
              "review_status": "pending_clinical_review"}
    _write_tables(out, rows, checkpoints, comparisons)
    write_json(out / "report.json", report)
    lines = ["# 伤口问诊机制 V2 开发对照", "",
             "覆盖率以预冻结的病例适用目标为分母。各字段内部属性权重归一。"
             "医生问句评分使用仅含医生问题的输入，患者披露另行审核。缺分保留为空。", "",
             "| 组别 | 已记录 / 计划 | CQCR 及有分场次 | 完全覆盖 | 有效提问 | 必要追问 | 重复率 | 提问 | 合理终止 | 调用 | Tokens |",
             "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]
    for arm, summary in summaries.items():
        def fmt(metric):
            value = summary["macro"][metric]["mean"]
            return "—" if value is None else f"{value:.1%}" if metric in RATES else f"{value:.1f}"
        lines.append(f"| {arm} | {summary['reported']} / {summary['planned']} | {fmt('cqcr')} "
                     f"({summary['macro']['cqcr']['scored_runs']}) | " + " | ".join(fmt(metric) for metric in
                     ("complete_coverage", "useful_question_rate", "necessary_followup_recall", "semantic_repeat_rate",
                      "questions", "appropriate_termination", "model_calls", "total_tokens")) + " |")
    lines.extend(["", "## CQCR 病例配对差", ""])
    for name, metrics in comparisons.items():
        result = metrics["cqcr"]
        diff = result["difference"]
        effect = "缺失" if diff is None else f"{diff:+.2f} 个百分点"
        lines.append(f"- {name} · {effect} · {result['paired_runs']}/{result['planned_pairs']} 对。")
    lines.extend(["", "## 问诊终止", "",
                  "| 组别 | 问诊完成 | 循环中断 | 其他失败 | 循环后新方案尝试 / 验证通过 |",
                  "| --- | ---: | ---: | ---: | ---: |"])
    for arm in arms:
        group = [row for row in rows if row["arm"] == arm]
        loops = sum(row["stop_reason"] == "loop_guard" for row in group)
        finished = sum(row["status"] == "completed" and row["stop_reason"] != "loop_guard" for row in group)
        attempts = sum(row["repeat_recovery_attempts"] for row in group)
        accepts = sum(row["repeat_recovery_accepts"] for row in group)
        lines.append(f"| {arm} | {finished} | {loops} | {len(group) - finished - loops} | {attempts} / {accepts} |")
    lines.extend(["", "## CQCR 缺分诊断", ""])
    failed = Counter(reason for row in rows for turn in row["scoring_failed_turns"]
                     for reason in row["coverage_attempt_errors"][turn][-1:])
    lines.append(f"CQCR 有分 {sum(row['cqcr'] is not None for row in rows)}/{len(rows)} 场。"
                 "未通过校验的问题在逐问表中附诊断码。")
    for reason, count in sorted(failed.items()):
        lines.append(f"- {reason} · {count} 问")
    lines.extend(["", "置信区间、配对分母、等预算曲线、逐病例数据和调试码见 JSON 及表格。"
                  "历史复评分别报告，不与新六组并作独立临床样本。", ""])
    secure_write(out / "report.md", "\n".join(lines))
    return report
