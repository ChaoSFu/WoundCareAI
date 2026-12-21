"""Explicit-denominator summaries for the retrospective and prospective cohorts."""

from __future__ import annotations

from collections import defaultdict
from statistics import mean

from scripts.interviews.sop_mechanism_v2_report import CONTRASTS, _csv

BUDGETS = (5, 10, 15, 20, 25, 32)
LABELS = {
    "cqcr": "CQCR", "complete_coverage": "完全覆盖目标", "key_question_coverage": "候选关键问题",
    "useful_question_rate": "有效提问", "necessary_followup_recall": "必要追问召回",
    "literal_repeat_rate": "字面重复", "semantic_repeat_rate": "语义重复",
    "questions": "实际提问数", "coverage_gain_per_question": "每问新增目标分",
    "capture_rate": "正确事实采集", "record_rate": "正确终稿记录", "evidence_retention": "正确采集留存",
    "documentation_loss": "正确采集但终稿未正确记录", "unsupported_record": "终稿无据陈述",
    "unsupported_patient": "患者无据陈述", "patient_wrong_time": "患者时段错误",
    "patient_wrong_subject": "患者对象错误", "question_wrong_time": "问句属性时段错配",
    "question_wrong_subject": "问句属性对象错配", "record_metadata_conflict": "终稿范围或时段冲突",
    "program_success_rate": "程序完成", "cqcr_available": "CQCR 可评分",
    "natural_finish": "主动结束", "budget_exhaustion": "预算耗尽",
    "deterministic_finish": "确定性调度结束", "technical_failure": "技术失败",
    "appropriate_termination": "临床合理结束", "information_sufficient": "信息充分",
    "internal_handoff": "有内部交接", "visible_finish": "患者可见收尾",
    "model_calls": "问诊及终稿相关模型调用", "total_tokens": "问诊及终稿相关模型 Token",
    "elapsed_question_phase": "问诊墙钟秒", "evaluation_model_calls": "独立评价调用", "evaluation_tokens": "独立评价 Token",
    "evaluation_seconds": "独立评价墙钟秒", "auxiliary_recheck_calls": "回顾性辅助复评调用",
}
LABELS.update({f"cqcr_at_{budget}": f"第 {budget} 问等预算 CQCR" for budget in BUDGETS})
COUNTS = {"questions", "coverage_gain_per_question", "documentation_loss", "unsupported_record", "unsupported_patient",
          "model_calls", "total_tokens", "elapsed_question_phase", "evaluation_model_calls", "evaluation_tokens",
          "evaluation_seconds", "auxiliary_recheck_calls",
          "question_wrong_time", "question_wrong_subject", "record_metadata_conflict"}
LOWER_IS_BETTER = {"literal_repeat_rate", "semantic_repeat_rate", "technical_failure", "questions",
                   "documentation_loss", "unsupported_record", "unsupported_patient", "patient_wrong_time",
                   "patient_wrong_subject", "question_wrong_time", "question_wrong_subject", "record_metadata_conflict",
                   "model_calls", "total_tokens", "elapsed_question_phase", "evaluation_model_calls", "evaluation_tokens",
                   "evaluation_seconds", "auxiliary_recheck_calls"}
DENOMINATORS = {
    "cqcr": "适用冻结目标", "complete_coverage": "适用冻结目标", "key_question_coverage": "适用候选关键目标",
    "useful_question_rate": "有明确独立判定的问句", "necessary_followup_recall": "已成立且履行可评的必要追问机会",
    "literal_repeat_rate": "实际发出问句", "semantic_repeat_rate": "有明确独立判定的问句",
    "coverage_gain_per_question": "实际发出问句", "capture_rate": "纳入评分的参考事实",
    "record_rate": "纳入评分的参考事实", "evidence_retention": "正确采集事实",
    "patient_wrong_time": "经独立核验的患者话轮", "patient_wrong_subject": "经独立核验的患者话轮",
    "appropriate_termination": "有明确合理性判定的场次", "information_sufficient": "有明确信息充分性判定的场次",
}
DENOMINATORS.update({f"cqcr_at_{budget}": "在相应问数有可评等预算终点的冻结目标" for budget in BUDGETS})


def measure(value, denominator=1, *, numerator=None, pending=0, planned=None):
    if not denominator or value is None:
        return {"value": None, "numerator": None, "denominator": None, "pending": pending, "planned": planned}
    return {"value": value, "numerator": value * denominator if numerator is None else numerator,
            "denominator": denominator, "pending": pending, "planned": denominator if planned is None else planned}


def scene_metrics(row: dict, saved: dict) -> dict:
    evaluation = saved["evaluation"]
    coverage = evaluation["coverage"]
    behavior = evaluation["behavior"]
    patient = evaluation["patient"]
    capture, record = saved.get("capture") or {}, saved.get("record_score") or {}
    n = row["questions"]
    qjudged = behavior.get("effective_denominators", {}).get("doctor_questions", 0)
    followup = row["followup_counts"]
    capture_valid = sum(item.get("rating_status") == "complete" for item in capture.get("fact_ratings", []))
    record_valid = sum(item.get("rating_status") == "complete" and item.get("supported_record_status") is not None
                       for item in record.get("fact_ratings", []))
    metrics = {
        "cqcr": measure(row["cqcr"], row["target_count"], numerator=row["coverage_points"],
                        pending=len(coverage["unknown_components"]), planned=row["target_count"]),
        "complete_coverage": measure(row["complete_coverage"], row["target_count"], numerator=row["complete_target_count"],
                                     pending=len(coverage["unknown_components"]), planned=row["target_count"]),
        "key_question_coverage": measure(row["key_question_coverage"], row["key_question_target_count"],
                                         pending=int(row["key_question_coverage"] is None and bool(row["key_question_target_count"])),
                                         planned=row["key_question_target_count"]),
        "useful_question_rate": measure(row["useful_question_rate"], qjudged, pending=(n or 0) - qjudged, planned=n),
        "necessary_followup_recall": measure(row["necessary_followup_recall"], followup.get("opportunities", 0),
                                             pending=followup.get("unknown_opportunity_attributes", 0) + followup.get("pending", 0),
                                             planned=followup.get("opportunities", 0)),
        "literal_repeat_rate": measure(row["literal_repeat_rate"], n),
        "semantic_repeat_rate": measure(row["semantic_repeat_rate"], qjudged, pending=(n or 0) - qjudged, planned=n),
        "questions": measure(n),
        "coverage_gain_per_question": measure(row["coverage_gain_per_question"], n, numerator=row["coverage_points"]),
        "capture_rate": measure(row["capture_rate"], row["eligible_facts"], numerator=row["correct_capture"],
                                planned=row["eligible_facts"], pending=row["eligible_facts"] - capture_valid),
        "record_rate": measure(row["record_rate"], row["eligible_facts"], numerator=row["correct_record"],
                               planned=row["eligible_facts"], pending=row["eligible_facts"] - record_valid),
        "evidence_retention": measure(row["evidence_retention"], row["correct_capture"],
                                      numerator=len(record.get("retained_fact_ids") or []), planned=row["correct_capture"]),
        "documentation_loss": measure(len(record["documentation_loss"]) if record.get("documentation_loss") is not None else None),
        "program_success_rate": measure(row["program_success_rate"]),
        "cqcr_available": measure(int(row["cqcr"] is not None)),
        "natural_finish": measure(int(row["completion_class"] == "doctor_finished")),
        "budget_exhaustion": measure(int(row["budget_exhausted"])),
        "deterministic_finish": measure(int(row["completion_class"] == "deterministic_schedule_finished")),
        "technical_failure": measure(int(row["status"] == "failed")),
        "appropriate_termination": measure(row["appropriate_termination"], pending=int(row["appropriate_termination"] is None)),
        "information_sufficient": measure({"sufficient": 1, "insufficient": 0}.get(row["information_sufficiency"]),
                                          pending=int(row["information_sufficiency"] not in {"sufficient", "insufficient"})),
        "internal_handoff": measure(int((row["internal_handoff_fields"] or 0) > 0) if n is not None else None),
        "visible_finish": measure(int(row["patient_visible_finish"]) if n is not None else None),
    }
    for key, verdict, field in (("unsupported_record", record, "unsupported_claims"), ("unsupported_patient", capture, "patient_claim_issues")):
        items = verdict.get(field)
        metrics[key] = measure(sum(item["kind"] == "unsupported" for item in items) if items is not None else None)
    for key in ("wrong_time", "wrong_subject"):
        audited = patient.get("validated_turns", 0)
        planned = patient.get("planned_turns", 0)
        count = patient.get("code_counts", {}).get(key, 0)
        metrics[f"patient_{key}"] = measure(count / audited if audited else None, audited, numerator=count,
                                            planned=planned, pending=planned - audited)
        count = sum(item["scope"] == key for q in coverage["questions"]
                    for item in (q["matches"] if q["matches"] is not None else q["validated_partial_matches"]))
        metrics[f"question_{key}"] = measure(count if not coverage["scoring_failed_turns"] and n is not None else None,
                                             pending=len(coverage["scoring_failed_turns"]))
    facts = [item for item in record.get("fact_ratings", []) if item.get("rating_status") == "complete"]
    metrics["record_metadata_conflict"] = measure(sum("record_reference_metadata_conflict" in item["support_warnings"] for item in facts)
                                                   if record.get("record_support_complete") else None)
    for key in ("model_calls", "total_tokens", "elapsed_question_phase", "evaluation_model_calls", "evaluation_tokens", "elapsed_evaluation_seconds"):
        metrics["evaluation_seconds" if key == "elapsed_evaluation_seconds" else key] = measure(row.get(key))
    auxiliary = row.get("auxiliary_diagnostics")
    metrics["auxiliary_recheck_calls"] = measure(auxiliary["extra_cost"]["calls"] if auxiliary else None)
    snapshots = coverage["snapshots"]
    for budget in BUDGETS:
        visible = snapshots[min(budget, len(snapshots) - 1)]
        eligible = n is not None and (budget <= n or row["status"] == "completed")
        valid = eligible and not visible.get("incomplete_to_here") and row["target_count"] > 0
        metrics[f"cqcr_at_{budget}"] = measure(visible["coverage_points"] / row["target_count"] if valid else None,
                                                row["target_count"], pending=len(visible.get("unknown_components", [])),
                                                planned=row["target_count"])
    return metrics


def complete_report(out, rows, checkpoints, plan):
    scopes = {"all": rows}
    for name in plan["cohorts"]:
        scopes[name] = [row for row in rows if row["cohort"] == name]
    measures = {row["scene_key"]: scene_metrics(row, checkpoints[row["scene_key"]]) for row in rows}
    scene_rows, summary, paired = [], [], []
    for cohort, subset in scopes.items():
        by_arm = defaultdict(list)
        for row in subset:
            by_arm[row["arm"]].append(row)
            if cohort != "all":
                scene_rows.extend({"cohort": cohort, "case_id": row["case_id"], "arm": row["arm"], "metric": key, **value}
                                  for key, value in measures[row["scene_key"]].items())
        for arm, entries in by_arm.items():
            for metric in LABELS:
                gathered = [measures[row["scene_key"]][metric] for row in entries]
                valid = [item for item in gathered if item["value"] is not None]
                denom = sum(item["denominator"] for item in valid)
                numerator = sum(item["numerator"] for item in valid)
                summary.append({"cohort": cohort, "arm": arm, "metric": metric,
                                "denominator_unit": DENOMINATORS.get(metric, "该指标可评价场次"),
                                "macro": mean(item["value"] for item in valid) if valid else None,
                                "micro": numerator / denom if denom else None, "numerator": numerator if denom else None,
                                "denominator": denom, "valid_cases": len(valid), "missing_cases": len(gathered) - len(valid),
                                "pending_items": sum(item["pending"] for item in gathered)})
        for left, right in CONTRASTS:
            rhs = {row["case_id"]: row for row in by_arm[right]}
            pairs = [(row, rhs[row["case_id"]]) for row in by_arm[left] if row["case_id"] in rhs]
            for metric in LABELS:
                deltas = {}
                for a, b in pairs:
                    x, y = (measures[row["scene_key"]][metric]["value"] for row in (a, b))
                    if x is not None and y is not None:
                        deltas[a["case_id"]] = x - y
                # Positive is always left minus right. A positive cost delta is extra cost.
                wins = sum(delta > 1e-10 for delta in deltas.values())
                losses = sum(delta < -1e-10 for delta in deltas.values())
                paired.append({"cohort": cohort, "left": left, "right": right, "metric": metric,
                               "mean_left_minus_right": mean(deltas.values()) if deltas else None,
                               "positive": wins, "tie": len(deltas) - wins - losses, "negative": losses,
                               "wins": losses if metric in LOWER_IS_BETTER else wins,
                               "losses": wins if metric in LOWER_IS_BETTER else losses,
                               "paired_cases": len(deltas), "missing_pairs": len(pairs) - len(deltas), "by_case": deltas})
    _csv(out / "scene_metrics.csv", scene_rows, tuple(scene_rows[0]))
    _csv(out / "cohort_metrics.csv", summary, tuple(summary[0]))
    _csv(out / "paired_metrics.csv", paired, tuple(paired[0]))
    lines = ["", "## 分层核心指标与显式分母", "",
             ("开发验证。所有问诊为本次新生成，关键问题在开跑前冻结。"
              if plan.get("independent_cohort_reason") else
              "开发验证。原四病例关键问题为回顾性评分，新增七病例为开跑前冻结的探索性候选评价。")
             + "临床审核状态 pending_clinical_review。以下各组单元为宏平均 / 微平均 · 有效病例数。",
             "CQCR 的目标内属性按冻结权重归一。宏平均每病例等权，微平均按表中分母汇总。"
             "例如两个病例分别覆盖 1/2、1/4 个目标分，宏平均为 37.5%，微平均为 2/6 或 33.3%。",
             "必要追问使用已成立机会为分母，并单列待核机会。终稿留存以正确采集事实为分母。"
             "计数类指标默认以可评价场次为分母。未评价和待核单列 CSV。",
             "字面重复以实际问句中超出唯一问句的次数为分子。语义重复和有效提问按明确的独立判定计数。"
             "例如 10 个有效判定中有 2 个语义重复，语义重复率为 20%。每问新增为属性加权目标分除以实际发问数。",
             "配对胜负以覆盖和质量更高、重复及成本更低为方向。原始正差、平局和负差另列。"
             "终止类别的频率差按描述性指标解读。",
             "病例配对为左组减右组。静态调度、流程反馈和临床状态路径可能同时不同，需结合执行证据解释。"]
    layout = (
        ("六组核心指标", ("cqcr", "complete_coverage", "key_question_coverage", "useful_question_rate", "necessary_followup_recall")),
        ("问诊效率和模型成本", ("literal_repeat_rate", "semantic_repeat_rate", "questions", "coverage_gain_per_question",
                          "model_calls", "total_tokens", "elapsed_question_phase", "evaluation_model_calls")),
        ("事实采集和记录质量", ("capture_rate", "record_rate", "evidence_retention", "documentation_loss", "unsupported_record",
                         "record_metadata_conflict")),
        ("技术异常及评价完整性", ("program_success_rate", "cqcr_available", "natural_finish", "budget_exhaustion", "deterministic_finish",
                            "technical_failure", "appropriate_termination", "information_sufficient", "internal_handoff", "visible_finish")),
        ("等预算累计覆盖", tuple(f"cqcr_at_{budget}" for budget in BUDGETS)),
    )
    indexed = {(item["cohort"], item["arm"], item["metric"]): item for item in summary}

    def fmt(value, metric):
        return "—" if value is None else (f"{value:.2f}" if metric in COUNTS else f"{value:.1%}")

    for cohort in scopes:
        lines.extend(["", f"### {cohort} · {len(scopes[cohort])} 场"])
        for title, metrics in layout:
            lines.extend(["", f"#### {title}", "", "| 组别 | " + " | ".join(LABELS[key] for key in metrics) + " |",
                          "| --- |" + " ---: |" * len(metrics)])
            for arm in plan["arms"]:
                group = [indexed[cohort, arm, key] for key in metrics]
                cells = [f"{fmt(item['macro'], item['metric'])} / {fmt(item['micro'], item['metric'])} · {item['valid_cases']}"
                         for item in group]
                lines.append(f"| {arm} | " + " | ".join(cells) + " |")
        lines.extend(["", "#### 病例配对 CQCR", "", "| 比较 | 平均差（百分点） | 左高 / 持平 / 左低 | 有效 / 计划 |",
                      "| --- | ---: | --- | --- |"])
        for item in paired:
            if item["cohort"] != cohort or item["metric"] != "cqcr":
                continue
            difference = item["mean_left_minus_right"]
            delta = "—" if difference is None else f"{100*difference:+.2f}"
            lines.append(f"| {item['left']} − {item['right']} | {delta} | {item['positive']} / {item['tie']} / {item['negative']} | "
                         f"{item['paired_cases']} / {item['paired_cases'] + item['missing_pairs']} |")
    lines.extend(["", "逐病例 CQCR 与剩余异常见上方逐场表。所有指标的描述性病例差与有效分母见 paired_metrics.csv、"
                  "scene_metrics.csv 和 cohort_metrics.csv。等预算曲线仅对正常提前结束且有分的场次沿用终点。"])
    return {"summary": summary, "paired": paired, "denominators": DENOMINATORS}, lines
