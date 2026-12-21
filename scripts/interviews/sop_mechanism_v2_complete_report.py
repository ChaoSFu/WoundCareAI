"""Explicit-denominator summaries for the retrospective and prospective cohorts."""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean

from scripts.interviews.sop_mechanism_v2_report import CONTRASTS, _csv

BUDGETS = (5, 10, 15, 20, 25, 32)
LABELS = {
    "cqcr": "CQCR", "complete_coverage": "完全覆盖目标", "key_question_coverage": "候选关键问题",
    "useful_question_rate": "有效提问", "necessary_followup_recall": "必要追问召回",
    "literal_repeat_rate": "字面重复", "semantic_repeat_rate": "语义重复",
    "questions": "实际提问数", "coverage_gain_per_question": "每问新增目标分",
    "capture_rate": "正确事实采集", "record_rate": "正确终稿覆盖", "evidence_retention": "条件事实留存",
    "end_to_end_retention": "端到端事实留存",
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
    "end_to_end_retention": "全部适用参照事实",
    "patient_wrong_time": "经独立核验的患者话轮", "patient_wrong_subject": "经独立核验的患者话轮",
    "appropriate_termination": "有明确合理性判定的场次", "information_sufficient": "有明确信息充分性判定的场次",
}
DENOMINATORS.update({f"cqcr_at_{budget}": "在相应问数有可评等预算终点的冻结目标" for budget in BUDGETS})


CORE = ("cqcr", "capture_rate", "record_rate", "evidence_retention", "end_to_end_retention")
STATUS_LABELS = {
    "valid": "有效数值", "not_applicable": "已完成 · N/A", "generation_failed": "生成失败",
    "evaluation_failed": "评分失败", "pending_human_review": "待人工审核",
}
COMPLETE = {"valid", "not_applicable"}


def measure(value, denominator=1, *, numerator=None, pending=0, planned=None, status=None):
    status = status or ("valid" if denominator and value is not None else "evaluation_failed")
    if status != "valid":
        return {"value": None, "numerator": None, "denominator": 0 if status == "not_applicable" else None,
                "pending": pending, "planned": planned, "status": status}
    return {"value": value, "numerator": value * denominator if numerator is None else numerator,
            "denominator": denominator, "pending": pending, "planned": denominator if planned is None else planned,
            "status": status}


def outcome_measures(row: dict, saved: dict) -> dict:
    capture, record = saved.get("capture") or {}, saved.get("record_score") or {}
    capture_rows = capture.get("fact_ratings", [])
    record_rows = record.get("fact_ratings", [])
    captured = {item["fact_id"] for item in capture_rows if item.get("rating_status") == "complete"
                and item.get("dialogue", {}).get("status") == "correct"}
    recorded = {item["fact_id"] for item in record_rows if item.get("rating_status") == "complete"
                and item.get("supported_record_status") == "correct"}
    eligible = row["eligible_facts"]
    capture_valid = sum(item.get("rating_status") == "complete" for item in capture_rows)
    record_valid = sum(item.get("rating_status") == "complete" and item.get("supported_record_status") is not None
                       for item in record_rows)
    record_missing = ("generation_failed" if saved.get("doctor_record") is None else "evaluation_failed")
    both_valid = (eligible > 0 and row["capture_rate"] is not None and row["record_rate"] is not None
                  and capture_valid == eligible and record_valid == eligible
                  and len(captured) == row["correct_capture"] and len(recorded) == row["correct_record"])
    both = len(captured & recorded) if both_valid else None
    retained = record.get("retained_fact_ids")
    correct_capture = row["correct_capture"]
    applicable = eligible > 0 and correct_capture != 0
    no_facts = "not_applicable" if eligible == 0 else None
    audit = record.get("unsupported_claims")
    audit_status = (record.get("record_claim_adjudication") or {}).get("status")
    return {
        "capture_rate": measure(row["capture_rate"], eligible, numerator=correct_capture, planned=eligible,
                                pending=eligible - capture_valid, status=no_facts),
        "record_rate": measure(row["record_rate"], eligible, numerator=row["correct_record"], planned=eligible,
                               pending=eligible - record_valid, status=no_facts or (
                                   record_missing if row["record_rate"] is None else None)),
        "evidence_retention": measure(row["evidence_retention"], correct_capture,
                                      numerator=len(retained) if retained is not None else None, planned=correct_capture,
                                      status=("not_applicable" if not applicable else
                                              record_missing if row["evidence_retention"] is None else None)),
        "end_to_end_retention": measure(both / eligible if both is not None else None, eligible, numerator=both,
                                        planned=eligible,
                                        status=no_facts or (record_missing if both is None else None)),
        "unsupported_record": measure(sum(item["kind"] == "unsupported" for item in audit) if audit is not None else None,
                                      status="pending_human_review" if audit_status == "pending_human_review" else
                                      record_missing if audit is None else None,
                                      pending=len(record.get("errors", {}).get("claims", []))),
    }


def scene_metrics(row: dict, saved: dict) -> dict:
    evaluation = saved["evaluation"]
    coverage = evaluation["coverage"]
    behavior = evaluation["behavior"]
    patient = evaluation["patient"]
    capture, record = saved.get("capture") or {}, saved.get("record_score") or {}
    n = row["questions"]
    qjudged = behavior.get("effective_denominators", {}).get("doctor_questions", 0)
    followup = row["followup_counts"]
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
        **outcome_measures(row, saved),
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
    issues = capture.get("patient_claim_issues")
    metrics["unsupported_patient"] = measure(sum(item["kind"] == "unsupported" for item in issues)
                                             if issues is not None else None)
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


def _summarize(entries, measures, metric):
    by_case = defaultdict(list)
    numerator, denominator = 0, 0
    gathered = [measures[row["scene_key"]][metric] for row in entries]
    counts = dict.fromkeys(STATUS_LABELS, 0)
    counts.update(Counter(item["status"] for item in gathered))
    for row, item in zip(entries, gathered):
        if item["status"] == "valid":
            by_case[row["case_id"]].append(item["value"])
            numerator += item["numerator"]
            denominator += item["denominator"]
    return {"denominator_unit": DENOMINATORS.get(metric, "该指标可评价场次"),
            "macro": mean(mean(values) for values in by_case.values()) if by_case else None,
            "macro_cases": len(by_case), "micro": numerator / denominator if denominator else None,
            "numerator": numerator if denominator else None, "denominator": denominator,
            "valid_cases": counts["valid"], "completed_scenes": sum(counts[key] for key in COMPLETE),
            "planned_scenes": len(entries),
            "missing_cases": sum(count for key, count in counts.items() if key not in COMPLETE),
            "pending_items": sum(item["pending"] for item in gathered), **counts}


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
                scene_rows.extend({"cohort": cohort, "case_id": row["case_id"], "arm": row["arm"], "repeat": row["repeat"],
                                   "scene_key": row["scene_key"], "metric": key, **value}
                                  for key, value in measures[row["scene_key"]].items())
        for arm, entries in by_arm.items():
            for metric in LABELS:
                summary.append({"cohort": cohort, "arm": arm, "metric": metric,
                                **_summarize(entries, measures, metric)})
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
             "必要追问使用已成立机会为分母，并单列待核机会。"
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
        ("事实采集和记录质量", ("capture_rate", "record_rate", "evidence_retention", "end_to_end_retention",
                         "documentation_loss", "unsupported_record",
                         "record_metadata_conflict")),
        ("技术异常及评价完整性", ("program_success_rate", "cqcr_available", "natural_finish", "budget_exhaustion", "deterministic_finish",
                            "technical_failure", "appropriate_termination", "information_sufficient", "internal_handoff", "visible_finish")),
        ("等预算累计覆盖", tuple(f"cqcr_at_{budget}" for budget in BUDGETS)),
    )
    indexed = {(item["cohort"], item["arm"], item["metric"]): item for item in summary}

    def fmt(value, metric):
        return "—" if value is None else (f"{value:.2f}" if metric in COUNTS else f"{value:.1%}")

    overall = {metric: _summarize(rows, measures, metric) for metric in (*CORE, "unsupported_record")}
    complete = sum(all(measures[row["scene_key"]][metric]["status"] in COMPLETE for metric in CORE) for row in rows)
    lines.extend(["", "### 全部场次评价状态", "",
                  f"核心指标评价完成 **{complete}/{len(rows)} 场**。终稿无据陈述审核单独统计。",
                  "条件事实留存沿用原评分分子，以正确采集事实为分母。分母为零的场次评价已完成，数值为 N/A。",
                  "端到端事实留存以同时正确采集、正确记录的事实为分子，以全部适用参照事实为分母。"
                  "正确采集为零且参照事实非空的已评分场次，端到端留存为 0%。"
                  "正确终稿覆盖使用所有证据支持且正确记录的事实，可包括未在本次问诊采集的适用病历事实。",
                  "合计宏平均先在同一病例内平均有数值的实验组，再按病例等权平均。微平均汇总各可评场次的分子和分母。",
                  "",
                  "| 指标 | 完成 / 计划 | 有效数值 | 已完成 · N/A | 生成失败 | 评分失败 | 待人工审核 | 宏平均 · 病例数 | 微平均 · 有效分母 |",
                  "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- | --- |"])
    for metric, stats in overall.items():
        lines.append(f"| {LABELS[metric]} | {stats['completed_scenes']}/{stats['planned_scenes']} | "
                     + " | ".join(str(stats[key]) for key in STATUS_LABELS)
                     + f" | {fmt(stats['macro'], metric)} · {stats['macro_cases']} | "
                     f"{fmt(stats['micro'], metric)} · {stats['denominator']} |")
    for cohort in scopes:
        lines.extend(["", f"### {cohort} · {len(scopes[cohort])} 场"])
        for title, metrics in layout:
            lines.extend(["", f"#### {title}", "", "| 组别 | " + " | ".join(LABELS[key] for key in metrics) + " |",
                          "| --- |" + " ---: |" * len(metrics)])
            for arm in plan["arms"]:
                group = [indexed[cohort, arm, key] for key in metrics]
                cells = [f"{fmt(item['macro'], item['metric'])} / {fmt(item['micro'], item['metric'])} · "
                         f"{item['valid_cases']}" + (f" + {item['not_applicable']} N/A" if item["not_applicable"] else "")
                         + (f" · 分母 {item['denominator']}" if item["metric"] in
                            ("record_rate", "evidence_retention", "end_to_end_retention") else "")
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
    if plan.get("evaluation_finalization"):
        review = plan["evaluation_finalization"]
        lines.extend(["", "### demo_006 M0 终稿陈述复核", ""])
        if review.get("method") == "manual_summary_and_entries":
            summary = review.get("summary", {"unsupported": 0, "contradiction": 0})
            lines.extend([f"**终稿陈述审核 {review['complete_before']}/{review['total']} → "
                          f"{review['complete_after']}/{review['total']} 场。** LLM 调用 0 次。",
                          f"整段摘要人工复核完成，合并后有无据陈述 {summary['unsupported']} 项、"
                          f"矛盾 {summary['contradiction']} 项。旧第 2、3、4 项原引文缺失，无法逐一对应。",
                          f"沿用本场其余 {review['preserved_count']} 项已核实的陈述判定。",
                          "旧审核、签核证据和合并差异见 private/claim_review_diff.json。", "",
                          "| 结构化条目 | 旧判定 | 人工判定 |", "| --- | --- | --- |"])
            for item in review["entries"]:
                lines.append(f"| {item['record_id']} | {item['old']} | {item['new']} |")
            if review.get("summary_reconciliation"):
                lines.extend(["", "| 摘要旧有效判定 | 旧判定 | 人工判定 |", "| --- | --- | --- |"])
                for item in review["summary_reconciliation"]:
                    lines.append(f"| {item['number']} | {item['old']} | {item['new']} |")
        else:
            lines.append(f"状态 {review['status']} · 新增调用 {review['added_cost']['calls']} 次。")
            for item in review["items"]:
                lines.append(f"- 第 {item.get('item_index', '—')} 项 · {item.get('record_id', '原编号不可定位')} · "
                             f"{item.get('verdict') or item.get('reason')}")
            if review["status"] == "pending_human_review":
                lines.append("待核证据及校验原因保存在服务器 private/pending_claim_review.json。")
    return {"summary": summary, "paired": paired, "denominators": DENOMINATORS, "overall": overall,
            "core_evaluation": {"completed_scenes": complete, "planned_scenes": len(rows)}}, lines
