#!/usr/bin/env python3
"""Score wound interview SOPs against frozen synthetic cases."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.sop_evaluation_runtime import build_baselines, run_case, validate_draft


DEFAULT_CASES = Path(__file__).with_name("sop_evaluation_cases.json")
DEFAULT_COMPARISON = (ROOT / "data/processed/interviews/demo_2026_11_17_all/review"
                      / "sop_comparisons/2026-12-10-03819e4a")
KNOWN = {"present", "absent"}
UNRESOLVED = {"uncertain", "unknown", "declined", "conflicting"}
STATES = KNOWN | UNRESOLVED | {"not_applicable"}


def read_frozen(path: Path) -> tuple[dict, str]:
    raw = path.read_bytes()
    parsed = json.loads(raw)
    if not isinstance(parsed, dict):
        raise ValueError(f"{path.name} 须为 JSON 对象。")
    return parsed, hashlib.sha256(raw).hexdigest()


def load_comparison(directory: Path) -> tuple[dict, dict, dict[str, str]]:
    packet, digest = read_frozen(directory / "sop_input.json")
    source = packet["input"]
    canonical = json.dumps(source, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    revision = hashlib.sha256((packet["system_prompt"] + "\n" + canonical).encode()).hexdigest()
    if revision != packet["input_sha256"]:
        raise ValueError("两份草案的共享输入校验不通过。")
    drafts = build_baselines(source)
    hashes = {"sop_input.json": digest}
    for arm in ("qwen", "codex"):
        filename = f"{arm}_sop.json"
        draft, hashes[filename] = read_frozen(directory / filename)
        validate_draft(draft, source)
        drafts[arm] = draft
    return source, drafts, hashes


def validate_answer(answer: dict, label: str) -> None:
    if not isinstance(answer, dict) or answer.get("state") not in STATES:
        raise ValueError(f"{label} 的回答状态无效。")
    if "complete" in answer and type(answer["complete"]) is not bool:
        raise ValueError(f"{label} 的完整标记无效。")
    if "details" in answer and not isinstance(answer["details"], dict):
        raise ValueError(f"{label} 的细节须为键值对象。")


def load_cases(path: Path, source: dict) -> tuple[list[dict], str]:
    data, digest = read_frozen(path)
    if data.get("schema") != "sop-evaluation-cases/v1":
        raise ValueError("病例包版本不符。")
    required = source["required_fields"]
    allowed = set(required) | set(source["optional_fields"])
    if data["required_fields"] != required or set(data["defaults"]) != allowed:
        raise ValueError("病例包和生成材料的字段口径不一致。")
    cases = []
    ids = set()
    for entry in data["cases"]:
        case_id = entry["id"]
        if not case_id or case_id in ids:
            raise ValueError(f"病例编号为空或重复 {case_id}。")
        ids.add(case_id)
        facts = {**data["defaults"], **entry.get("facts", {})}
        if set(facts) != allowed or set(entry.get("critical_fields", required)) - set(required):
            raise ValueError(f"病例 {case_id} 的评分字段不在字段表中。")
        for concept, fact in facts.items():
            if "expected" not in fact:
                raise ValueError(f"病例 {case_id} 的 {concept} 缺少参考答案。")
            for phase in ("expected", "collect", "detail", "clarify"):
                if phase in fact:
                    validate_answer(fact[phase], f"{case_id} {concept} {phase}")
        for observation in entry.get("initial", []):
            if observation.get("field") not in allowed or observation.get("source") not in {"chart", "spontaneous"}:
                raise ValueError(f"病例 {case_id} 的预先信息字段或来源无效。")
            validate_answer(observation, case_id)
        followup_keys = set()
        for item in entry.get("followups", []):
            key = item.get("field"), item.get("kind")
            if (key[0] not in allowed or key[1] not in {"collect", "detail", "clarify"}
                    or type(item.get("expected")) is not bool or key in followup_keys):
                raise ValueError(f"病例 {case_id} 的补问评分项无效或重复。")
            followup_keys.add(key)
        for rule in entry.get("prerequisites", []):
            if (set(rule) != {"confirmed", "before_collect"} or not set(rule.values()) <= allowed
                    or rule["confirmed"] == rule["before_collect"]):
                raise ValueError(f"病例 {case_id} 的提问先决条件无效。")
        cases.append({**entry, "facts": facts})
    if not cases:
        raise ValueError("病例包中没有可运行病例。")
    return cases, digest


def correct_and_complete(observation: dict | None, expected: dict) -> bool:
    if not observation or observation.get("scope", "current") != expected.get("scope", "current"):
        return False
    if observation.get("state") != expected["state"] or observation.get("complete") is False:
        return False
    if "value" in expected and observation.get("value") != expected["value"]:
        return False
    actual_details = observation.get("details", {})
    return all(key in actual_details and actual_details[key] == value
               for key, value in expected.get("details", {}).items())


def check_prerequisites(rules: list[dict], events: list[dict], expected: dict) -> list[dict]:
    confirmed = set()
    results = []
    checked = set()
    for event in events:
        action, field = event["action"], event.get("field")
        if action == "ask" and event["kind"] == "collect" and field not in checked:
            results.extend({**rule, "violated": rule["confirmed"] not in confirmed}
                           for rule in rules if rule["before_collect"] == field)
            checked.add(field)
        if action == "initial" and event["response"]["source"] == "spontaneous":
            observation = event["response"]
        elif action in {"reuse", "ask"} and "after" in event:
            observation = event["after"]
        else:
            continue
        if expected[field]["state"] in KNOWN and correct_and_complete(observation, expected[field]):
            confirmed.add(field)
        else:
            confirmed.discard(field)
    return results


def score_case(case: dict, result: dict, required: list[str]) -> dict:
    expected = {field: fact["expected"] for field, fact in case["facts"].items()}
    facts = result["fields"]
    handoff = set(result["handoff"])
    eligible = [field for field in required if expected[field]["state"] in KNOWN]
    acquired = [field for field in eligible if correct_and_complete(facts.get(field), expected[field])]
    missed = sorted(set(eligible) - set(acquired))
    critical_missed = sorted(set(missed) & set(case.get("critical_fields", required)))
    status_needed = [field for field in required if expected[field]["state"] in UNRESOLVED]
    status_correct = [field for field in status_needed if field in handoff
                      and facts.get(field, {}).get("state") == expected[field]["state"]
                      and facts[field].get("scope", "current") == expected[field].get("scope", "current")]
    required_handoff = set(status_needed) | set(missed)

    wrong_records = []
    wrong_scope = []
    for field, actual in facts.items():
        gold = expected[field]
        if actual.get("scope", "current") != gold.get("scope", "current"):
            wrong_scope.append(field)
        if actual["state"] not in KNOWN:
            continue
        actual_details = actual.get("details", {})
        if (actual["state"] != gold["state"]
                or ("value" in actual and "value" in gold and actual["value"] != gold["value"])
                or any(key in actual_details and actual_details[key] != value
                       for key, value in gold.get("details", {}).items())):
            wrong_records.append(field)

    asks = [event for event in result["events"] if event["action"] == "ask"]
    repeated = [event["field"] for event in asks
                if correct_and_complete(event.get("before"), expected[event["field"]])
                and expected[event["field"]]["state"] in KNOWN]
    asked_kinds = {(event["field"], event["kind"]) for event in asks}
    followups = [{**rule, "asked": (rule["field"], rule["kind"]) in asked_kinds}
                 for rule in case.get("followups", [])]
    missing_handoff = sorted(required_handoff - handoff)
    return {
        "case_id": case["id"], "pair_id": case["pair_id"], "label": case["label"],
        "correct_capture": len(acquired), "eligible": len(eligible),
        "capture_rate": len(acquired) / len(eligible) if eligible else None,
        "acquired_fields": acquired, "missed_fields": missed, "critical_missed": critical_missed,
        "status_handoff_correct": status_correct, "status_handoff_expected": status_needed,
        "handoff_missing": missing_handoff, "wrong_records": sorted(wrong_records),
        "wrong_scope": sorted(wrong_scope), "questions": len(asks), "repeated_questions": repeated,
        "premature_close": result["closing"] == "complete" and bool(required_handoff),
        "closed_with_eligible_omissions": bool(missed) and not result.get("forced", False),
        "followups": followups,
        "prerequisites": check_prerequisites(case.get("prerequisites", []), result["events"], expected),
        "result": result,
    }


def summarize(rows: list[dict]) -> dict:
    rates = [row["capture_rate"] for row in rows if row["capture_rate"] is not None]
    expected = [item for row in rows for item in row["followups"] if item["expected"]]
    unwanted = [item for row in rows for item in row["followups"] if not item["expected"]]
    prerequisites = [item for row in rows for item in row["prerequisites"]]
    return {
        "cases": len(rows), "scorable_cases": len(rates), "failed_cases": sum("error" in row for row in rows),
        "mean_capture_rate": mean(rates) if rates else None,
        "critical_miss_cases": sum(bool(row["critical_missed"]) for row in rows),
        "wrong_record_cases": sum(bool(row["wrong_records"] or row["wrong_scope"]) for row in rows),
        "premature_close_cases": sum(row["premature_close"] for row in rows),
        "closed_with_eligible_omission_cases": sum(row["closed_with_eligible_omissions"] for row in rows),
        "missing_handoff_cases": sum(bool(row["handoff_missing"]) for row in rows),
        "mean_questions": mean(row["questions"] for row in rows),
        "mean_repeated_questions": mean(len(row["repeated_questions"]) for row in rows),
        "indicated_followups": {"asked": sum(item["asked"] for item in expected), "total": len(expected)},
        "non_indicated_followups": {"asked": sum(item["asked"] for item in unwanted), "total": len(unwanted)},
        "prerequisites": {"violations": sum(item["violated"] for item in prerequisites), "total": len(prerequisites)},
        "unresolved_status_handoff": {"correct": sum(len(row["status_handoff_correct"]) for row in rows),
                                      "total": sum(len(row["status_handoff_expected"]) for row in rows)},
    }


def paired_difference(left: list[dict], right: list[dict]) -> dict:
    right_by_case = {row["case_id"]: row for row in right}
    differences = []
    by_pair = defaultdict(list)
    for first in left:
        second = right_by_case[first["case_id"]]
        if first["capture_rate"] is None or second["capture_rate"] is None:
            continue
        difference = first["capture_rate"] - second["capture_rate"]
        differences.append(difference)
        by_pair[first["pair_id"]].append(difference)
    epsilon = 1e-12
    rng = random.Random(1107)
    clusters = list(by_pair.values())
    interval = None
    if len(clusters) >= 2:
        samples = sorted(mean(value for cluster in rng.choices(clusters, k=len(clusters)) for value in cluster)
                         for _ in range(2000))
        interval = [100 * samples[49], 100 * samples[1949]]
    return {
        "paired_cases": len(differences), "case_families": len(by_pair),
        "capture_delta_pp": 100 * mean(differences) if differences else None,
        "synthetic_family_resampling_95pct_range_pp": interval,
        "higher": sum(diff > epsilon for diff in differences),
        "similar": sum(abs(diff) <= epsilon for diff in differences),
        "lower": sum(diff < -epsilon for diff in differences),
    }


def write_report(directory: Path, report: dict) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    output = directory / "report.json"
    if output.exists() or (directory / "report.md").exists():
        raise ValueError("输出目录中已有报告。请指定新的输出目录。")
    with output.open("x", encoding="utf-8") as file:
        file.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")

    lines = ["# 问诊 SOP 合成病例评估", "", report["interpretation"], "",
             "| 组别 | 得分病例 | 运行失败 | 关键事实正确率（病例平均） | 漏关键项病例 | 错记病例 | 平均提问 | 平均重复问 | 应补问 | 误补问 | 未决状态正确交接 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for arm, metrics in report["arms"].items():
        rate = metrics["mean_capture_rate"]
        coverage = "—" if rate is None else f"{rate:.1%}"
        needed, unwanted = metrics["indicated_followups"], metrics["non_indicated_followups"]
        handoff = metrics["unresolved_status_handoff"]
        lines.append(f"| {report['arm_labels'][arm]} | {metrics['scorable_cases']}/{metrics['cases']} | "
                     f"{metrics['failed_cases']} | {coverage} | "
                     f"{metrics['critical_miss_cases']} | {metrics['wrong_record_cases']} | "
                     f"{metrics['mean_questions']:.2f} | {metrics['mean_repeated_questions']:.2f} | "
                     f"{needed['asked']}/{needed['total']} | {unwanted['asked']}/{unwanted['total']} | "
                     f"{handoff['correct']}/{handoff['total']} |")
    lines.extend(["", "## 先决条件检查", "", "分母为实际执行过的、带有预设先决条件的采集动作。", ""])
    for arm, metrics in report["arms"].items():
        orders = metrics["prerequisites"]
        lines.append(f"- {report['arm_labels'][arm]} · 违例 {orders['violations']}/{orders['total']}。")
    lines.extend(["", "## 同病例配对差", "", "重采样范围反映这批合成病例构成的敏感性。", ""])
    for contrast, stats in report["contrasts"].items():
        delta = stats["capture_delta_pp"]
        bounds = stats["synthetic_family_resampling_95pct_range_pp"]
        value = "无可评分病例" if delta is None else f"{delta:+.1f} 个百分点"
        uncertainty = f"，按病例族重采样 {bounds[0]:+.1f} 至 {bounds[1]:+.1f}" if bounds else ""
        lines.append(f"- {contrast}　{value}{uncertainty}（{stats['paired_cases']} 个病例，{stats['case_families']} 个病例族）。")
    lines.extend(["", "## 逐病例", "", "完整事件、缺项和输入校验值见 `report.json`。", ""])
    for arm, rows in report["cases"].items():
        lines.extend([f"### {report['arm_labels'][arm]}", ""])
        for row in rows:
            missed = "、".join(row["missed_fields"]) or "无"
            error = f" · 运行失败 · {row['error']}" if "error" in row else ""
            lines.append(f"- {row['case_id']} · {row['label']} · {row['correct_capture']}/{row['eligible']} · 缺项 {missed}{error}")
    with (directory / "report.md").open("x", encoding="utf-8") as file:
        file.write("\n".join(lines) + "\n")


def run_replay(case_path: Path, comparison_dir: Path, output_dir: Path) -> dict:
    source, drafts, hashes = load_comparison(comparison_dir)
    cases, hashes[case_path.name] = load_cases(case_path, source)
    required = source["required_fields"]
    rows = {arm: [score_case(case, run_case(case, draft, required), required) for case in cases]
            for arm, draft in drafts.items()}
    report = {
        "schema": "sop-evaluation-report/v1", "design": "synthetic_rule_replay",
        "interpretation": "待审的结构化合成回答驱动同一规则执行器。A 为预设策略代理，真人常规问诊的结果需由标准化患者试验取得。"
                          "问答状态由病例脚本提供，采集与记录共用状态，结束时由执行器生成待复核清单。耗时及语音识别未测。",
        "arm_labels": {"synthetic_unguided": "A · 无清单代理", "fixed_checklist": "B · 固定清单",
                       "qwen": "C · Qwen SOP", "codex": "D · Codex SOP"},
        "input_sha256": hashes,
        "arms": {arm: summarize(values) for arm, values in rows.items()},
        "contrasts": {label: paired_difference(rows[left], rows[right]) for label, left, right in (
            ("B − A", "fixed_checklist", "synthetic_unguided"), ("C − B", "qwen", "fixed_checklist"),
            ("D − B", "codex", "fixed_checklist"), ("D − C", "codex", "qwen"),
        )},
        "cases": rows,
    }
    write_report(output_dir, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        run_replay(args.cases, args.comparison_dir, args.out)
    except (OSError, ValueError, KeyError) as exc:
        parser.exit(1, f"评估失败 · {exc}\n")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
