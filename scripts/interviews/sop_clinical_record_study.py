#!/usr/bin/env python3
"""Compare record assembly on five saved dialogues with frozen capture scores."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import sys
from collections import Counter
from pathlib import Path
from statistics import mean

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import secure_write
from scripts.interviews.sop_clinical_fact_ledger import ClinicalFactLedger
from scripts.interviews.sop_clinical_record_methods import extract_ledger_candidates, generate_g1_record, generate_g2_record
from scripts.interviews.sop_core_mechanism_audit import _load
from scripts.interviews.sop_core_study import ModelCalls, PHASE_ERRORS, _judge_config, core_code_hashes, load_source
from scripts.interviews.sop_dialogue_analysis import compare_arms
from scripts.interviews.sop_dialogue_evaluation import save_json
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_independent_scoring import _digest
from src.perception.segmentation.interview_simulation_state import session_write_lock


CONFIG = ROOT / "docs/research/sop_atomic_record_pilot_config.json"
METHODS = ("G0", "G1", "G2")
CONTRASTS = {"G1-G0": ("G1", "G0"), "G2-G0": ("G2", "G0"), "G2-G1": ("G2", "G1")}
SCORES = ("record_rate", "semantic_record_coverage", "evidence_retention", "unsupported_claim_rate",
          "temporal_error_rate", "subject_scope_error_rate", "missing_fact_rate", "temporal_missing_rate", "subject_scope_missing_rate")
SCHEMA = "sop-atomic-record-study/v1"


def _error(exc: Exception) -> str:
    return str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__


def _cost(rows: list[dict] | None) -> dict:
    if rows is None:
        return {"calls": None, "total_tokens": None, "elapsed_call_seconds": None}
    tokens = [(row.get("usage") or {}).get("total_tokens") for row in rows]
    seconds = [row.get("elapsed_seconds") for row in rows]
    return {"calls": len(rows), "total_tokens": sum(tokens) if all(type(t) is int and t >= 0 for t in tokens) else None,
            "elapsed_call_seconds": round(sum(seconds), 3) if all(type(t) in (int, float) and t >= 0 for t in seconds) else None}


def _sum_cost(*costs: dict) -> dict:
    return {key: sum(item[key] for item in costs) if all(item[key] is not None for item in costs) else None
            for key in ("calls", "total_tokens", "elapsed_call_seconds")}


def _historical_cost(checkpoint: dict) -> dict:
    detail = checkpoint.get("runtime_metrics", {}).get("model_calls_detail")
    return _cost([row for row in detail if row["role"] == "record"] if isinstance(detail, list) else None)


def _make_ledger(checkpoint: dict, catalog: dict) -> ClinicalFactLedger:
    from scripts.interviews.sop_clinical_field_catalog import catalog_definitions

    ledger = ClinicalFactLedger(catalog_definitions(catalog), subjects=catalog["subjects"], allow_engineering_fields=True)
    ledger.register_turns(checkpoint["dialogue"]["turns"], include_question_context=True)
    ledger.register_chart(checkpoint["dialogue"].get("initial_chart", []))
    return ledger


def _extract(checkpoint: dict, setup: dict, catalog: dict) -> tuple[ClinicalFactLedger, dict]:
    ledger = _make_ledger(checkpoint, catalog)
    calls = ModelCalls(setup, checkpoint["seed"])
    model = calls.chat("extractor")
    raw = None

    def chat(messages):
        nonlocal raw
        raw = model(messages)
        return raw

    receipt, error = None, None
    try:
        receipt = extract_ledger_candidates(ledger, chat)
    except PHASE_ERRORS as exc:
        error = _error(exc)
    if error:
        state = "failed"
    elif receipt["rejected"]:
        state = "partial" if receipt["accepted"] else "failed"
    else:
        state = "complete"
    return ledger, {"state": state, "error": error, "model_output": raw, "receipt": receipt,
                    "ledger": ledger.snapshot(), "cost": _cost(calls.rows)}


def _restore_ledger(checkpoint: dict, catalog: dict, saved: dict) -> ClinicalFactLedger:
    ledger = _make_ledger(checkpoint, catalog)
    if saved["receipt"] is not None:
        receipt = ledger.ingest(saved["model_output"]["facts"])
        if receipt != saved["receipt"]:
            raise ValueError("保存的账本抽取校验与续跑输入不一致。")
    if ledger.snapshot() != saved["ledger"]:
        raise ValueError("保存的事实账本与续跑输入不一致。")
    return ledger


def _generate(method: str, checkpoint: dict, setup: dict, ledger: ClinicalFactLedger, extraction: dict) -> dict:
    calls = ModelCalls(setup, checkpoint["seed"])
    generation, error = None, None
    if method == "G0":
        if checkpoint.get("doctor_record") is not None:
            generation = {"method": "G0", "record": checkpoint["doctor_record"]}
        else:
            error = "archived_record_unavailable"
        method_cost = _historical_cost(checkpoint)
        allocated_cost = method_cost
    else:
        if extraction["state"] == "failed":
            error = "shared_extraction_failed"
        else:
            try:
                generator = generate_g1_record if method == "G1" else generate_g2_record
                generation = generator(ledger, calls.chat("record"))
            except PHASE_ERRORS as exc:
                error = _error(exc)
        method_cost = _cost(calls.rows)
        allocated_cost = _sum_cost(extraction["cost"], method_cost)
    return {"method": method, "generation": generation, "error": error, "generation_success": generation is not None,
            "method_generation_cost": method_cost, "allocated_record_generation_cost": allocated_cost,
            "generation_cost_source": "historic_record_only" if method == "G0" else "shared_extraction_plus_method"}


def _evaluate(checkpoint: dict, setup: dict, catalog: dict, generation: dict) -> dict:
    from scripts.interviews.sop_clinical_record_evaluation import evaluate_record

    calls = ModelCalls(setup, checkpoint["seed"])
    score, error = None, None
    if generation["generation_success"]:
        try:
            score = evaluate_record({"facts": checkpoint["reference_facts"]}, checkpoint["dialogue"],
                                    generation["generation"], checkpoint["capture"], calls.chat("record_judge"),
                                    judge_model=setup["models"]["judge"], subject_scopes=catalog["subject_scopes"],
                                    judge_configuration=_judge_config(setup, "record_judge"))
        except PHASE_ERRORS as exc:
            error = _error(exc)
    else:
        error = "record_generation_unavailable"
    return {"score": score, "error": error, "judge_cost": _cost(calls.rows)}


def _load_or_save(path: Path, identity: dict, create) -> dict:
    if path.is_file():
        saved = read_frozen(path)[0]
        if saved["identity"] != identity:
            raise ValueError("已有阶段产物与源检查点或输入不一致。")
        return saved["value"]
    value = create()
    save_json(path, {"identity": identity, "value": value})
    return value


def _row(index: int, checkpoint: dict, extraction: dict, generation: dict, evaluation: dict, group: str | None) -> dict:
    score = evaluation["score"] or {}
    references = [fact for fact in checkpoint["reference_facts"] if fact["scorable"] is True]
    ratings = {fact["fact_id"]: fact for fact in score.get("fact_ratings", [])}
    outcomes = []
    for number, fact in enumerate(references, 1):
        rating = ratings.get(fact["id"], {})
        outcomes.append({"fact_number": number, "field": fact["field"],
                         "rating_status": rating.get("rating_status"), "supported_record_status": rating.get("supported_record_status")})
    return {"case": index, "case_id": checkpoint["case_id"], "group": group, "repeat": 1, "arm": generation["method"],
            "eligible_facts": len(references), "capture_sha256": checkpoint["capture"]["capture_sha256"],
            "frozen_correct_capture": checkpoint["capture"]["correct_capture"],
            "extraction_state": extraction["state"] if generation["method"] != "G0" else "not_applicable",
            "generation_success": generation["generation_success"], "generation_error": generation["error"],
            "scoring_error": evaluation["error"], "record_fact_rating_status": score.get("record_fact_rating_status"),
            "record_claim_issue_status": score.get("record_claim_issue_status"),
            "strict_metadata_missing": score.get("metadata_observed_count"),
            "unsupported_claim_count": score.get("unsupported_claim_count"), "record_item_count": score.get("record_item_count"),
            "legacy_structured_record_rate": (score.get("raw_independent_score") or {}).get("record_rate"),
            "historic_full_record_rate": (checkpoint.get("record_score") or {}).get("record_rate")
            if generation["method"] == "G0" else None,
            "correct_record": score.get("correct_record"), "measures": {key: score.get(key) for key in SCORES},
            "fact_outcomes": outcomes, "method_generation_cost": generation["method_generation_cost"],
            "allocated_record_generation_cost": generation["allocated_record_generation_cost"],
            "judge_cost": evaluation["judge_cost"]}


def _fact_review(checkpoint: dict, evaluations: dict) -> dict:
    """Provide server-local evidence for semantic, metadata and attribution review."""
    turns = checkpoint["dialogue"]["turns"]
    patient_context = {}
    previous_question = None
    for turn in turns:
        if turn["role"] == "doctor" and turn.get("action") == "ask":
            previous_question = {key: turn[key] for key in ("turn_id", "text")}
        elif turn["role"] == "patient":
            patient_context[turn["turn_id"]] = {"patient": {key: turn[key] for key in ("turn_id", "text")},
                                               "preceding_question": previous_question}
            previous_question = None
    capture = {row["fact_id"]: row for row in checkpoint["capture"]["fact_ratings"]}
    result = []
    for number, fact in enumerate((fact for fact in checkpoint["reference_facts"] if fact["scorable"] is True), 1):
        anchor = capture[fact["id"]]
        pointers = (anchor.get("dialogue") or {}).get("evidence", [])
        methods = {}
        for method, evaluation in evaluations.items():
            score = evaluation.get("score") or {}
            rating = next((row for row in score.get("fact_ratings", []) if row["fact_id"] == fact["id"]), None)
            projection = score.get("projection") or {}
            record = projection.get("scoring_record") or {}
            related = [{"record_id": f"{prefix}_{i:02d}", **item} for section, prefix in (("entries", "entry"), ("handoff", "handoff"))
                       for i, item in enumerate(record.get(section, []), 1) if item["field"] == fact["field"]]
            methods[method] = {"rating": rating, "related_structured_entries": related,
                               "native_atomic_metadata": {item["record_id"]: projection["record_id_map"][item["record_id"]]
                                                          for item in related if item["record_id"] in projection.get("record_id_map", {})}}
        result.append({"fact_number": number, "reference": fact, "frozen_capture_rating": anchor,
                       "captured_patient_contexts": [patient_context[ptr["turn_id"]] for ptr in pointers if ptr["turn_id"] in patient_context],
                       "methods": methods, "review_status": "pending_review"})
    return {"capture_sha256": checkpoint["capture"]["capture_sha256"], "case_id": checkpoint["case_id"], "facts": result}


def _summarize(rows: list[dict]) -> dict:
    contrasts = compare_arms(rows, CONTRASTS, {row["case"]: row["group"] for row in rows})
    arms = {}
    for method in METHODS:
        selected = [row for row in rows if row["arm"] == method]
        metrics = {}
        for key in SCORES:
            values = [row["measures"][key] for row in selected if row["measures"][key] is not None]
            metrics[key] = {"mean": mean(values) if values else None, "scored": len(values)}
        for key in ("legacy_structured_record_rate", "historic_full_record_rate"):
            values = [row[key] for row in selected if row[key] is not None]
            metrics[key] = {"mean": mean(values) if values else None, "scored": len(values)}
        arms[method] = {"planned": len(selected), "generated": sum(row["generation_success"] for row in selected),
                        "partial_scoring": sum(row["record_fact_rating_status"] == "partial" for row in selected),
                        "claim_audits_complete": sum(row["record_claim_issue_status"] == "complete" for row in selected),
                        "scenes_with_unsupported_claims": sum(row["unsupported_claim_count"] is not None
                                                              and row["unsupported_claim_count"] > 0 for row in selected),
                        "metrics": metrics, "allocated_record_generation_cost": _sum_cost(
                            *(row["allocated_record_generation_cost"] for row in selected)),
                        "judge_cost": _sum_cost(*(row["judge_cost"] for row in selected))}
    pairs = {}
    by_case = {(row["case"], row["arm"]): row for row in rows}
    for name, (left, right) in CONTRASTS.items():
        transitions, included = [], []
        for case in sorted({row["case"] for row in rows}):
            a, b = by_case[case, left], by_case[case, right]
            if a["measures"]["record_rate"] is None or b["measures"]["record_rate"] is None:
                continue
            included.append(a["case_id"])
            for l, r in zip(a["fact_outcomes"], b["fact_outcomes"], strict=True):
                if l["supported_record_status"] is None or r["supported_record_status"] is None:
                    continue
                transitions.append({"case_id": a["case_id"], "fact_number": l["fact_number"], "field": l["field"],
                                    "left": l["supported_record_status"], "right": r["supported_record_status"]})
        pairs[name] = {**contrasts[name]["record_rate"], "included_cases": included, "fact_transitions": transitions,
                       "gained_correct_facts": sum(t["left"] == "correct" and t["right"] != "correct" for t in transitions),
                       "lost_correct_facts": sum(t["right"] == "correct" and t["left"] != "correct" for t in transitions)}
    common = [by_case[case, "G0"]["case_id"] for case in sorted({row["case"] for row in rows})
              if all(by_case[case, method]["measures"]["record_rate"] is not None for method in METHODS)]
    return {"arms": arms, "contrasts": pairs, "all_methods_scored_cases": common}


def _write_report(out: Path, report: dict):
    save_json(out / "report.json", report)
    lines = ["# 原子事实终稿组装开发试跑", "",
             "G0 为原已保存终稿，G1、G2 每例共享一次抽取。三组按相同结构化条目评价，原历史全文分数独立保留。"
             "评分是自动候选内容评价，语义临床审核待完成。", "",
             "| 组别 | 生成 / 计划 | 有分 | 语义覆盖 | 证据覆盖 | 留存 | 无据条目率 | 时段错误 | 对象错误 | 生成分摊 token |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]

    def fmt(value):
        return "—" if value is None else f"{value:.2%}"

    for method, arm in report["arms"].items():
        m = arm["metrics"]
        lines.append(f"| {method} | {arm['generated']}/{arm['planned']} | {m['record_rate']['scored']} | "
                     + " | ".join(fmt(m[key]["mean"]) for key in ("semantic_record_coverage", "record_rate", "evidence_retention",
                                                                    "unsupported_claim_rate", "temporal_error_rate", "subject_scope_error_rate"))
                     + f" | {arm['allocated_record_generation_cost']['total_tokens']} |")
    lines.extend(["", "| 组别 | 同结构化条目原 v2 覆盖 | 原历史全文覆盖 | 缺失事实率 | 时段缺失率 | 对象缺失率 | 无据审查完整 | 有无据陈述场次 | 部分事实评分 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
    for method, arm in report["arms"].items():
        m = arm["metrics"]
        lines.append(f"| {method} | {fmt(m['legacy_structured_record_rate']['mean'])} | "
                     f"{fmt(m['historic_full_record_rate']['mean'])} | {fmt(m['missing_fact_rate']['mean'])} | {fmt(m['temporal_missing_rate']['mean'])} | "
                     f"{fmt(m['subject_scope_missing_rate']['mean'])} | {arm['claim_audits_complete']} | "
                     f"{arm['scenes_with_unsupported_claims']} | {arm['partial_scoring']} |")
    lines.extend(["", "| 对比 | 证据覆盖病例配对差（百分点） | 有分 / 计划 | 缺分界限（百分点） | 纳入病例 |",
                  "| --- | ---: | ---: | --- | --- |"])
    for label, pair in report["contrasts"].items():
        diff = pair["difference_pp"]
        bounds = pair["bounded_difference_pp"]
        shown = f"{diff:.2f}" if diff is not None else "—"
        lines.append(f"| {label} | {shown} | {pair['paired_runs']}/{pair['planned_pairs']} | "
                     f"{bounds if bounds is not None else '—'} | {', '.join(pair['included_cases']) or '—'} |")
    lines.extend(["", "共同有终稿覆盖分的病例 " + ("、".join(report["all_methods_scored_cases"]) or "—"),
                  "", "| 对比 | 配对事实新增正确 | 配对事实失去正确 |",
                  "| --- | ---: | ---: |"])
    lines.extend(f"| {name} | {pair['gained_correct_facts']} | {pair['lost_correct_facts']} |"
                 for name, pair in report["contrasts"].items())
    lines.extend(["", "| 阶段 | 模型调用 | token | 模型请求秒数 |", "| --- | ---: | ---: | ---: |"])
    shared = report["shared_extraction_cost"]
    lines.append(f"| 原子账本实际共享抽取 | {shared['calls']} | {shared['total_tokens']} | {shared['elapsed_call_seconds']} |")
    for method, arm in report["arms"].items():
        for key, label in (("allocated_record_generation_cost", "生成分摊"), ("judge_cost", "自动评分")):
            cost = arm[key]
            lines.append(f"| {method} {label} | {cost['calls']} | {cost['total_tokens']} | {cost['elapsed_call_seconds']} |")
    lines.extend(["", "| 病例 | 组别 | 生成 | 正确终稿 / 可评事实 | 冻结采集正确 |", "| --- | --- | --- | ---: | ---: |"])
    for row in report["runs"]:
        lines.append(f"| {row['case_id']} | {row['arm']} | {row['generation_success']} | "
                     f"{row['correct_record'] if row['correct_record'] is not None else '—'}/{row['eligible_facts']} | "
                     f"{row['frozen_correct_capture']} |")
    secure_write(out / "report.md", "\n".join(lines) + "\n")
    stream = io.StringIO(newline="")
    fields = ["case_id", "arm", "generation_success", "generation_error", "scoring_error", "correct_record", "eligible_facts", *SCORES]
    writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
    writer.writeheader()
    writer.writerows({**row, **row["measures"]} for row in report["runs"])
    secure_write(out / "run_metrics.csv", stream.getvalue())


def run_study(source: Path, comparison: Path, out: Path, *, resume: bool = False) -> dict:
    from scripts.interviews.sop_clinical_field_catalog import build_frozen_field_catalog

    source, out = source.resolve(), out.resolve()
    if out == source or source in out.parents:
        raise ValueError("终稿对照须写入原运行之外的目录。")
    plan, archived_mapping, archived, lineage = _load(source, None)
    config, config_sha = read_frozen(CONFIG)
    field_source, mapping, provenance = load_source(comparison)
    if mapping != archived_mapping or any(plan["provenance"].get(key) != value for key, value in provenance.items()):
        raise ValueError("终稿对照的字段目录与原冻结比较包不一致。")
    selected = {checkpoint["case_id"]: (checkpoint, sha) for _, checkpoint, _, sha in archived
                if checkpoint["arm"] == config["arm"] and checkpoint["repeat"] == config["repeat"]
                and checkpoint["case_id"] in config["case_ids"]}
    if len(archived) != 44 or set(selected) != set(config["case_ids"]) or any(
            cp.get("capture") is None or cp["capture"].get("correct_capture") is None for cp, _ in selected.values()):
        raise ValueError("须使用预登记的原 44 场和五例完整冻结采集评分。")
    cases = [(selected[case_id]) for case_id in config["case_ids"]]
    catalog = build_frozen_field_catalog(field_source, provenance)
    setup = {**plan["setup"], "max_tokens": {**plan["setup"]["max_tokens"], "extractor": config["extractor_max_tokens"]}}
    identity = {**lineage, "config_sha256": config_sha, "catalog_sha256": _digest(catalog), "setup": setup,
                "code_sha256": core_code_hashes(), "study_code_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                for name in (Path(__file__).name, "sop_clinical_fact_ledger.py", "sop_clinical_field_catalog.py",
                             "sop_clinical_record_methods.py", "sop_clinical_record_evaluation.py", "sop_core_mechanism_audit.py")},
                "cases": {cp["case_id"]: sha for cp, sha in cases}, "methods": list(METHODS)}
    plan_path = out / "record_study_plan.json"
    with session_write_lock(plan_path):
        if resume:
            if read_frozen(plan_path)[0] != identity:
                raise ValueError("续跑须匹配原运行、配置及代码。")
        elif plan_path.exists() or any(path != plan_path.with_suffix(".lock") for path in out.iterdir()):
            raise FileExistsError("请选择新目录或使用 --resume。")
        else:
            save_json(plan_path, identity)
        catalog_path = out / "field_catalog.json"
        if catalog_path.is_file():
            if read_frozen(catalog_path)[0] != catalog:
                raise ValueError("已有字段目录与本次冻结研究输入不一致。")
        else:
            save_json(catalog_path, catalog)
        rows = []
        shared_extraction_costs = []
        for index, (checkpoint, sha) in enumerate(cases, 1):
            directory = out / "review" / checkpoint["case_id"]
            context = {"source_checkpoint_sha256": sha, "capture_sha256": checkpoint["capture"]["capture_sha256"]}
            extraction = _load_or_save(directory / "ledger.json", context, lambda: _extract(checkpoint, setup, catalog)[1])
            ledger = _restore_ledger(checkpoint, catalog, extraction)
            shared_extraction_costs.append(extraction["cost"])
            case_evaluations = {}
            for method in METHODS:
                generation = _load_or_save(directory / f"{method}-generation.json", context,
                                           lambda: _generate(method, checkpoint, setup, ledger, extraction))
                evaluation = _load_or_save(directory / f"{method}-evaluation.json", {**context, "generation_sha256": _digest(generation)},
                                           lambda: _evaluate(checkpoint, setup, catalog, generation))
                case_evaluations[method] = evaluation
                rows.append(_row(index, checkpoint, extraction, generation, evaluation, plan["cases"][checkpoint["case"] - 1].get("group")))
                print(f"病例 {index}/{len(cases)} · {method} · 生成 {generation['generation_success']} · "
                      f"评分 {'有分' if rows[-1]['measures']['record_rate'] is not None else '缺分'}", flush=True)
            _load_or_save(directory / "fact_review.json", context, lambda: _fact_review(checkpoint, case_evaluations))
        report = {"schema": SCHEMA, "plan": identity, "runs": rows, **_summarize(rows),
                  "shared_extraction_cost": _sum_cost(*shared_extraction_costs)}
        _write_report(out, report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_study(args.source, args.comparison_dir, args.out, resume=args.resume)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"原子终稿对照失败 · {exc}\n")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
