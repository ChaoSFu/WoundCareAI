#!/usr/bin/env python3
"""Re-evaluate the record stage of a saved four-arm study on its original model service."""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.sop_core_analysis import MECHANISM_ARMS, MECHANISM_CONTRASTS, analyze_core_run, summarize_core_runs
from scripts.interviews.sop_core_study import (
    ARMS,
    PHASE_ERRORS,
    SCHEMA,
    ModelCalls,
    _judge_config,
    _save_report,
    core_code_hashes,
    generate_terminal_record,
    same_core_inputs_for_replay,
)
from scripts.interviews.sop_dialogue_evaluation import save_json
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_independent_scoring import (
    CAPTURE_PROMPT,
    CAPTURE_SCHEMA,
    RECORD_SCHEMA,
    _digest,
    _frozen_inputs,
    _verify_capture,
    score_record,
)
from src.perception.segmentation.interview_simulation_state import session_write_lock


RECORD_MEASURES = (
    "correct_record", "record_rate", "evidence_retention", "chart_supported_record",
    "unsupported_record_item_rate", "unsupported_claims",
)


def _error_counts(scoring: dict) -> dict:
    return {
        side: dict(Counter(item["reason"] for item in scoring.get("errors", {}).get(side, [])))
        for side in ("facts", "claims")
    }


def _replay_record(checkpoint: dict, setup: dict, source_sha: str, *, incomplete_only: bool = False) -> None:
    existing = checkpoint.get("doctor_record")
    capture = checkpoint.get("capture")
    dialogue = checkpoint["dialogue"]
    case = {"facts": checkpoint["reference_facts"]}
    original_score = checkpoint.get("record_score") or {}
    original_errors = checkpoint.get("phase_errors", {})
    if (incomplete_only and existing is not None and capture is not None
            and original_score.get("scoring_protocol_version") == RECORD_SCHEMA
            and original_score.get("capture_sha256") == capture["capture_sha256"]
            and original_score.get("record_rate") is not None
            and original_score.get("record_fact_rating_status") == "complete"
            and original_score.get("record_claim_issue_status") == "complete"):
        checkpoint["record_replay"] = {
            "source_checkpoint_sha256": source_sha,
            "previous": {"record_generated": True, "record_sha256": _digest(existing),
                         "judge_error": original_score.get("judge_error"), "errors": _error_counts(original_score),
                         "phase_errors": original_errors},
            "capture_sha256": capture["capture_sha256"], "record_generation_replayed": False,
            "preserved_complete_score": True, "cost": ModelCalls(setup, checkpoint["seed"]).metrics(),
        }
        return
    errors = {key: value for key, value in original_errors.items()
              if key not in {"record_generation", "record_scoring"}}
    previous = {
        "record_generated": existing is not None,
        "record_sha256": _digest(existing) if existing is not None else None,
        "record_fact_rating_status": original_score.get("record_fact_rating_status"),
        "record_claim_issue_status": original_score.get("record_claim_issue_status"),
        "judge_error": original_score.get("judge_error"),
        "errors": _error_counts(original_score),
        "phase_errors": original_errors,
    }
    calls = ModelCalls(setup, checkpoint["seed"])
    record, scoring = existing, None
    if capture is not None:
        _, _, hashes = _frozen_inputs(case, dialogue)
        _verify_capture(capture, hashes)
        if record is None and dialogue["status"] == "completed" and dialogue["turns"]:
            try:
                record, flags = generate_terminal_record(dialogue, checkpoint["field_labels"], calls.chat("record"))
                checkpoint["record_flags"] = flags
            except PHASE_ERRORS as exc:
                errors["record_generation"] = type(exc).__name__
        if record is not None:
            try:
                scoring = score_record(
                    case, dialogue, record, capture, calls.chat("record_judge"), judge_model=setup["models"]["judge"],
                    judge_configuration=_judge_config(setup, "record_judge"),
                )
            except PHASE_ERRORS as exc:
                errors["record_scoring"] = type(exc).__name__
    checkpoint.update(doctor_record=record, record_score=scoring, phase_errors=errors)
    checkpoint["record_replay"] = {
        "source_checkpoint_sha256": source_sha,
        "previous": previous,
        "capture_sha256": capture["capture_sha256"] if capture is not None else None,
        "record_generation_replayed": existing is None and record is not None,
        "cost": calls.metrics(),
    }
    if capture is not None:
        checkpoint["case_analysis"] = _analysis_with_record(checkpoint["case_analysis"], checkpoint, setup)


def _analysis_with_record(old_analysis: dict, checkpoint: dict, setup: dict) -> dict:
    result = analyze_core_run(checkpoint, max_questions=setup["max_questions"])
    record_measures = {key: result["measures"].get(key) for key in RECORD_MEASURES}
    new_facts = {fact["number"]: fact for fact in result["facts"]}
    facts = []
    for old in old_analysis["facts"]:
        update = new_facts[old["number"]]
        facts.append({**old, **{key: update[key]
                               for key in ("record_grade", "supported_record_grade", "chart_supported")}})
    return {**old_analysis, "facts": facts, "measures": {**old_analysis["measures"], **record_measures}}


def _refresh_row(row: dict, checkpoint: dict) -> dict:
    scoring = checkpoint.get("record_score") or {}
    analysis = checkpoint["case_analysis"]
    record_measures = {key: analysis["measures"].get(key) for key in RECORD_MEASURES}
    return {
        **row, "facts": analysis.get("facts", []), "record_scoring_protocol": scoring.get("scoring_protocol_version"),
        "record_replay": checkpoint["record_replay"],
        "measures": {**row["measures"], **record_measures},
        "phase_status": {**row["phase_status"], "record_facts": scoring.get("record_fact_rating_status"),
                         "record_claims": scoring.get("record_claim_issue_status"),
                         "technical_errors": checkpoint["phase_errors"]},
        "record_evidence_flag_counts": dict(Counter(flag["code"] for flag in checkpoint.get("record_flags", []))),
    }


def run_replay(source: Path, out: Path, *, resume: bool = False, incomplete_only: bool = False) -> dict:
    source, out = source.resolve(), out.resolve()
    if source == out or source in out.parents:
        raise ValueError("终稿复评结果须保存到原试跑目录以外。")
    report, report_sha = read_frozen(source / "report.json")
    plan, plan_sha = read_frozen(source / "run_plan.json")
    if report.get("schema") != SCHEMA or report.get("plan") != plan or "record_replay" in report:
        raise ValueError("请使用未复评的原四组运行及与其对应的计划。")
    codes = core_code_hashes()
    if not same_core_inputs_for_replay(plan["provenance"]["code_sha256"], codes):
        raise ValueError("当前问诊、分析或输入处理代码与原试跑不一致。")
    identity = {"source_report_sha256": report_sha, "source_run_plan_sha256": plan_sha,
                "record_scoring_protocol": RECORD_SCHEMA, "code_sha256": codes,
                "incomplete_only": incomplete_only}
    setup = plan["setup"]
    mechanism = setup.get("study_kind") == "mechanism"
    expected = {(scene["case"], scene["repeat"], arm): scene for scene in plan["scenes"] for arm in scene["order"]}
    prepared = []
    for row in report["runs"]:
        key = row["case"], row["repeat"], row["arm"]
        scene = expected.pop(key, None)
        if scene is None:
            raise ValueError("原试跑报告的场次重复或不在运行计划中。")
        name = f"{key[0]:04d}-{key[1]:02d}-{key[2]}.json"
        checkpoint, sha = read_frozen(source / "review" / name)
        if ((checkpoint["case"], checkpoint["repeat"], checkpoint["arm"]) != key
                or checkpoint["case_id"] != plan["cases"][key[0] - 1]["case_id"]
                or checkpoint["seed"] != scene["seed"]
                or checkpoint["dialogue"]["status"] != row["status"]
                or checkpoint["dialogue"]["stop_reason"] != row["stop_reason"]):
            raise ValueError(f"原检查点和计划不符 · {name}")
        capture = checkpoint.get("capture")
        if capture is not None:
            _, _, hashes = _frozen_inputs({"facts": checkpoint["reference_facts"]}, checkpoint["dialogue"])
            _verify_capture(capture, hashes)
            if (capture.get("scoring_protocol_version") != CAPTURE_SCHEMA
                    or capture.get("judge_prompt_sha256") != _digest(CAPTURE_PROMPT)):
                raise ValueError(f"原采集评分协议与当前采集入口不一致 · {name}")
            if (checkpoint["case_analysis"]["reference_sha256"] != row["reference_sha256"]
                    or capture["correct_capture"] != row["measures"].get("correct_capture")):
                raise ValueError(f"冻结采集评分与原报告不符 · {name}")
        original_record = checkpoint.get("doctor_record")
        original_score = checkpoint.get("record_score") or {}
        record_sha = original_score.get("record_sha256")
        if record_sha is not None and (original_record is None or _digest(original_record) != record_sha):
            raise ValueError(f"原终稿与评分校验值不一致 · {name}")
        prepared.append((row, checkpoint, name, sha))
    if expected:
        raise ValueError("原试跑报告缺少计划场次。")

    replay_plan = out / "record_replay_plan.json"
    with session_write_lock(replay_plan):
        if resume:
            old, _ = read_frozen(replay_plan)
            if old != identity:
                raise ValueError("续跑须匹配原试跑和复评代码。")
        elif replay_plan.exists() or any(path != replay_plan.with_suffix(".lock") for path in out.iterdir()):
            raise FileExistsError("请选择新的复评结果目录或使用 --resume。")
        else:
            save_json(replay_plan, identity)
        rows = []
        for row, checkpoint, name, sha in prepared:
            path = out / "review" / name
            if path.is_file():
                saved, _ = read_frozen(path)
                if (saved["record_replay"]["source_checkpoint_sha256"] != sha
                        or any(saved.get(key) != checkpoint.get(key)
                               for key in ("dialogue", "capture", "reference_facts"))
                        or (checkpoint.get("doctor_record") is not None
                            and saved.get("doctor_record") != checkpoint["doctor_record"])):
                    raise ValueError(f"复评检查点与原文件不符 · {name}")
                checkpoint = saved
            else:
                _replay_record(checkpoint, setup, sha, incomplete_only=incomplete_only)
                save_json(path, checkpoint)
            updated = _refresh_row(row, checkpoint)
            rows.append(updated)
            scoring = checkpoint.get("record_score") or {}
            prior = checkpoint["record_replay"]["previous"]
            print(checkpoint["case_id"], row["arm"], "· 原终稿", "已有" if prior["record_generated"] else "缺失",
                  "· 原评分错误", prior["errors"], "· 原阶段错误", prior["phase_errors"],
                  "· 原模型错误", prior["judge_error"] or "—", flush=True)
            print("记录事实", updated["phase_status"]["record_facts"], "· 无据审查",
                  updated["phase_status"]["record_claims"], "· 新错误", _error_counts(scoring),
                  "· 新阶段错误", checkpoint["phase_errors"], "· 新模型错误", scoring.get("judge_error") or "—",
                  flush=True)
        summary = summarize_core_runs(rows, {i: item["group"] for i, item in enumerate(plan["cases"], 1)},
                                      seed=setup["seed"], **({"arm_names": MECHANISM_ARMS,
                                      "contrast_pairs": MECHANISM_CONTRASTS} if mechanism else {}))
        result = {**summary, "summary_schema": summary["schema"], "schema": SCHEMA, "plan": plan,
                  "record_replay": identity, "runs": rows, "shared_openings": report["shared_openings"]}
        _save_report(out, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="已完成的原四组试跑目录。")
    parser.add_argument("--out", type=Path, required=True, help="新的终稿阶段复评目录。")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--incomplete-only", action="store_true", help="保留新版协议已完整评分的场次，仅补评缺失或未完成的终稿评分。")
    args = parser.parse_args()
    try:
        result = run_replay(args.source, args.out, resume=args.resume, incomplete_only=args.incomplete_only)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"终稿阶段复评失败 · {exc}\n")
    print(args.out / "report.md")
    runs = result["runs"]
    scored = [row for row in runs if row["measures"].get("record_rate") is not None]
    complete = Counter((row["case"], row["repeat"]) for row in scored
                       if row["status"] == "completed" and row["measures"].get("capture_rate") is not None)
    arms = MECHANISM_ARMS if result["plan"]["setup"].get("study_kind") == "mechanism" else ARMS
    group_label = "四组" if len(arms) == 4 else "五组"
    print(f"终稿有分 {len(scored)}/{len(runs)} 场 · 同病例同轮{group_label}均完成且双评分 "
          f"{sum(count == len(arms) for count in complete.values())}/{len(result['plan']['scenes'])}")


if __name__ == "__main__":
    main()
