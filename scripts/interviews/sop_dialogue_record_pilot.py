#!/usr/bin/env python3
"""Compare record generation on one frozen, completed interview."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import PipelineError, local_chat
from scripts.interviews.sop_dialogue_evaluation import (
    ARM_LABELS,
    DEFAULT_URL,
    assess_dialogue,
    load_saved_dialogue_run,
    save_json,
)
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput, extract_record_evidence, recover_doctor_record
from scripts.interviews.sop_evaluation import read_frozen
from src.perception.segmentation.interview_simulation_state import session_write_lock


SCHEMA = "sop-frozen-dialogue-record-pilot/v1"
BASE_PROTOCOL = "joint-dialogue/v1"
REPLAY_PROTOCOL = "joint-dialogue/v1+record-id-reminder"
CODE_FILES = ("sop_dialogue_record_pilot.py", "sop_dialogue_runtime.py", "sop_dialogue_scoring.py",
              "sop_dialogue_evaluation.py", "offline_sop_pipeline.py")


def _frozen_dialogue(checkpoint: dict) -> dict:
    stored = checkpoint["dialogue"]
    if (stored["status"] != "completed" or not stored["turns"]
            or (stored["turns"][-1]["role"], stored["turns"][-1]["action"]) != ("doctor", "finish")):
        raise ValueError("终稿对照须使用有完整收尾的原问诊。")
    return {
        "turns": [{key: turn[key] for key in ("turn_id", "role", "text")} for turn in stored["turns"][:-1]],
        "initial_chart": stored.get("initial_chart", []),
    }


def _capture_grades(checkpoint: dict) -> dict[str, str]:
    old_scores = (checkpoint["scoring"] or {}).get("fact_scores", [])
    baseline = {row["fact_id"]: row["dialogue"]["status"] for row in old_scores}
    eligible = {fact["id"] for fact in checkpoint["reference_facts"] if fact["scorable"] is True}
    if set(baseline) != eligible or len(old_scores) != len(eligible) or "correct" not in baseline.values():
        raise ValueError("原场次缺少可用的已采集事实评分。")
    return baseline


def _score_records(checkpoint: dict, dialogue: dict, baseline: dict[str, str], result: dict, judge_chat) -> None:
    case = {"facts": checkpoint["reference_facts"]}
    captured = sorted(fact_id for fact_id, status in baseline.items() if status == "correct")
    if result.get("fixed_capture_fact_ids", captured) != captured:
        raise ValueError("已有终稿报告的固定评分事实与原场次不符。")

    arms = result["arms"]
    for arm in arms.values():
        if "doctor_record" not in arm or "scoring" in arm:
            continue
        scoring, error, assessment = assess_dialogue(
            case, {**dialogue, "doctor_record": arm["doctor_record"]}, judge_chat, repair_dialogue_evidence=True,
        )
        arm["validation_retries"] = assessment["judge_validation_retries"]
        if scoring is None:
            arm["scoring_error"] = error
            continue
        arm.pop("scoring_error", None)
        ratings = {row["fact_id"]: row for row in scoring["fact_scores"]}
        arm.update(
            scoring=scoring,
            captured_and_recorded=sum(ratings[fact_id]["supported_record_status"] == "correct" for fact_id in captured),
            capture_changed=[fact_id for fact_id, status in baseline.items()
                             if ratings[fact_id]["dialogue"]["status"] != status],
        )

    stable = all("scoring" in arm and not arm["capture_changed"] for arm in arms.values())
    difference = None
    if stable:
        delta = arms["with_evidence"]["captured_and_recorded"] - arms["direct"]["captured_and_recorded"]
        difference = 100 * delta / len(captured)
    result.update(fixed_capture_fact_ids=captured, retention_difference_pp=difference)


def compare_records(checkpoint: dict, doctor_chat, judge_chat) -> dict:
    """Generate two records and score their retention of the same fixed facts."""
    dialogue = _frozen_dialogue(checkpoint)
    baseline = _capture_grades(checkpoint)
    fields = checkpoint["field_labels"]

    def generate(evidence=None) -> dict:
        try:
            record, flags = recover_doctor_record(dialogue, fields, doctor_chat, evidence=evidence)
        except (InvalidModelOutput, PipelineError, OSError) as exc:
            error = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
            return {"generation_error": error}
        return {"doctor_record": record, "record_flags": flags}

    arms = {"direct": generate()}
    try:
        candidates, rejected = extract_record_evidence(dialogue, fields, doctor_chat)
    except (InvalidModelOutput, PipelineError, OSError) as exc:
        error = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
        extraction = {"error": error}
        arms["with_evidence"] = {"generation_error": "evidence_extraction_failed"}
    else:
        extraction = {"candidates": candidates, "rejected": rejected}
        arms["with_evidence"] = generate(candidates) if candidates else {"generation_error": "no_valid_evidence"}

    result = {"evidence_extraction": extraction, "arms": arms}
    _score_records(checkpoint, dialogue, baseline, result, judge_chat)
    return result


def rescore_records(checkpoint: dict, result: dict, judge_chat) -> dict:
    """Reassess saved records missing a score, preserving successful scores."""
    if set(result["arms"]) != {"direct", "with_evidence"}:
        raise ValueError("已有终稿报告的组别无效。")
    missing = {key: arm.get("scoring_error") for key, arm in result["arms"].items()
               if "doctor_record" in arm and "scoring" not in arm}
    if not missing:
        raise ValueError("没有已生成、待复评的终稿。")

    def judge_with_record_ids(messages):
        records = json.loads(messages[-1]["content"]).get("final_record")
        if records is None:
            return judge_chat(messages)
        ids = json.dumps([item["record_id"] for item in records])
        reminder = (
            f"\n\n复评引文时，record_id 只能逐字使用 final_record 中的实际编号 {ids}。"
            "record.evidence 和 record_claim_issues 都从对应条目的 text、value 或 state 逐字引用。"
            "不要使用话轮编号或自编编号。缺少记录时填 missing。若没有需要报告的无据或矛盾陈述，填空数组。"
        )
        return judge_chat([{**messages[0], "content": messages[0]["content"] + reminder}, *messages[1:]])

    if "fixed_capture_fact_ids" not in result:
        raise ValueError("已有终稿报告缺少固定评分事实。")
    _score_records(checkpoint, _frozen_dialogue(checkpoint), _capture_grades(checkpoint),
                   result, judge_with_record_ids)
    return missing


def _record_digest(record: dict) -> str:
    content = json.dumps(record, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(content.encode()).hexdigest()


def _append_attempts(result: dict, arm_names, *, scoring_hash: str, source_digest: str | None = None,
                     replay: bool = False) -> None:
    for name in arm_names:
        arm = result["arms"][name]
        if "doctor_record" not in arm:
            continue
        digest = _record_digest(arm["doctor_record"])
        if arm.get("record_sha256", digest) != digest:
            raise ValueError("已有终稿与记录校验值不符。")
        arm["record_sha256"] = digest
        history = arm.setdefault("scoring_attempts", [])
        scoring = arm.get("scoring", {})
        history.append({
            "scoring_protocol_version": REPLAY_PROTOCOL if replay else BASE_PROTOCOL,
            "scoring_code_sha256": scoring_hash,
            "judge_model": result["judge_model"],
            "judge_prompt_revision": "joint-record-id-reminder/v1" if replay else "joint/v1",
            "record_sha256": digest,
            "rescore_attempt": int(replay),
            "validation_retries": arm.get("validation_retries", scoring.get("judge_validation_retries")),
            "source_pilot_sha256": source_digest,
            "status": "scored" if "scoring" in arm else "scoring_failed",
            "error": arm.get("scoring_error"),
        })


def run_pilot(source: Path, out: Path, case_id: str, arm: str, repeat: int, doctor_url: str, judge_url: str, *,
              rescore_from: Path | None = None) -> dict:
    source, out = source.resolve(), out.resolve()
    if source == out or source in out.parents:
        raise ValueError("终稿对照须写入原结果目录以外的新文件。")
    checkpoint, setup, provenance = load_saved_dialogue_run(source, case_id, arm, repeat)
    endpoints = {"judge": judge_url}
    if rescore_from is None:
        endpoints["doctor"] = doctor_url
    for role, url in endpoints.items():
        if setup["endpoint_sha256"][role] != hashlib.sha256(url.encode()).hexdigest():
            raise ValueError(f"终稿对照须使用原 {role} 模型地址。")

    def chat(role: str, url: str):
        return lambda messages: local_chat(
            url, setup[f"{role}_model"], messages, setup["request_timeout_seconds"], setup["max_tokens"][role],
        )

    identity = {
        "schema": SCHEMA, "case_id": case_id, "source_arm": arm, "repeat": repeat,
        **provenance, "doctor_model": setup["doctor_model"], "judge_model": setup["judge_model"],
        "request_timeout_seconds": setup["request_timeout_seconds"],
        "max_tokens": {role: setup["max_tokens"][role] for role in ("doctor", "judge")},
    }
    hashes = {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in CODE_FILES}
    with session_write_lock(out):
        if out.exists():
            raise FileExistsError(f"终稿对照文件已存在 · {out}")
        judge = chat("judge", judge_url)
        if rescore_from is None:
            result = compare_records(checkpoint, chat("doctor", doctor_url), judge)
            result.update(identity, code_sha256=hashes)
            _append_attempts(result, result["arms"], scoring_hash=hashes["sop_dialogue_scoring.py"])
        else:
            result, digest = read_frozen(rescore_from)
            if any(result.get(key) != value for key, value in identity.items()):
                raise ValueError("已有终稿报告的原场次、模型配置或输入校验值不符。")
            if "rescore" in result or any(
                attempt["rescore_attempt"] for arm in result["arms"].values()
                for attempt in arm.get("scoring_attempts", [])
            ):
                raise ValueError("003 类工程试跑的原终稿只进行一次缺分复评，请从已复评结果安排人工核查。")
            original_hash = result["code_sha256"]["sop_dialogue_scoring.py"]
            legacy_arms = [name for name, arm in result["arms"].items() if "scoring_attempts" not in arm]
            _append_attempts(result, legacy_arms, scoring_hash=original_hash, source_digest=digest)
            if any(arm["record_sha256"] != _record_digest(arm["doctor_record"])
                   for arm in result["arms"].values() if "doctor_record" in arm):
                raise ValueError("已有终稿与记录校验值不符。")
            missing = rescore_records(checkpoint, result, judge)
            _append_attempts(result, missing, scoring_hash=hashes["sop_dialogue_scoring.py"],
                             source_digest=digest, replay=True)
            result["rescore"] = {"source_pilot_sha256": digest, "prior_errors": missing,
                                 "code_sha256": hashes, "record_id_reminder": True}
            result["pending_manual_review"] = [
                {"variant": name, "reason": result["arms"][name].get("scoring_error")}
                for name in missing if "scoring" not in result["arms"][name]
            ]
        protocols = {arm["scoring_attempts"][-1]["scoring_protocol_version"]
                     for arm in result["arms"].values() if "scoring" in arm}
        result["comparison_protocol_status"] = (
            "incomplete" if any("scoring" not in arm for arm in result["arms"].values()) else
            "mixed_protocol_engineering" if len(protocols) > 1 else "same_protocol"
        )
        save_json(out, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report-dir", type=Path, required=True, help="包含运行计划的原问诊结果目录。")
    parser.add_argument("--case-id", required=True)
    parser.add_argument("--arm", choices=ARM_LABELS, required=True, help="固定该组已保存的单场问答。")
    parser.add_argument("--repeat", type=int, default=1)
    parser.add_argument("--llm-base-url", default=os.environ.get("WOUNDCARE_LLM_BASE_URL") or DEFAULT_URL)
    parser.add_argument("--judge-llm-base-url")
    parser.add_argument("--rescore-from", type=Path, help="只复评已生成终稿中没有通过评分的版本。")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        result = run_pilot(args.report_dir, args.out, args.case_id, args.arm, args.repeat,
                           args.llm_base_url, args.judge_llm_base_url or args.llm_base_url,
                           rescore_from=args.rescore_from)
    except (OSError, PipelineError, ValueError, TypeError, KeyError) as exc:
        parser.exit(1, f"终稿对照失败 · {exc}\n")

    count = len(result["fixed_capture_fact_ids"])
    if "rescore" in result:
        print("已保存终稿复评 · " + "、".join(result["rescore"]["prior_errors"]))
    if result["comparison_protocol_status"] == "mixed_protocol_engineering":
        print("混合评分提示 · 工程诊断")
    extraction = result["evidence_extraction"]
    if "candidates" in extraction:
        print(f"患者逐字引文 · 通过 {len(extraction['candidates'])} 条 · 丢弃 {extraction['rejected']} 条")
    for key, label in (("direct", "直接终稿"), ("with_evidence", "附患者引文终稿")):
        arm = result["arms"][key]
        if "scoring" in arm:
            warnings = len(arm["record_flags"])
            issues = len(arm["scoring"]["summary_unsupported_claims"])
            print(f"{label} · 已采集事实正确记录 {arm['captured_and_recorded']}/{count} · "
                  f"采集判定变动 {len(arm['capture_changed'])} 条 · 记录证据警告 {warnings} 条 · 无据或矛盾记录 {issues} 条")
        else:
            print(f"{label} · {arm.get('scoring_error') or arm.get('generation_error')}")
    if all("scoring" in arm for arm in result["arms"].values()):
        direct = result["arms"]["direct"]["scoring"]["fact_scores"]
        guided = {row["fact_id"]: row for row in result["arms"]["with_evidence"]["scoring"]["fact_scores"]}
        for row in direct:
            fact_id = row["fact_id"]
            if fact_id in result["fixed_capture_fact_ids"]:
                print(f"{row['field']} · {row['supported_record_status']} → {guided[fact_id]['supported_record_status']}")
    difference = result["retention_difference_pp"]
    if difference is not None:
        print(f"终稿留存差 {difference:+.2f} 个百分点")
    else:
        print("终稿留存差暂缺，详见逐组评分或采集判定变动。")
    print(args.out)
    if any("scoring" not in arm for arm in result["arms"].values()):
        parser.exit(1, "终稿对照材料已保存，尚有版本缺少评分。\n")


if __name__ == "__main__":
    main()
