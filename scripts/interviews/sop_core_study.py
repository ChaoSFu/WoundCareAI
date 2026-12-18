#!/usr/bin/env python3
"""Run the frozen Qwen SOP four-arm development comparison on an authorized server."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import random
import sys
from collections import Counter
from pathlib import Path
from time import monotonic


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError, local_chat, secure_write
from scripts.interviews.sop_core_analysis import MECHANISM_ARMS, MECHANISM_CONTRASTS, analyze_core_run, summarize_core_runs
from scripts.interviews.sop_core_dialogue import (
    doctor_chart_view,
    doctor_system_prompt,
    prepare_patient,
    public_initial_chart,
    run_prompt_dialogue,
)
from scripts.interviews.sop_core_executable import (
    FROZEN_QWEN_SHA256, map_qwen_sop, map_qwen_static, run_qwen_executable, run_qwen_static,
)
from scripts.interviews.sop_dialogue_evaluation import CASE_SCHEMA, DEFAULT_URL, load_saved_dialogue_run, save_json
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput, recover_doctor_record
from scripts.interviews.sop_independent_scoring import RECORD_SCHEMA, score_capture, score_record
from scripts.interviews.sop_evaluation import DEFAULT_COMPARISON, read_frozen
from scripts.interviews.sop_evaluation_runtime import validate_draft
from src.perception.segmentation.interview_simulation_state import session_write_lock


CONFIG = ROOT / "docs/research/sop_v2_four_arm_config.json"
MECHANISM_CONFIG = ROOT / "docs/research/sop_v2_mechanism_config.json"
ARMS = ("M0", "M1", "M2", "M3")
SCHEMA = "wound-sop-core-study/v1"
TOKEN_FIELDS = ("prompt_tokens", "completion_tokens", "total_tokens")
ROLE_MODELS = {"opening": "patient", "patient": "patient", "doctor": "doctor", "extractor": "doctor",
               "record": "doctor", "capture_judge": "judge", "record_judge": "judge", "case_judge": "judge"}
PHASE_ERRORS = (PipelineError, OSError, ValueError, TypeError, KeyError)
CODE_FILES = (
    "sop_core_study.py", "sop_core_dialogue.py", "sop_core_executable.py", "sop_core_analysis.py",
    "sop_dialogue_runtime.py", "sop_independent_scoring.py", "sop_state_tracker.py", "sop_case_011_audit.py",
    "sop_executable_interview.py", "sop_evaluation_runtime.py", "sop_dialogue_scoring.py",
    "sop_dialogue_analysis.py", "offline_sop_pipeline.py", "sop_core_record_replay.py",
)
REPLAY_CODE_FILES = {"sop_core_study.py", "sop_independent_scoring.py", "sop_core_record_replay.py"}


def _digest(data: dict) -> str:
    encoded = json.dumps(data, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(encoded.encode()).hexdigest()


def core_code_hashes() -> dict:
    return {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest() for name in CODE_FILES}


def same_core_inputs_for_replay(original: dict, current: dict) -> bool:
    return ({key: value for key, value in original.items() if key not in REPLAY_CODE_FILES}
            == {key: value for key, value in current.items() if key not in REPLAY_CODE_FILES})


def load_source(directory: Path) -> tuple[dict, dict, dict]:
    packet, packet_hash = read_frozen(directory / "sop_input.json")
    source = packet["input"]
    canonical = json.dumps(source, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    if hashlib.sha256((packet["system_prompt"] + "\n" + canonical).encode()).hexdigest() != packet["input_sha256"]:
        raise ValueError("冻结比较输入校验失败。")
    draft, sop_hash = read_frozen(directory / "qwen_sop.json")
    if sop_hash != FROZEN_QWEN_SHA256:
        raise ValueError("此对照只使用已登记的冻结 Qwen SOP。")
    validate_draft(draft, source)
    mapping = map_qwen_sop(draft, source, sop_hash)
    if not mapping["ready_for_run"] or len(source["fields"]) != 16:
        raise ValueError("冻结 SOP 存在待审核映射或字段目录不完整。")
    return source, mapping, {"sop_input_sha256": packet_hash, "source_sop_sha256": sop_hash,
                             "m2_m3_shared_knowledge_sha256": _digest(mapping["knowledge"])}


def select_cases(packet_path: Path | None, historical: Path | None, input_hash: str,
                 ids: list[str] | None, all_cases: bool, smoke_cases: list[str]) -> tuple[list[dict], dict]:
    prior, prior_hash = read_frozen(historical / "run_plan.json") if historical else ({}, None)
    if historical and not (historical / "report.json").is_file():
        raise ValueError("需要已保存的原配对运行报告。")
    expected_packet_hash = prior.get("setup", {}).get("input_sha256", {}).get("case_packet.json")
    if packet_path is None:
        if not expected_packet_hash:
            raise ValueError("未定位原病例包，请提供 --case-packet。")
        for path in sorted(historical.parent.rglob("case_packet.json")):
            if hashlib.sha256(path.read_bytes()).hexdigest() == expected_packet_hash:
                packet_path = path
                break
        if packet_path is None:
            raise ValueError("未在评估目录找到与原计划哈希一致的病例包，请提供 --case-packet。")
    packet, packet_hash = read_frozen(packet_path)
    if expected_packet_hash and expected_packet_hash != packet_hash:
        raise ValueError("病例包校验值与原运行计划不一致。")
    if packet["schema"] != CASE_SCHEMA or packet["comparison_input_sha256"] != input_hash:
        raise ValueError("病例包与冻结 SOP 输入口径不一致。")
    by_id = {case["case_id"]: case for case in packet["cases"]}
    if len(by_id) != len(packet["cases"]):
        raise ValueError("病例包编号重复。")
    if not historical and packet.get("reference_kind") != "standardized":
        raise ValueError("真实录音开发病例须提供原配对运行目录。")
    ordered = [item["id"] for item in prior["cases"]] if historical else list(by_id)
    picked = set(ordered if all_cases else ids or smoke_cases)
    if not picked or not picked <= set(ordered) or not picked <= by_id.keys():
        raise ValueError("指定病例不在冻结运行计划或病例包内。")
    cases, reference_hashes = [], {}
    for case_id in ordered:
        if case_id not in picked:
            continue
        case = by_id[case_id]
        if historical:
            left, _, lh = load_saved_dialogue_run(historical, case_id, "with_sop", 1)
            right, _, rh = load_saved_dialogue_run(historical, case_id, "without_sop", 1)
            if (left["reference_facts"] != right["reference_facts"] or
                    left["source_revision"] != case["source_revision"]):
                raise ValueError("原配对参照不一致。")
            case = {**case, "facts": left["reference_facts"]}
            reference_hashes[case_id] = {"with_sop": lh["source_checkpoint_sha256"],
                                         "without_sop": rh["source_checkpoint_sha256"]}
        cases.append(case)
    return cases, {"case_packet_sha256": packet_hash, "source_run_plan_sha256": prior_hash,
                   "source_checkpoint_sha256": reference_hashes,
                   "reference_review_status": prior.get("setup", {}).get("reference_review_status", packet.get("review_status"))}


class ModelCalls:
    def __init__(self, setup: dict, seed: int):
        self.setup, self.seed = setup, seed
        self.rows = []

    def chat(self, role: str):
        service = ROLE_MODELS[role]

        def call(messages):
            entry = {"role": role, "usage": None, "status": "failed"}
            if role == "doctor" and self.setup.get("study_kind") == "mechanism":
                correction = json.loads(messages[1]["content"]).get("response_correction")
                if isinstance(correction, dict):
                    entry["doctor_correction_reason"] = correction.get("reason")
            self.rows.append(entry)

            def usage(metadata):
                if isinstance(metadata, dict):
                    entry["usage"] = {name: metadata[name] for name in TOKEN_FIELDS
                                      if type(metadata.get(name)) is int and metadata[name] >= 0}

            started = monotonic()
            try:
                result = local_chat(
                    self.setup["endpoints"][service], self.setup["models"][service], messages,
                    self.setup["timeout_seconds"], self.setup["max_tokens"][role],
                    seed=self.seed, usage_observer=usage,
                )
                entry["status"] = "returned"
                return result
            finally:
                entry["elapsed_seconds"] = round(monotonic() - started, 3)

        return call

    def metrics(self) -> dict:
        by_role = Counter(row["role"] for row in self.rows)
        usage = {name: [row["usage"][name] for row in self.rows if row["usage"] and name in row["usage"]]
                 for name in TOKEN_FIELDS}
        total = {name: sum(values) if len(values) == len(self.rows) else None for name, values in usage.items()}
        result = {
            "model_calls": len(self.rows),
            "doctor_model_calls": by_role["doctor"] + by_role["extractor"],
            "state_extraction_calls": by_role["extractor"],
            "model_calls_by_role": dict(by_role),
            **total,
            "observed_token_usage": {name: sum(values) for name, values in usage.items()},
            "calls_reporting_token_usage": {name: len(values) for name, values in usage.items()},
        }
        if self.setup.get("study_kind") == "mechanism":
            repairs = [row for row in self.rows if "doctor_correction_reason" in row]
            result.update(doctor_correction_calls=len(repairs),
                          doctor_correction_seconds=round(sum(row["elapsed_seconds"] for row in repairs), 3))
            for name in TOKEN_FIELDS:
                values = [row["usage"][name] for row in repairs if row["usage"] and name in row["usage"]]
                result[f"doctor_correction_{name}"] = sum(values) if len(values) == len(repairs) else None
        return result


def _judge_config(setup: dict, phase: str) -> dict:
    return {"endpoint_sha256": hashlib.sha256(setup["endpoints"]["judge"].encode()).hexdigest(),
            "model_revision": setup["model_revision"], "request_timeout_seconds": setup["timeout_seconds"],
            "max_tokens": setup["max_tokens"][phase]}


def generate_terminal_record(dialogue: dict, fields: dict, doctor_chat) -> tuple[dict, list[dict]]:
    turns = dialogue["turns"]
    if turns and turns[-1]["role"] == "doctor" and turns[-1]["action"] == "finish":
        turns = turns[:-1]
    source = {"turns": turns, "initial_chart": dialogue.get("initial_chart", [])}
    try:
        return recover_doctor_record(source, fields, doctor_chat)
    except (InvalidModelOutput, LLMOutputError):
        def repair(messages):
            reminder = ("\n\n上一次记录未通过格式校验。只输出 summary、entries、handoff 三个键，"
                        "entries 和 handoff 均为数组。摘要简短，未取得的信息留待核实。"
                        "每个条目按要求提供字段和真实引用。")
            return doctor_chat([{**messages[0], "content": messages[0]["content"] + reminder}, *messages[1:]])

        return recover_doctor_record(source, fields, repair)


def run_arm(case: dict, arm: str, opening: dict, labels: dict, mapping: dict, setup: dict, calls: ModelCalls) -> dict:
    started = monotonic()
    chart = public_initial_chart(case)
    actor = prepare_patient(case, calls.chat("patient"))
    if arm == "M3":
        dialogue = run_qwen_executable(mapping, labels, doctor_chart_view(chart), calls.chat("extractor"), actor.reply,
                                      opening=opening, max_questions=setup["max_questions"])
    elif arm == "M3_static":
        dialogue = run_qwen_static(map_qwen_static(mapping), labels, doctor_chart_view(chart), actor.reply,
                                   opening=opening, max_questions=setup["max_questions"])
    else:
        recovery = ({"repeat_policy": setup["repeat_policy"], "max_correction_attempts": setup["max_correction_attempts"]}
                    if setup.get("study_kind") == "mechanism" else {})
        dialogue = run_prompt_dialogue(
            arm, labels, mapping["knowledge"], chart, calls.chat("doctor"), actor.reply,
            opening=opening, max_questions=setup["max_questions"], **recovery,
        )
    question_phase_seconds = round(monotonic() - started, 3)
    dialogue["initial_chart"] = chart
    dialogue["actor_flags"] = actor.flags
    capture = record = record_score = None
    record_flags = []
    errors = {}
    if dialogue["turns"]:
        try:
            capture = score_capture(
                case, dialogue, calls.chat("capture_judge"), judge_model=setup["models"]["judge"],
                judge_configuration=_judge_config(setup, "capture_judge"),
            )
        except PHASE_ERRORS as exc:
            errors["capture_scoring"] = type(exc).__name__
        try:
            record, record_flags = generate_terminal_record(dialogue, labels, calls.chat("record"))
        except PHASE_ERRORS as exc:
            errors["record_generation"] = type(exc).__name__
        if record is not None and capture is not None:
            try:
                record_score = score_record(
                    case, dialogue, record, capture, calls.chat("record_judge"), judge_model=setup["models"]["judge"],
                    judge_configuration=_judge_config(setup, "record_judge"),
                )
            except PHASE_ERRORS as exc:
                errors["record_scoring"] = type(exc).__name__
    interview_seconds = round(monotonic() - started, 3)
    checkpoint = {
        "arm": arm, "case_id": case["case_id"], "field_labels": labels, "reference_facts": case["facts"],
        "dialogue": dialogue, "capture": capture, "doctor_record": record, "record_score": record_score,
        "record_flags": record_flags, "phase_errors": errors,
    }
    checkpoint["case_analysis"] = analyze_core_run(
        {**checkpoint, "dialogue": {**dialogue, "doctor_record": record}},
        calls.chat("case_judge") if setup["annotate"] else None, max_questions=setup["max_questions"],
    )
    checkpoint["runtime_metrics"] = {**calls.metrics(), "model_calls_detail": calls.rows,
                                     "elapsed_question_phase": question_phase_seconds,
                                     "elapsed_through_record_scoring": interview_seconds,
                                     "elapsed_seconds": round(monotonic() - started, 3)}
    return checkpoint


def _order(seed: int, case: int, repeat: int, arm_names: tuple[str, ...] = ARMS) -> list[str]:
    arms = list(arm_names)
    random.Random(seed).shuffle(arms)
    offset = (case + repeat - 2) % len(arms)
    return arms[offset:] + arms[:offset]


def _run_plan(cases: list[dict], setup: dict, provenance: dict) -> dict:
    arms = MECHANISM_ARMS if setup.get("study_kind") == "mechanism" else ARMS
    return {
        "schema": SCHEMA, "setup": setup, "provenance": provenance,
        "cases": [{"case_id": case["case_id"], "source_revision": case["source_revision"],
                   "group": case.get("group_id") or case.get("demo_id") or case["case_id"]} for case in cases],
        "scenes": [{"case": n, "repeat": repeat, "order": _order(setup["seed"], n, repeat, arms),
                    "seed": random.Random(f"{setup['seed']}:{case['case_id']}:{repeat}").randrange(2**31)}
                   for n, case in enumerate(cases, 1) for repeat in range(1, setup["repeats"] + 1)],
    }


def verify_smoke(report_path: Path, setup: dict, provenance: dict) -> str:
    report, digest = read_frozen(report_path)
    if report.get("schema") != SCHEMA:
        raise ValueError("全批运行须提供新版四组试跑报告。")
    plan = report["plan"]
    old_codes = plan["provenance"].get("code_sha256", {})
    codes = old_codes
    replay = report.get("record_replay")
    if replay is not None:
        codes = replay["code_sha256"]
        if (replay["record_scoring_protocol"] != RECORD_SCHEMA
                or not same_core_inputs_for_replay(old_codes, codes)):
            raise ValueError("终稿复评与原问诊代码或当前记录评分协议不一致。")
    if (any(plan["provenance"].get(key) != provenance.get(key)
            for key in ("source_sop_sha256", "sop_input_sha256", "case_packet_sha256", "source_run_plan_sha256",
                        "m2_m3_shared_knowledge_sha256", "config_sha256"))
            or codes != provenance.get("code_sha256", {})
            or any(plan["setup"].get(key) != setup[key] for key in setup if key != "repeats")):
        raise ValueError("试跑和全批的病例来源、模型、评分或执行配置须一致。")
    complete = {}
    for row in report["runs"]:
        measures = row.get("measures") or {}
        if (row.get("status") == "completed" and measures.get("capture_rate") is not None
                and measures.get("record_rate") is not None
                and (replay is None or row.get("record_scoring_protocol") == RECORD_SCHEMA)):
            complete.setdefault((row["case"], row["repeat"]), set()).add(row["arm"])
    if set(ARMS) not in complete.values():
        raise ValueError("验收报告须有同一病例和轮次的四组完成问诊、采集及记录评分。")
    return digest


def mechanism_setup(report_path: Path, provenance: dict) -> tuple[dict, dict, dict]:
    baseline, digest = read_frozen(report_path)
    config, config_hash = read_frozen(MECHANISM_CONFIG)
    plan = baseline["plan"]
    original = plan["setup"]
    scenes = plan["scenes"]
    expected = {(scene["case"], scene["repeat"], arm) for scene in scenes for arm in scene["order"]}
    actual = {(row["case"], row["repeat"], row["arm"]) for row in baseline["runs"]}
    if (baseline.get("schema") != SCHEMA or original.get("study_kind") is not None
            or len(plan["cases"]) != 11 or len(expected) != 44 or expected != actual
            or len(baseline["runs"]) != 44 or any(set(scene["order"]) != set(ARMS) for scene in scenes)):
        raise ValueError("机制试跑须使用完整 11 例四组历史报告。")
    if any(plan["provenance"].get(key) != provenance.get(key)
           for key in ("source_sop_sha256", "sop_input_sha256", "m2_m3_shared_knowledge_sha256")):
        raise ValueError("机制试跑须使用原冻结 Qwen SOP。")
    if any(original[key] != config[key] for key in ("repeats", "max_questions", "seed")):
        raise ValueError("机制试跑预算、轮数和随机种子与预登记配置不一致。")
    if list(MECHANISM_ARMS) != config["arms"]:
        raise ValueError("机制试跑组别与预登记配置不一致。")
    setup = {**original, "study_kind": "mechanism", "repeat_policy": config["repeat_policy"],
             "max_correction_attempts": config["max_correction_attempts"]}
    return setup, config, {"mechanism_baseline_report_sha256": digest, "mechanism_config_sha256": config_hash,
                           "mechanism_baseline_provenance": plan["provenance"]}


def _save_report(out: Path, report: dict) -> None:
    save_json(out / "report.json", report)
    lines = [
        ("# 冻结 Qwen SOP 五组机制开发对照" if report["plan"]["setup"].get("study_kind") == "mechanism"
         else "# 冻结 Qwen SOP 四组开发对照"), "",
        "同一病例和轮次共享一次开场，随后分别问诊。缺失评分与失败保留在计划分母里。"
        "自动评分和失败候选待医护复核。", "",
    ]
    if "record_replay" in report:
        lines.extend(["问诊和采集沿用原试跑，终稿与记录评分的复评来源见 report.json。", ""])
    lines.extend(["| 组别 | 已尝试 / 计划 | 宏平均采集 | 微平均正确 / 事实 | 平均提问 | 宏平均记录覆盖 | 记录有分 |",
                  "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"])

    def number(value, places=2):
        return "—" if value is None else f"{value:.{places}f}"

    def percent(value):
        return "—" if value is None else f"{value:.2%}"

    for name, data in report["arms"].items():
        macro, micro = data["macro"], data["micro_capture"]
        capture = macro["capture_rate"]["mean"]
        recorded = macro["record_rate"]["mean"]
        lines.append(f"| {name} | {data['attempted_runs']} / {data['planned_runs']} | "
                     f"{percent(capture)} | "
                     f"{number(micro['correct'], 0)} / {micro['eligible']} | {number(macro['questions']['mean'])} | "
                     f"{percent(recorded)} | {macro['record_rate']['available_runs']} |")
    lines.extend(["", "| 对比 | 病例配对采集差（百分点） | 95% 区间 | 事实配对差（百分点） | 有分 / 计划 |",
                  "| --- | ---: | --- | ---: | ---: |"])
    for item in report["contrasts"].values():
        macro, micro = item["capture_rate"], item["paired_micro_capture"]
        ci = macro["ci95_pp"]
        interval = " 至 ".join(number(value) for value in ci) if ci is not None else "—"
        lines.append(f"| {item['left']} − {item['right']} | {number(macro['difference_pp'])} | {interval} | "
                     f"{number(micro['difference_pp'])} | {macro['paired_runs']} / {macro['planned_pairs']} |")
    lines.extend(["", "累计曲线用每条正确事实首次获评分引用的患者话轮定位。第 0 点对应开场。"
                  "曲线提供各点实际观察的场数与提前停止后延用最终计数的场数。逐轮证据码值见 report.json。", "",
                  "| 病例 | 轮次 | 组别 | 采集正确 / 可评事实 | 记录正确 | 提问 | 结束原因 |",
                  "| --- | ---: | --- | ---: | ---: | ---: | --- |"])
    for row in report["runs"]:
        measures = row["measures"]
        case = report["plan"]["cases"][row["case"] - 1]["case_id"]
        lines.append(f"| {case} | {row['repeat']} | {row['arm']} | "
                     f"{number(measures.get('correct_capture'), 0)} / {measures.get('eligible', '—')} | "
                     f"{number(measures.get('correct_record'), 0)} | {number(measures.get('questions'), 0)} | "
                     f"{row['stop_reason']} |")
    secure_write(out / "report.md", "\n".join(lines) + "\n")
    buffer = io.StringIO(newline="")
    writer = csv.DictWriter(buffer, ("arm", "questions", "mean_correct_facts", "scored_runs", "cases",
                                     "runs_observed_at_question"))
    writer.writeheader()
    for arm, data in report["arms"].items():
        writer.writerows({"arm": arm, **point} for point in data["cumulative_capture"])
    secure_write(out / "cumulative_capture.csv", buffer.getvalue())


def run_study(out: Path, cases: list[dict], labels: dict, mapping: dict, setup: dict, provenance: dict, *,
              resume: bool = False) -> dict:
    plan = _run_plan(cases, setup, provenance)
    mechanism = setup.get("study_kind") == "mechanism"
    static_mapping = None
    if mechanism:
        static_mapping = map_qwen_static(mapping)
    plan_path = out / "run_plan.json"
    with session_write_lock(plan_path):
        if resume:
            old, _ = read_frozen(plan_path)
            old_mapping, _ = read_frozen(out / "sop_mapping.json")
            if old != plan or old_mapping != mapping:
                raise ValueError("续跑须匹配原病例、模型配置、规则和代码哈希。")
            if mechanism and read_frozen(out / "sop_static_mapping.json")[0] != static_mapping:
                raise ValueError("续跑须匹配原静态消融映射。")
        elif plan_path.exists() or any(path != plan_path.with_suffix(".lock") for path in out.iterdir()):
            raise FileExistsError("请选择新结果目录或使用 --resume。")
        else:
            save_json(plan_path, plan)
            save_json(out / "sop_mapping.json", mapping)
            if mechanism:
                save_json(out / "sop_static_mapping.json", static_mapping)
            secure_write(out / "m0_doctor_prompt.txt", doctor_system_prompt("M0") + "\n")
            save_json(out / "knowledge_consistency.json", {
                "source_sop_sha256": mapping["source_sop_sha256"],
                "m2_m3_shared_knowledge_sha256": _digest(mapping["knowledge"]),
                "field_count": len(labels), "source_step_count": mapping["source_step_count"],
                "mapped_prompt_counts": mapping["mapped_prompt_counts"],
                "mapping_ready": mapping["ready_for_run"], "needs_review": mapping["needs_review"],
                "execution_semantics": mapping["execution_semantics"],
            })
        rows = []
        opening_metrics = []
        for scene in plan["scenes"]:
            number, repeat, seed = scene["case"], scene["repeat"], scene["seed"]
            case = cases[number - 1]
            prefix = f"{number:04d}-{repeat:02d}"
            opening_path = out / "openings" / f"{prefix}.json"
            if opening_path.is_file():
                shared, _ = read_frozen(opening_path)
            else:
                opening_calls = ModelCalls(setup, seed)
                actor = prepare_patient(case, opening_calls.chat("opening"))
                try:
                    shared = {"opening": actor.opening()}
                except PHASE_ERRORS as exc:
                    shared = {"opening_error": type(exc).__name__}
                shared.update(metrics=opening_calls.metrics(), flags=actor.flags)
                save_json(opening_path, shared)
            opening_metrics.append({"case": number, "repeat": repeat, **shared["metrics"]})
            opening_sha256 = _digest(shared)
            for arm in scene["order"]:
                path = out / "review" / f"{prefix}-{arm}.json"
                if path.is_file():
                    checkpoint, _ = read_frozen(path)
                    if (checkpoint["case"], checkpoint["repeat"], checkpoint["arm"], checkpoint["case_id"],
                        checkpoint["shared_opening_sha256"]) != (
                        number, repeat, arm, case["case_id"], opening_sha256,
                    ):
                        raise ValueError("续跑检查点与原计划不符。")
                else:
                    if "opening" in shared:
                        checkpoint = run_arm(case, arm, shared["opening"], labels, mapping, setup, ModelCalls(setup, seed))
                    else:
                        checkpoint = {"arm": arm, "case_id": case["case_id"], "reference_facts": case["facts"],
                                      "dialogue": {"status": "failed", "stop_reason": "opening_failed",
                                                   "failure_stage": "patient_opening", "turns": []},
                                      "case_analysis": {"measures": {
                                          "eligible": sum(fact["scorable"] is True for fact in case["facts"]),
                                      }}, "runtime_metrics": {}}
                    checkpoint.update(case=number, repeat=repeat, seed=seed, shared_opening_sha256=opening_sha256)
                    save_json(path, checkpoint)
                analysis = checkpoint["case_analysis"]
                capture = checkpoint.get("capture") or {}
                record = checkpoint.get("record_score") or {}
                row = {**analysis, "case": number, "repeat": repeat, "arm": arm,
                       "status": checkpoint["dialogue"]["status"],
                       "stop_reason": checkpoint["dialogue"]["stop_reason"],
                       "phase_status": {
                           "interview_failure": checkpoint["dialogue"].get("failure_stage"),
                           "capture_facts": capture.get("capture_fact_rating_status"),
                           "patient_claims": capture.get("patient_claim_issue_status"),
                           "record_facts": record.get("record_fact_rating_status"),
                           "record_claims": record.get("record_claim_issue_status"),
                           "technical_errors": checkpoint.get("phase_errors", {}),
                       },
                       "patient_actor_flag_counts": dict(Counter(
                           flag["code"] for flag in checkpoint["dialogue"].get("actor_flags", [])
                       )),
                       "record_evidence_flag_counts": dict(Counter(
                           flag["code"] for flag in checkpoint.get("record_flags", [])
                       ))}
                row["measures"] = {**analysis.get("measures", {}),
                                   **{key: value for key, value in checkpoint["runtime_metrics"].items()
                                      if key != "model_calls_detail"}}
                if mechanism:
                    row["termination_category"] = checkpoint["dialogue"].get("termination_category", row["stop_reason"])
                    row["doctor_action_counts"] = checkpoint["dialogue"].get("doctor_action_counts", {})
                if "opening_error" in shared:
                    row["shared_opening_failed"] = True
                rows.append(row)
                print(f"病例 {number}/{len(cases)} · 第 {repeat} 轮 · {arm} · {row['status']}", flush=True)
        summary = summarize_core_runs(rows, {i: entry["group"] for i, entry in enumerate(plan["cases"], 1)},
                                      seed=setup["seed"], **({"arm_names": MECHANISM_ARMS,
                                      "contrast_pairs": MECHANISM_CONTRASTS} if mechanism else {}))
        report = {**summary, "summary_schema": summary["schema"], "schema": SCHEMA, "plan": plan,
                  "runs": rows, "shared_openings": opening_metrics}
        _save_report(out, report)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    mapping_parser = commands.add_parser("map", help="核验冻结 Qwen SOP 并输出完整规则映射。")
    run = commands.add_parser("run", help="默认仅运行代表性病例。")
    for command in (mapping_parser, run):
        command.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
        command.add_argument("--out", type=Path, required=True)
    run.add_argument("--original-run-dir", type=Path)
    run.add_argument("--case-packet", type=Path)
    run.add_argument("--case-id", action="append")
    run.add_argument("--all-cases", action="store_true", help="执行通过试跑验收后的全部病例。")
    run.add_argument("--accepted-smoke-report", type=Path, help="用于核验全批配置和第一阶段四组链路。")
    run.add_argument("--mechanism-from-report", type=Path, help="采用原 11 例实验配置执行预登记的四病例五组机制试跑。")
    run.add_argument("--resume", action="store_true")
    run.add_argument("--max-questions", type=int)
    run.add_argument("--repeats", type=int)
    run.add_argument("--seed", type=int)
    run.add_argument("--timeout", type=int)
    run.add_argument("--model-revision", help="原机部署版本或权重及服务版本记录。机制试跑从历史报告读取。")
    run.add_argument("--llm-base-url")
    for role in ("doctor", "patient", "judge"):
        run.add_argument(f"--{role}-model")
    run.add_argument("--skip-case-annotation", action="store_true", help="先做确定性证据与轨迹分析。")
    args = parser.parse_args()
    try:
        source, mapping, provenance = load_source(args.comparison_dir)
        if args.command == "map":
            with session_write_lock(args.out):
                if args.out.exists():
                    raise FileExistsError("映射输出文件已存在。")
                save_json(args.out, mapping)
            print(f"{mapping['source_step_count']} 个源步骤 · {mapping['mapped_prompt_counts']} · {args.out}")
            return
        config, config_hash = read_frozen(CONFIG)
        defaults = config["defaults"]
        if args.case_id and args.all_cases:
            raise ValueError("--case-id 和 --all-cases 不能同时使用。")
        if args.all_cases and args.accepted_smoke_report is None:
            raise ValueError("全批前请提供已验收的小规模报告 --accepted-smoke-report。")
        if not args.mechanism_from_report and not (args.model_revision or "").strip():
            raise ValueError("须登记模型部署版本。")
        if args.original_run_dir and args.original_run_dir.resolve() in (args.out.resolve(), *args.out.resolve().parents):
            raise ValueError("新实验结果须保存在原运行目录以外。")
        setup = {
            "max_questions": args.max_questions if args.max_questions is not None else defaults["max_questions"],
            "repeats": args.repeats if args.repeats is not None else defaults["repeats"],
            "seed": args.seed if args.seed is not None else defaults["seed"],
            "sampling": {"temperature": 0.1, "scene_seed_sent_to_backend": True},
            "timeout_seconds": args.timeout if args.timeout is not None else defaults["timeout_seconds"],
            "model_revision": (args.model_revision or "").strip(), "annotate": not args.skip_case_annotation,
            "models": {key: getattr(args, f"{key}_model") or "qwen-vl-wound" for key in ("doctor", "patient", "judge")},
            "endpoints": {key: args.llm_base_url or os.environ.get("WOUNDCARE_LLM_BASE_URL") or DEFAULT_URL
                          for key in ("doctor", "patient", "judge")},
            "max_tokens": {"doctor": 1800, "extractor": 3000, "patient": 900, "opening": 900, "record": 1800,
                           "capture_judge": 9000, "record_judge": 9000, "case_judge": 9000},
        }
        if args.mechanism_from_report:
            if args.all_cases or args.case_id or args.accepted_smoke_report:
                raise ValueError("机制试跑使用预登记四个病例和历史全批报告。")
            if not args.original_run_dir:
                raise ValueError("请指定原配对实验目录以冻结病例参照。")
            setup, mechanism, lineage = mechanism_setup(args.mechanism_from_report, provenance)
            if args.mechanism_from_report.resolve().parent in (args.out.resolve(), *args.out.resolve().parents):
                raise ValueError("机制试跑须保存到历史全批目录以外。")
            for key, value in (("max_questions", args.max_questions), ("repeats", args.repeats),
                               ("seed", args.seed), ("timeout_seconds", args.timeout), ("model_revision", args.model_revision)):
                if value is not None and value != setup[key]:
                    raise ValueError(f"机制试跑的 {key} 须与预登记历史配置一致。")
            if args.skip_case_annotation and setup["annotate"]:
                raise ValueError("机制试跑使用历史病例分析设置。")
            for role in ("doctor", "patient", "judge"):
                model = getattr(args, f"{role}_model")
                if ((model is not None and model != setup["models"][role])
                        or (args.llm_base_url is not None and args.llm_base_url != setup["endpoints"][role])):
                    raise ValueError("机制试跑须使用历史模型及服务地址。")
            baseline_provenance = lineage.pop("mechanism_baseline_provenance")
            provenance.update(lineage)
            args.case_id = mechanism["case_ids"]
        if min(setup["max_questions"], setup["repeats"], setup["timeout_seconds"]) < 1:
            raise ValueError("提问预算、重复次数和请求超时须为正数。")
        cases, case_source = select_cases(args.case_packet, args.original_run_dir, provenance["sop_input_sha256"],
                                          args.case_id, args.all_cases, config["smoke_cases"])
        if args.mechanism_from_report:
            if (any(case_source[key] != baseline_provenance.get(key)
                    for key in ("case_packet_sha256", "source_run_plan_sha256"))
                    or any(value != baseline_provenance.get("source_checkpoint_sha256", {}).get(key)
                           for key, value in case_source["source_checkpoint_sha256"].items())):
                raise ValueError("机制试跑病例来源或参照与原全批不一致。")
        provenance.update(case_source, config_sha256=config_hash, code_sha256=core_code_hashes())
        if args.all_cases:
            provenance["accepted_smoke_report_sha256"] = verify_smoke(args.accepted_smoke_report, setup, provenance)
        labels = {item["id"]: item["label"] for item in source["fields"]}
        run_study(args.out.resolve(), cases, labels, mapping, setup, provenance, resume=args.resume)
    except (OSError, PipelineError, ValueError, KeyError, TypeError) as exc:
        parser.exit(1, f"四组对照失败 · {exc}\n")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
