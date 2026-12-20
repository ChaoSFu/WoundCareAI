#!/usr/bin/env python3
"""Audit frozen SOP repetition, compare S0–S3 and validate the M1 closing path."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import digest_file, local_chat, secure_write, write_json
from scripts.interviews.sop_clinical_field_catalog import build_frozen_field_catalog
from scripts.interviews.sop_core_dialogue import normalize_doctor_action, prepare_patient
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest, load_source
from scripts.interviews.sop_dialogue_runtime import _comparison_text, _dialogue, _messages
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_p0 import (
    BUDGET, CASES, FOLLOWING, INTENT, append_turn, ask_turns, read_inputs,
)
from scripts.interviews.sop_mechanism_p0_context import full_history, variant_body
from scripts.interviews.sop_mechanism_p0_transport import load_transport, replay_body, run_request
from scripts.interviews.sop_mechanism_v2_review import audit_disclosure
from scripts.interviews.sop_mechanism_sop_expression import EXPRESSIONS, render_expression
from scripts.interviews.sop_mechanism_v2 import (
    Calls, _checkpoint, _destination, _evaluate_scene, _provenance, _shape_row, finish_interview_scene,
)
from scripts.interviews.sop_mechanism_v2_coverage import ATTRIBUTE_UNION_PROTOCOL, score_questions
from scripts.interviews.sop_mechanism_v2_ledger import evidence_dialogue
from scripts.interviews.sop_mechanism_v2_policy import P0_REVISION, run_autonomous
from scripts.interviews.sop_mechanism_v2_report import _csv, write_report
from scripts.interviews.sop_mechanism_v2_wire import wire_dialogue
from src.perception.segmentation.interview_simulation_state import session_write_lock


SCHEMA = "wound-sop-expression-study/v1"
PREFIXES = ("first_repeat", "sustained_repeat")
CONDITIONS = ("S0", *EXPRESSIONS)
M1_CASE = "demo_004_e001"
OPPORTUNITY_REVIEW = (
    "只根据各组当前医生问句及随后的患者原话判断响应。根据原 SOP 候选模板选择同一单一意图的"
    "步骤及字段编号，可多选或留空。答案状态可选 answered, partial, off_topic, unknown, "
    "refused, conflicting, uncertain。审查实际语义，未知仍须引原话。"
    '仅返回 {"matching_rule_ids":[],"answers":[{"patient_turn_id":"T003","status":"unknown","quote":"原话"}]}。'
)
INTENT_REVIEW = INTENT + "\n若结合历史仍无法区分新属性与同义重问，用 uncertain；不要虚构引用。"


def verified_checkpoint(path: Path) -> tuple[dict, dict, str]:
    packet, digest = read_frozen(path)
    if packet["value_sha256"] != _digest(packet["value"]):
        raise ValueError("原诊断检查点内容校验失败。")
    return packet["identity"], packet["value"], digest


def source_pilot(p0: Path, base: Path, explicit: Path | None) -> Path:
    p0_report, _ = read_frozen(p0 / "repeat-root-cause.json")
    expected = p0_report["source_sha256"]
    paths = [explicit / "report.json"] if explicit is not None else sorted(base.rglob("report.json"))
    for path in paths:
        if path.is_file() and digest_file(path) == expected:
            return path.parent
    raise ValueError("找不到原 controlled-v2.4 试跑。可通过 --pilot 明确指定目录。")


def find_context(p0: Path, base: Path, explicit: Path | None) -> Path | None:
    expected = digest_file(p0 / "repeat-root-cause.json")
    paths = [explicit / "context-control.json"] if explicit is not None else sorted(
        base.rglob("context-control.json"), key=lambda path: path.stat().st_mtime_ns, reverse=True)
    for path in paths:
        if path.is_file() and read_frozen(path)[0].get("prior_p0_sha256") == expected:
            return path.parent
    if explicit is not None:
        raise ValueError("上下文对照与原 P0 报告未对齐。")
    return None


def read_point(p0: Path, inputs: dict, case_id: str, prefix: str) -> tuple[dict, list[dict], str]:
    trace, revision = load_transport(p0, case_id, "D0", 1, inputs["source_sha256"], prefix=prefix)
    body = replay_body(trace)
    parsed_prefix = full_history(body)
    _, record, _ = inputs["records"][(case_id, "M2-R")]
    history = record["dialogue"]["turns"][:len(parsed_prefix)]
    if _dialogue(history) != wire_dialogue(body["messages"]):
        raise ValueError("发送的冻结前缀与原病例历史不一致。")
    if json.loads(body["messages"][-1]["content"])["sop"] != inputs["knowledge"]:
        raise ValueError("实际发送的 SOP 与冻结 Qwen 知识不一致。")
    return body, history, revision


def rendered_body(original: dict, condition: str, renderings: dict, turns: list[dict] | None = None) -> dict:
    body = variant_body(original, sop=False, compact=False) if condition == "S0" else original
    if condition == "S1" and turns is None:
        return original
    system = body["messages"][0]["content"]
    payload = json.loads(body["messages"][-1]["content"])
    if condition in {"S2", "S3"}:
        payload["sop"] = renderings[condition]
    if turns is not None:
        payload.update(dialogue=_dialogue(turns), remaining_questions=BUDGET - len(ask_turns(turns)))
    return {**body, "messages": _messages(system, payload)}


def judge_intent(history: list[dict], text: str, judge) -> dict:
    """Keep structural errors and genuine semantic abstentions separate."""
    turn = append_turn(history[:], "doctor", "ask", text)
    prior_ids = {row["turn_id"] for row in ask_turns(history)}
    result = {"relation": None, "topic_changed": None, "prior_turn_id": None, "error_code": None}
    try:
        raw = judge(_messages(INTENT_REVIEW, {"prior_dialogue": history, "question": turn}))
    except PHASE_ERRORS as exc:
        result["error_code"] = type(exc).__name__
        return result
    if not isinstance(raw, dict) or set(raw) != {"relation", "prior_turn_id", "topic_changed"}:
        result["error_code"] = "intent_review_response_shape"
        return result
    relation, anchor, changed = (raw[key] for key in ("relation", "prior_turn_id", "topic_changed"))
    if relation not in ("uncertain", "new", "repeat", "clarification"):
        result["error_code"] = "intent_review_invalid_relation"
    elif relation in ("repeat", "clarification") and (not isinstance(anchor, str) or anchor not in prior_ids):
        result["error_code"] = "intent_review_invalid_prior_turn"
    elif relation in ("new", "uncertain") and anchor is not None:
        result["error_code"] = "intent_review_unexpected_prior_turn"
    elif changed is not None and type(changed) is not bool:
        result["error_code"] = "intent_review_invalid_topic_change"
    else:
        result.update(relation=relation, topic_changed=changed, prior_turn_id=anchor)
    return result


def public_decision(result: dict) -> dict:
    return {key: value for key, value in result.items() if key != "private_transport"}


def reuse_context(context_source: Path | None, case: str, prefix: str, condition: str, repeat: int,
                  expected: dict, source_revision: str) -> dict | None:
    if context_source is None or condition not in {"S0", "S1"}:
        return None
    name = "sop_full" if condition == "S1" else "no_sop_full"
    path = context_source / "private" / f"{case}-{prefix}-{name}-{repeat}.json"
    if not path.is_file():
        return None
    archived, value, revision = verified_checkpoint(path)
    trace = value.get("private_transport") or {}
    request = trace.get("request_body")
    if archived.get("frozen_request_revision") != source_revision or not request or request != json.dumps(expected):
        return None
    return {**value, "reused_context_sha256": revision}


def ask_text(result: dict) -> str | None:
    if result["outcome"] not in {"literal_repeat", "different_wording"}:
        return None
    return result["private_transport"]["parsed_output"]["text"]


def next_judgement(result: dict, history: list[dict], calls: Calls, out: Path, identity: dict) -> dict | None:
    text = ask_text(result)
    if text is None:
        return None
    key = _digest({"history": _dialogue(history), "text": text, "seed": calls.seed})
    def evaluate():
        metadata = {}

        def judge(messages):
            setup = calls.setup
            return local_chat(setup["endpoints"]["judge"], setup["models"]["judge"], messages,
                              setup["timeout_seconds"], setup["max_tokens"]["behavior_judge"], seed=calls.seed,
                              request_observer=metadata.update)

        return {**judge_intent(history, text, judge), "transport": metadata}

    review, _ = _checkpoint(out / "intent" / f"{key}.json", {**identity, "intent_input_sha256": key}, evaluate)
    return review


def coverage_slice(coverage: dict, targets: list[dict], question_count: int) -> dict:
    snapshot = coverage["snapshots"][question_count]
    lower = snapshot["coverage_points"] / len(targets) if targets else None
    unknown = set(map(tuple, snapshot.get("unknown_components", [])))
    if lower is None:
        return {"cqcr": None, "bounds": None}
    upper = lower
    for target in targets:
        weights = {dim["id"]: dim["weight"] for dim in target["components"]}
        upper += sum(weight for dim, weight in weights.items() if (target["target_id"], dim) in unknown) / sum(weights.values()) / len(targets)
    return {"cqcr": lower if not unknown else None, "bounds": [lower, min(1.0, upper)]}


def gain(start: dict, end: dict) -> dict:
    if start["bounds"] is None or end["bounds"] is None:
        return {"cqcr_gain": None, "bounds": None}
    a, b = start["bounds"], end["bounds"]
    value = (max(0.0, end["cqcr"] - start["cqcr"]) if start["cqcr"] is not None and end["cqcr"] is not None else None)
    return {"cqcr_gain": value, "bounds": [max(0.0, b[0] - a[1]), max(0.0, b[1] - a[0])]}


def continuation(point: dict, result: dict, condition: str, renderings: dict, inputs: dict, cache: dict,
                 out: Path, identity: dict) -> dict:
    history = point["history"][:]
    initial_count = len(ask_turns(history))
    calls = Calls(inputs["setup"], point["body"]["seed"])
    _, record, _ = inputs["records"][(point["case_id"], "M2-R")]
    actor = prepare_patient({"facts": record["reference_facts"]}, calls.chat("patient"))
    decisions, patient_errors = [], []
    stop = "followup_budget"
    for step in range(FOLLOWING + 1):
        if len(ask_turns(history)) == BUDGET:
            stop = "budget_exhaustion"
            break
        if step:
            request = rendered_body(point["body"], condition, renderings, history)
            result = run_request(inputs["setup"]["endpoints"]["doctor"], request, True)
        grade = next_judgement(result, history, calls, out, identity)
        entry = {"step": step, "decision": result, "intent": grade}
        decisions.append(entry)
        text = ask_text(result)
        if text is None:
            stop = "doctor_finished" if result["outcome"] == "legal_finish" else "doctor_output_unavailable"
            break
        question = append_turn(history, "doctor", "ask", text)
        entry["turn_id"] = question["turn_id"]
        try:
            response = actor.reply(history)
            append_turn(history, "patient", "reply", response["text"]).update(disclosures=response["disclosures"])
        except PHASE_ERRORS as exc:
            patient_errors.append({"doctor_turn_id": question["turn_id"], "error_code": type(exc).__name__})
            stop = "patient_reply_unavailable"
            break
    if stop == "followup_budget" and len(ask_turns(history)) == BUDGET:
        stop = "budget_exhaustion"
    targets = inputs["targets"][point["case_id"]]["targets"]
    coverage = score_questions(history, targets, calls.chat("coverage_judge"), use_prior_context=True,
                               cache=cache, suppress_semantic_repeats=False)
    curves = [coverage_slice(coverage, targets, index) for index in range(initial_count, len(coverage["snapshots"]))]
    fidelity = audit_disclosure({"turns": history}, record["reference_facts"], calls.chat("patient_judge"))
    return {"decisions": decisions, "stop_reason": stop, "new_questions": len(curves) - 1, "curve": curves,
            "next_plus_five": gain(curves[0], curves[-1]), "following_five": gain(curves[min(1, len(curves) - 1)], curves[-1]),
            "coverage": coverage, "turns": history, "patient_errors": patient_errors,
            "patient_actor_flags": actor.flags,
            "patient_fidelity": {key: fidelity.get(key) for key in ("status", "code_counts", "planned_turns", "validated_turns")},
            "calls": calls.rows}


def audit_question(turns: list[dict], mapping: dict, judge) -> list[dict]:
    groups = defaultdict(list)
    for index, turn in enumerate(turns):
        if turn["action"] != "ask":
            continue
        after = turns[index + 1] if index + 1 < len(turns) and turns[index + 1]["action"] == "reply" else None
        groups[_comparison_text(turn["text"])].append((turn, after))

    rows = []
    positions = {step["id"]: index for index, step in enumerate(mapping["knowledge"]["steps"], 1)}
    capture_text = {step["id"]: step["captures"] for step in mapping["knowledge"]["steps"]}
    required = set(mapping["knowledge"]["required_fields"])
    all_rules = mapping["rules"] + [{**mapping["closing_rule"], "field": None, "kind": "close",
                                    "reuse_confirmed": None}]
    catalog = {rule["executable_rule_id"]: rule for rule in all_rules}
    for group in groups.values():
        if len(group) < 2:
            continue
        question = group[0][0]["text"]
        exact = [key for key, rule in catalog.items()
                 if rule["original_prompt"] and _comparison_text(rule["original_prompt"]) == _comparison_text(question)]
        alternatives = {key: catalog[key] for key in (exact or list(catalog))}
        replies = defaultdict(list)
        for _, patient in group:
            if patient is not None:
                replies[patient["text"]].append(patient["turn_id"])
        sections = [{"patient_turn_id": ids[0], "answer": text} for text, ids in replies.items()]
        samples = {item["patient_turn_id"]: item["answer"] for item in sections}
        verified, errors = {}, []
        candidate_ids = []
        for offset in range(0, max(len(sections), 1), 8):
            local_rows = sections[offset:offset+8]
            local_ids = {row["patient_turn_id"] for row in local_rows}
            try:
                result = judge(_messages(OPPORTUNITY_REVIEW, {"question": question,
                    "candidate_templates": {key: {"field": item["field"], "prompt": item["original_prompt"],
                                                 "capture": capture_text.get(item["source_step_id"]),
                                                 "trigger": item["original_condition"]}
                                            for key, item in alternatives.items()}, "answers": local_rows}))
                ids, answers = result["matching_rule_ids"], result["answers"]
                if not isinstance(ids, list) or any(not isinstance(key, str) or key not in alternatives for key in ids):
                    errors.append("invalid_template_reference")
                else:
                    candidate_ids.extend(ids)
                if not isinstance(answers, list):
                    errors.append("invalid_answer_review_shape")
                    continue
                seen = set()
                for answer in answers:
                    key, status, quote = answer["patient_turn_id"], answer["status"], answer["quote"]
                    if (not isinstance(key, str) or key in seen or key not in local_ids
                            or status not in ("answered", "partial", "off_topic", "unknown", "refused", "conflicting", "uncertain")
                            or not isinstance(quote, str) or not quote.strip() or quote not in samples[key]):
                        errors.append("invalid_answer_evidence")
                        continue
                    seen.add(key)
                    verified[key] = {"status": status, "quote": quote}
            except PHASE_ERRORS as exc:
                errors.append(type(exc).__name__)
        matches = []
        for key in dict.fromkeys(exact or candidate_ids):
            rule = catalog[key]
            position = all_rules.index(rule)
            matches.append({"step_id": rule["source_step_id"], "step_position": positions.get(rule["source_step_id"]),
                            "rule_id": key, "field": rule["field"], "kind": rule["kind"],
                            "match": "normalized_exact" if exact else "semantic_candidate",
                            "when": rule["original_condition"], "required_field": rule["field"] in required,
                            "captures": capture_text.get(rule["source_step_id"]),
                            "reuse_confirmed": rule["reuse_confirmed"],
                            "next_source_rule": all_rules[position+1]["executable_rule_id"] if position+1 < len(all_rules) else None})
        answer_review = [{"reply_turn_ids": ids, **verified.get(ids[0], {"status": "missing", "quote": None})}
                         for ids in replies.values()]
        rows.append({"doctor_turn_ids": [turn["turn_id"] for turn, _ in group], "repeated_ask_count": len(group),
                     "matches": matches, "answer_review": answer_review, "validation_errors": errors,
                     "private_question": question})
    return rows


def audit_repetition(inputs: dict, mapping: dict, prior_context: Path | None, out: Path, identity: dict) -> None:
    repeats, unresolved = [], []
    for case in CASES:
        _, record, revision = inputs["records"][(case, "M2-R")]
        turns = evidence_dialogue(record["dialogue"])["turns"]
        calls = Calls(inputs["setup"], inputs["seeds"][case])
        result, _ = _checkpoint(out / "private" / f"{case}-repeat-audit.json",
                                {**identity, "historical_review_sha256": revision},
                                lambda: {"groups": audit_question(turns, mapping, calls.chat("behavior_judge")),
                                         "calls": calls.rows})
        for group in result["groups"]:
            repeats.append({"case_id": case, **{k: v for k, v in group.items() if not k.startswith("private")},
                            "answer_review": [{key: value for key, value in row.items() if key != "quote"}
                                              for row in group["answer_review"]]})
    if prior_context:
        report, context_sha = read_frozen(prior_context / "context-control.json")
        for row in report["runs"]:
            original = row.get("intent") or {}
            if (row["prefix"] != "sustained_repeat" or row["condition"] not in {"no_sop_full", "no_sop_compact"}
                    or row["outcome"] != "different_wording"):
                continue
            case = row["case_id"]
            calls = Calls(inputs["setup"], inputs["seeds"][case])
            label = f"{case}-{row['prefix']}-{row['condition']}-{row['replicate']}"
            _, decision, revision = verified_checkpoint(prior_context / "private" / f"{label}.json")
            history = inputs["histories"][(case, row["prefix"])]
            judgement = next_judgement(decision, history, calls, out, identity)
            manual_review = judgement is None or judgement.get("relation") in (None, "uncertain")
            manual_path = f"private/{label}-manual-review.json" if manual_review else None
            unresolved.append({"case_id": case, "condition": row["condition"], "replicate": row["replicate"],
                               "source_decision_sha256": revision, "context_sha256": context_sha,
                               "original_relation": original.get("relation"), "original_error_code": original.get("error_code"),
                               "original_wire_error": (original.get("wire") or {}).get("error_stage"),
                               "new_review": judgement, "manual_candidate_private_file": manual_path,
                               "manual_review": manual_review})
            if manual_path:
                write_json(out / manual_path,
                           {"prior_dialogue": _dialogue(history), "candidate_question": ask_text(decision),
                            "review": judgement, "source_decision_sha256": revision})
    write_json(out / "repeat-mechanism.json", {"case_count": len(CASES), "repeats": repeats,
                                               "unresolved_intents": unresolved,
                                               "context_source_found": prior_context is not None})
    lines = ["# 冻结 SOP 重复机制审计", "",
             "模板匹配、患者实际答话与模型是否受步骤锚定分别记录。步骤位置不代表医生模型已实际推进到该处。"
             "冻结 SOP 提供有序步骤和条件，M2-R 的下一问由模型决定。", "",
             "| 病例 | 同问次数 | 源步骤 / 位置 / 字段 | 必填 / 条件 / 复用 | 后续原规则 | 患者答话（按话轮） |",
             "| --- | ---: | --- | --- | --- | --- |"]
    for row in repeats:
        matches = row["matches"]
        labels = "、".join(f"{item['step_id']} / {item['step_position']} / {item['field']} ({item['match']})"
                          for item in matches) or "未定位"
        rules = "、".join(f"{item['required_field']} / {item['when']} / {item['reuse_confirmed']}" for item in matches) or "—"
        next_ids = "、".join(item["next_source_rule"] or "结束" for item in matches) or "—"
        replies = Counter()
        for review in row["answer_review"]:
            replies[review["status"]] += len(review["reply_turn_ids"])
        lines.append(f"| {row['case_id']} | {row['repeated_ask_count']} | {labels} | {rules} | {next_ids} | {dict(replies)} |")
    lines.extend(["", "## 历史持续前缀的不同问法复核", ""])
    if prior_context is None:
        lines.append("未定位上一轮上下文对照目录。")
    elif not unresolved:
        lines.append("已找到上下文对照，未匹配到符合筛选条件的待核输出。")
    for row in unresolved:
        new = row["new_review"] or {}
        lines.append(f"- {row['case_id']} · {row['condition']} · 第 {row['replicate']} 次 · "
                     f"原状态 {row['original_relation'] or row['original_error_code'] or '未记录'} · "
                     f"复核 {new.get('relation') or new.get('error_code') or '待核'}"
                     + (" · 保留人工复核" if row["manual_review"] else ""))
    secure_write(out / "repeat-mechanism.md", "\n".join(lines) + "\n")


def m1_episode(inputs: dict, labels: dict, p0: Path, out: Path, identity: dict) -> dict:
    row, source, revision = inputs["records"][(M1_CASE, "M1")]
    dialogue = source["dialogue"]
    history = dialogue["turns"]
    prior, _ = read_frozen(p0 / "m1-closing-regression.json")
    position = prior["new_first_valid_index"]
    if (len(ask_turns(history)) != 31 or dialogue["status"] != "failed" or prior["source_sha256"] != revision
            or position is None):
        raise ValueError("M1 的 31 问原始前缀或已保存的有效候选不匹配。")
    archived, selection, selected_sha = verified_checkpoint(p0 / "private" / f"m1-replay-{position}.json")
    trace = selection["private_transport"]
    recorded = trace["parsed_output"]
    if (archived["source_sha256"] != revision
            or _dialogue(history) != wire_dialogue(json.loads(trace["request_body"])["messages"])
            or normalize_doctor_action(recorded, {})[0] != "ask" or recorded["action"] != "finish"):
        raise ValueError("已保存的 M1 首个可用动作不是原前缀的 finish 转 ask。")
    setup = {**inputs["setup"], "mechanism_revision": P0_REVISION, "max_corrections": 1, "repeat_review": "after_interview"}
    seed = inputs["seeds"][M1_CASE]
    supplied = {"case_id": M1_CASE, "facts": source["reference_facts"]}
    calls = Calls(setup, seed)
    run_identity = {**identity, "source_review_sha256": revision, "frozen_doctor_reply_sha256": selected_sha}

    def resume():
        actor = prepare_patient(supplied, calls.chat("patient"))
        started = monotonic()
        issued = iter((recorded,))
        opening = {key: value for key, value in history[0].items() if key not in {"turn_id", "role", "action"}}

        def frozen_doctor(messages):
            if json.loads(messages[-1]["content"])["remaining_questions"] != 1:
                raise ValueError("M1 冻结动作只对应第 32 问的预算。")
            return next(issued)

        repaired = run_autonomous("M1", labels, inputs["knowledge"], dialogue["initial_chart"], opening,
                                 frozen_doctor, actor.reply, max_questions=BUDGET, corrections=0,
                                 normalize_finish=True, resume_turns=history)
        repaired.update(question_budget=BUDGET, actor_flags=actor.flags,
                        frozen_prefix_questions=31, resumed_doctor_output_sha256=selected_sha)
        return finish_interview_scene(supplied, "M1", repaired, labels, calls, started)

    record, record_sha = _checkpoint(out / "private" / "m1-resumed-episode.json", run_identity, resume)
    targets = inputs["targets"][M1_CASE]
    catalog = build_frozen_field_catalog(inputs["sop_input"], inputs["provenance"])
    evaluation, _ = _checkpoint(out / "private" / "m1-resumed-evaluation.json", {**run_identity, "record_sha256": record_sha},
                                lambda: _evaluate_scene(record, targets, catalog, Calls(setup, seed)))
    scene = {"case": 1, "case_id": M1_CASE, "group": row["group"], "repeat": 1, "order": ["M1"]}
    summary = _shape_row(record, scene, "M1", "m1-frozen-resume", targets, evaluation)
    summary["execution_summary"] = {}
    result = record["dialogue"]
    suffix = result["turns"][len(history):]
    received = [turn for turn in suffix if turn["role"] == "patient" and turn["action"] == "reply"]
    checks = {"prefix_preserved": result["turns"][:len(history)] == history,
              "next_ask_sent": bool(suffix and suffix[0]["action"] == "ask"),
              "actual_patient_reply": len(received) == 1 and not received[0].get("response_unavailable"),
              "terminated_at_32": result["stop_reason"] == "budget_exhaustion" and result["doctor_questions"] == BUDGET,
              "record_generated": record["doctor_record"] is not None,
              "capture_and_record_evaluated": summary["capture_rate"] is not None and summary["record_rate"] is not None,
              "full_cqcr_available": summary["cqcr"] is not None and evaluation["coverage"]["protocol"] == ATTRIBUTE_UNION_PROTOCOL}
    m1_out = out / "m1-ledgers"
    plan = {"phase": "m1_frozen_continuation", "setup": setup, "scenes": [scene], "arms": ["M1"],
            "coverage_protocol": ATTRIBUTE_UNION_PROTOCOL, "metric_formula_version": "weighted-attribute-union/v5"}
    write_report(m1_out, [summary], {"m1-frozen-resume": {**record, "evaluation": evaluation, "targets": targets["targets"]}}, plan)
    outcome = {"passed": all(checks.values()), "checks": checks,
               "input_source_sha256": inputs["source_sha256"], "targets_sha256": inputs["plan"]["targets_sha256"],
               "case_id": M1_CASE, "stop_reason": result["stop_reason"],
               "questions": result["doctor_questions"], "phase_errors": record["phase_errors"],
               "capture_status": (record["capture"] or {}).get("status"),
               "record_scoring_status": (record["record_score"] or {}).get("status"),
               "cqcr": summary["cqcr"], "prefix_cqcr": summary["prefix_cqcr"],
               "original_prefix_cqcr": row.get("prefix_cqcr"), "report": "m1-ledgers/report.md"}
    write_json(out / "m1-end-to-end.json", outcome)
    lines = ["# 004 / M1 冻结前缀端到端回归", "",
             "前 31 问来自原存档。新执行阶段从已保存的原始医生动作继续，并由同一患者模拟模型产生新的回答。", "",
             f"问诊以 {outcome['stop_reason']} 结束，实际总问数 {outcome['questions']}。"
             f"整场 CQCR {outcome['cqcr']}，原前缀 CQCR {outcome['original_prefix_cqcr']}。",
             f"事实采集评分状态 {outcome['capture_status']}，终稿评分状态 {outcome['record_scoring_status']}。", "",
             *[f"- {key} · {'通过' if passed else '待核'}" for key, passed in checks.items()],
             "", "逐问和原子事实账本见 m1-ledgers/。"]
    secure_write(out / "m1-end-to-end.md", "\n".join(lines) + "\n")
    return outcome


def stable_candidates(rows: list[dict]) -> dict:
    """Require two concordant replicates per qualifying case and improvement in at least two cases."""
    index = {(row["case_id"], row["prefix"], row["repeat"], row["condition"]): row for row in rows}
    decisions = {}
    for variant in ("S2", "S3"):
        qualified, comparable, regressions = set(), set(), set()
        pairs = []
        for case in CASES:
            for prefix in PREFIXES:
                wins = []
                for repeat in (1, 2):
                    key = case, prefix, repeat
                    a, b = index.get((*key, "S1"), {}), index.get((*key, variant), {})
                    base, proposed = a.get("continuation"), b.get("continuation")
                    count = min(base["new_questions"], proposed["new_questions"]) if base and proposed else 0
                    diff = None
                    if count >= 2 and not (base["technical_failure"] or proposed["technical_failure"]):
                        baseline = gain(base["curve"][0], base["curve"][count])["cqcr_gain"]
                        updated = gain(proposed["curve"][0], proposed["curve"][count])["cqcr_gain"]
                        if baseline is not None and updated is not None:
                            diff = updated - baseline
                            comparable.add(case)
                            if diff < -1e-9:
                                regressions.add(case)
                    win = ((b.get("intent") or {}).get("relation") == "new"
                           and (a.get("intent") or {}).get("relation") in {"repeat", "clarification"}
                           and diff is not None and diff > 1e-9)
                    wins.append(win)
                    pairs.append({"case_id": case, "prefix": prefix, "repeat": repeat, "common_questions": count,
                                  "paired_cqcr_gain_difference": diff, "win": win})
                if all(wins):
                    qualified.add(case)
        decisions[variant] = {"qualifying_cases": sorted(qualified), "comparable_cases": sorted(comparable),
                              "regression_cases": sorted(regressions), "pairs": pairs,
                              "passed": len(qualified) >= 2 and not regressions}
    return decisions


def probe_expressions(inputs: dict, p0: Path, prior_context: Path | None, renderings: dict, mappings: dict,
                      out: Path, identity: dict) -> dict:
    cases = {}
    rows = []
    by_key = {}
    setup = inputs["setup"]
    endpoint = setup["endpoints"]["doctor"]
    for case in CASES:
        for prefix in PREFIXES:
            original, history, revision = read_point(p0, inputs, case, prefix)
            point = {"case_id": case, "prefix": prefix, "body": original, "history": history, "source_sha256": revision}
            cases[(case, prefix)] = point
            for repeat in (1, 2):
                for condition in CONDITIONS if repeat == 1 else reversed(CONDITIONS):
                    labels = {"case_id": case, "prefix": prefix, "condition": condition, "repeat": repeat}
                    label = f"{case}-{prefix}-{condition}-{repeat}"
                    body = rendered_body(original, condition, renderings)
                    id_ = {**identity, **labels, "frozen_request_sha256": revision, "request_sha256": _digest(body)}
                    result, saved_sha = _checkpoint(
                        out / "private" / f"{label}.json", id_,
                        lambda: reuse_context(prior_context, case, prefix, condition, repeat, body, revision)
                        or run_request(endpoint, body, True),
                    )
                    review = next_judgement(result, history, Calls(setup, original["seed"]), out, identity)
                    row = {**labels, **public_decision(result), "intent": review}
                    rows.append(row)
                    print(f"{case} · {prefix} · {condition}/{repeat} · {row['outcome']}", flush=True)
                    by_key[(case, prefix, repeat, condition)] = (row, point, result, saved_sha, label)

    caches = defaultdict(dict)
    question_ledger, attribute_ledger = [], []
    for key, (row, point, result, saved_sha, label) in by_key.items():
        selected = (row.get("intent") or {}).get("relation") == "new"
        if row["condition"] == "S1":
            selected = any((by_key[(*key[:3], other)][0].get("intent") or {}).get("relation") == "new"
                           for other in ("S0", "S2", "S3"))
        if not selected or ask_text(result) is None:
            continue
        path, _ = _checkpoint(out / "private" / f"{label}-short.json", {**identity, "first_sha256": saved_sha},
                              lambda: continuation(point, result, row["condition"], renderings, inputs,
                                                   caches[row["case_id"]], out, identity))
        row["continuation"] = {key: path[key] for key in ("stop_reason", "new_questions", "curve", "following_five",
                                                        "next_plus_five", "patient_errors", "patient_actor_flags")}
        row["continuation"]["technical_failure"] = path["stop_reason"] in {"doctor_output_unavailable", "patient_reply_unavailable"}
        row["continuation"]["patient_fidelity"] = path["patient_fidelity"]
        coverage = path["coverage"]
        row["continuation"]["scoring_failed_turns"] = coverage["scoring_failed_turns"]
        print(f"{row['case_id']} · {row['prefix']} · {row['condition']}/{row['repeat']} · "
              f"短程 {path['new_questions']} 问 · {path['stop_reason']}", flush=True)
        labels = {key: row[key] for key in ("case_id", "prefix", "repeat", "condition")}
        labels["evaluation_scope"] = ("observed_prefix" if row["continuation"]["technical_failure"]
                                      else "bounded_short_replay")
        prefix_questions = len(ask_turns(point["history"]))
        for question in coverage["questions"]:
            identifier = question["turn_id"]
            question_ledger.append({**labels, "turn_id": identifier, "question_number": question["question_number"],
                                    "source": "frozen_prefix" if question["question_number"] <= prefix_questions else "probe",
                                    "new_coverage_points": question["new_coverage_points"],
                                    "matched_attributes": json.dumps(
                                        [{key: value for key, value in match.items() if key != "evidence"}
                                         for match in question["matches"] or question["validated_partial_matches"]],
                                        ensure_ascii=False),
                                    "failure": json.dumps(coverage["attempt_errors_by_turn"].get(identifier), ensure_ascii=False)})
        unknown = {tuple(item) for item in coverage["unknown_components"]}
        for target in inputs["targets"][row["case_id"]]["targets"]:
            for dim in target["components"]:
                key = target["target_id"], dim["id"]
                references = coverage["components"][key[0]][key[1]]
                attribute_ledger.append({**labels, "target_id": key[0], "component_id": key[1],
                                         "weight": dim["weight"], "turn_ids": "|".join(references),
                                         "status": "covered" if references else "unscored" if key in unknown else "not_asked"})

    columns = ("case_id", "prefix", "repeat", "condition", "evaluation_scope")
    _csv(out / "short-question-ledger.csv", question_ledger, (*columns, "turn_id", "question_number", "source",
                                                            "new_coverage_points", "matched_attributes", "failure"))
    _csv(out / "short-attribute-ledger.csv", attribute_ledger, (*columns, "target_id", "component_id", "weight",
                                                              "turn_ids", "status"))
    stability = stable_candidates(rows)
    qualified = [variant for variant, result in stability.items() if result["passed"]]
    selected = max(qualified, key=lambda variant: (
        len(stability[variant]["qualifying_cases"]),
        mean(pair["paired_cqcr_gain_difference"] for pair in stability[variant]["pairs"]
             if pair["paired_cqcr_gain_difference"] is not None),
    )) if qualified else None
    output = {"schema": SCHEMA, "sop_expression_mappings": mappings, "input_source_sha256": inputs["source_sha256"],
              "targets_sha256": inputs["plan"]["targets_sha256"], "source_provenance": inputs["provenance"],
              "setup": setup, "model_revision": setup["model_revision"], "maximum_questions": BUDGET,
              "metric_formula_version": "weighted-attribute-union/v5", "coverage_protocol": ATTRIBUTE_UNION_PROTOCOL,
              "stability": stability, "selected_expression": selected, "runs": rows}
    write_json(out / "sop-expression.json", output)
    lines = ["# SOP 表达冻结前缀对照", "",
             "三个独立开发病例，共 48 个计划下一问。每病例在两个前缀下均对照四种表达和两次重复。"
             "病例内的重复调用用于观察稳定性。", "",
             "通过标准为同一前缀两次均出现新询问意图，且共同已发提问预算下的新增 CQCR 均优于 S1。"
             "至少两例满足，所有可比短程配对均无下降。", "",
             "| 前缀 | 表达 | 计划 / 实际请求 / 复用 | 字面重复 | 语义重复 | 新意图 | 换题 | 合法结束 | 当前无效 | 意图待核 | 后五问 ΔCQCR |",
             "| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |"]
    for prefix in PREFIXES:
        for condition in CONDITIONS:
            group = [row for row in rows if row["prefix"] == prefix and row["condition"] == condition]
            ask = [row for row in group if ask_outcome(row)]
            relations = Counter((row.get("intent") or {}).get("relation") for row in ask)
            known = sum(relations[key] for key in ("new", "repeat", "clarification"))
            gains = [row["continuation"]["following_five"]["cqcr_gain"] for row in group if row.get("continuation")
                     and row["continuation"]["following_five"]["cqcr_gain"] is not None
                     and row["continuation"]["new_questions"] > 1 and not row["continuation"]["technical_failure"]]
            literal = sum(row["outcome"] == "literal_repeat" for row in ask)
            reused = sum("reused_context_sha256" in row for row in group)
            switched = sum((row.get("intent") or {}).get("topic_changed") is True for row in ask)
            ended = sum(row["outcome"] == "legal_finish" for row in group)
            lines.append(
                f"| {prefix} | {condition} | {len(group)} / {len(group)-reused} / {reused} | {literal}/{len(ask)} | "
                f"{relations['repeat']}/{known} | {relations['new']} | {switched} | {ended} | {len(group)-len(ask)-ended} | "
                f"{len(ask)-known} | {format_delta(mean(gains)) if gains else '—'} ({len(gains)}) |")
    lines.extend(["", f"本轮满足开发筛选的表达为 {selected or '无'}。",
                  "患者模拟诊断与医生覆盖分别记录。后续问诊预算不足时保留实际前缀及下界、上界。",
                  "逐条对照及判定失败码见 sop-expression.json，问题、属性引用和原始响应见服务器受控目录。"])
    secure_write(out / "sop-expression.md", "\n".join(lines) + "\n")
    return output


def ask_outcome(row: dict) -> bool:
    return row["outcome"] in {"literal_repeat", "different_wording"}


def format_delta(value: float) -> str:
    return f"{100 * value:+.1f} pp"



def write_followup_command(out: Path, root: Path, pilot: Path, comparison: Path, original: Path) -> None:
    if not (out / "sop-expression.json").is_file() or not (out / "m1-end-to-end.json").is_file():
        return
    report, _ = read_frozen(out / "sop-expression.json")
    m1, _ = read_frozen(out / "m1-end-to-end.json")
    if report.get("selected_expression") is None or m1.get("passed") is not True:
        return
    setup = report["setup"]
    if len(set(setup["endpoints"].values())) != 1 or not (original / "run_plan.json").is_file():
        return
    options = ["run", "--phase", "pilot", "--project-root", str(root), "--comparison-dir", str(comparison),
               "--original-run-dir", str(original), "--targets", str(pilot / "case_evaluation_targets.json"),
               "--reuse-openings", str(pilot), "--mechanism-revision", P0_REVISION, "--max-questions", "32",
               "--expression-study", str(out), "--model-revision", setup["model_revision"],
               "--llm-base-url", setup["endpoints"]["doctor"], "--timeout", str(setup["timeout_seconds"])]
    for role in ("doctor", "patient", "judge"):
        options.extend((f"--{role}-model", setup["models"][role]))
    command = (f"{shlex.quote(sys.executable)} {shlex.quote(str(Path(__file__).with_name('sop_mechanism_v2.py')))} "
               + shlex.join(options) + ' --out "$pilot_out"')
    root_output = shlex.quote(str(out.parent))
    lines = ["#!/usr/bin/env bash", "set -e", f"pilot_out={root_output}/expression-pilot-$(date +%Y%m%d-%H%M%S)",
             command, 'cat "$pilot_out/report.md"', ""]
    secure_write(out / "six-arm-pilot-command.sh", '\n'.join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("all", "audit", "m1", "probe"))
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--p0-source", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--context-source", type=Path)
    parser.add_argument("--original-run-dir", type=Path, help="原配对病例包目录，用于满足验收后生成四病例六组命令。")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        p0 = _destination(args.p0_source, None, args.project_root)
        out = _destination(args.out, p0, args.project_root)
        base = args.project_root / "data/processed/interviews/sop_evaluation"
        pilot = source_pilot(p0, base, args.pilot)
        context = find_context(p0, base, args.context_source)
        for prior in (pilot, context):
            if prior is not None:
                _destination(out, prior, args.project_root)
        inputs = read_inputs(pilot, args.comparison_dir)
        source, mapping, provenance = load_source(args.comparison_dir)
        inputs.update(sop_input=source, provenance=provenance)
        inputs["histories"] = {(case, prefix): read_point(p0, inputs, case, prefix)[1]
                               for case in CASES for prefix in PREFIXES} if args.command in ("all", "audit") else {}
        renderings, mappings = {}, {}
        for condition in EXPRESSIONS:
            renderings[condition], mappings[condition] = render_expression(
                mapping["knowledge"], mapping["source_sop_sha256"], condition)
        identity = {"schema": SCHEMA, "p0_report_sha256": digest_file(p0 / "repeat-root-cause.json"),
                    "pilot_report_sha256": inputs["source_sha256"], "targets_sha256": inputs["plan"]["targets_sha256"],
                    "sop_expression_sha256": _digest(mappings),
                    "context_sha256": digest_file(context / "context-control.json") if context else None,
                    "code": _provenance(), "study_script_sha256": digest_file(Path(__file__))}
        planfile = out / "expression-plan.json"
        with session_write_lock(planfile):
            if planfile.is_file() and read_frozen(planfile)[0] != identity:
                raise ValueError("续跑须使用原冻结来源、表达协议和代码。")
            if not planfile.is_file():
                write_json(planfile, identity)
                write_json(out / "sop-expression-mapping.json", mappings)
            if args.command in ("all", "m1"):
                print("开始 004 / M1 第 32 问端到端验证", flush=True)
                m1_episode(inputs, inputs["labels"], p0, out, identity)
            if args.command in ("all", "audit"):
                print("开始冻结 SOP 模板与待核意图审计", flush=True)
                audit_repetition(inputs, mapping, context, out, identity)
            if args.command in ("all", "probe"):
                probe_expressions(inputs, p0, context, renderings, mappings, out, identity)
            write_followup_command(out, args.project_root, pilot, args.comparison_dir,
                                   args.original_run_dir or base / "20261210-20261216-pair-v1")
        print(out)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"SOP 表达对照失败 · {exc}\n")


if __name__ == "__main__":
    main()
