#!/usr/bin/env python3
"""Inspect v2.4 checkpoints, probe M2-R repetition and recheck the M1 closing decision."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import digest_file, local_chat, local_model_context, secure_write, write_json
from scripts.interviews.sop_core_dialogue import (
    TEXTUAL_SOP_INSTRUCTION, _doctor_action, doctor_decision_payload, normalize_doctor_action, prepare_patient,
)
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest, load_source
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput, _comparison_text, _messages
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_v2 import Calls, _checkpoint, _destination, _phase_cost, _provenance
from scripts.interviews.sop_mechanism_v2_coverage import score_questions
from scripts.interviews.sop_mechanism_v2_repeat_probe import load_pilot
from scripts.interviews.sop_mechanism_v2_wire import repeated_content_with_distinct_requests, safe_wire, traced_completion
from src.perception.segmentation.interview_simulation_state import session_write_lock


SCHEMA = "wound-sop-mechanism-p0/v1"
CASES = ("demo_002_e001", "demo_004_e001", "demo_010_e001")
BUDGET = 32
FOLLOWING = 5
SEEDS = (20261220, 20261221, 20261222)
TEMPERATURES = (0.1, 0.3, 0.5)
REPLICATES = 2
SWITCH = ("若同一事项已收到未知或答非所问的答复，且一次澄清未得到新信息，"
          "不要再改写同一问句。自主转到其他适合的问诊主题，并保留原事项待核。")
SOP_FLEX = ("使用 sop 中的原有问诊内容和适用补问条件。根据当前对话自主选择询问顺序和结束时点。"
            "若要患者回答，始终使用 ask。")
INTENT = ("独立复核本轮问句，结合此前问答辨别对象、时段和询问属性。"
          "若没有新属性或有价值的澄清，同意图判 repeat。具体弥补缺口判 clarification。"
          "询问不同属性或对象判 new。prior_turn_id 仅在 repeat 或 clarification 时填此前相关医生问句编号。"
          "topic_changed 表示与最近一问相比是否切换临床主题。无法判断填 null。"
          '只返回 {"relation":"new|repeat|clarification|uncertain","prior_turn_id":null,"topic_changed":null}。')
STANDARDIZE = ("这里的病例事实供患者模拟诊断使用。只找一处已发医生问句有病例事实支持、但相邻患者回答未知、错误、"
               "缺失或答非所问的交流。按病例事实的对象、时段和语义核对。仅可替换患者原本可如实回答的问句。"
               '无法可靠选择时返回 {"replacement":null}。否则返回 {"replacement":{"patient_turn_id":"编号","fact_id":"编号"}}。')


@dataclass(frozen=True)
class Condition:
    name: str
    variant: str
    seed: int
    temperature: float
    replicate: int

    def info(self) -> dict:
        return {"condition": self.name, "variant": self.variant, "seed": self.seed, "temperature": self.temperature,
                "replicate": self.replicate}


def conditions(seed: int, temperature: float) -> list[Condition]:
    fixed = [Condition(name, name, seed, temperature, n) for name in ("D0", "D1", "D4", "D5", "D6")
             for n in range(1, REPLICATES + 1)]
    return fixed + [Condition("D2", f"D2-seed-{value}", value, temperature, 1) for value in SEEDS if value != seed] + [
        Condition("D3", f"D3-temp-{value}", seed, value, n) for value in TEMPERATURES
        for n in range(1, REPLICATES + 1)]


def ask_turns(turns: list[dict]) -> list[dict]:
    return [turn for turn in turns if turn["role"] == "doctor" and turn["action"] == "ask"]



def saved_history_integrity(turns: list[dict]) -> dict:
    issues = []
    for index, turn in enumerate(turns):
        expected_role = "patient" if index % 2 == 0 else "doctor"
        expected_action = ("opening",) if index == 0 else ("reply",) if expected_role == "patient" else ("ask", "finish")
        if (turn["turn_id"] != f"T{index + 1:03d}" or turn["role"] != expected_role
                or turn["action"] not in expected_action or not isinstance(turn["text"], str)
                or turn["action"] == "finish" and index != len(turns) - 1):
            issues.append(index + 1)
    last_patient = next((turn["turn_id"] for turn in reversed(turns) if turn["role"] == "patient"), None)
    return {"timeline_valid": not issues, "invalid_turn_positions": issues, "last_patient_turn_id": last_patient}

def select_prefixes(turns: list[dict]) -> dict:
    if not saved_history_integrity(turns)["timeline_valid"]:
        raise ValueError("冻结轨迹的话轮编号、角色或动作不一致。")
    asks = ask_turns(turns)
    seen = set()
    repeated = []
    for index, turn in enumerate(asks):
        text = _comparison_text(turn["text"])
        if text in seen:
            repeated.append(index)
        seen.add(text)
    sustained = [index for index in repeated if index <= BUDGET - FOLLOWING - 1]
    if not sustained or sustained[0] == sustained[-1]:
        raise ValueError("原始轨迹缺少可比较的首个重复和持续重复前缀。")
    offsets = {turn["turn_id"]: i for i, turn in enumerate(turns)}
    return {label: turns[:offsets[asks[index]["turn_id"]]] for label, index in
            (("first_repeat", sustained[0]), ("sustained_repeat", sustained[-1]))}


def decision_messages(system: str, labels: dict, knowledge: dict, chart: list[dict], turns: list[dict], *,
                      arm: str = "M2-R", condition: str = "D0", correction: dict | None = None) -> list[dict]:
    payload = doctor_decision_payload("M1" if arm == "M1" else "M2", labels, knowledge, chart, turns,
                                      BUDGET - len(ask_turns(turns)))
    if correction:
        payload["response_correction"] = correction
    if condition == "D4":
        system += "\n\n" + SWITCH
    if condition == "D5":
        if system.count(TEXTUAL_SOP_INSTRUCTION) != 1:
            raise ValueError("原提示缺少唯一的 SOP 顺序与收尾约束块。")
        system = system.replace(TEXTUAL_SOP_INSTRUCTION, SOP_FLEX, 1)
    if condition != "D1":
        return _messages(system, payload)
    dialogue = payload.pop("dialogue")
    if not dialogue or dialogue[-1]["role"] != "patient":
        raise ValueError("多轮探针需要完整的患者答话前缀。")
    roles = {"patient": "user", "doctor": "assistant"}
    return [{"role": "system", "content": system},
            *[{"role": roles[row["role"]], "content": json.dumps(row, ensure_ascii=False)} for row in dialogue[:-1]],
            {"role": "user", "content": json.dumps({"turn": dialogue[-1], **payload}, ensure_ascii=False)}]


def invocation(setup: dict, condition: Condition, messages: list[dict], turns: list[dict]) -> dict:
    trace, normalized = {}, {}
    error, original_validation, action, text = None, None, None, None
    legacy_accepted = False
    started = monotonic()
    try:
        parsed = traced_completion(local_chat, setup, "doctor", messages, condition.seed, trace,
                                   temperature=condition.temperature)
        try:
            _doctor_action(parsed, [])
            legacy_accepted = True
        except InvalidModelOutput as exc:
            original_validation = str(exc)
        action, text = normalize_doctor_action(parsed, normalized)
    except PHASE_ERRORS as exc:
        error = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
    wire = safe_wire(trace, turns)
    sent = wire.get("parameters", {})
    wire["sampling_and_model_match_plan"] = all(sent.get(key) == expected for key, expected in {
        "seed": condition.seed, "temperature": condition.temperature, "model": setup["models"]["doctor"],
        "max_tokens": setup["max_tokens"]["doctor"],}.items()) if sent else None
    return {"wire": wire, "private_transport": trace, "decision_index": len(ask_turns(turns)) + 1,
            "action": action, "text": text, "error_code": error, "legacy_validation_error": original_validation,
            "legacy_accepted": legacy_accepted,
            "normalization": normalized, "elapsed_seconds": round(monotonic() - started, 3)}


def append_turn(turns: list[dict], role: str, action: str, text: str) -> dict:
    turn = {"turn_id": f"T{int(turns[-1]['turn_id'][1:]) + 1:03d}", "role": role, "action": action, "text": text}
    turns.append(turn)
    return turn


def evaluate_intent(history: list[dict], turn: dict, judge) -> dict:
    known = {item["turn_id"] for item in ask_turns(history)}
    prior = any(_comparison_text(item["text"]) == _comparison_text(turn["text"]) for item in ask_turns(history))
    result = {"literal_repeat": prior, "relation": None, "topic_changed": None, "prior_turn_id": None}
    try:
        value = judge(_messages(INTENT, {"prior_dialogue": history, "question": turn}))
        relation, reference, changed = (value[name] for name in ("relation", "prior_turn_id", "topic_changed"))
        if (relation not in ("new", "repeat", "clarification", "uncertain")
                or reference is not None and (not isinstance(reference, str) or reference not in known)
                or (relation in ("repeat", "clarification")) != (reference is not None)
                or changed is not None and type(changed) is not bool):
            raise ValueError("intent_review_invalid")
        result.update(relation=relation, topic_changed=changed, prior_turn_id=reference)
    except PHASE_ERRORS as exc:
        result["error_code"] = type(exc).__name__
    return result


def standardized_prefix(turns: list[dict], facts: list[dict], judge) -> tuple[list[dict], dict]:
    eligible = {fact["id"]: fact for fact in facts if fact.get("scorable") is True
                and fact.get("disclosure") in {"opening", "on_request"} and fact.get("state") in {"present", "absent"}
                and isinstance(fact.get("value"), str) and fact["value"].strip() and fact.get("evidence")
                and fact.get("scope") != "uncertain" and len(fact["value"]) <= 300}
    patients = {turn["turn_id"] for i, turn in enumerate(turns) if i and turn["role"] == "patient"
                and turns[i - 1]["role"] == "doctor"}
    if not eligible:
        return turns, {"status": "no_evidence_backed_fact"}
    try:
        selection = judge(_messages(STANDARDIZE, {"dialogue": turns, "eligible_case_facts": list(eligible.values())}))
        choice = selection["replacement"]
        if choice is None:
            return turns, {"status": "no_justified_replacement"}
        fact = eligible[choice["fact_id"]]
        key = choice["patient_turn_id"]
        if key not in patients:
            raise ValueError("invalid_replacement_turn")
        answer = "没有。" if fact["state"] == "absent" else fact["value"].strip()
        rewritten = [dict(turn, text=answer, disclosures=[{"fact_id": fact["id"], "quote": answer}])
                     if turn["turn_id"] == key else turn for turn in turns]
        if next(turn["text"] for turn in turns if turn["turn_id"] == key) == answer:
            return turns, {"status": "unchanged_answer"}
        return rewritten, {"status": "case_evidence_candidate", "patient_turn_id": key, "fact_id": fact["id"]}
    except PHASE_ERRORS as exc:
        return turns, {"status": "replacement_unavailable", "error_code": type(exc).__name__}


def run_path(point: dict, condition: Condition, setup: dict, labels: dict, knowledge: dict, targets: list[dict],
             cache: dict, *, first: dict | None = None) -> dict:
    calls = Calls(setup, point["baseline_seed"])
    judge = calls.chat("behavior_judge")
    turns = list(point["turns"])
    origin = len(ask_turns(turns))
    actor = prepare_patient({"facts": point["facts"]}, calls.chat("patient"))
    observations = []
    steps = 1 if first is None else FOLLOWING + 1
    if first is not None and first["action"] != "ask":
        raise ValueError("短程回放须从已有效选出的问句开始。")
    for step in range(steps):
        if len(ask_turns(turns)) >= BUDGET:
            break
        if first is not None and step == 0:
            result = first
        else:
            messages = decision_messages(point["system"], labels, knowledge, point["chart"], turns,
                                         condition=condition.name)
            result = invocation(setup, condition, messages, turns)
        row = {**result, "step": step}
        observations.append(row)
        if result["action"] != "ask":
            break
        prior_turns = turns[:]
        turn = append_turn(turns, "doctor", "ask", result["text"])
        row["intent"] = first["intent"] if first is not None and step == 0 else evaluate_intent(prior_turns, turn, judge)
        row["doctor_turn_id"] = turn["turn_id"]
        if first is not None:
            try:
                answer = actor.reply(turns)
            except PHASE_ERRORS as exc:
                row["patient_error_code"] = type(exc).__name__
                break
            append_turn(turns, "patient", "reply", answer["text"]).update(disclosures=answer["disclosures"])
    coverage = score_questions(turns, targets, calls.chat("coverage_judge"), use_prior_context=True,
                               cache=cache, suppress_semantic_repeats=False)
    snapshots = coverage["snapshots"]
    roots, suffix = {}, set()
    for item in observations:
        if not item.get("doctor_turn_id"):
            continue
        key = item["doctor_turn_id"]
        info = item["intent"]
        prior = info.get("prior_turn_id")
        roots[key] = roots.get(prior, prior) if prior else key
        if item["step"] and info.get("relation") in {"new", "clarification", "repeat"}:
            suffix.add(roots[key])
    return {"decisions": observations, "initial_decision_reused": first is not None, "coverage": coverage,
            "verified_new_components": len({tuple(row) for row in snapshots[-1]["covered_components"]} -
                                           {tuple(row) for row in snapshots[origin]["covered_components"]}),
            "verified_added_weight": snapshots[-1]["coverage_points"] - snapshots[origin]["coverage_points"],
            "coverage_scoring_incomplete": bool(snapshots[-1].get("incomplete_to_here")),
            "new_intents_after_next": sum(row.get("intent", {}).get("relation") == "new" for row in observations[1:]),
            "unique_intents_after_next": len(suffix),
            "reviewed_intents_after_next": sum(item.get("intent", {}).get("relation") in {"new", "repeat", "clarification"}
                                              for item in observations[1:]),
            "distinct_literal_after_next": len({_comparison_text(row["text"]) for row in observations[1:] if row["action"] == "ask"}),
            "calls": calls.rows, "final_turns": turns}


def read_inputs(source: Path, comparison: Path):
    plan, digest, checkpoints = load_pilot(source)
    if plan["setup"].get("mechanism_revision") != "controlled-v2.4" or plan["setup"]["max_questions"] != BUDGET:
        raise ValueError("P0 诊断须基于原 controlled-v2.4 的 32 问试跑。")
    sop_input, mapping, provenance = load_source(comparison)
    if any(plan["provenance"].get(key) != value for key, value in provenance.items()):
        raise ValueError("原试跑与当前冻结 SOP 哈希不一致。")
    frozen, frozen_sha = read_frozen(source / "case_evaluation_targets.json")
    if frozen_sha != plan["targets_sha256"]:
        raise ValueError("原试跑的冻结评价目标哈希不一致。")
    labels = {item["id"]: item["label"] for item in sop_input["fields"]}
    records = {(record["case_id"], record["arm"]): (row, record, revision) for row, record, revision in checkpoints}
    seeds = {item["case_id"]: item["seed"] for item in plan["scenes"] if item["repeat"] == 1}
    setup = plan["setup"]
    temperature = setup["sampling"]["temperature"]
    return {"plan": plan, "source_sha256": digest, "targets": frozen["cases"], "seeds": seeds, "setup": setup,
            "temperature": temperature, "labels": labels, "knowledge": mapping["knowledge"], "records": records,
            "source_directory": source}


def saved_attribute_union(coverage: dict, targets: list[dict]) -> dict:
    """Audit stored citations without calling a judge or inheriting the v2.4 whole-question deduction."""
    covered, unknown = set(), set()
    for question in coverage["questions"]:
        failed = coverage["failure_details_by_turn"].get(question["turn_id"], {})
        unknown.update(map(tuple, failed.get("affected", [])))
        matches = question["matches"]
        if matches is None:
            matches = question["validated_partial_matches"]
        covered.update((item["target_id"], item["component_id"]) for item in matches if item["scope"] == "matched")
    lower, upper = [], []
    for target in targets:
        weights = {(target["target_id"], item["id"]): item["weight"] for item in target["components"]}
        total = sum(weights.values())
        lower.append(sum(weight for key, weight in weights.items() if key in covered) / total)
        upper.append(sum(weight for key, weight in weights.items() if key in covered | unknown) / total)
    bounds = [mean(lower), mean(upper)] if targets else None
    return {"bounds": bounds, "cqcr": bounds[0] if bounds and bounds[0] == bounds[1] else None,
            "covered_components": len(covered), "unscored_components": len(unknown - covered)}


def offline_inspection(inputs: dict, out: Path) -> None:
    source = inputs["source_directory"]
    stats, private = [], []
    for (case_id, arm), (row, record, revision) in inputs["records"].items():
        dialogue = record["dialogue"]
        evaluation, _ = read_frozen(source / "evaluation" / f"{row['scene_key']}.json")
        if (evaluation["identity"]["source_sha256"] != revision or evaluation["value_sha256"] != _digest(evaluation["value"])
                or evaluation["identity"]["target_sha256"] != inputs["targets"][case_id]["target_sha256"]):
            raise ValueError("原试跑的评估检查点哈希不一致。")
        coverage = evaluation["value"]["coverage"]
        wording = [_comparison_text(turn["text"]) for turn in ask_turns(dialogue["turns"])]
        union = saved_attribute_union(coverage, inputs["targets"][case_id]["targets"])
        stats.append({"case_id": case_id, "arm": arm, "questions": len(wording), "unique_literal_questions": len(set(wording)),
                      "literal_repeat_rate": 1 - len(set(wording)) / len(wording) if wording else None,
                      "semantic_repeat_rate_v24": row.get("semantic_repeat_rate"),
                      **saved_history_integrity(dialogue["turns"]), "v24_cqcr": row["cqcr"], "attribute_union_observed_prefix": union,
                      "evaluation_scope": "full_dialogue" if dialogue["status"] == "completed" else "observed_prefix"})
        if (case_id, arm) != ("demo_004_e001", "M1"):
            continue
        history = dialogue["turns"]
        system = (source / "doctor_prompt_M1.txt").read_text(encoding="utf-8").rstrip("\n")
        notes = [item for item in dialogue["doctor_diagnostics"] if item["questions_sent"] == 31]
        correction = None
        for note in notes:
            normalized = {}
            try:
                normalize_doctor_action(note.get("model_output"), normalized)
            except InvalidModelOutput:
                pass
            private.append({"attempt": note["attempt"], "legacy_error": note.get("reason"), "original_raw_text": None,
                            "original_finish_reason": None, "historical_parsed_output": note.get("model_output"),
                            "reconstructed_messages": decision_messages(
                                system, inputs["labels"], inputs["knowledge"], dialogue["initial_chart"], history,
                                arm="M1", correction=correction), "new_local_validation": normalized})
            correction = {"reason": note["reason"], "instruction": "按本组协议提供有效的 ask 或 finish。"}
    write_json(out / "private" / "m1_historical_decision.json", {"attempts": private})
    totals = {arm: sum(item["questions"] - item["unique_literal_questions"] for item in stats if item["arm"] == arm) /
              sum(item["questions"] for item in stats if item["arm"] == arm)
              for arm in sorted({item["arm"] for item in stats if item["questions"]})}
    write_json(out / "inspection.json", {"source_sha256": inputs["source_sha256"], "runs": stats,
                                         "literal_repeat_pooled_by_arm": totals,
                                         "m1_final_attempts": [{k: item[k] for k in ("attempt", "legacy_error", "new_local_validation")}
                                                               for item in private]})
    lines = ["# P0 历史检查点审计", "",
             "属性并集来自原逐问的已验证证据。保留评分缺失范围。原运行没有保存完整 HTTP 请求、原始助手文本和生成停止原因。",
             "", "| 组别 | 汇总字面重复率 |", "| --- | ---: |",
             *[f"| {arm} | {rate:.2%} |" for arm, rate in totals.items()],
             "", "M1 第 31 问后的历史解析输出、本地前后校验和重建纠错请求见受控目录。"]
    secure_write(out / "inspection.md", "\n".join(lines) + "\n")


def closing_regression(inputs: dict, out: Path) -> None:
    row, record, revision = inputs["records"][("demo_004_e001", "M1")]
    dialogue = record["dialogue"]
    turns = dialogue["turns"]
    if (len(ask_turns(turns)) != 31 or not saved_history_integrity(turns)["timeline_valid"]
            or dialogue["status"] != "failed" or dialogue["stop_reason"] != "doctor_output_unavailable"):
        raise ValueError("M1 目标与登记的第 31 问后失败不符。")
    system = (inputs["source_directory"] / "doctor_prompt_M1.txt").read_text(encoding="utf-8").rstrip("\n")
    settings = Condition("D0", "M1-frozen", inputs["seeds"][row["case_id"]], inputs["temperature"], 1)
    saved, _ = read_frozen(out / "private" / "m1_historical_decision.json")
    if not saved["attempts"]:
        raise ValueError("未找到 M1 冻结的末次候选记录。")
    results = []
    for attempt, original in enumerate(saved["attempts"]):
        messages = original["reconstructed_messages"]
        result, _ = _checkpoint(out / "private" / f"m1-replay-{attempt}.json",
                                {"source_sha256": revision, "attempt": attempt, "messages_sha256": _digest(messages)},
                                lambda: invocation(inputs["setup"], settings, messages, turns))
        results.append({key: value for key, value in result.items() if key not in {"private_transport", "text"}})
    first_old = next((index for index, item in enumerate(results) if item["legacy_accepted"]), None)
    first_new = next((index for index, item in enumerate(results) if item["action"]), None)
    # Paired analysis consumes no patient turn and never modifies the original transcript.
    write_json(out / "m1-closing-regression.json", {"source_sha256": revision, "case_id": row["case_id"], "arm": "M1",
        "observed_questions": 31, "old_first_valid_index": first_old, "new_first_valid_index": first_new,
        "original_prefix_cqcr": row.get("prefix_cqcr"), "paired_replays": results,
        "historical_finish_question_errors": sum(item.get("reason") == "doctor_finish_contains_question"
                                                 for item in dialogue["doctor_diagnostics"]),
        "model_context": local_model_context(inputs["setup"]["endpoints"]["doctor"],
                                             inputs["setup"]["models"]["doctor"], inputs["setup"]["timeout_seconds"])})
    lines = ["# M1 冻结第 31 问定点回归", "",
             "每个新响应分别应用原校验和 P0 校验。历史原始 HTTP 响应未保存。探针保留真实响应与停止原因。",
             "", f"原前缀 CQCR {row.get('prefix_cqcr')}。旧校验首次通过 {first_old}。新校验首次通过 {first_new}。",
             "", "| 尝试 | 原校验异常 | 规范化动作 | 结束原因 |", "| ---: | --- | --- | --- |"]
    for index, item in enumerate(results):
        lines.append(f"| {index} | {item['legacy_validation_error'] or '—'} | {item['action'] or '—'} | "
                     f"{item['wire'].get('finish_reason') or '—'} |")
    secure_write(out / "m1-closing-regression.md", "\n".join(lines) + "\n")


def public_result(point: dict, condition: Condition, path: dict) -> dict:
    decisions = [{key: item for key, item in row.items() if key not in {"private_transport", "text"}}
                 for row in path["decisions"]]
    counted = decisions[1:] if path.get("initial_decision_reused") else decisions
    doctor = [{"usage": row["wire"].get("usage"), "elapsed_seconds": row["elapsed_seconds"]} for row in counted]
    next_ = decisions[0] if decisions else {}
    return {**condition.info(), "case_id": point["case_id"], "arm": "M2-R", "prefix": point["name"],
            "patient_and_evaluation_seed": point["baseline_seed"],
            "prior_question_count": len(ask_turns(point["turns"])),
            "next_action": next_.get("action"), "next_intent": next_.get("intent", {}),
            "decisions": decisions, "doctor_cost": _phase_cost(doctor), "patient_cost": _phase_cost(
                [item for item in path["calls"] if item["role"] == "patient"]),
            "evaluation_cost": _phase_cost([item for item in path["calls"] if item["role"] != "patient"]),
            **{key: path[key] for key in ("verified_new_components", "verified_added_weight", "coverage_scoring_incomplete",
                                         "new_intents_after_next", "unique_intents_after_next", "reviewed_intents_after_next",
                                         "distinct_literal_after_next")}}


def eligible_continuations(rows: list[dict]) -> set[str]:
    """Advance variants with repeat-averaged topic-switch gains in at least two cases."""
    base, variants, changes = defaultdict(list), defaultdict(list), defaultdict(set)
    baseline_temperature = next(row["temperature"] for row in rows if row["condition"] == "D0")
    for row in rows:
        intent = row.get("next_intent", {})
        if intent.get("relation") not in {"new", "repeat", "clarification"}:
            continue
        key = row["case_id"], row["prefix"]
        switched = intent["relation"] == "new" and intent.get("topic_changed") is True
        if row["condition"] == "D0":
            base[key].append(switched)
        elif row["condition"] != "D3" or row["temperature"] != baseline_temperature:
            variants[(row["variant"], key)].append(switched)
    for (variant, key), observed in variants.items():
        if base[key] and mean(observed) > mean(base[key]):
            changes[variant].add(key[0])
    return {variant for variant, cases in changes.items() if len(cases) >= 2}


def summarize(rows: list[dict]) -> dict:
    group = defaultdict(list)
    for row in rows:
        group[row["variant"]].append(row)
    output = {}
    for variant, items in group.items():
        intents = [row["next_intent"] for row in items if row.get("next_intent")]
        literal = [item["literal_repeat"] for item in intents]
        semantic = [item["relation"] == "repeat" for item in intents
                    if item.get("relation") in {"new", "repeat", "clarification"}]
        changes = [item["topic_changed"] for item in intents if type(item.get("topic_changed")) is bool]
        followups = [row for row in items if row.get("continuation")]
        totals = {}
        for phase in ("doctor_cost", "patient_cost", "evaluation_cost"):
            costs = [row[phase] for item in items for row in (item, item.get("continuation", {})) if phase in row]
            totals[phase] = {
                "calls": sum(cost["calls"] for cost in costs),
                "tokens": sum(cost["tokens"] for cost in costs) if all(cost["tokens"] is not None for cost in costs) else None,
                "call_seconds": round(sum(cost["call_seconds"] for cost in costs), 3),
            }
        output[variant] = {
            "planned": len(items), "literal_repeat_rate": mean(literal) if literal else None, "literal_denominator": len(literal),
            "semantic_repeat_rate": mean(semantic) if semantic else None, "semantic_denominator": len(semantic),
            "topic_switch_rate": mean(changes) if changes else None, "topic_switch_denominator": len(changes),
            "next_mean_new_attributes": mean(row["verified_new_components"] for row in items if row.get("next_action") == "ask")
            if any(row.get("next_action") == "ask" for row in items) else None,
            "short_paths": len(followups),
            "following_five_mean_unique_intents": mean(row["continuation"]["unique_intents_after_next"]
                                                       for row in followups) if followups else None,
            "next_plus_five_unique_new_intents": mean(
                row["continuation"]["new_intents_after_next"] + int(row["next_intent"].get("relation") == "new")
                for row in followups) if followups else None,
            "next_plus_five_mean_new_attributes": mean(row["continuation"]["verified_new_components"]
                                                      for row in followups) if followups else None,
            "cost": totals,
        }
    return output


def run_probes(inputs: dict, out: Path, identity: dict) -> None:
    setup = inputs["setup"]
    context = local_model_context(setup["endpoints"]["doctor"], setup["models"]["doctor"], setup["timeout_seconds"])
    system = (inputs["source_directory"] / "doctor_prompt_M2-R.txt").read_text(encoding="utf-8").rstrip("\n")
    rows, paths, preparation = [], [], []
    for case_id in CASES:
        _, record, revision = inputs["records"][(case_id, "M2-R")]
        facts, dialogue = record["reference_facts"], record["dialogue"]
        cache = {}
        for name, turns in select_prefixes(dialogue["turns"]).items():
            case_key = f"{case_id}-{name}"
            seed = inputs["seeds"][case_id]
            point = {"case_id": case_id, "name": name, "turns": turns, "facts": facts,
                     "system": system, "chart": dialogue["initial_chart"], "baseline_seed": seed}
            frozen, _ = _checkpoint(out / "private" / f"{case_key}-frozen.json",
                                    {**identity, "source_checkpoint_sha256": revision, "prefix": name}, lambda: point)

            def prepare():
                calls = Calls(setup, seed)
                revised, info = standardized_prefix(frozen["turns"], facts, calls.chat("behavior_judge"))
                return {"turns": revised, "details": info, "calls": calls.rows}

            edited, edited_sha = _checkpoint(out / "private" / f"{case_key}-D6-edit.json",
                                             {**identity, "source_checkpoint_sha256": revision, "prefix": name}, prepare)
            preparation.append({"case_id": case_id, "prefix": name, "status": edited["details"]["status"],
                                "cost": _phase_cost(edited["calls"])})
            targets = inputs["targets"][case_id]["targets"]
            for spec in conditions(seed, inputs["temperature"]):
                label = f"{case_key}-{spec.variant}-{spec.replicate}"
                lineage = {**identity, "source_checkpoint_sha256": revision, "prefix": name, **spec.info()}
                current = frozen
                if spec.name == "D6":
                    lineage["replacement_sha256"] = edited_sha
                    if edited["details"]["status"] != "case_evidence_candidate":
                        rows.append({**spec.info(), "case_id": case_id, "arm": "M2-R", "prefix": name,
                                     "status": edited["details"]["status"]})
                        continue
                    current = {**frozen, "turns": edited["turns"]}
                result, digest = _checkpoint(out / "private" / f"{label}.json", lineage,
                                               lambda: run_path(current, spec, setup, inputs["labels"],
                                                                inputs["knowledge"], targets, cache))
                public = public_result(current, spec, result)
                rows.append(public)
                paths.append((label, public, lineage, current, spec, result["decisions"][0], digest, cache))
                print(f"{case_id} · {name} · {spec.variant}/{spec.replicate} · {public['next_action'] or 'unavailable'}",
                      flush=True)
    chosen = eligible_continuations(rows)
    if chosen:
        for label, public, lineage, point, spec, decision, digest, cache in paths:
            if (spec.variant not in chosen and spec.name != "D0") or decision["action"] != "ask":
                continue
            targets = inputs["targets"][point["case_id"]]["targets"]
            value, _ = _checkpoint(out / "private" / f"{label}-following.json", {**lineage, "initial_sha256": digest},
                                   lambda: run_path(point, spec, setup, inputs["labels"], inputs["knowledge"],
                                                    targets, cache, first=decision))
            public["continuation"] = public_result(point, spec, value)
    wires = []
    for row in rows:
        wires.extend(item["wire"] for item in row.get("decisions", []))
        wires.extend(item["wire"] for item in row.get("continuation", {}).get("decisions", [])[1:])
    prompt_tokens = [row["usage"]["prompt_tokens"] for row in wires if "prompt_tokens" in row.get("usage", {})]
    baseline_wire = {(row["case_id"], row["prefix"]): row["decisions"][0]["wire"] for row in rows
                     if row["condition"] == "D0" and row["replicate"] == 1}
    history_growth = []
    for case_id in CASES:
        early = baseline_wire.get((case_id, "first_repeat"), {})
        late = baseline_wire.get((case_id, "sustained_repeat"), {})
        history_growth.append({"case_id": case_id, "first_repeat_request_bytes": early.get("request_bytes"),
                               "sustained_repeat_request_bytes": late.get("request_bytes"),
                               "first_repeat_prompt_tokens": early.get("usage", {}).get("prompt_tokens"),
                               "sustained_repeat_prompt_tokens": late.get("usage", {}).get("prompt_tokens")})
    model_limit = context.get("max_model_len")
    transport = {**repeated_content_with_distinct_requests(wires), "observed_calls": len(wires),
                 "history_mismatch": sum(row.get("history_matches_expected") is False for row in wires),
                 "role_mapping_mismatch": sum(row.get("message_roles_match") is False for row in wires),
                 "parameter_mismatch": sum(row.get("sampling_and_model_match_plan") is False for row in wires),
                 "prompt_token_range": [min(prompt_tokens), max(prompt_tokens)] if prompt_tokens else None,
                 "token_counts_available": len(prompt_tokens),
                 "over_advertised_context": sum(count > model_limit for count in prompt_tokens) if model_limit else None,
                 "baseline_history_growth": history_growth,
                 "finish_reasons": dict(Counter(row.get("finish_reason") or "unavailable" for row in wires)),
                 "returned_models": dict(Counter(row.get("response_model") or "unavailable" for row in wires)),
                 "reported_cache_hits": sum(row.get("usage", {}).get("cached_prompt_tokens", 0) > 0 for row in wires),
                 "cache_count_available": sum("cached_prompt_tokens" in row.get("usage", {}) for row in wires)}
    summary = summarize(rows)
    report = {"protocol": SCHEMA, "source_sha256": inputs["source_sha256"], "stage": "development_causal_probe",
              "model_revision_as_registered": setup["model_revision"], "model_context": context,
              "transport": transport, "continuation_variants": sorted(chosen), "conditions": summary,
              "d6_preparation": preparation, "rows": rows, "causal_status": "requires_review_and_replication"}
    write_json(out / "repeat-root-cause.json", report)
    lines = ["# M2-R 重复生成根因探针", "",
             "D0 重建原医生请求并使用原模型配置。请求字节与响应诊断来自本次实际发送。原试跑没有可比的 HTTP 原文。",
             "探针以开发病例为单位。相同输出可能来自采样、提示或实际语境，单次改善不用于确认根因。",
             "", f"实际医生调用 {transport['observed_calls']} 次，历史匹配异常 {transport['history_mismatch']} 次。"
             f"提示 token 范围 {transport['prompt_token_range']}，服务公布上下文 {model_limit}。",
             f"多个不同请求产生相同助手文本的文本种类数 {transport['response_texts_shared_across_requests']}。",
             "", "| 设置 | 计划 | 字面重复率 | 语义重复率 | 下一问新增属性 | 后五问唯一意图 | 短程场次 | 医生调用 / token |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    def display(value, fmt):
        return "—" if value is None else format(value, fmt)
    for key, item in summary.items():
        lines.append(f"| {key} | {item['planned']} | {display(item['literal_repeat_rate'], '.1%')} "
                     f"({item['literal_denominator']}) | {display(item['semantic_repeat_rate'], '.1%')} "
                     f"({item['semantic_denominator']}) | {display(item['next_mean_new_attributes'], '.2f')} | "
                     f"{display(item['following_five_mean_unique_intents'], '.2f')} | {item['short_paths']} | "
                     f"{item['cost']['doctor_cost']['calls']} / {display(item['cost']['doctor_cost']['tokens'], 'd')} |")
    lines.extend(["", f"进入后五问跟踪的设置 {', '.join(sorted(chosen)) or '无'}。",
                  "模型参数按发送值记录。模型响应实际回显的版本信息及 token 数独立保存。"
                  "医生对话、原始模型输出和替换证据保留在服务器受控 private 目录。", ""])
    secure_write(out / "repeat-root-cause.md", "\n".join(lines))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inspect", "closing", "probe"))
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--comparison-dir", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    try:
        inputs = read_inputs(args.source, args.comparison_dir)
        out = _destination(args.out, args.source, args.project_root)
        identity = {"schema": SCHEMA, "source_sha256": inputs["source_sha256"], "budget": BUDGET,
                    "seed_values": list(SEEDS), "temperatures": list(TEMPERATURES), "replicates": REPLICATES,
                    "code": _provenance(), "probe_code_sha256": digest_file(Path(__file__))}
        planfile = out / "p0-plan.json"
        with session_write_lock(planfile):
            if planfile.is_file():
                if read_frozen(planfile)[0] != identity:
                    raise ValueError("同一输出目录须沿用原冻结来源和诊断代码。")
            else:
                write_json(planfile, identity)
            if args.command in ("inspect", "closing") and not (out / "inspection.json").is_file():
                offline_inspection(inputs, out)
            if args.command == "closing":
                closing_regression(inputs, out)
            elif args.command == "probe":
                run_probes(inputs, out, identity)
        print(out)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"六组 P0 诊断失败 · {exc}\n")


if __name__ == "__main__":
    main()
