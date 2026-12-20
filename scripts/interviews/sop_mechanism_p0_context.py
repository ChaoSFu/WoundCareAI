#!/usr/bin/env python3
"""Separate frozen SOP exposure from repeated exchanges in existing P0 histories."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import digest_file, local_chat, secure_write, write_json
from scripts.interviews.sop_core_dialogue import TEXTUAL_SOP_INSTRUCTION
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest
from scripts.interviews.sop_dialogue_runtime import _messages
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_p0 import CASES, append_turn, evaluate_intent, saved_history_integrity
from scripts.interviews.sop_mechanism_p0_transport import load_transport, replay_body, run_request
from scripts.interviews.sop_mechanism_v2 import _checkpoint, _destination
from scripts.interviews.sop_mechanism_v2_wire import wire_dialogue
from src.perception.segmentation.interview_simulation_state import session_write_lock


SCHEMA = "wound-sop-p0-context-factorial/v1"
PREFIXES = ("first_repeat", "sustained_repeat")
CONDITIONS = (("sop_full", True, False), ("no_sop_full", False, False),
              ("sop_compact", True, True), ("no_sop_compact", False, True))


def compact_dialogue(dialogue: list[dict]) -> list[dict]:
    """Keep the opening, first occurrence of each exact exchange and the most recent exchange."""
    pairs = list(zip(dialogue[1::2], dialogue[2::2], strict=True))
    turns = dialogue[:1]
    seen = set()
    for index, (question, answer) in enumerate(pairs):
        key = question["text"], answer["text"]
        if key not in seen or index == len(pairs) - 1:
            turns.extend((question, answer))
            seen.add(key)
    return turns


def variant_body(original: dict, *, sop: bool, compact: bool) -> dict:
    system = original["messages"][0]["content"]
    payload = json.loads(original["messages"][1]["content"])
    if len(original["messages"]) != 2 or "sop" not in payload or "fields" not in payload:
        raise ValueError("需要保存的原版 M2-R 消息和冻结 SOP。")
    if sop and not compact:
        return original
    if compact:
        payload["dialogue"] = compact_dialogue(payload["dialogue"])
    if not sop:
        block = "\n\n" + TEXTUAL_SOP_INSTRUCTION
        if system.count(block) != 1:
            raise ValueError("未找到可单独移除的原 SOP 提示块。")
        system = system.replace(block, "", 1)
        del payload["sop"]
    return {**original, "messages": _messages(system, payload)}


def full_history(body: dict) -> list[dict]:
    turns = [dict(turn, action="opening" if index == 0 else "ask" if turn["role"] == "doctor" else "reply")
             for index, turn in enumerate(wire_dialogue(body["messages"]))]
    if (len(turns) < 3 or turns[-1]["role"] != "patient" or not saved_history_integrity(turns)["timeline_valid"]):
        raise ValueError("冻结前缀缺少连贯的医生问句及患者回答。")
    return turns


def review_intent(endpoint: str, original: dict, history: list[dict], text: str) -> dict:
    turns = history[:]
    turn = append_turn(turns, "doctor", "ask", text)

    receipt = {}

    def judge(messages):
        return local_chat(endpoint, original["model"], messages, 240, 900, seed=original["seed"],
                          request_observer=receipt.update)

    started = monotonic()
    decision = evaluate_intent(history, turn, judge)
    return {**decision, "wire": receipt, "elapsed_seconds": round(monotonic() - started, 3)}


def counts(rows: list[dict]) -> dict:
    outcomes = Counter(row["outcome"] for row in rows if row["outcome"] != "no_redundant_exchange")
    intents = Counter((row.get("intent") or {}).get("relation") for row in rows
                      if row["outcome"] in {"literal_repeat", "different_wording"})
    return {"calls_attempted": sum(outcomes.values()), "skipped_no_redundancy": len(rows) - sum(outcomes.values()),
            "outcomes": dict(outcomes), "new_intent": intents["new"],
            "semantic_repeat": intents["repeat"], "clarification": intents["clarification"],
            "topic_changed": sum((row.get("intent") or {}).get("topic_changed") is True for row in rows),
            "intent_unresolved": intents[None] + intents["uncertain"]}


def paired_counts(rows: list[dict]) -> list[dict]:
    cells = {(row["case_id"], row["prefix"], row["condition"], row["replicate"]): row for row in rows}
    comparisons = (
        ("remove_sop_at_full", "sop_full", "no_sop_full"),
        ("remove_sop_at_compact", "sop_compact", "no_sop_compact"),
        ("compact_with_sop", "sop_full", "sop_compact"),
        ("compact_without_sop", "no_sop_full", "no_sop_compact"),
    )
    results = []
    for prefix in PREFIXES:
        for name, left, right in comparisons:
            if prefix == "first_repeat" and "compact" in name:
                continue
            eligible, gains, losses, stable, unknown = set(), 0, 0, 0, 0
            for case in CASES:
                for attempt in (1, 2):
                    a = cells[(case, prefix, left, attempt)]
                    b = cells[(case, prefix, right, attempt)]
                    if b["outcome"] == "no_redundant_exchange" or a["outcome"] == "no_redundant_exchange":
                        continue
                    eligible.add(case)
                    relations = ["ended" if item["outcome"] == "legal_finish" else (item.get("intent") or {}).get("relation")
                                 for item in (a, b)]
                    if any(relation not in {"new", "repeat", "clarification", "ended"} for relation in relations):
                        unknown += 1
                    elif relations[0] != "new" and relations[1] == "new":
                        gains += 1
                    elif relations[0] == "new" and relations[1] != "new":
                        losses += 1
                    else:
                        stable += 1
            results.append({"prefix": prefix, "contrast": name, "eligible_cases": len(eligible),
                            "gains": gains, "losses": losses, "stable": stable, "unresolved": unknown})
    return results


def diagnose(source: Path, out: Path, endpoint: str) -> dict:
    prior, prior_hash = read_frozen(source / "repeat-root-cause.json")
    code = (Path(__file__), *(Path(__file__).with_name(name) for name in (
        "sop_mechanism_p0.py", "sop_mechanism_p0_transport.py", "offline_sop_pipeline.py")))
    identity = {"schema": SCHEMA, "prior_p0_sha256": prior_hash, "endpoint": endpoint,
                "code_sha256": {path.name: digest_file(path) for path in code}}
    entries = []
    planfile = out / "context-plan.json"
    with session_write_lock(planfile):
        if planfile.is_file() and read_frozen(planfile)[0] != identity:
            raise ValueError("已有上下文对照目录使用了不同来源或代码。")
        if not planfile.is_file():
            write_json(planfile, identity)
        for case in CASES:
            for prefix in PREFIXES:
                trace, revision = load_transport(source, case, "D0", 1, prior["source_sha256"], prefix=prefix)
                original = replay_body(trace)
                history = full_history(original)
                for attempt in (1, 2):
                    conditions = CONDITIONS if prefix == "sustained_repeat" else CONDITIONS[:2]
                    for name, sop, compact in conditions if attempt == 1 else reversed(conditions):
                        labels = {"case_id": case, "prefix": prefix, "condition": name, "replicate": attempt}
                        body = variant_body(original, sop=sop, compact=compact)
                        removed = (len(history) - len(wire_dialogue(body["messages"]))) // 2
                        if compact and not removed:
                            entries.append({**labels, "removed_exchanges": 0, "outcome": "no_redundant_exchange"})
                            continue
                        saved, _ = _checkpoint(
                            out / "private" / f"{case}-{prefix}-{name}-{attempt}.json",
                            {**identity, **labels, "frozen_request_revision": revision, "removed_exchanges": removed},
                            lambda: run_request(endpoint, body, True),
                        )
                        row = {**labels, "removed_exchanges": removed,
                               **{key: value for key, value in saved.items() if key != "private_transport"}}
                        if saved["outcome"] in {"literal_repeat", "different_wording"}:
                            text = saved["private_transport"]["parsed_output"]["text"]
                            text_hash = _digest({"text": text})
                            judgement, _ = _checkpoint(
                                out / "intent" / f"{case}-{prefix}-{text_hash}.json",
                                {**identity, "frozen_request_revision": revision, "text_sha256": text_hash},
                                lambda: review_intent(endpoint, original, history, text),
                            )
                            row["intent"] = judgement
                        entries.append(row)

        report = {**identity, "runs": entries, "paired_intent": paired_counts(entries)}
        write_json(out / "context-control.json", report)
        lines = [
            "# P0 问诊上下文定点对照", "",
            "三个原病例的冻结前缀。移除 SOP 同时移除其专用提示和结构化数据，保留原通用策略、字段目录和可见病例历史。",
            "压缩历史只移除问句和相邻答话完全相同的中间重复轮次。保留首次、最近一次、全部不同答话与原剩余预算。",
            "独立评审以完整原前缀核对询问意图。结果用于优先排查工程机制。", "",
            "| 前缀 | 设置 | 调用 | 字面重复 | 语义重复 | 新询问意图 | 换题 | 合法结束 | 无效动作 | 意图待核 | 无轮次可压缩 |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
        for prefix in PREFIXES:
            for name, _, compact in CONDITIONS:
                if prefix == "first_repeat" and compact:
                    continue
                summary = counts([row for row in entries if row["prefix"] == prefix and row["condition"] == name])
                outcomes = summary["outcomes"]
                cells = [prefix, name, summary["calls_attempted"], outcomes.get("literal_repeat", 0),
                         summary["semantic_repeat"], summary["new_intent"], summary["topic_changed"],
                         outcomes.get("legal_finish", 0), outcomes.get("unavailable", 0),
                         summary["intent_unresolved"], summary["skipped_no_redundancy"]]
                lines.append("| " + " | ".join(map(str, cells)) + " |")
        lines.extend(["", "| 前缀 | 变化 | 可比较病例 | 新意图增加 | 新意图减少 | 持平 | 待核 |",
                      "| --- | --- | ---: | ---: | ---: | ---: | ---: |"])
        for row in report["paired_intent"]:
            lines.append("| " + " | ".join(str(row[key]) for key in (
                "prefix", "contrast", "eligible_cases", "gains", "losses", "stable", "unresolved")) + " |")
        lines.extend(["", "同一病例的重复调用用于核对稳定性。逐病例判定与发送哈希见 context-control.json。", ""])
        secure_write(out / "context-control.md", "\n".join(lines))
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--p0-source", type=Path, required=True)
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:8001/v1")
    args = parser.parse_args()
    try:
        source = _destination(args.p0_source, None, args.project_root)
        out = _destination(args.out, source, args.project_root)
        diagnose(source, out, args.llm_base_url)
        print(out / "context-control.md")
    except PHASE_ERRORS as exc:
        parser.exit(1, f"P0 上下文对照失败 · {exc}\n")


if __name__ == "__main__":
    main()
