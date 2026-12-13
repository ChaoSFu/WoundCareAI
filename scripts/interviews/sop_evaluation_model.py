#!/usr/bin/env python3
"""Compare the same local interview model with and without a frozen SOP."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from collections.abc import Callable
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import PipelineError, local_chat
from scripts.interviews.sop_evaluation import (
    DEFAULT_CASES, DEFAULT_COMPARISON, load_cases, load_comparison,
    paired_difference, score_case, summarize, write_report,
)
from scripts.interviews.sop_evaluation_runtime import Interview, KINDS


SYSTEM = """
你正在对合成患者进行伤口病史采集。仅采集与确认信息。每轮输出一个 JSON 对象。
询问一个字段用 {"action":"ask","field":"可用字段 ID","kind":"collect|detail|clarify","prompt":"给患者的一句问话"}。
collect 表示初次采集，detail 表示补问明确肯定但缺失的细节，clarify 表示澄清不确定或冲突。
核对过的当前伤口或当前就诊记录可用 {"action":"reuse","field":"可用字段 ID"}。
结束时用 {"action":"close","prompt":"向患者核对并结束本轮采集的一句话"}。
保留患者的未知或拒答，区分本次与其他伤口及过往时段。若提供 SOP，按其中的顺序、分支与结束核对执行。
问句与 field、kind 一致。一个动作只能针对一个字段。
""".strip()


def guidance(draft: dict | None) -> dict | None:
    if draft is None:
        return None
    return {
        "steps": [{key: step[key] for key in ("id", "kind", "prompts", "reuse_confirmed", "when")}
                  for step in draft["steps"]],
        "closing": draft["closing"],
    }


def validate_move(move: dict, fields: dict[str, str]) -> dict:
    if not isinstance(move, dict):
        raise ValueError("模型动作须为 JSON 对象。")
    action = move.get("action")
    keys = {"ask": {"action", "field", "kind", "prompt"}, "reuse": {"action", "field"},
            "close": {"action", "prompt"}}
    if not isinstance(action, str) or action not in keys or set(move) != keys[action]:
        raise ValueError("模型动作或键不符合约定。")
    if action != "close" and (not isinstance(move["field"], str) or move["field"] not in fields):
        raise ValueError("模型动作引用了未知字段。")
    if action == "ask" and (not isinstance(move["kind"], str) or move["kind"] not in KINDS):
        raise ValueError("模型提问类型无效。")
    if action != "reuse" and (not isinstance(move["prompt"], str) or not 0 < len(move["prompt"].strip()) <= 300):
        raise ValueError("模型问句为空或超出长度。")
    return move


def run_model_case(case: dict, source: dict, sop: dict | None, chat: Callable[[list[dict]], dict],
                   max_turns: int) -> dict:
    fields = {item["id"]: item["label"] for item in source["fields"]}
    interview = Interview(case, source["required_fields"])
    instructions = guidance(sop)
    started = monotonic()
    error = None
    for _ in range(max_turns):
        visible_events = [{key: event[key] for key in ("action", "kind", "field", "prompt", "response", "reason")
                           if key in event} for event in interview.events]
        snapshot = {"fields": fields, "visible_dialogue": visible_events}
        if instructions is not None:
            snapshot["sop"] = instructions
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": json.dumps(snapshot, ensure_ascii=False)}]
        try:
            move = validate_move(chat(messages), fields)
        except (PipelineError, ValueError) as exc:
            error = str(exc)
            break
        if move["action"] == "close":
            result = interview.close(prompt=move["prompt"])
            break
        if move["action"] == "reuse":
            interview.reuse(move["field"])
        else:
            interview.ask(move["field"], move["kind"], prompt=move["prompt"])
    else:
        error = f"达到动作上限 {max_turns}，未主动结束。"
    if error is not None:
        result = interview.close(forced=True)
    row = score_case(case, result, source["required_fields"])
    row["runner_elapsed_seconds"] = round(monotonic() - started, 3)
    if error is not None:
        row["error"] = error
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
    parser.add_argument("--cases", type=Path, default=DEFAULT_CASES)
    parser.add_argument("--case-id", action="append", help="仅运行指定病例，可重复。")
    parser.add_argument("--model", required=True)
    parser.add_argument("--llm-base-url", default=os.environ.get("WOUNDCARE_LLM_BASE_URL") or "http://127.0.0.1:8001/v1")
    parser.add_argument("--sop", choices=("qwen", "codex", "fixed_checklist"), required=True)
    parser.add_argument("--max-turns", type=int, default=30)
    parser.add_argument("--timeout", type=int, default=45)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    if args.max_turns < 1 or args.timeout < 1:
        parser.error("动作上限与请求超时须为正数。")

    def chat(messages: list[dict]) -> dict:
        return local_chat(args.llm_base_url, args.model, messages, args.timeout, 1024)

    try:
        source, drafts, hashes = load_comparison(args.comparison_dir)
        cases, hashes[args.cases.name] = load_cases(args.cases, source)
        if args.case_id:
            invalid = sorted(set(args.case_id) - {case["id"] for case in cases})
            if invalid:
                raise ValueError(f"未知病例 {', '.join(invalid)}。")
            cases = [case for case in cases if case["id"] in args.case_id]
        if any((args.out / filename).exists() for filename in ("report.json", "report.md")):
            raise ValueError("输出目录中已有报告。请指定新的输出目录。")
        chat([{"role": "user", "content": '连接检查。只输出 JSON 对象 {"ready": true}。'}])
        rows: dict[str, list[dict]] = {"without_sop": [], "with_sop": []}
        for index, case in enumerate(cases):
            arms = [("without_sop", None), ("with_sop", drafts[args.sop])]
            if index % 2:
                arms.reverse()
            for arm, draft in arms:
                rows[arm].append(run_model_case(case, source, draft, chat, args.max_turns))
                print(f"{case['id']} · {arm} · {'失败' if 'error' in rows[arm][-1] else '完成'}", flush=True)
        report = {
            "schema": "sop-evaluation-report/v1", "design": "same_local_model_sop_guidance_ab",
            "interpretation": "同一本机模型选择字段与动作。病例脚本按声明的动作返回结构化答案。"
                              "有 SOP 组收到冻结流程作为指引，模型仍可偏离。运行时间反映本机推理和请求，"
                              "实际问诊时间及对自然语音的理解由真人试验验证。",
            "arm_labels": {"without_sop": "无 SOP", "with_sop": f"有 SOP（{args.sop}）"},
            "model": args.model, "sop": args.sop,
            "input_sha256": {**hashes, "system_prompt": hashlib.sha256(SYSTEM.encode()).hexdigest()},
            "max_turns": args.max_turns, "request_timeout_seconds": args.timeout,
            "arms": {arm: summarize(values) for arm, values in rows.items()},
            "contrasts": {"有 SOP − 无 SOP": paired_difference(rows["with_sop"], rows["without_sop"])},
            "cases": rows,
        }
        write_report(args.out, report)
    except (OSError, PipelineError, ValueError, KeyError) as exc:
        parser.exit(1, f"模型对照失败 · {exc}\n")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
