#!/usr/bin/env python3
"""Compare retry message format and seed on frozen terminal M2 decisions."""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError, local_chat, secure_write, write_json_once
from scripts.interviews.sop_core_dialogue import (
    BOUNDED_REPEAT_POLICY, _next_doctor_action, doctor_decision_payload, doctor_system_prompt,
)
from scripts.interviews.sop_core_retry_probe import load_frozen_retry_cases
from scripts.interviews.sop_core_study import PHASE_ERRORS, core_code_hashes
from scripts.interviews.sop_dialogue_evaluation import save_json
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput, _comparison_text, _messages
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_independent_scoring import _digest
from src.perception.segmentation.interview_simulation_state import session_write_lock


CONDITIONS = {
    "R0": ("json", "fixed"), "R1": ("json", "per_attempt"),
    "R2": ("multi_turn", "fixed"), "R3": ("multi_turn", "per_attempt"),
}
SCHEMA = "sop-core-retry-factorial/v1"
INTENT_DECISIONS = {"distinct_reasonable_ask", "reasonable_finish", "paraphrase", "inappropriate", "unclear"}
CORRECTION_TEXT = {
    "doctor_repeated_question": (
        "上一次动作重复了已经发送的问句。若还有合理的不同询问意图，请输出一个新问句。"
        "换个说法重复同一意图仍是重复。若应结束，请输出合法的结束动作。只输出规定 JSON。"
    ),
    "doctor_finish_contains_question": "上一次结束动作中还有问句。请按任务规则提交合法的提问或结束。只输出规定 JSON。",
}


def retry_seed(scene_seed: int, attempt: int, mode: str) -> int:
    """Use the same deterministic seed schedule in the two per-attempt cells."""
    return (scene_seed + 1_000_003 * attempt) % (2 ** 31) if mode == "per_attempt" else scene_seed


def run_cell(checkpoint: dict, setup: dict, guidance: dict, initial: dict, condition: str) -> dict:
    message_format, seed_mode = CONDITIONS[condition]
    dialogue = checkpoint["dialogue"]
    turns = dialogue["turns"]
    system = doctor_system_prompt("M2")
    payload = doctor_decision_payload("M2", checkpoint["field_labels"], guidance, dialogue["initial_chart"], turns,
                                      setup["max_questions"] - dialogue["doctor_questions"])
    original = _messages(system, payload)
    diagnostics = []
    requests = []
    attempt = 0
    previous = json.dumps(initial, ensure_ascii=False, separators=(",", ":"))
    previous_source = "archived_parsed_output"

    def chat(messages):
        nonlocal attempt, previous, previous_source
        if attempt == 0:
            attempt = 1
            return initial
        seed = retry_seed(checkpoint["seed"], attempt, seed_mode)
        request = messages
        source = None
        if message_format == "multi_turn" and previous is not None:
            reason = json.loads(messages[-1]["content"])["response_correction"]["reason"]
            correction = CORRECTION_TEXT.get(reason, "请修复上一次输出的格式并提交合法动作。只输出规定 JSON。")
            request = [*original, {"role": "assistant", "content": previous}, {"role": "user", "content": correction}]
            source = previous_source
        elif message_format == "multi_turn":
            # A request that yields no assistant content cannot provide an assistant turn.
            source = "prior_content_unavailable_used_json_correction"

        def record_request(trace):
            requests.append({"attempt": attempt, "prior_assistant_source": source, **trace})

        def remember(raw):
            nonlocal previous, previous_source
            previous, previous_source = raw, "provider_content"

        previous, previous_source = None, None
        try:
            return local_chat(setup["endpoints"]["doctor"], setup["models"]["doctor"], request,
                              setup["timeout_seconds"], setup["max_tokens"]["doctor"], seed=seed,
                              request_observer=record_request, response_content_observer=remember)
        finally:
            attempt += 1

    result, error, failure_type = None, None, None
    try:
        result = _next_doctor_action(system, payload, turns, chat, repeat_policy=BOUNDED_REPEAT_POLICY,
                                     max_correction_attempts=setup["max_correction_attempts"], flags=[],
                                     diagnostics=diagnostics, action_counts=Counter())
    except PHASE_ERRORS as exc:
        error = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
        failure_type = ("request_or_service_error" if isinstance(exc, (PipelineError, OSError))
                        and not isinstance(exc, LLMOutputError) else "invalid_output")

    outcome = failure_type or "repeat_exhausted"
    if result:
        action, text = result
        if action == "ask" and any(turn["action"] == "ask" and _comparison_text(turn["text"]) == _comparison_text(text)
                                   for turn in turns):
            outcome = "earlier_exact_repeat"
        else:
            outcome = f"candidate_{action}"
    return {
        "condition": condition, "outcome": outcome, "error": error, "requests": requests,
        "accepted_action": result[0] if result else None, "accepted_text": result[1] if result else None,
        "rejection_counts": dict(Counter(item["reason"] for item in diagnostics[1:] if item["status"] == "rejected")),
    }


def _summary(cell: dict, case_id: str, review_id: str | None) -> dict:
    requests = cell["requests"]
    return {
        "case_id": case_id, "condition": cell["condition"], "outcome": cell["outcome"], "error": cell["error"],
        "requests": len(requests), "review_id": review_id, "rejection_counts": cell["rejection_counts"],
        "unique_hashes": {
            key: len({row[key] for row in requests if row.get(key)})
            for key in ("request_sha256", "response_sha256", "content_sha256", "parsed_output_sha256")
        },
    }


def _save_intent_packet(out: Path, review: list[dict]) -> None:
    review.sort(key=lambda row: row["review_id"])
    save_json(out / "review" / "intent_cases.json", {"cases": review})
    path = out / "review" / "intent_decisions.csv"
    if not path.exists():
        stream = io.StringIO(newline="")
        writer = csv.writer(stream)
        writer.writerow(("review_id", "decision", "reviewer"))
        writer.writerows((row["review_id"], "", "") for row in review)
        secure_write(path, stream.getvalue())


def run_factorial(source: Path, out: Path, *, resume: bool = False) -> dict:
    source, out = source.resolve(), out.resolve()
    if out == source or source in out.parents:
        raise ValueError("2×2 探针须写入原运行之外的目录。")
    setup, guidance, cases, lineage = load_frozen_retry_cases(source)
    identity = {
        **lineage, "code_sha256": core_code_hashes(), "conditions": {key: list(value) for key, value in CONDITIONS.items()},
        "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "message_factor": "original_json_feedback_vs_multi_turn_with_explicit_distinct_intent_instruction",
        "source_reader_sha256": {name: hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()
                                 for name in ("sop_core_retry_probe.py", "sop_core_mechanism_audit.py")},
        "frozen_case_checkpoints": {cp["case_id"]: sha for cp, sha, _ in cases},
        "seed_schedule": "(scene_seed+1000003*attempt) mod 2^31, attempt starts at 1",
        "initial_rejection_source": "archived_parsed_output", "retry_limit": setup["max_correction_attempts"],
    }
    plan_path = out / "factorial_plan.json"
    with session_write_lock(plan_path):
        if resume:
            if read_frozen(plan_path)[0] != identity:
                raise ValueError("续跑须匹配冻结检查点及探针配置。")
        elif plan_path.exists() or any(path != plan_path.with_suffix(".lock") for path in out.iterdir()):
            raise FileExistsError("请选择新输出目录或使用 --resume。")
        else:
            save_json(plan_path, identity)

        rows, request_rows, review = [], [], []
        conditions = tuple(CONDITIONS)
        for index, (checkpoint, sha, initial) in enumerate(cases):
            order = conditions[index:] + conditions[:index]
            case_id = checkpoint["case_id"]
            for condition in order:
                path = out / "review" / f"{index + 1:02d}-{condition}.json"
                if path.is_file():
                    cell = read_frozen(path)[0]
                    if (cell["source_checkpoint_sha256"], cell["condition"]) != (sha, condition):
                        raise ValueError("已保存的探针场次来源不一致。")
                else:
                    cell = run_cell(checkpoint, setup, guidance, initial, condition)
                    cell["source_checkpoint_sha256"] = sha
                    save_json(path, cell)
                review_id = None
                if cell["outcome"] in {"candidate_ask", "candidate_finish"}:
                    review_id = _digest({"case": case_id, "condition": condition, "source": sha})[:16]
                    review.append({"review_id": review_id, "case_id": case_id,
                                   "dialogue": [{"role": t["role"], "text": t["text"]}
                                                for t in checkpoint["dialogue"]["turns"]],
                                   "rejected_question": initial["text"], "action": cell["accepted_action"],
                                   "candidate": cell["accepted_text"]})
                rows.append(_summary(cell, case_id, review_id))
                request_rows.extend({"case_id": case_id, "condition": condition, **row} for row in cell["requests"])

        counts = {condition: dict(Counter(row["outcome"] for row in rows if row["condition"] == condition))
                  for condition in CONDITIONS}
        report = {"schema": SCHEMA, "plan": identity, "outcome_counts": counts, "pending_intent_review": len(review),
                  "runs": rows}
        save_json(out / "retry_request_diagnostics.json", {"requests": request_rows, "plan": identity})
        save_json(out / "retry_probe_factorial_report.json", report)
        _save_intent_packet(out, review)
        lines = ["# M2 冻结决策 2×2 纠错探针", "",
                 "请求和响应按实际发送和收到的内容分别计算校验值。历史首次拒绝仅有已解析 JSON。"
                 "消息条件比较原 JSON 反馈与包含被拒助手消息及不同意图指令的多轮反馈组合。",
                 f"{len(review)} 个通过格式与字面重复校验的动作待盲审询问意图及结束合理性。", "",
                 "| 条件 | 计划 | 纠错请求 | 候选新问 | 候选结束 | 其他结局 |",
                 "| --- | ---: | ---: | ---: | ---: | --- |"]
        for condition, values in counts.items():
            selected = [row for row in rows if row["condition"] == condition]
            other = ", ".join(f"{key} {count}" for key, count in values.items() if not key.startswith("candidate_"))
            lines.append(f"| {condition} | {len(selected)} | {sum(row['requests'] for row in selected)} | "
                         f"{values.get('candidate_ask', 0)} | {values.get('candidate_finish', 0)} | {other or '—'} |")
        lines.extend(["", "| 病例 | 条件 | 不同请求哈希 | 不同 HTTP 响应哈希 | 不同助手文本哈希 | 不同解析结果哈希 |",
                      "| --- | --- | ---: | ---: | ---: | ---: |"])
        for row in rows:
            hashes = row["unique_hashes"]
            lines.append(f"| {row['case_id']} | {row['condition']} | {hashes['request_sha256']} | "
                         f"{hashes['response_sha256']} | {hashes['content_sha256']} | {hashes['parsed_output_sha256']} |")
        secure_write(out / "retry_probe_factorial_report.md", "\n".join(lines) + "\n")
    return report


def review_intents(run: Path, decisions: Path, out: Path) -> dict:
    report, digest = read_frozen(run / "retry_probe_factorial_report.json")
    if report.get("schema") != SCHEMA:
        raise ValueError("不是预期的 2×2 探针报告。")
    expected = {row["review_id"]: row for row in report["runs"] if row["review_id"]}
    graded = {}
    with decisions.open(encoding="utf-8-sig", newline="") as file:
        for row in csv.DictReader(file):
            identifier = row["review_id"]
            decision, reviewer = row["decision"].strip(), row["reviewer"].strip()
            if identifier not in expected or identifier in graded or decision not in INTENT_DECISIONS or not reviewer:
                raise ValueError(f"意图审核编号、决定或审核人无效 · {identifier}")
            outcome = expected[identifier]["outcome"]
            if ((decision in {"distinct_reasonable_ask", "paraphrase"} and outcome != "candidate_ask")
                    or (decision == "reasonable_finish" and outcome != "candidate_finish")):
                raise ValueError(f"意图审核决定与动作类型不符 · {identifier}")
            graded[identifier] = {"decision": decision, "reviewer": reviewer}
    if graded.keys() != expected.keys():
        raise ValueError("须复核全部候选动作再汇总成功率。")
    counts = {}
    for condition in CONDITIONS:
        rows = [row for row in report["runs"] if row["condition"] == condition]
        outcomes = Counter(graded[row["review_id"]]["decision"] if row["review_id"] else row["outcome"] for row in rows)
        successes = outcomes["distinct_reasonable_ask"] + outcomes["reasonable_finish"]
        counts[condition] = {"planned": len(rows), "successes": successes,
                             "success_rate": successes / len(rows) if rows else None, "outcomes": dict(outcomes)}
    result = {"source_sha256": digest, "review_status": "human_reviewed", "conditions": counts, "decisions": graded}
    if run.resolve() in (out.resolve(), *out.resolve().parents):
        raise ValueError("另存意图审核汇总。")
    write_json_once(out, result)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest="action", required=True)
    run = actions.add_parser("run")
    run.add_argument("--source", required=True, type=Path)
    run.add_argument("--out", required=True, type=Path)
    run.add_argument("--resume", action="store_true")
    review = actions.add_parser("review")
    review.add_argument("--run", required=True, type=Path)
    review.add_argument("--decisions", required=True, type=Path)
    review.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    try:
        if args.action == "run":
            run_factorial(args.source, args.out, resume=args.resume)
            print(args.out / "retry_probe_factorial_report.md")
        else:
            review_intents(args.run, args.decisions, args.out)
            print(args.out)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"2×2 纠错探针失败 · {exc}\n")


if __name__ == "__main__":
    main()
