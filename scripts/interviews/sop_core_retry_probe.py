#!/usr/bin/env python3
"""Compare correction messages on the frozen M2 decisions that exhausted retry budgets."""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import secure_write
from scripts.interviews.sop_core_dialogue import (
    BOUNDED_REPEAT_POLICY, DIVERSIFIED_REPEAT_POLICY, _doctor_action, _next_doctor_action,
    doctor_decision_payload, doctor_system_prompt,
)
from scripts.interviews.sop_core_executable import FROZEN_QWEN_SHA256
from scripts.interviews.sop_core_mechanism_audit import _load
from scripts.interviews.sop_core_study import MECHANISM_CONFIG, PHASE_ERRORS, ModelCalls, core_code_hashes
from scripts.interviews.sop_dialogue_evaluation import save_json
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_independent_scoring import _digest
from src.perception.segmentation.interview_simulation_state import session_write_lock


POLICIES = (BOUNDED_REPEAT_POLICY, DIVERSIFIED_REPEAT_POLICY)


def _last_rejection(checkpoint: dict, setup: dict) -> dict:
    dialogue = checkpoint["dialogue"]
    turns = dialogue["turns"]
    sent = dialogue["doctor_questions"]
    limit = setup["max_correction_attempts"]
    tail = [entry for entry in dialogue["doctor_diagnostics"] if entry["questions_sent"] == sent]
    if (dialogue["stop_reason"] != "loop_guard" or dialogue["repeat_policy"] != BOUNDED_REPEAT_POLICY
            or len(tail) != limit + 1 or [entry["attempt"] for entry in tail] != list(range(limit + 1))
            or sent != sum(turn["action"] == "ask" for turn in turns) or not 0 < sent < setup["max_questions"]
            or tail[0]["response_correction"] is not None or tail[-1]["reason"] != "doctor_repeated_question"
            or any(entry["status"] != "rejected" or entry["remaining_questions"] != setup["max_questions"] - sent
                   for entry in tail)):
        raise ValueError(f"原问诊未保存可验证的循环决策 · {checkpoint['case_id']}")
    initial = tail[0]["model_output"]
    try:
        _doctor_action(initial, turns)
    except InvalidModelOutput as exc:
        if str(exc) == tail[0]["reason"] == "doctor_repeated_question" and tail[0]["model_output_available"]:
            return initial
    raise ValueError(f"原首次被拒输出与循环保护规则不符 · {checkpoint['case_id']}")


def probe_decision(checkpoint: dict, setup: dict, guidance: dict, initial: dict, policy: str) -> dict:
    dialogue = checkpoint["dialogue"]
    turns = dialogue["turns"]
    payload = doctor_decision_payload("M2", checkpoint["field_labels"], guidance, dialogue["initial_chart"], turns,
                                      setup["max_questions"] - dialogue["doctor_questions"])
    calls = ModelCalls(setup, checkpoint["seed"])
    model = calls.chat("doctor")
    diagnostics = []
    first = True

    def chat(messages):
        nonlocal first
        if first:
            first = False
            return initial
        return model(messages)

    result, error = None, None
    try:
        result = _next_doctor_action(doctor_system_prompt("M2"), payload, turns, chat, repeat_policy=policy,
                                     max_correction_attempts=setup["max_correction_attempts"], flags=[],
                                     diagnostics=diagnostics, action_counts=Counter())
    except PHASE_ERRORS as exc:
        error = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
    attempts = diagnostics[1:]
    return {
        "policy": policy, "scene_seed": checkpoint["seed"], "error": error,
        "outcome": f"accepted_{result[0]}" if result else "invalid_output" if error else "repeat_exhausted",
        "accepted_text": result[1] if result else None,
        "retry_count": len(calls.rows), "retry_details": attempts, "cost": calls.metrics(),
        "distinct_parsed_retry_outputs": len({_digest(row["model_output"]) for row in attempts
                                              if row["model_output_available"]}),
        "retry_rejections": dict(Counter(row["reason"] for row in attempts if row["status"] == "rejected")),
    }


def _public_row(result: dict) -> dict:
    keys = ("policy", "outcome", "error", "retry_count", "distinct_parsed_retry_outputs", "retry_rejections", "cost")
    return {key: result[key] for key in keys}


def load_frozen_retry_cases(source: Path) -> tuple[dict, dict, list, dict]:
    """Verify the four terminal decision points before any new requests."""
    plan, mapping, runs, lineage = _load(source, None)
    config, config_sha = read_frozen(MECHANISM_CONFIG)
    setup = plan["setup"]
    selected = [(checkpoint, sha) for row, checkpoint, _, sha in runs if row["arm"] == "M2"]
    if (len(runs) != 20 or len(selected) != 4 or {cp["case_id"] for cp, _ in selected} != set(config["case_ids"])
            or mapping["source_sop_sha256"] != FROZEN_QWEN_SHA256 or setup.get("study_kind") != "mechanism"
            or any(setup[key] != config[key] for key in ("repeats", "seed", "repeat_policy", "max_questions",
                                                       "max_correction_attempts"))):
        raise ValueError("须使用已冻结的四例五组机制试跑。")
    cases = [(checkpoint, sha, _last_rejection(checkpoint, setup)) for checkpoint, sha in selected]
    return setup, mapping["knowledge"], cases, {**lineage, "mechanism_config_sha256": config_sha}


def run_probe(source: Path, out: Path, *, resume: bool = False) -> dict:
    source, out = source.resolve(), out.resolve()
    if out == source or source in out.parents:
        raise ValueError("纠错探针须写入原运行之外的目录。")
    setup, guidance, cases, lineage = load_frozen_retry_cases(source)
    identity = {**lineage, "code_sha256": core_code_hashes(),
                "probe_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "mode": "M2", "policies": list(POLICIES), "fixed_common_scene_seed": True,
                "source_checkpoint_sha256": {cp["case_id"]: sha for cp, sha, _ in cases}}
    plan_path = out / "probe_plan.json"
    with session_write_lock(plan_path):
        if resume:
            if read_frozen(plan_path)[0] != identity:
                raise ValueError("续跑须匹配原检查点、纠错条件和代码。")
        elif plan_path.exists() or any(path != plan_path.with_suffix(".lock") for path in out.iterdir()):
            raise FileExistsError("请选择新输出目录或使用 --resume。")
        else:
            save_json(plan_path, identity)

        rows = []
        for index, (checkpoint, sha, initial) in enumerate(cases, 1):
            order = POLICIES if index % 2 else POLICIES[::-1]
            for policy in order:
                path = out / "review" / f"{index:02d}-{policy}.json"
                if path.is_file():
                    result, _ = read_frozen(path)
                    if (result["source_checkpoint_sha256"], result["policy"]) != (sha, policy):
                        raise ValueError("已保存的纠错探针来源不符。")
                else:
                    result = probe_decision(checkpoint, setup, guidance, initial, policy)
                    result["source_checkpoint_sha256"] = sha
                    save_json(path, result)
                rows.append({"case_id": checkpoint["case_id"], **_public_row(result)})
        summary = {policy: dict(Counter(row["outcome"] for row in rows if row["policy"] == policy))
                   for policy in POLICIES}
        report = {"schema": "sop-core-retry-probe/v1", "plan": identity, "outcome_counts": summary, "runs": rows}
        save_json(out / "report.json", report)
        lines = ["# 冻结问诊循环纠错探针", "",
                 "两种反馈复用相同历史、已拒输出、模型参数和场景种子。只检查下一动作。"
                 "问句通过当前格式及重复校验后仍需判断其问诊意义。", "",
                 "| 病例 | 纠错策略 | 结果 | 纠错调用 | 不同模型输出 |",
                 "| --- | --- | --- | ---: | ---: |"]
        lines.extend(f"| {row['case_id']} | {row['policy']} | {row['outcome']} | {row['retry_count']} | "
                     f"{row['distinct_parsed_retry_outputs']} |" for row in rows)
        secure_write(out / "report.md", "\n".join(lines) + "\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_probe(args.source, args.out, resume=args.resume)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"纠错探针失败 · {exc}\n")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
