#!/usr/bin/env python3
"""Diagnose the three archived G0 generation failures using their frozen dialogue."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError, local_chat, secure_write
from scripts.interviews.sop_core_mechanism_audit import _load
from scripts.interviews.sop_core_study import PHASE_ERRORS, core_code_hashes
from scripts.interviews.sop_dialogue_evaluation import save_json
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput, _validate_doctor, recover_doctor_record
from scripts.interviews.sop_evaluation import read_frozen
from src.perception.segmentation.interview_simulation_state import session_write_lock


FAILED_CASES = {("demo_008_e001", "M0"), ("demo_008_e001", "M3"), ("demo_012_e001", "M2")}


def _record_shape_error(record):
    try:
        _validate_doctor({"action": "finish", "text": "采集结束。", "record": record})
    except InvalidModelOutput as exc:
        return str(exc)
    return None


def invalid_locations(record) -> list[dict]:
    """Identify malformed rows separately after validating the shared container."""
    if (not isinstance(record, dict) or set(record) != {"summary", "entries", "handoff"}
            or any(not isinstance(record[section], list) for section in ("entries", "handoff"))):
        return [{"section": "record", "reason": "doctor_record_shape"}]
    empty = {"summary": record["summary"], "entries": [], "handoff": []}
    error = _record_shape_error(empty)
    if error:
        return [{"section": "summary", "reason": error}]
    locations = []
    for section in ("entries", "handoff"):
        for index, row in enumerate(record[section]):
            error = _record_shape_error({**empty, section: [row]})
            if error:
                locations.append({"section": section, "index": index, "reason": error})
    return locations


def _apply_row_repairs(record: dict, locations: list[dict], response: object) -> dict:
    if not isinstance(response, dict) or set(response) != {"repairs"} or not isinstance(response["repairs"], list):
        raise InvalidModelOutput("record_repair_shape")
    expected = {(item["section"], item["index"]) for item in locations}
    repaired = deepcopy(record)
    for item in response["repairs"]:
        if (not isinstance(item, dict) or set(item) != {"section", "index", "item"}
                or not isinstance(item["section"], str) or type(item["index"]) is not int):
            raise InvalidModelOutput("record_repair_shape")
        key = item["section"], item["index"]
        if key not in expected:
            raise InvalidModelOutput("record_repair_unrequested_row")
        repaired[key[0]][key[1]] = item["item"]
        expected.remove(key)
    if expected:
        raise InvalidModelOutput("record_repair_missing_row")
    return repaired


def diagnose(checkpoint: dict, setup: dict) -> dict:
    dialogue = checkpoint["dialogue"]
    turns = dialogue["turns"]
    if turns and turns[-1]["role"] == "doctor" and turns[-1]["action"] == "finish":
        turns = turns[:-1]
    source = {"turns": turns, "initial_chart": dialogue.get("initial_chart", [])}
    attempts = []
    original_request = None

    def invoke(messages, correction=None):
        entry = {"raw_assistant_content": None, "parsed_output": None, "request_diagnostics": None,
                 "repair_request": correction}
        attempts.append(entry)

        def content(raw):
            entry["raw_assistant_content"] = raw

        def diagnostic(trace):
            entry["request_diagnostics"] = trace

        result = local_chat(setup["endpoints"]["doctor"], setup["models"]["doctor"], messages,
                            setup["timeout_seconds"], setup["max_tokens"]["record"], seed=checkpoint["seed"],
                            request_observer=diagnostic, response_content_observer=content)
        entry["parsed_output"] = result
        return result

    def first_request(messages):
        nonlocal original_request
        original_request = messages
        return invoke(messages)

    record = flags = None
    failure = None
    try:
        record, flags = recover_doctor_record(source, checkpoint["field_labels"], first_request)
    except (InvalidModelOutput, LLMOutputError) as exc:
        initial = attempts[-1]
        initial["validation_error"] = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
        previous = initial["parsed_output"]
        locations = invalid_locations(previous) if isinstance(exc, InvalidModelOutput) else []
        initial["invalid_locations"] = locations
        scoped = bool(locations) and all("index" in row for row in locations)
        repair_rule = (
            "仅修复指定无效条目，返回 {\"repairs\":[{\"section\":\"entries 或 handoff\",\"index\":0,\"item\":{}}]}。"
            "编号从 0 开始，其他条目由程序保留。不得补造事实或证据。"
            if scoped else "按原记录 JSON 结构修正输出。只使用原对话证据，未知部分保留待核实。"
        )
        correction = {"validation_error": initial["validation_error"], "invalid_locations": locations, "instruction": repair_rule}

        def repair_request(messages):
            request = list(original_request)
            if initial["raw_assistant_content"] is not None:
                request.append({"role": "assistant", "content": initial["raw_assistant_content"]})
            request.append({"role": "user", "content": json.dumps(correction, ensure_ascii=False)})
            response = invoke(request, correction)
            return _apply_row_repairs(previous, locations, response) if scoped else response

        try:
            record, flags = recover_doctor_record(source, checkpoint["field_labels"], repair_request)
        except PHASE_ERRORS as repair_error:
            failure = str(repair_error) if isinstance(repair_error, InvalidModelOutput) else type(repair_error).__name__
    except PHASE_ERRORS as exc:
        failure = type(exc).__name__
    if failure and attempts:
        attempts[-1]["validation_error"] = failure
    return {"case_id": checkpoint["case_id"], "arm": checkpoint["arm"], "record": record, "record_flags": flags,
            "generation_success": record is not None, "failure": failure, "attempts": attempts}


def run_diagnostics(source: Path, out: Path, *, resume: bool = False) -> dict:
    source, out = source.resolve(), out.resolve()
    if out == source or source in out.parents:
        raise ValueError("诊断结果须保存在原运行目录之外。")
    plan, _, runs, lineage = _load(source, None)
    selected = [(original, sha) for _, original, _, sha in runs
                if (original["case_id"], original["arm"]) in FAILED_CASES]
    if (len(runs) != 44 or len(selected) != 3 or any(cp.get("doctor_record") is not None
            or cp.get("phase_errors", {}).get("record_generation") != "InvalidModelOutput" for cp, _ in selected)):
        raise ValueError("须使用有三场已知终稿格式失败的原 44 场运行。")
    identity = {**lineage, "code_sha256": core_code_hashes(),
                "diagnostic_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                "cases": {f"{cp['case_id']}:{cp['arm']}": sha for cp, sha in selected}}
    path = out / "diagnostic_plan.json"
    with session_write_lock(path):
        if resume:
            if read_frozen(path)[0] != identity:
                raise ValueError("续跑须匹配原检查点和诊断版本。")
        elif path.exists() or any(item != path.with_suffix(".lock") for item in out.iterdir()):
            raise FileExistsError("请选择新输出目录或使用 --resume。")
        else:
            save_json(path, identity)
        rows = []
        for checkpoint, sha in selected:
            file = out / "review" / f"{checkpoint['case_id']}-{checkpoint['arm']}.json"
            if file.exists():
                result = read_frozen(file)[0]
                if result["source_checkpoint_sha256"] != sha:
                    raise ValueError("已有诊断与源检查点不符。")
            else:
                result = diagnose(checkpoint, plan["setup"])
                result["source_checkpoint_sha256"] = sha
                save_json(file, result)
            rows.append({"case_id": result["case_id"], "arm": result["arm"],
                         "generation_success": result["generation_success"], "failure": result["failure"],
                         "attempts": [{key: item[key] for key in ("validation_error", "invalid_locations", "request_diagnostics")
                                       if key in item} for item in result["attempts"]]})
        report = {"plan": identity, "runs": rows}
        save_json(out / "report.json", report)
        lines = ["# 冻结问答终稿生成诊断", "", "| 病例 | 组别 | 终稿生成 | 模型调用 | 最终失败 |",
                 "| --- | --- | --- | ---: | --- |"]
        lines.extend(f"| {row['case_id']} | {row['arm']} | {row['generation_success']} | "
                     f"{len(row['attempts'])} | {row['failure'] or '—'} |" for row in rows)
        secure_write(out / "report.md", "\n".join(lines) + "\n")
        return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    try:
        run_diagnostics(args.source, args.out, resume=args.resume)
    except PHASE_ERRORS as exc:
        parser.exit(1, f"终稿诊断失败 · {exc}\n")
    print(args.out / "report.md")


if __name__ == "__main__":
    main()
