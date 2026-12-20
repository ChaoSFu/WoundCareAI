#!/usr/bin/env python3
"""Run a small response-format control on previously saved P0 requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import digest_file, local_chat, secure_write, write_json
from scripts.interviews.sop_core_dialogue import _doctor_action
from scripts.interviews.sop_core_study import PHASE_ERRORS, _digest
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput, _comparison_text
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_mechanism_p0 import CASES
from scripts.interviews.sop_mechanism_v2 import _checkpoint, _destination
from scripts.interviews.sop_mechanism_v2_wire import wire_dialogue
from src.perception.segmentation.interview_simulation_state import session_write_lock


SCHEMA = "wound-sop-p0-response-format-control/v1"
JSON_FORMAT = {"type": "json_object"}
SHAPE_FIELDS = {"action", "text"}
BODY_FIELDS = {"model", "messages", "temperature", "max_tokens", "response_format", "chat_template_kwargs", "seed"}
CONTROL_TOKENS = ("蓝色方块", "橙色圆形")
CONTROL_SYSTEM = '把最后一条用户消息逐字复制到 text，只输出 JSON 对象 {"action":"ask","text":"收到的文字"}。'


def load_transport(source: Path, case_id: str, condition: str, attempt: int, source_sha: str,
                   *, prefix: str = "sustained_repeat") -> tuple[dict, str]:
    file = source / "private" / f"{case_id}-{prefix}-{condition}-{attempt}.json"
    saved, revision = read_frozen(file)
    if (saved["identity"]["source_sha256"] != source_sha or saved["identity"]["condition"] != condition
            or saved["identity"]["replicate"] != attempt or saved["identity"]["prefix"] != prefix
            or _digest(saved["value"]) != saved["value_sha256"]):
        raise ValueError("原 P0 传输检查点的来源或内容哈希不符。")
    trace = saved["value"]["decisions"][0]["private_transport"]
    body = trace["request_body"].encode("utf-8")
    if hashlib.sha256(body).hexdigest() != trace["wire"]["request_sha256"]:
        raise ValueError("原发送请求的字节哈希不符。")
    return trace, revision


def replay_body(trace: dict) -> dict:
    body = json.loads(trace["request_body"])
    if (set(body) != BODY_FIELDS or body["response_format"] != JSON_FORMAT
            or body["chat_template_kwargs"] != {"enable_thinking": False}):
        raise ValueError("原请求的参数超出当前单变量探针能逐项复现的范围。")
    return body


def response_shape(trace: dict) -> dict:
    """Summarize a stored JSON shape without relying on or disclosing its values."""
    parsed = trace.get("parsed_output")
    if not isinstance(parsed, dict):
        return {"top_level": type(parsed).__name__ if "parsed_output" in trace else "not_parsed"}
    return {"top_level": "object", "missing_action_or_text": sorted(SHAPE_FIELDS - parsed.keys()),
            "extra_keys_count": len(parsed.keys() - SHAPE_FIELDS),
            "action_value_status": "valid" if parsed.get("action") in ("ask", "finish") else "invalid",
            "text_type": type(parsed.get("text")).__name__}


def run_request(endpoint: str, body: dict, enforced: bool, *, expected_token: str | None = None) -> dict:
    trace, result_code = {}, None
    started = monotonic()
    try:
        result = local_chat(endpoint, body["model"], body["messages"], 240, body["max_tokens"],
                            seed=body["seed"], temperature=body["temperature"], enforce_json=enforced,
                            request_observer=lambda meta: trace.update(wire=meta),
                            wire_observer=lambda content: trace.update(request_body=content.decode("utf-8")),
                            response_content_observer=lambda content: trace.update(raw_model_output=content))
        trace["parsed_output"] = result
        action, text = _doctor_action(result, [])
    except PHASE_ERRORS as exc:
        result_code = str(exc) if isinstance(exc, InvalidModelOutput) else type(exc).__name__
        action, text = None, None

    matches_expected = None
    if "request_body" in trace:
        expected = dict(body)
        if not enforced:
            expected.pop("response_format")
        matches_expected = trace["request_body"].encode("utf-8") == json.dumps(expected).encode("utf-8")
        if not matches_expected:
            raise ValueError("探针请求与冻结设置不一致，已停止，避免将多变量运行纳入诊断。")

    if expected_token is not None:
        outcome = "control_correct" if action == "ask" and text == expected_token else "control_incorrect"
    elif action == "ask":
        prior = {_comparison_text(turn["text"]) for turn in wire_dialogue(body["messages"]) if turn["role"] == "doctor"}
        outcome = "literal_repeat" if _comparison_text(text) in prior else "different_wording"
    else:
        outcome = "legal_finish" if action == "finish" else "unavailable"

    return {"outcome": outcome, "error_code": result_code, "same_as_expected_wire": matches_expected,
            "elapsed_seconds": round(monotonic() - started, 3), "wire": trace.get("wire"),
            "shape": response_shape(trace), "private_transport": trace}


def table(values: list[dict]) -> list[str]:
    lines = [
        "| 输入 | API 格式 | 调用 | 字面重复 | 不同问法 | 合法结束 | 缺失 | 合成对照正确 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for sample in sorted({row["sample"] for row in values}):
        for mode in ("json_object", "omitted"):
            rows = [row for row in values if row["sample"] == sample and row["mode"] == mode]
            counts = Counter(row["outcome"] for row in rows)
            cells = [sample, mode, len(rows), *(counts[outcome] for outcome in
                     ("literal_repeat", "different_wording", "legal_finish", "unavailable", "control_correct"))]
            lines.append("| " + " | ".join(map(str, cells)) + " |")
    return lines


def diagnose(source: Path, out: Path, endpoint: str) -> dict:
    prior, prior_sha = read_frozen(source / "repeat-root-cause.json")
    if prior["transport"]["observed_calls"] < 1:
        raise ValueError("原 P0 报告没有真实调用。")
    source_sha = prior["source_sha256"]
    samples = {}
    d1_shapes = []
    for case in CASES:
        trace, revision = load_transport(source, case, "D0", 1, source_sha)
        body = replay_body(trace)
        if "dialogue" not in json.loads(body["messages"][-1]["content"]):
            raise ValueError("D0 请求需为原冻结的 JSON 历史。")
        samples[case] = (body, revision, None)
    for row in prior["rows"]:
        if row["condition"] == "D1" and row["prefix"] == "sustained_repeat" and row.get("next_action") is None:
            trace, _ = load_transport(source, row["case_id"], "D1", row["replicate"], source_sha)
            d1_shapes.append({"case_id": row["case_id"], "replicate": row["replicate"], **response_shape(trace)})

    baseline_params = next(iter(samples.values()))[0]
    for index, token in enumerate(CONTROL_TOKENS, 1):
        body = {**baseline_params, "messages": [{"role": "system", "content": CONTROL_SYSTEM},
                                               {"role": "user", "content": token}]}
        samples[f"synthetic_{index}"] = (body, _digest(body), token)

    identity = {"schema": SCHEMA, "prior_p0_sha256": prior_sha, "endpoint": endpoint,
                "code_sha256": {str(path.name): digest_file(path) for path in
                                 (Path(__file__), Path(__file__).with_name("offline_sop_pipeline.py"))}}
    path = out / "transport-control-plan.json"
    report_rows = []
    with session_write_lock(path):
        if path.is_file() and read_frozen(path)[0] != identity:
            raise ValueError("已有对照目录使用了不同来源或设置。")
        if not path.is_file():
            write_json(path, identity)
        for sample, (body, revision, token) in samples.items():
            for index in (1, 2):
                modes = ("json_object", "omitted") if index == 1 else ("omitted", "json_object")
                for mode in modes:
                    labels = {"sample": sample, "mode": mode, "attempt": index}
                    saved, _ = _checkpoint(
                        out / "private" / f"{sample}-{mode}-{index}.json",
                        {**identity, **labels, "frozen_request_revision": revision},
                        lambda: run_request(endpoint, body, mode == "json_object", expected_token=token),
                    )
                    report_rows.append({**labels, **{key: value for key, value in saved.items()
                                                     if key != "private_transport"}})
        report = {**identity, "d1_invalid_shapes": d1_shapes, "runs": report_rows}
        write_json(out / "transport-control.json", report)
        lines = [
            "# P0 请求格式定点对照", "",
            "三个原 M2-R 持续重复前缀与两个无病例的正对照。每个输入、每种格式各调用两次。"
            "同一输入仅切换 API 的 response_format，系统提示、历史、模型、seed、温度和预算沿用该输入的原设置。",
            "不同问法仅按字面判断。是否真的换了询问意图，需要结合私有问答复核。", "",
            *table(report_rows), "", "## 旧 D1 异常的 JSON 结构", "",
            *[f"- {row['case_id']} · 第 {row['replicate']} 次 · {json.dumps(row, ensure_ascii=False)}" for row in d1_shapes],
            "", "逐次传输哈希和模型用量见 transport-control.json。原始请求和响应保存在 private/。", "",
        ]
        secure_write(out / "transport-control.md", "\n".join(lines))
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
        print(out / "transport-control.md")
    except PHASE_ERRORS as exc:
        parser.exit(1, f"P0 请求格式对照失败 · {exc}\n")


if __name__ == "__main__":
    main()
