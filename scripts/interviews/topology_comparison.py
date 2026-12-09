#!/usr/bin/env python3
"""Freeze one interview topology input and compare drafts without changing the workbench."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, TextIO
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import (
    PipelineError, batch_root, local_chat, now_iso, read_json, write_json, write_json_once,
)
from src.perception.segmentation.interview_simulation_state import session_write_lock, valid_fact_value
from src.perception.segmentation.interview_topology import (
    FIELD_STATES, KNOWN_ASSERTIONS, TopologyValidationError, choose_transition, normalize_topology,
)
from src.perception.segmentation.interview_topology_suggestion import (
    TOPOLOGY_COMPARISONS as COMPARISONS, TopologySuggestionError, input_revision, normalize_topology_suggestion,
    read_topology_input, request_topology_suggestion, topology_suggestion_messages,
)
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


def print_coverage(packet: dict[str, Any], node_coverage: dict[str, Any] | None, stream: TextIO) -> None:
    counts = packet["counts"]
    nodes = packet["inputs"]["sop_nodes"]
    excerpts = [source for source in packet["inputs"]["sources"] if source["kind"] == "transcript"]
    candidates = f" · 候选 {node_coverage['candidate_count']} 个" if node_coverage else ""
    batch_recordings = f"批次 {counts['batch_recording_count']} 份录音 · " if "batch_recording_count" in counts else ""
    print(f"SOP {packet['sop_version'] or '版本未标注'}{candidates} · 拓扑纳入 {len(nodes)} 个", file=stream)
    print(f"{batch_recordings}{counts['recording_count']} 份复核通过的脱敏稿用于匹配 · "
          f"匹配 {counts['observed_encounter_count']} 次问诊", file=stream)
    recordings = {source["demo_id"] for source in excerpts}
    encounters = {(source["demo_id"], source["encounter_id"]) for source in excerpts}
    print(f"模型输入 {len(excerpts)} 组脱敏摘录（来自 {len(recordings)} 份录音、{len(encounters)} 次问诊） · "
          f"纳入 {counts['knowledge_chunk_count']} 条已审核知识片段", file=stream)
    if "dialogue_encounter_count" in counts:
        print(f"全批问答分析 · {counts['dialogue_encounter_count']} 次可追踪问诊 · "
              f"{counts['dialogue_answer_count']} 轮对齐问答 · 模型引用 {counts['aligned_excerpt_count']} 组对齐引文",
              file=stream)


def export_packet(args: argparse.Namespace) -> None:
    service = InterviewWorkflowService(args.project_root)
    current, inputs, counts = service.prepare_topology_suggestion(args.batch_id)
    if service.get_topology(args.batch_id)["editing_revision"] != current["editing_revision"]:
        raise PipelineError("导出期间 SOP 或来源发生了变化，请重新导出。")
    packet = {
        "schema_version": 1, "batch_id": args.batch_id, "sop_version": current["sop_version"],
        "candidate_revision": current["candidate_revision"], "counts": counts,
        "node_coverage": current["node_coverage"],
        "system_prompt": topology_suggestion_messages(inputs)[0]["content"], "inputs": inputs,
    }
    packet["input_revision"] = input_revision(packet)
    path = batch_root(args.batch_id, args.project_root).resolve() / COMPARISONS / uuid4().hex / "topology_input.json"
    write_json_once(path, packet)
    print_coverage(packet, packet["node_coverage"], sys.stderr)
    print(path)


def read_packet(path: Path, project_root: Path) -> dict[str, Any]:
    packet = read_topology_input(path)
    comparison_root = batch_root(packet["batch_id"], project_root).resolve() / COMPARISONS
    if path.resolve().parent.parent != comparison_root or path.name != "topology_input.json":
        raise PipelineError("请使用导出时打印的服务器材料路径。")
    return packet


def inspect_packet(args: argparse.Namespace) -> None:
    packet = read_packet(args.packet, args.project_root)
    current = InterviewWorkflowService(args.project_root).get_topology(packet["batch_id"])
    same_revision = packet["candidate_revision"] == current["candidate_revision"]
    coverage = packet.get("node_coverage") or (current["node_coverage"] if same_revision else None)
    print_coverage(packet, coverage, sys.stdout)
    print("纳入编号 " + "、".join(node["question_id"] for node in packet["inputs"]["sop_nodes"]))
    if coverage and coverage["excluded_nodes"]:
        print("未纳入 " + "、".join(f"{node['question_id']}（{node['reason']}）" for node in coverage["excluded_nodes"]))
    if same_revision:
        print("材料对应服务器当前草案。")
    else:
        live_coverage = current["node_coverage"]
        print(f"材料来自先前的 SOP 修订。当前草案 {current['sop_version'] or '版本未标注'} · "
              f"候选 {live_coverage['candidate_count']} 个 · 拓扑纳入 {live_coverage['included_count']} 个")
    baseline_path = args.packet.with_name("qwen_topology.json")
    if baseline_path.is_file():
        baseline = read_json(baseline_path)
        if baseline.get("status") == "valid":
            route = " · 兜底按 SOP 顺序生成" if baseline.get("default_route_source") == "sop_order" else ""
            priorities = len(baseline.get("adjusted_priorities", []))
            priority_info = f" · {priorities} 条规则的优先级已重排" if priorities else ""
            duplicates = len(baseline.get("deduplicated_conditions", []))
            duplicate_info = f" · {duplicates} 条重复条件已归并" if duplicates else ""
            print(f"Qwen 草案 · {len(baseline['branch_node_ids'])} 个可分流节点 · "
                  f"{len(baseline.get('adjusted_conditions', []))} 条条件字段已规范{priority_info}{duplicate_info}{route}")
        else:
            print(f"Qwen 草案未通过校验 · {baseline.get('error', '无详细原因')}")


def generate_baseline(packet: dict[str, Any], model: str, base_url: str, *, retry: bool = False) -> dict[str, Any]:
    inputs = packet["inputs"]
    messages = [
        {"role": "system", "content": packet["system_prompt"]},
        {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
    ]
    baseline = {"input_revision": packet["input_revision"], "model": model, "generated_at": now_iso()}
    try:
        topology, notes, branches, generation = request_topology_suggestion(
            messages, inputs["sop_nodes"], inputs["fields"], inputs["sources"],
            lambda prompt: local_chat(base_url, model, prompt, 120, 5000),
            condition_only_first=retry,
        )
    except TopologySuggestionError as exc:
        baseline.update(status="invalid", attempts=exc.attempts, error=str(exc))
        try:
            topology, notes, branches, generation = normalize_topology_suggestion(
                exc.last_result, inputs["sop_nodes"], inputs["fields"], inputs["sources"], require_branches=False,
            )
        except TopologyValidationError:
            pass
        else:
            baseline.update(topology=topology, notes=notes, branch_node_ids=branches, **generation)
        print(str(exc), file=sys.stderr)
    else:
        baseline.update(status="valid", topology=topology, notes=notes, branch_node_ids=branches, **generation)
        route = " · 兜底按 SOP 顺序生成" if generation["default_route_source"] == "sop_order" else ""
        priorities = len(generation["adjusted_priorities"])
        priority_info = f" · {priorities} 条规则的优先级已重排" if priorities else ""
        duplicates = len(generation["deduplicated_conditions"])
        duplicate_info = f" · {duplicates} 条重复条件已归并" if duplicates else ""
        print(f"Qwen 生成通过校验 · {len(branches)} 个可分流节点 · "
              f"{len(generation['adjusted_conditions'])} 条条件字段已规范{priority_info}{duplicate_info}{route}", file=sys.stderr)
    return baseline


def run_baseline(args: argparse.Namespace) -> None:
    packet = read_packet(args.packet, args.project_root)
    path = args.packet.with_name("qwen_topology.json")
    with session_write_lock(path):
        previous = read_json(path) if path.is_file() else None
        if previous is not None:
            if previous.get("input_revision") != packet["input_revision"]:
                raise PipelineError("已存 Qwen 结果与材料指纹不一致。")
            if previous.get("status") != "invalid" or not args.retry_invalid:
                print("复用本轮已记录的 Qwen 结果。", file=sys.stderr)
                print(path)
                return
        baseline = generate_baseline(packet, args.model, args.llm_base_url, retry=previous is not None)
        if previous is None:
            write_json_once(path, baseline)
        else:
            history = path.with_name(f"qwen_topology_failed_{uuid4().hex}.json")
            write_json_once(history, previous)
            write_json(path, baseline)
            print(f"上次失败记录 {history}", file=sys.stderr)
    print(path)


def replay_path(topology: dict[str, Any], states: list[dict[str, Any]]) -> list[str]:
    """Replay identical predefined field states, independently of answer extraction."""
    path = []
    node_id = topology["entry_node_id"]
    while node_id is not None:
        path.append(node_id)
        node_id = choose_transition(topology, node_id, states)["to_node_id"]
    return path


def comparison_cases(cases: Any, inputs: dict[str, Any]) -> list[dict[str, Any]]:
    if not isinstance(cases, list) or len(cases) > 50:
        raise PipelineError("test_cases 应为最多 50 条虚构测试场景组成的数组。")
    context = {"concept_snapshot": inputs["fields"], "fact_schema_version": "1.2.0"}
    fields = {field for node in inputs["sop_nodes"] for field in node["concept_ids"]}
    names = set()
    for case in cases:
        name = case.get("case_id") if isinstance(case, dict) else None
        states = case.get("states") if isinstance(case, dict) else None
        if not isinstance(name, str) or not name.strip() or len(name) > 100 or name in names or not isinstance(states, list):
            raise PipelineError("每个测试场景须提供唯一的 case_id 和 states 数组。")
        names.add(name)
        seen = set()
        for state in states:
            concept_id = state.get("concept_id") if isinstance(state, dict) else None
            if (not isinstance(concept_id, str) or concept_id not in fields or concept_id in seen
                    or state.get("state") not in FIELD_STATES):
                raise PipelineError(f"测试场景 {name} 包含无效或重复的字段状态。")
            seen.add(concept_id)
            status = state["state"]
            if status == "known":
                assertion, value = state.get("assertion_status"), state.get("value")
                if assertion not in KNOWN_ASSERTIONS or not valid_fact_value(context, concept_id, value, assertion):
                    raise PipelineError(f"测试场景 {name} 的已知值与字段定义不符。")
            elif status not in {"missing", "conflicting"} and not valid_fact_value(context, concept_id, None, status):
                raise PipelineError(f"测试场景 {name} 的字段状态不在定义范围内。")
    return cases


def import_comparison(args: argparse.Namespace) -> None:
    packet = read_packet(args.packet, args.project_root)
    inputs = packet["inputs"]
    baseline = read_json(args.packet.with_name("qwen_topology.json"))
    candidate = read_json(args.candidate)
    if any(not isinstance(result, dict) or result.get("input_revision") != packet["input_revision"]
           for result in (baseline, candidate)):
        raise PipelineError("两份草案须对应同一份导出的材料。")
    topology, notes, branches, generation = normalize_topology_suggestion(
        candidate.get("topology"), inputs["sop_nodes"], inputs["fields"], inputs["sources"],
    )
    reference = baseline.get("topology")
    if reference is not None:
        reference = normalize_topology(reference, inputs["sop_nodes"], inputs["fields"])
    cases = [{"case_id": case["case_id"], "states": case["states"],
              "qwen_path": replay_path(reference, case["states"]) if reference is not None else None,
              "codex_path": replay_path(topology, case["states"])}
             for case in comparison_cases(candidate.get("test_cases", []), inputs)]
    result = {
        "schema_version": 1, "batch_id": packet["batch_id"], "sop_version": packet["sop_version"],
        "input_revision": packet["input_revision"], "compared_at": now_iso(), "qwen": baseline,
        "codex": {"topology": topology, "notes": notes, "branch_node_ids": branches, **generation},
        "cases": cases,
    }
    path = args.packet.with_name("topology_comparison.json")
    write_json_once(path, result)
    qwen_summary = f"{len(baseline['branch_node_ids'])} 个可分流节点" if reference is not None else "无可回放路径"
    if baseline.get("error"):
        qwen_summary += f" · {baseline['error']}"
    print(f"Qwen · {qwen_summary}\nCodex · {len(branches)} 个可分流节点", file=sys.stderr)
    for case in cases:
        qwen_path = " → ".join(case["qwen_path"]) if case["qwen_path"] is not None else "无可回放路径"
        codex_path = " → ".join(case["codex_path"])
        print(f"{case['case_id']} · Qwen {qwen_path} · Codex {codex_path}", file=sys.stderr)
    print(path)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="导出问诊拓扑输入并对照两份草案")
    parser.add_argument("--project-root", type=Path, default=ROOT, help=argparse.SUPPRESS)
    subcommands = parser.add_subparsers(dest="command", required=True)
    export = subcommands.add_parser("export", help="冻结可用于对照的拓扑输入")
    export.add_argument("--batch-id", required=True)
    export.set_defaults(run=export_packet)
    inspect = subcommands.add_parser("inspect", help="核对材料版本、节点覆盖和 Qwen 校验结果")
    inspect.add_argument("--packet", required=True, type=Path)
    inspect.set_defaults(run=inspect_packet)
    baseline = subcommands.add_parser("baseline", help="用同一份输入运行本机 Qwen")
    baseline.add_argument("--packet", required=True, type=Path)
    baseline.add_argument("--llm-base-url", default=os.environ.get("WOUNDCARE_LLM_BASE_URL") or "http://127.0.0.1:8001/v1")
    baseline.add_argument("--model", default=os.environ.get("WOUNDCARE_LLM_MODEL") or "qwen-vl-wound")
    baseline.add_argument("--retry-invalid", action="store_true", help="用同一份材料重试并归档先前失败结果")
    baseline.set_defaults(run=run_baseline)
    comparison = subcommands.add_parser("import", help="导入对照草案并比较两份路径")
    comparison.add_argument("--packet", required=True, type=Path)
    comparison.add_argument("--candidate", required=True, type=Path)
    comparison.set_defaults(run=import_comparison)
    args = parser.parse_args(argv)
    try:
        args.run(args)
    except (PipelineError, ValueError, OSError) as exc:
        print(f"错误：{exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
