#!/usr/bin/env python3
"""Freeze one interview topology input and compare drafts without changing the workbench."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any
from uuid import uuid4


ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import (
    PipelineError, batch_root, local_chat, now_iso, read_json, write_json_once,
)
from src.perception.segmentation.interview_simulation_state import valid_fact_value
from src.perception.segmentation.interview_topology import (
    FIELD_STATES, KNOWN_ASSERTIONS, TopologyValidationError, branching_nodes, choose_transition, normalize_topology,
)
from src.perception.segmentation.interview_topology_suggestion import (
    TopologySuggestionError, normalize_topology_suggestion, request_topology_suggestion, topology_suggestion_messages,
)
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


COMPARISONS = Path("review/topology_comparisons")


def input_revision(material: dict[str, Any]) -> str:
    content = json.dumps(material, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return hashlib.sha256(content.encode("utf-8")).hexdigest()


def export_packet(args: argparse.Namespace) -> None:
    service = InterviewWorkflowService(args.project_root)
    current, inputs, counts = service.prepare_topology_suggestion(args.batch_id)
    if service.get_topology(args.batch_id)["editing_revision"] != current["editing_revision"]:
        raise PipelineError("导出期间 SOP 或来源发生了变化，请重新导出。")
    packet = {
        "schema_version": 1, "batch_id": args.batch_id, "sop_version": current["sop_version"],
        "candidate_revision": current["candidate_revision"], "counts": counts,
        "system_prompt": topology_suggestion_messages(inputs)[0]["content"], "inputs": inputs,
    }
    packet["input_revision"] = input_revision(packet)
    path = batch_root(args.batch_id, args.project_root).resolve() / COMPARISONS / uuid4().hex / "topology_input.json"
    write_json_once(path, packet)
    print(f"{len(inputs['sop_nodes'])} 个节点 · {counts['transcript_excerpt_count']} 组脱敏摘录 · "
          f"{counts['knowledge_chunk_count']} 条已审核知识", file=sys.stderr)
    print(path)


def read_packet(path: Path, project_root: Path) -> dict[str, Any]:
    packet = read_json(path)
    if not isinstance(packet, dict) or packet.get("schema_version") != 1 or not isinstance(packet.get("batch_id"), str):
        raise PipelineError("请输入当前项目导出的拓扑材料 JSON。")
    comparison_root = batch_root(packet["batch_id"], project_root).resolve() / COMPARISONS
    if path.resolve().parent.parent != comparison_root or path.name != "topology_input.json":
        raise PipelineError("请使用导出时打印的服务器材料路径。")
    frozen = {key: value for key, value in packet.items() if key != "input_revision"}
    if packet.get("input_revision") != input_revision(frozen):
        raise PipelineError("材料内容与导出指纹不一致，请重新导出后在同一份材料上比较。")
    return packet


def run_baseline(args: argparse.Namespace) -> None:
    packet = read_packet(args.packet, args.project_root)
    inputs = packet["inputs"]
    messages = [
        {"role": "system", "content": packet["system_prompt"]},
        {"role": "user", "content": json.dumps(inputs, ensure_ascii=False)},
    ]
    path = args.packet.with_name("qwen_topology.json")
    if path.exists():
        print("复用本轮已记录的 Qwen 结果。", file=sys.stderr)
        print(path)
        return
    baseline = {"input_revision": packet["input_revision"], "model": args.model, "generated_at": now_iso()}
    try:
        topology, notes, branches, attempts = request_topology_suggestion(
            messages, inputs["sop_nodes"], inputs["fields"], inputs["sources"],
            lambda prompt: local_chat(args.llm_base_url, args.model, prompt, 120, 5000),
        )
    except TopologySuggestionError as exc:
        baseline.update(status="invalid", attempts=2, error=str(exc))
        try:
            topology = normalize_topology(exc.last_result, inputs["sop_nodes"], inputs["fields"])
        except TopologyValidationError:
            pass
        else:
            baseline.update(topology=topology, branch_node_ids=branching_nodes(topology, inputs["fields"]))
        print(str(exc), file=sys.stderr)
    else:
        baseline.update(status="valid", attempts=attempts, topology=topology, notes=notes, branch_node_ids=branches)
        print(f"Qwen 生成通过校验 · {len(branches)} 个可分流节点", file=sys.stderr)
    write_json_once(path, baseline)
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
    topology, notes, branches = normalize_topology_suggestion(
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
        "codex": {"topology": topology, "notes": notes, "branch_node_ids": branches},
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
    baseline = subcommands.add_parser("baseline", help="用同一份输入运行本机 Qwen")
    baseline.add_argument("--packet", required=True, type=Path)
    baseline.add_argument("--llm-base-url", default=os.environ.get("WOUNDCARE_LLM_BASE_URL") or "http://127.0.0.1:8001/v1")
    baseline.add_argument("--model", default=os.environ.get("WOUNDCARE_LLM_MODEL") or "qwen-vl-wound")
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
