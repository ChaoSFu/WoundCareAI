#!/usr/bin/env python3
"""Diagnose annotation-to-trajectory losses and prepare controlled review sheets."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import (
    PipelineError, batch_root, digest_file, manifest_for, read_json, read_jsonl, secure_write, write_json,
)
from scripts.interviews.sop_dialogue_cases import APPROVALS, DEMO_ID
from src.perception.segmentation.interview_dialogue_flow import discover_dialogue_flow
from src.perception.segmentation.interview_encounters import group_encounters
from src.perception.segmentation.interview_observations import (
    get_observations, load_concept_catalog, stable_observation_id,
)
from src.perception.segmentation.interview_sop import SOP_CANDIDATE, qualify_sop_evidence, sop_input_observations


_FORMATS = ("legacy_without_encounter_metadata", "with_encounter_metadata")
_KINDS = {"question", "answer", "clinician_observation", "plan", "decision", "handoff", "missing_information"}
_SOURCES = {"patient_report", "caregiver_report", "clinician_observation", "clinician_statement"}
_FLOW_COUNTS = ("recording_count", "encounter_count", "traced_recording_count", "traced_encounter_count",
                "question_count", "paired_answer_count", "unmapped_question_count")
_EXCLUSIONS = (
    "non_question_answer", "inferred", "answer_unmapped", "answer_invalid_assertion", "source_role",
    "no_evidence", "malformed_reference", "segment_unavailable", "quote_not_found", "quote_ambiguous",
    "speaker_role", "encounter_mismatch",
)
_STAGE_COUNTS = (
    "input_observations", "input_question", "input_answer", "anchored_question_events", "anchored_answer_events",
    "deduplicated_events", "overlapping_questions_merged", "multi_concept_boundaries_unresolved",
    "linked_answer_events", "conflicting_paired_questions",
)
_REVIEW_COUNTS = (
    "candidate_answer_invalid_assertion", "candidate_source_speaker_mismatch_references",
    "questions_only_out_of_window_answers", "unlinked_answers_with_related_question", "possible_spontaneous_answers",
)
_FILES_ERRORS = (OSError, ValueError, TypeError, KeyError, PipelineError)


def _flow_counts(items: list[dict], transcripts: dict[str, list[dict]]) -> dict:
    counter: Counter[str] = Counter()
    flow = discover_dialogue_flow(items, transcripts, diagnostics=counter)
    return {
        "denominators_and_results": {**{key: counter[key] for key in _STAGE_COUNTS},
                                    **{key: flow[key] for key in _FLOW_COUNTS}},
        "first_exclusions_by_observation": {reason: counter[f"excluded_{reason}"] for reason in _EXCLUSIONS},
        "overlapping_diagnostic_counts": {key: counter[key] for key in _REVIEW_COUNTS},
    }


def _candidate_hint(item: dict, concepts: dict[str, dict]) -> tuple[str, str]:
    proposed = item.get("concept_id")
    raw = proposed.strip().casefold() if isinstance(proposed, str) else ""
    if item.get("kind") in ("clinician_observation", "plan", "decision", "handoff", "missing_information"):
        return "possible_non_interview_information", ""
    normalized = re.sub(r"[._\-\s]", "", raw)
    identical = [field for field, spec in concepts.items()
                 if raw and (raw == str(spec.get("label") or "").casefold()
                             or normalized == re.sub(r"[._\-\s]", "", field.casefold()))]
    if len(identical) == 1:
        return "possible_synonym", identical[0]
    parents = [field for field in concepts if raw.startswith(f"{field.casefold()}.")]
    if parents:
        return "possible_subfield", max(parents, key=len)
    if re.fullmatch(r"[a-z][a-z_]*(\.[a-z][a-z0-9_]*)+", raw):
        return "possible_new_concept", ""
    return "undetermined", ""


def _category(value: object, allowed: set[str]) -> str:
    return value if isinstance(value, str) and value in allowed else "unknown"


def _archive_counts(root: Path) -> dict:
    path = root / SOP_CANDIDATE
    if not path.is_file():
        return {"status": "unavailable"}
    try:
        candidate = read_json(path)
        flow = candidate.get("dialogue_flow") if isinstance(candidate, dict) else None
        if not isinstance(flow, dict):
            return {"status": "no_flow"}
        return {"status": "recorded", "candidate_sha256": digest_file(path),
                "counts": {key: flow[key] for key in _FLOW_COUNTS if type(flow.get(key)) is int}}
    except _FILES_ERRORS:
        return {"status": "invalid"}


def audit_trajectory(project_root: Path, batch_id: str) -> tuple[dict, list[dict], list[dict]]:
    root = batch_root(batch_id, project_root)
    manifest, rows = manifest_for(root)
    identifiers = [row.get("demo_id", "") for row in rows]
    if len(set(identifiers)) != len(identifiers) or not all(DEMO_ID.fullmatch(i) for i in identifiers):
        raise ValueError("清单录音编号无效或重复。")
    catalog = load_concept_catalog(project_root)
    concepts = {item["concept_id"]: item for item in catalog["concepts"]}
    if not concepts:
        raise ValueError("概念目录为空。")
    by_format = {key: [] for key in _FORMATS}
    annotations, transcripts, source_hashes = {}, {}, {}
    issues: Counter[str] = Counter()
    observation_counts: Counter[str] = Counter()
    candidates = []
    for row in rows:
        demo = row["demo_id"]
        if not all(row.get(key) == "approved" for key in APPROVALS):
            issues["source_approval_missing"] += 1
            continue
        transcript_path = root / "redaction" / f"{demo}.jsonl"
        try:
            segments = read_jsonl(transcript_path)
            group_encounters(demo, segments, stored=True)
            ids = [segment["segment_id"] for segment in segments]
            if not all(isinstance(value, str) and value for value in ids) or len(set(ids)) != len(ids):
                raise ValueError("invalid segment identifiers")
            transcript_hash = digest_file(transcript_path)
        except _FILES_ERRORS:
            issues["verified_transcript_invalid" if transcript_path.exists() else "verified_transcript_missing"] += 1
        else:
            transcripts[demo] = segments
            source_hashes.setdefault(demo, {})["deidentified_transcript_sha256"] = transcript_hash
        annotation_path = root / "annotations" / f"{demo}.json"
        try:
            annotation = read_json(annotation_path)
            items = annotation["items"]
            if not isinstance(items, list) or not all(isinstance(item, dict) for item in items):
                raise ValueError("invalid annotation items")
            annotation_hash = digest_file(annotation_path)
        except _FILES_ERRORS:
            issues["annotation_invalid" if annotation_path.exists() else "annotation_missing"] += 1
            continue
        mode = ("with_encounter_metadata" if "encounter_ids" in annotation or any(item.get("encounter_id") for item in items)
                else "legacy_without_encounter_metadata")
        by_format[mode].append(demo)
        sequence = []
        for index, item in enumerate(items):
            proposed = item.get("concept_id")
            registered = isinstance(proposed, str) and proposed in concepts
            sequence.append({**item, "demo_id": demo, "concept_id": proposed if registered else None})
            if registered:
                observation_counts[proposed] += 1
                continue
            category, suggestion = _candidate_hint(item, concepts)
            candidates.append({
                "demo_id": demo, "annotation_item": index + 1,
                "observation_id": stable_observation_id(demo, index, item), "annotation_format": mode,
                "kind": _category(item.get("kind"), _KINDS),
                "source_type": _category(item.get("source_type"), _SOURCES),
                "candidate_category": category, "suggested_registered_field": suggestion,
                "evidence_source": "model_annotation_from_corpus", "review_status": "pending",
                "review_category": "", "review_concept_id": "", "reviewer": "", "review_reason": "",
            })
        annotations[demo] = sequence
        source_hashes.setdefault(demo, {})["annotation_sha256"] = annotation_hash

    baseline: dict = {"status": "unavailable"}
    if len(transcripts) == len(rows) and rows:
        try:
            state = get_observations(project_root, batch_id)
            eligible = sop_input_observations(state, include_pending=True)
            qualified = qualify_sop_evidence(eligible, transcripts)
            baseline = {"status": "computed_from_stored_annotations_only",
                        "source_revision": state["source_revision"], "eligible_observations": len(eligible),
                        "qualified_observations": len(qualified)}
        except _FILES_ERRORS:
            issues["qualified_source_unavailable"] += 1
    scope = {"all": sorted(annotations.keys() | transcripts.keys()), **by_format}
    groups = {}
    for label, demos in scope.items():
        selected = set(demos)
        texts = {demo: transcripts[demo] for demo in demos if demo in transcripts}
        items = [observation for demo in demos for observation in annotations.get(demo, [])]
        group = {
            "annotation_recordings": len(selected.intersection(annotations)), "transcript_recordings": len(texts),
            "unregistered_observations": sum(item["concept_id"] is None for item in items),
            "raw_annotation_trace": _flow_counts(items, texts),
        }
        if baseline["status"] == "computed_from_stored_annotations_only":
            group["qualified_annotation_trace"] = _flow_counts(
                [item for item in qualified if item["demo_id"] in selected], texts,
            )
            group["selection_counts"] = {
                "all_annotations": len(items), "review_and_provenance_eligible": sum(item["demo_id"] in selected for item in eligible),
                "qualified_evidence": sum(item["demo_id"] in selected for item in qualified),
            }
        groups[label] = group
    fields = [{
        "concept_id": concept, "label": spec.get("label") or concept, "catalog_definition": spec.get("definition", ""),
        "catalog_version": catalog["version"], "definition_source": "development_catalog",
        "corpus_annotated_observation_count": observation_counts[concept],
        "corpus_source_type": "model_annotation_from_corpus", "guideline_reference": "", "expert_knowledge_reference": "",
        "clinical_priority": "", "applicability": "", "sufficient_answer": "", "necessary_followup": "",
        "reuse_conditions": "", "review_status": "pending", "reviewer": "", "review_reason": "",
    } for concept, spec in concepts.items()]
    return {
        "schema": "sop-trajectory-audit/v1", "batch_id": batch_id,
        "status": "partial" if issues or not rows else "computed", "manifest_sha256": digest_file(manifest),
        "audit_code_sha256": digest_file(Path(__file__)),
        "flow_code_sha256": digest_file(ROOT / "src/perception/segmentation/interview_dialogue_flow.py"),
        "manifest_recordings": len(rows), "catalog_revision": catalog["revision"],
        "annotation_recordings": len(annotations), "approved_transcript_recordings": len(transcripts),
        "source_file_issues": dict(issues), "source_hashes_by_recording": source_hashes, "groups": groups,
        "qualifier_replay": baseline, "archived_sop_dialogue_flow": _archive_counts(root),
        "candidate_category_counts": dict(Counter(row["candidate_category"] for row in candidates)),
    }, candidates, fields


def _write_csv(path: Path, rows: list[dict], columns: tuple[str, ...]) -> None:
    stream = io.StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=columns)
    writer.writeheader()
    writer.writerows(rows)
    secure_write(path, "\ufeff" + stream.getvalue())


def write_audit(project_root: Path, batch_id: str, out: Path) -> dict:
    result, candidates, fields = audit_trajectory(project_root, batch_id)
    out.mkdir(parents=True, mode=0o700, exist_ok=False)
    write_json(out / "trajectory_diagnostics.json", result)
    _write_csv(out / "concept_discovery_review.csv", candidates, (
        "demo_id", "annotation_item", "observation_id", "annotation_format", "kind", "source_type",
        "candidate_category", "suggested_registered_field", "evidence_source", "review_status", "review_category",
        "review_concept_id", "reviewer", "review_reason",
    ))
    _write_csv(out / "clinical_field_review.csv", fields, tuple(fields[0]))
    lines = ["# 问诊轨迹诊断", "", f"清单 {result['manifest_recordings']} 份，"
             f"观察标注 {result['annotation_recordings']} 份，读取通过复核的脱敏稿 {result['approved_transcript_recordings']} 份。",
             "", "| 分组 | 标注份数 | 原始问题 | 原始回答 | 对齐后已映射问题 | 配对问题 | 未登记观察 |",
             "| --- | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for label, group in result["groups"].items():
        counts = group["raw_annotation_trace"]["denominators_and_results"]
        lines.append(f"| {label} | {group['annotation_recordings']} | {counts['input_question']} | {counts['input_answer']} | "
                     f"{counts['question_count']} | {counts['paired_answer_count']} | {group['unregistered_observations']} |")
    raw = result["groups"]["all"]["raw_annotation_trace"]
    stage = raw["denominators_and_results"]
    excluded = raw["first_exclusions_by_observation"]
    flagged = raw["overlapping_diagnostic_counts"]
    lines.extend([
        "", "上表从已授权的结构化观察开始。JSON 另列经当前工程筛选后的轨迹，以及可读的历史草案轨迹。",
        "历史草案也可能使用当时额外从全批脱敏稿抽取的话轮。当前诊断使用已有文件。",
        "", "## 匹配机制核查", "",
        f"- 引文位置不唯一导致 {excluded['quote_ambiguous']} 条观察在定位阶段首个被排除。"
        "回看有片段内重复的样本时，可测试附加位置证据的匹配方式。",
        f"- {stage['overlapping_questions_merged']} 个重叠问题事件被合并，其中 "
        f"{stage['multi_concept_boundaries_unresolved']} 个边界因不同已映射概念变为未解析。"
        "复合提问可按人工标注的问句边界另行评测。",
        f"- {flagged['questions_only_out_of_window_answers']} 个问题同次问诊有同字段回答而未进入其回答窗口。"
        f"{flagged['possible_spontaneous_answers']} 个未链接回答事件提示可能的主动披露。"
        "先审核先答后问、跨主题回复及被打断的问句。",
        "- 目前只在同次问诊按完全相同的概念编号匹配。前序字段仅反映已有且无冲突的明确断言。"
        "新匹配算法应以人工标注的问答关联对比较精确率和召回率。",
        "", "## 计数口径", "",
        "首个排除原因按观察计数。去重、重叠合并与配对分别按事件或问题计数。候选诊断可重叠，"
        "其中来源与说话者不同的提示按到达对应检查的证据引用计数。",
        "同字段窗口不匹配按未关联的问题或回答事件分别计数。可能主动披露的回答按未关联事件计数，"
        "包括早于第一个同字段问题或没有同字段问题的回答。",
        "",
        "两张审核表仅提供编号、已登记概念及待审候选类型。临床充分性、适用范围和是否复用由医护填写。", "",
    ])
    secure_write(out / "trajectory_diagnostics.md", "\n".join(lines))
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-root", type=Path, default=ROOT, help="语料所在项目根目录。")
    parser.add_argument("--batch-id", default="demo_2026_11_17_all")
    parser.add_argument("--out", type=Path, required=True, help="新的诊断输出目录。")
    args = parser.parse_args()
    try:
        report = write_audit(args.project_root, args.batch_id, args.out)
    except _FILES_ERRORS as error:
        parser.exit(1, f"问诊轨迹诊断失败 · {error}\n")
    print(f"{report['status']} · {report['annotation_recordings']}/{report['manifest_recordings']} 份标注 · "
          f"{args.out / 'trajectory_diagnostics.md'}")


if __name__ == "__main__":
    main()
