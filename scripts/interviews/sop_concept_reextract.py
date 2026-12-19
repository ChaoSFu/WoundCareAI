#!/usr/bin/env python3
"""Plan or explicitly run an isolated local-only legacy annotation re-extraction."""

from __future__ import annotations

import argparse
import csv
import io
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import (
    PipelineError, batch_root, digest_file, extract_observation_chunks, manifest_for, read_json, read_jsonl,
    secure_mkdir, secure_write, validate_evidence, write_json,
)
from scripts.interviews.sop_concept_audit import LEGACY, SCHEMA, _output_directory, _source_path
from scripts.interviews.sop_concept_evidence import annotation_privacy_flags, read_transcript
from scripts.interviews.sop_dialogue_cases import APPROVALS, DEMO_ID
from src.perception.segmentation.interview_observations import load_concept_catalog, stable_observation_id


REEXTRACT_SCHEMA = "sop-legacy-reextraction/v1"
ITEM_FIELDS = (
    "kind", "concept_id", "observation", "question_intent", "answer_type", "directness",
    "source_type", "assertion_status", "effective_time", "temporal_status", "value", "unit",
)
CLEARANCE_COLUMNS = ("demo_id", "transcript_sha256", "privacy_status", "reviewer", "reviewed_at")


def _load_plan(args: argparse.Namespace) -> tuple[dict, dict, dict]:
    root = batch_root(args.batch_id, args.project_root).resolve()
    directory = args.audit_dir.resolve()
    manifest_path = directory / "audit_manifest.json"
    audit = read_json(manifest_path)
    manifest, entries = manifest_for(root)
    catalog = load_concept_catalog(args.project_root)
    if (not isinstance(audit, dict) or audit.get("schema") != SCHEMA or audit.get("batch_id") != args.batch_id
            or audit.get("corpus_manifest_sha256") != digest_file(manifest)
            or audit.get("v1_catalog_revision") != catalog["revision"]):
        raise ValueError("审计来源或冻结目录与当前批次不一致，请重新运行概念审计。")
    observations_path = directory / "normalized_observations.jsonl"
    if digest_file(observations_path) != audit["artifacts_sha256"]["normalized_observations.jsonl"]:
        raise ValueError("归一化侧车已变动，请重新运行概念审计。")
    flagged = {row["demo_id"] for row in read_jsonl(observations_path) if row.get("privacy_flags")}
    approvals = {row["demo_id"]: all(row.get(key) == "approved" for key in APPROVALS) for row in entries}
    legacy = {demo for demo, source in audit["sources"].items() if source["annotation_format"] == LEGACY}
    selected = sorted(set(args.demo_id or legacy))
    if not selected or any(demo not in legacy or not DEMO_ID.fullmatch(demo) for demo in selected):
        raise ValueError("请选择审计中存在的旧版标注录音。")
    plan = {"schema": REEXTRACT_SCHEMA, "batch_id": args.batch_id, "source_audit_sha256": digest_file(manifest_path),
            "catalog_revision": catalog["revision"], "protocol_sha256": digest_file(ROOT / "scripts/interviews/offline_sop_pipeline.py"),
            "segments_per_chunk": args.segments_per_chunk, "max_completion_tokens_per_request": args.max_tokens, "sources": {}}
    batches = {}
    for demo in selected:
        source = audit["sources"][demo]
        transcript = read_transcript(_source_path(root, f"redaction/{demo}.jsonl"), demo, approvals.get(demo, False))
        if (transcript.sha256 != source["transcript_sha256"]
                or digest_file(_source_path(root, f"annotations/{demo}.json")) != source["annotation_sha256"]):
            raise ValueError(f"{demo} 输入已变更，请重新审计。")
        groups = defaultdict(list)
        for key, item in transcript.by_id.items():
            row = item["row"]
            if row["deidentified_text"].strip():
                groups[item["encounter"]].append({
                    "segment_id": key, "speaker_role": row.get("speaker_role", "unknown"), "text": row["deidentified_text"],
                })
        blocked = transcript.issue or ("privacy_flags_present" if transcript.risks or demo in flagged else None)
        chunks = sum((len(rows) + args.segments_per_chunk - 1) // args.segments_per_chunk for rows in groups.values())
        plan["sources"][demo] = {
            "transcript_sha256": transcript.sha256, "legacy_annotation_sha256": source["annotation_sha256"],
            "status": blocked or "waiting_for_human_clearance", "base_chunks": chunks,
            "input_transcript_characters": sum(len(segment["text"]) for rows in groups.values() for segment in rows),
            "response_budget_no_retries": chunks * args.max_tokens,
        }
        if not blocked:
            batches[demo] = groups
    return plan, batches, catalog


def _verify_clearance(path: Path, plan: dict, batches: dict) -> str:
    revision = digest_file(path)
    selected = set(plan["sources"])
    approved = set()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if not set(CLEARANCE_COLUMNS).issubset(reader.fieldnames or ()):
            raise ValueError("隐私审核 CSV 缺少必要列。")
        for row in reader:
            demo = row["demo_id"]
            if demo not in selected:
                continue
            if (demo not in batches or demo in approved or row["privacy_status"] != "approved_for_local_reextraction"
                    or row["transcript_sha256"] != plan["sources"][demo]["transcript_sha256"]
                    or not (row["reviewer"] or "").strip() or not (row["reviewed_at"] or "").strip()):
                raise ValueError(f"{demo} 仍有隐私问题，或缺少对应输入版本的人工审核。")
            approved.add(demo)
    if selected != approved or digest_file(path) != revision:
        raise ValueError("选中的录音尚未全部完成对应版本的隐私审核。")
    return revision


def _run(args: argparse.Namespace, out: Path, plan: dict, batches: dict, catalog: dict) -> None:
    for demo, groups in batches.items():
        items = []
        rejected = 0
        for encounter, segments in groups.items():
            for offset in range(0, len(segments), args.segments_per_chunk):
                chunk = segments[offset:offset + args.segments_per_chunk]
                for inputs, candidates in extract_observation_chunks(args, demo, encounter, catalog["concepts"], chunk):
                    literal = {(demo, row["segment_id"]): row["text"] for row in inputs}
                    for raw in candidates:
                        refs = raw.get("evidence") if isinstance(raw, dict) else None
                        evidence = validate_evidence(refs, literal)
                        if not evidence or len(evidence) != len(refs) or annotation_privacy_flags(raw):
                            rejected += 1
                            continue
                        item = {key: raw.get(key) for key in ITEM_FIELDS}
                        item.update({"demo_id": demo, "encounter_id": encounter, "evidence": evidence})
                        item["observation_id"] = stable_observation_id(demo, len(items), item)
                        items.append(item)
        target = out / "annotations" / f"{demo}.json"
        write_json(target, {
            "schema": REEXTRACT_SCHEMA, "demo_id": demo, "encounter_ids": list(groups), "items": items,
            "status": "candidate", "concept_catalog_revision": catalog["revision"], "extractor_model": args.model,
            "legacy_source": plan["sources"][demo], "rejected_candidates": rejected,
        })
        plan["sources"][demo]["output_annotation_sha256"] = digest_file(target)
        plan["sources"][demo]["output_candidates"] = len(items)
        plan["sources"][demo]["privacy_or_literal_rejections"] = rejected
    plan["model"] = args.model
    plan["model_revision"] = args.model_revision
    write_json(out / "reextraction_manifest.json", plan)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("plan", "run"))
    parser.add_argument("--project-root", type=Path, default=ROOT)
    parser.add_argument("--batch-id", default="demo_2026_11_17_all")
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--demo-id", action="append")
    parser.add_argument("--segments-per-chunk", type=int, default=40)
    parser.add_argument("--max-tokens", type=int, default=5000)
    parser.add_argument("--timeout", type=int, default=240)
    parser.add_argument("--privacy-clearance", type=Path)
    parser.add_argument("--llm-base-url", default="http://127.0.0.1:8001/v1")
    parser.add_argument("--model")
    parser.add_argument("--model-revision", default="unverified")
    args = parser.parse_args()
    try:
        if min(args.segments_per_chunk, args.max_tokens, args.timeout) < 1:
            raise ValueError("分段参数、输出上限和超时必须为正整数。")
        out = _output_directory(args.project_root, args.batch_id, args.out)
        plan, batches, catalog = _load_plan(args)
        if args.mode == "run":
            if not args.model or not args.privacy_clearance:
                raise ValueError("重新抽取须提供本机模型及人工隐私审核文件。")
            plan["privacy_clearance_sha256"] = _verify_clearance(args.privacy_clearance, plan, batches)
        secure_mkdir(out.parent)
        out.mkdir(mode=0o700, exist_ok=False)
        write_json(out / "plan.json", plan)
        if args.mode == "plan":
            stream = io.StringIO(newline="")
            writer = csv.DictWriter(stream, fieldnames=CLEARANCE_COLUMNS)
            writer.writeheader()
            for demo in batches:
                writer.writerow({"demo_id": demo, "transcript_sha256": plan["sources"][demo]["transcript_sha256"]})
            secure_write(out / "privacy_clearance.csv", "\ufeff" + stream.getvalue())
        else:
            _run(args, out, plan, batches, catalog)
    except (OSError, TypeError, KeyError, ValueError, PipelineError) as exc:
        print(f"旧版标注重新抽取 · {exc}", file=sys.stderr)
        return 1
    print(json.dumps({"recordings": len(plan["sources"]), "base_chunks": sum(row["base_chunks"] for row in plan["sources"].values()),
                      "waiting_for_human_clearance": len(batches), "out": str(out)}, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
