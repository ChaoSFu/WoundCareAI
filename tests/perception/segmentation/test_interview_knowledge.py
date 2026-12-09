from __future__ import annotations

import argparse
import csv
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.interviews import offline_sop_pipeline as pipeline
from src.perception.segmentation.interview_knowledge import (
    KNOWLEDGE_BASE_ENV, KNOWLEDGE_BASE_PATH, MAX_MATCHES, knowledge_rebuild_reason, load_knowledge_base,
    retrieve_knowledge,
)
from src.perception.segmentation.interview_sop import SOP_CANDIDATE, SOP_REVIEW
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


def chunk(chunk_id: str = "example.location", **fields) -> dict:
    return {
        "chunk_id": chunk_id,
        "title": "合成资料示例",
        "source_version": "example-1",
        "locator": "示例第 1 节",
        "text": "示例：描述伤口部位时保留左侧或右侧。",
        "review_status": "approved",
        "reviewer": "mock reviewer",
        "reviewed_at": "2026-11-20",
        "concept_ids": ["wound.location"],
        **fields,
    }


class InterviewKnowledgeTests(unittest.TestCase):
    def setUp(self) -> None:
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name)
        self.corpus_file = self.project / KNOWLEDGE_BASE_PATH
        environment = patch.dict(os.environ, {KNOWLEDGE_BASE_ENV: ""})
        environment.start()
        self.addCleanup(environment.stop)

    def write_corpus(self, *chunks: dict) -> None:
        pipeline.write_json(self.corpus_file, {"schema_version": 1, "chunks": list(chunks)})

    def test_optional_corpus_uses_single_configuration_source(self):
        self.assertEqual(load_knowledge_base(self.project), {"revision": None, "chunks": []})
        self.assertEqual(knowledge_rebuild_reason(self.project, {"nodes": []}), "")
        with patch.dict(os.environ, {KNOWLEDGE_BASE_ENV: "other.json"}):
            with self.assertRaisesRegex(ValueError, "文件不存在"):
                load_knowledge_base(self.project)
            pipeline.write_json(self.project / "other.json", {"schema_version": 1, "chunks": [chunk()]})
            self.assertEqual(len(load_knowledge_base(self.project)["chunks"]), 1)
        self.assertEqual(load_knowledge_base(self.project)["chunks"], [])

    def test_hash_is_stable_for_unreviewed_changes_and_detects_approved_edits(self):
        self.write_corpus(chunk("pending.item", review_status="pending"))
        self.assertEqual(knowledge_rebuild_reason(self.project, {"nodes": []}), "")
        self.write_corpus(chunk(), chunk("pending.item", review_status="pending"))
        first = load_knowledge_base(self.project)
        candidate = {"knowledge_retrieval": {"revision": first["revision"]}}
        self.write_corpus(chunk("pending.item", review_status="rejected", text="草稿被编辑"), chunk())
        self.assertEqual(knowledge_rebuild_reason(self.project, candidate), "")
        self.write_corpus(chunk(text="合成资料修订。"))
        self.assertIn("版本已变化", knowledge_rebuild_reason(self.project, candidate))
        self.assertIn("版本已变化", knowledge_rebuild_reason(self.project, {"nodes": []}))

    def test_rank_by_reviewed_tags_then_label_without_unapproved_content(self):
        self.write_corpus(
            chunk("a.pending", review_status="pending"),
            chunk("b.related", concept_ids=[], title="伤口部位"),
            chunk("c.unrelated", concept_ids=["wound.onset"]),
            chunk("z.tagged"),
            chunk("too_generic", concept_ids=[], title="伤口记录", text="示例。"),
        )
        result = retrieve_knowledge(load_knowledge_base(self.project), {"wound.location"}, [
            {"concept_id": "wound.location", "label": "伤口部位"},
        ])
        self.assertEqual([item["chunk_id"] for item in result], ["z.tagged", "b.related"])

    def test_retrieval_budget_covers_additional_concepts_before_repeating_matches(self):
        common = ["wound.location", "wound.onset"]
        self.write_corpus(
            *(chunk(f"common.item_{i:02d}", concept_ids=common) for i in range(MAX_MATCHES + 1)),
            chunk("extra.dressing", concept_ids=["care.dressing"]),
            chunk("extra.medications", concept_ids=[], title="当前用药", text="核对当前用药。"),
            chunk("extra.pending", concept_ids=["patient.preference"], review_status="pending"),
        )
        concepts = [
            {"concept_id": "wound.location", "label": "伤口部位"},
            {"concept_id": "wound.onset", "label": "发现时间"},
            {"concept_id": "care.dressing", "label": "换药记录"},
            {"concept_id": "medications.current", "label": "当前用药"},
            {"concept_id": "patient.preference", "label": "患者偏好"},
        ]
        result = retrieve_knowledge(load_knowledge_base(self.project),
                                    {concept["concept_id"] for concept in concepts}, concepts)
        self.assertEqual([item["chunk_id"] for item in result], [
            "common.item_00", "extra.dressing", "extra.medications",
            *(f"common.item_{i:02d}" for i in range(1, MAX_MATCHES - 2)),
        ])
        self.assertEqual(result[1]["matched_concept_ids"], ["care.dressing"])
        self.assertEqual(result[2]["matched_concept_ids"], ["medications.current"])

    def test_malformed_approval_is_rejected(self):
        for bad, message in (
            ([chunk(), chunk()], "重复"),
            ([chunk(reviewer="")], "reviewer"),
            ([chunk(reviewed_at="下周")], "ISO"),
            ([chunk(source_url="javascript:alert(1)")], "HTTP"),
        ):
            with self.subTest(message=message):
                self.write_corpus(*bad)
                with self.assertRaisesRegex(ValueError, message):
                    load_knowledge_base(self.project)

    def test_cli_import_adds_pending_content_and_preserves_existing_reviews(self):
        active = self.project / "custom.json"
        incoming = self.project / "incoming.json"
        original = chunk(source_id=1)
        pipeline.write_json(active, {
            "schema_version": 1, "chunks": [original],
            "source_index": [{"source_id": 1, "title": "第一份资料"}],
        })
        pipeline.write_json(incoming, {
            "schema_version": 1,
            "chunks": [chunk(text="不同的候选摘要"), chunk("new.source", source_id=1)],
            "source_index": [{"source_id": 1, "title": "第二份资料"}],
        })
        command = ["knowledge-import", "--project-root", str(self.project), "--input", str(incoming)]
        with patch.dict(os.environ, {KNOWLEDGE_BASE_ENV: str(active)}):
            before = load_knowledge_base(self.project)
            self.assertEqual(pipeline.main(command), 0)
            self.assertEqual(load_knowledge_base(self.project), before)
            imported = pipeline.read_json(active)
            self.assertEqual(imported["chunks"][0], original)
            new_chunk = imported["chunks"][1]
            self.assertEqual((new_chunk["review_status"], new_chunk["reviewer"]), ("pending", ""))
            self.assertNotEqual(new_chunk["source_id"], original["source_id"])
            self.assertEqual(imported["source_index"][1]["source_id"], new_chunk["source_id"])
            content = active.read_bytes()
            self.assertEqual(pipeline.main(command), 0)
            self.assertEqual(active.read_bytes(), content)

    def test_cli_review_changes_only_explicit_existing_chunks(self):
        self.write_corpus(chunk("pending.a", review_status="pending"), chunk("pending.b", review_status="pending"))
        command = ["knowledge-review", "--project-root", str(self.project), "--status", "approved",
                   "--reviewer", "synthetic reviewer", "--chunk-id"]
        previous = self.corpus_file.read_bytes()
        self.assertEqual(pipeline.main([*command, "pending.a", "missing.chunk"]), 2)
        self.assertEqual(self.corpus_file.read_bytes(), previous)
        self.assertEqual(pipeline.main([*command, "pending.a"]), 0)
        approved = load_knowledge_base(self.project)["chunks"]
        self.assertEqual([record["chunk_id"] for record in approved], ["pending.a"])
        self.assertEqual(approved[0]["reviewer"], "synthetic reviewer")
        self.assertTrue(approved[0]["reviewed_at"])

    def ready_batch(self) -> tuple[Path, argparse.Namespace, dict]:
        batch = "knowledge_demo"
        root = pipeline.batch_root(batch, self.project)
        pipeline.save_manifest(root / "corpus_manifest.csv", [{
            "demo_id": "demo_001", "authorization_status": "approved", "transcript_status": "approved",
            "redaction_status": "approved", "annotation_status": "complete",
        }])
        pipeline.write_jsonl(root / "redaction" / "demo_001.jsonl", [
            {"segment_id": "s01", "deidentified_text": "伤口在左脚"},
            {"segment_id": "s02", "deidentified_text": "约两周"},
        ])
        quote = {"demo_id": "demo_001", "segment_id": "s01", "quote": "左脚"}
        pipeline.write_json(root / "annotations" / "demo_001.json", {"items": [
            {"concept_id": "wound.location", "observation": "伤口在左脚", "evidence": [quote]},
            {"concept_id": "wound.onset", "observation": "大约两周前发现", "evidence": [
                {"demo_id": "demo_001", "segment_id": "s02", "quote": "约两周"},
            ]},
        ]})
        service = InterviewWorkflowService(self.project)
        state = service.get_observations(batch)
        service.save_observation_reviews(batch, [
            {"observation_id": item["observation_id"], "decision": "approve"} for item in state["items"]
        ], state["revision"], state["source_revision"])
        args = argparse.Namespace(project_root=self.project, batch_id=batch, llm_base_url="http://127.0.0.1",
                                  model="mock", timeout=1, max_tokens=1000)
        return root, args, {
            "question_id": "Q01", "candidate_question": "伤口在哪一侧？",
            "concept_ids": ["wound.location"], "evidence": [quote],
        }

    def test_draft_persists_verifiable_knowledge_without_replacing_observation_evidence(self):
        root, args, node = self.ready_batch()
        self.write_corpus(
            chunk(source_url="https://example.org/reference"),
            chunk("example.time", concept_ids=["wound.onset"], text="示例：记录首次发现时间。"),
            chunk("example.pending", review_status="pending"),
        )
        answer = {
            "nodes": [
                {**node, "knowledge_evidence": [
                    {"chunk_id": "example.location", "quote": "保留左侧或右侧", "title": "模型伪造标题"},
                    {"chunk_id": "example.location", "quote": "伪造引文"},
                    {"chunk_id": "example.time", "quote": "记录首次发现时间"},
                    {"chunk_id": "example.pending", "quote": "保留左侧或右侧"},
                ], "branch_rules": {"Q01": "stop"}},
                {**node, "question_id": "Q02", "evidence": [], "knowledge_evidence": [
                    {"chunk_id": "example.location", "quote": "保留左侧或右侧"},
                ]},
            ],
            "topology": {"approved": True},
            "automation_enabled": True,
        }
        with patch.object(pipeline, "local_chat", return_value=answer) as model:
            pipeline.cmd_build_sop(args)
        model_input = json.loads(model.call_args.args[2][1]["content"])
        self.assertEqual([item["chunk_id"] for item in model_input["reviewed_knowledge_chunks"]],
                         ["example.location", "example.time"])
        draft = pipeline.read_json(root / SOP_CANDIDATE)
        self.assertEqual(draft["knowledge_retrieval"]["status"], "retrieved")
        self.assertFalse(draft["automation_enabled"])
        self.assertNotIn("topology", draft)
        self.assertEqual([record["question_id"] for record in draft["nodes"]], ["Q01"])
        self.assertNotIn("branch_rules", draft["nodes"][0])
        ref, = draft["nodes"][0]["evidence"]
        self.assertEqual({field: ref[field] for field in ("demo_id", "segment_id", "quote")}, node["evidence"][0])
        self.assertEqual(draft["nodes"][0]["knowledge_evidence"], [{
            "chunk_id": "example.location", "quote": "保留左侧或右侧", "title": "合成资料示例",
            "source_version": "example-1", "locator": "示例第 1 节", "reviewer": "mock reviewer",
            "reviewed_at": "2026-11-20", "source_url": "https://example.org/reference",
        }])
        pipeline.cmd_review_pack(args)
        with (root / SOP_REVIEW).open(encoding="utf-8-sig", newline="") as handle:
            self.assertEqual(json.loads(next(csv.DictReader(handle))["knowledge_evidence"]),
                             draft["nodes"][0]["knowledge_evidence"])

    def test_corpus_change_during_model_call_does_not_publish(self):
        root, args, node = self.ready_batch()
        self.write_corpus(chunk())

        def update_corpus(*_args):
            self.write_corpus(chunk(text="合成资料已修订。"))
            return {"nodes": [node]}

        with patch.object(pipeline, "local_chat", side_effect=update_corpus):
            with self.assertRaisesRegex(pipeline.PipelineError, "生成期间专业知识库已变化"):
                pipeline.cmd_build_sop(args)
        self.assertFalse((root / SOP_CANDIDATE).exists())

    def test_adding_approved_knowledge_requires_explicit_rebuild_and_preserves_old_draft(self):
        root, args, node = self.ready_batch()
        service = InterviewWorkflowService(self.project)
        self.write_corpus(chunk(review_status="pending"))
        with patch.object(pipeline, "local_chat", return_value={"nodes": [node]}):
            pipeline.cmd_build_sop(args)
        pipeline.cmd_review_pack(args)
        active = root / SOP_CANDIDATE
        previous_bytes = active.read_bytes()
        old_session = service.start_simulation(args.batch_id)
        self.assertFalse(service.get_sop(args.batch_id)["needs_rebuild"])
        self.write_corpus(chunk())
        self.assertIn("知识库", service.get_sop(args.batch_id)["stale_reason"])
        with self.assertRaisesRegex(ValueError, "重新生成 SOP"):
            service.start_simulation(args.batch_id)
        with self.assertRaisesRegex(pipeline.PipelineError, "已有 SOP"):
            pipeline.cmd_build_sop(args)
        args.rebuild = True
        with patch.object(pipeline, "local_chat", return_value={"nodes": [node]}):
            pipeline.cmd_build_sop(args)
        generated = service.get_sop(args.batch_id)
        self.assertEqual(generated["provenance_status"], "current")
        self.assertEqual(generated["candidate"]["knowledge_retrieval"]["status"], "retrieved")
        archived = root / "review" / "sop_revisions" / generated["candidate"]["previous_archive_id"]
        self.assertEqual((archived / SOP_CANDIDATE).read_bytes(), previous_bytes)
        self.assertEqual(service.get_simulation(args.batch_id, old_session["session_id"])["protocol_revision"],
                         old_session["protocol_revision"])


if __name__ == "__main__":
    unittest.main()
