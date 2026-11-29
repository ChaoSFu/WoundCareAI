"""Regression tests for reviewed observation provenance and SOP build gates."""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.interviews import offline_sop_pipeline as pipeline
from src.perception.segmentation.interview_observations import (
    accepted_observations,
    get_observations,
    load_concept_catalog,
    save_observation_reviews,
)


class ObservationReviewTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.project = Path(self.temp.name)
        self.batch_id = "demo_test"
        self.root = pipeline.batch_root(self.batch_id, self.project)
        self.rows = [{"demo_id": "demo_001", "authorization_status": "approved", "transcript_status": "approved",
                      "redaction_status": "approved", "annotation_status": "complete"}]
        pipeline.save_manifest(self.root / "corpus_manifest.csv", self.rows)
        self.item = {"kind": "answer", "concept_id": "wound.location", "observation": "患者说伤口在左脚",
                     "directness": "direct", "evidence": [{"demo_id": "demo_001", "segment_id": "s01", "quote": "左脚"}]}
        self.annotation_path = self.root / "annotations" / "demo_001.json"
        pipeline.write_json(self.annotation_path, {"demo_id": "demo_001", "status": "candidate", "items": [self.item]})
        pipeline.write_jsonl(self.root / "redaction" / "demo_001.jsonl", [{"segment_id": "s01", "deidentified_text": "伤口在左脚，出现两周"}])

    def state(self):
        return get_observations(self.project, self.batch_id)

    def review(self, decision="approve", **updates):
        state = self.state()
        return save_observation_reviews(self.project, self.batch_id,
            [{"observation_id": state["items"][0]["observation_id"], "decision": decision, **updates}],
            "tester", expected_revision=state["revision"])

    def test_legacy_reads_are_stable_and_do_not_rewrite_annotations(self):
        original = self.annotation_path.read_bytes()
        first, second = self.state(), self.state()
        self.assertEqual(first["items"][0]["observation_id"], second["items"][0]["observation_id"])
        self.assertEqual(original, self.annotation_path.read_bytes())
        self.assertEqual(first["summary"]["pending"], 1)
        self.assertIsNone(first["items"][0]["assertion_status"])
        self.assertFalse(first["ready_for_sop"])

    def test_reviewed_observations_keep_original_and_history(self):
        accepted = self.review("edit", reason="明确来源", observation="患者自述左脚伤口", source_type="patient_report")
        self.assertTrue(accepted["ready_for_sop"])
        self.assertEqual(accepted["items"][0]["observation"], "患者自述左脚伤口")
        self.assertEqual(accepted["items"][0]["original_observation"]["observation"], self.item["observation"])
        self.assertEqual(len(accepted["history"]), 1)
        self.assertEqual(accepted_observations(self.project, self.batch_id)["items"][0]["evidence"], self.item["evidence"])
        reapproved = self.review()
        self.assertEqual(reapproved["items"][0]["observation"], "患者自述左脚伤口")
        self.assertEqual(reapproved["items"][0]["review"]["decision"], "approve")

    def test_unregistered_concept_requires_mapping_or_exclusion(self):
        self.item["concept_id"] = "generated.unregistered"
        pipeline.write_json(self.annotation_path, {"items": [self.item]})
        with self.assertRaisesRegex(ValueError, "已登记概念"):
            self.review()
        mapped = self.review("edit", concept_id="wound.location", reason="归一概念")
        self.assertTrue(mapped["ready_for_sop"])

    def test_rejection_is_allowed_for_unregistered_but_needs_reason(self):
        self.item["concept_id"] = "generated.unregistered"
        pipeline.write_json(self.annotation_path, {"items": [self.item]})
        with self.assertRaisesRegex(ValueError, "原因"):
            self.review("reject")
        rejected = self.review("reject", reason="不纳入流程")
        self.assertEqual(rejected["summary"]["rejected"], 1)
        self.assertFalse(rejected["ready_for_sop"])

    def test_invalid_evidence_cannot_be_accepted(self):
        self.item["evidence"][0]["quote"] = "右手"
        pipeline.write_json(self.annotation_path, {"items": [self.item]})
        with self.assertRaisesRegex(ValueError, "有效.*证据"):
            self.review()

    def test_source_or_catalog_change_invalidates_reviews(self):
        self.review()
        pipeline.write_jsonl(self.root / "redaction" / "demo_001.jsonl", [{"segment_id": "s01", "deidentified_text": "伤口在左脚，约两周"}])
        stale = self.state()
        self.assertTrue(stale["stale_reviews"])
        self.assertEqual(stale["summary"]["pending"], 1)
        self.assertFalse(stale["ready_for_sop"])
        self.review()
        catalog = load_concept_catalog()
        catalog["concepts"][0]["definition"] += "定义更新"
        catalog.pop("revision")
        pipeline.write_json(self.project / "configs" / "interview_concepts.json", catalog)
        self.assertTrue(self.state()["stale_reviews"])

    def test_stale_review_revision_cannot_overwrite(self):
        state = self.review()
        with self.assertRaisesRegex(ValueError, "其他页面更新"):
            save_observation_reviews(self.project, self.batch_id,
                [{"observation_id": state["items"][0]["observation_id"], "decision": "reject", "reason": "旧页面"}],
                "tester", expected_revision=0)
        self.assertTrue(self.state()["ready_for_sop"])

    def test_stale_source_revision_cannot_approve_new_source(self):
        state = self.state()
        pipeline.write_jsonl(self.root / "redaction" / "demo_001.jsonl", [{"segment_id": "s01", "deidentified_text": "左脚，约两周"}])
        with self.assertRaisesRegex(ValueError, "来源或概念定义已经变化"):
            save_observation_reviews(self.project, self.batch_id,
                [{"observation_id": state["items"][0]["observation_id"], "decision": "approve"}], "tester",
                expected_revision=state["revision"], expected_source_revision=state["source_revision"])

    def test_incomplete_extraction_blocks_sop_even_with_reviewed_items(self):
        self.review()
        pipeline.save_manifest(self.root / "corpus_manifest.csv", self.rows + [{**self.rows[0], "demo_id": "demo_002", "annotation_status": "pending"}])
        self.assertFalse(self.state()["extraction_complete"])
        self.assertFalse(self.state()["ready_for_sop"])

    def test_appended_extraction_preserves_existing_review_and_requires_new_review(self):
        before = self.review("edit", reason="明确来源", source_type="patient_report")
        old_review = before["items"][0]["review"]
        old_sources = [{
            "demo_id": "demo_001",
            "annotation": pipeline.read_json(self.annotation_path),
            "evidence": (self.root / "redaction" / "demo_001.jsonl").read_text(encoding="utf-8"),
            "authorization_status": "approved", "redaction_status": "approved", "transcript_status": "approved",
        }]
        legacy_fingerprint = json.dumps(
            {"sources": old_sources, "catalog_revision": before["catalog_revision"]},
            ensure_ascii=False, sort_keys=True, separators=(",", ":"),
        ).encode()
        self.assertEqual(before["source_revision"], hashlib.sha256(legacy_fingerprint).hexdigest())

        pipeline.save_manifest(self.root / "corpus_manifest.csv", self.rows + [{**self.rows[0], "demo_id": "demo_002"}])
        new_item = {**self.item, "evidence": [{**self.item["evidence"][0], "demo_id": "demo_002"}]}
        pipeline.write_json(self.root / "annotations" / "demo_002.json", {"items": [new_item]})
        pipeline.write_jsonl(self.root / "redaction" / "demo_002.jsonl", [{"segment_id": "s01", "deidentified_text": "左脚"}])

        after = self.state()
        self.assertFalse(after["stale_reviews"])
        self.assertNotEqual(before["source_revision"], after["source_revision"])
        self.assertEqual(after["items"][0]["review"], old_review)
        self.assertEqual(after["items"][0]["source_type"], "patient_report")
        self.assertEqual(after["summary"]["pending"], 1)
        self.assertFalse(after["ready_for_sop"])
        new_review = [{"observation_id": after["items"][1]["observation_id"], "decision": "approve"}]
        with self.assertRaisesRegex(ValueError, "来源或概念定义已经变化"):
            save_observation_reviews(
                self.project, self.batch_id, new_review, "tester", before["revision"], before["source_revision"],
            )
        saved = save_observation_reviews(
            self.project, self.batch_id, new_review, "tester", after["revision"], after["source_revision"],
        )
        self.assertTrue(saved["ready_for_sop"])
        self.assertEqual(saved["items"][0]["review"], old_review)
        self.assertEqual(len(saved["history"]), 2)

        pipeline.write_jsonl(self.root / "redaction" / "demo_001.jsonl", [{"segment_id": "s01", "deidentified_text": "左脚伤口"}])
        changed = self.state()
        self.assertTrue(changed["stale_reviews"])
        self.assertEqual(changed["summary"]["pending"], 2)

    def test_boolean_concept_rejects_text_value(self):
        with self.assertRaisesRegex(ValueError, "值类型"):
            self.review("edit", concept_id="history.diabetes", value="没有", assertion_status="absent", reason="检查类型")

    def args(self, **updates):
        return argparse.Namespace(project_root=self.project, batch_id=self.batch_id, demo_id=None,
            llm_base_url="http://127.0.0.1:8001/v1", model="test", timeout=1, max_tokens=1000,
            segments_per_chunk=40, **updates)

    def test_build_blocks_unreviewed_before_calling_model(self):
        with patch.object(pipeline, "local_chat") as llm:
            with self.assertRaisesRegex(pipeline.PipelineError, "结构化观察复核"):
                pipeline.cmd_build_sop(self.args())
            llm.assert_not_called()

    def test_build_accepts_only_reviewed_concepts_and_evidence(self):
        self.review()
        base = {"question_id": "Q01", "candidate_question": "伤口在哪里？", "concept_ids": ["wound.location"], "evidence": self.item["evidence"]}
        invalid_concept = {**copy.deepcopy(base), "question_id": "Q02", "concept_ids": ["wound.onset"]}
        invalid_quote = {**copy.deepcopy(base), "question_id": "Q03", "evidence": [{"demo_id": "demo_001", "segment_id": "s01", "quote": "出现两周"}]}
        with patch.object(pipeline, "local_chat", return_value={"nodes": [base, invalid_concept, invalid_quote]}) as llm:
            pipeline.cmd_build_sop(self.args())
        candidate = pipeline.read_json(self.root / "sop_candidates" / "sop_candidate_v0.1.json")
        self.assertEqual(len(candidate["nodes"]), 1)
        self.assertEqual(candidate["observation_review_revision"], 1)
        self.assertEqual(len(candidate["nodes"][0]["source_observation_ids"]), 1)
        sent = json.loads(llm.call_args.args[2][1]["content"])
        self.assertIn("reviewed_accepted_observations", sent)
        self.assertNotIn("approved_observations", sent)
        with self.assertRaisesRegex(pipeline.PipelineError, "不覆盖"):
            pipeline.cmd_build_sop(self.args())

    def test_extract_reuses_existing_annotations_without_model(self):
        original = self.annotation_path.read_bytes()
        self.review()
        with patch.object(pipeline, "local_chat") as llm:
            pipeline.cmd_extract(self.args())
            llm.assert_not_called()
        self.assertEqual(original, self.annotation_path.read_bytes())
        self.assertTrue(self.state()["ready_for_sop"])

    def test_cli_review_export_and_import_requires_explicit_decision(self):
        destination = self.project / "review_export.json"
        pipeline.cmd_observation_review_export(self.args(output=str(destination)))
        exported = pipeline.read_json(destination)
        self.assertEqual(exported["items"][0]["decision"], "pending")
        exported["items"][0]["decision"] = "approve"
        pipeline.write_json(destination, exported)
        pipeline.cmd_observation_review_import(self.args(input=str(destination), reviewer="tester"))
        self.assertTrue(self.state()["ready_for_sop"])
        with self.assertRaisesRegex(pipeline.PipelineError, "版本已变化"):
            pipeline.cmd_observation_review_import(self.args(input=str(destination), reviewer="tester"))

    def test_build_does_not_publish_after_review_changed_during_model_call(self):
        self.review()
        def mutate_review(*args):
            self.review("reject", reason="生成过程中重新评审")
            return {"nodes": [{"question_id": "Q01", "candidate_question": "在哪里", "concept_ids": ["wound.location"], "evidence": self.item["evidence"]}]}
        with patch.object(pipeline, "local_chat", side_effect=mutate_review):
            with self.assertRaisesRegex(pipeline.PipelineError, "生成期间观察审核已变化"):
                pipeline.cmd_build_sop(self.args())
        self.assertFalse((self.root / "sop_candidates" / "sop_candidate_v0.1.json").exists())

    def test_malformed_candidate_concept_can_be_excluded(self):
        self.item["concept_id"] = ["unexpected", "model", "value"]
        pipeline.write_json(self.annotation_path, {"items": [self.item]})
        self.assertFalse(self.state()["items"][0]["concept_registered"])
        self.assertEqual(self.review("reject", reason="格式异常")["summary"]["rejected"], 1)


if __name__ == "__main__":
    unittest.main()
