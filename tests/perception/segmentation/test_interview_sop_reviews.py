"""Exercise revision-aware SOP node review with synthetic drafts."""

from __future__ import annotations

import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.interviews.offline_sop_pipeline import save_manifest, write_json
from src.perception.segmentation.interview_simulation_state import SimulationConflict
from src.perception.segmentation.interview_sop import SOP_PREVIEW
from src.perception.segmentation.interview_workflow import InterviewWorkflowService, _sop_review_revision


class InterviewSopReviewTests(TestCase):
    def setUp(self) -> None:
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.service = InterviewWorkflowService(Path(temp.name), reviewer="reviewer_a")
        self.other_service = InterviewWorkflowService(Path(temp.name), reviewer="reviewer_b")
        self.batch_id = "demo_sop_review"
        self.root = self.service._root(self.batch_id)
        self.candidate_path = self.root / "sop_candidates" / "sop_candidate_v0.1.json"
        self.review_path = self.root / "review" / "sop_review.csv"
        save_manifest(self.root / "corpus_manifest.csv", [
            {"demo_id": "demo_001", "redaction_status": "approved"},
        ])
        self.draft = {"nodes": [
            {"question_id": "Q01", "candidate_question": "伤口在哪里？", "concept_ids": ["wound.location"]},
            {"question_id": "Q02", "candidate_question": "什么时候发现的？", "concept_ids": ["legacy.onset"]},
        ]}
        write_json(self.candidate_path, self.draft)
        self.review_path.parent.mkdir()
        with self.review_path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=["question_id", "decision", "clinician_edit", "reason", "reviewer", "reviewed_at"])
            writer.writeheader()
            writer.writerows({"question_id": node["question_id"]} for node in self.draft["nodes"])

    def revision(self) -> str:
        return _sop_review_revision(self.candidate_path.read_bytes(), self.review_path.read_bytes())

    def reviews(self) -> dict[str, dict[str, str]]:
        with self.review_path.open(encoding="utf-8-sig", newline="") as handle:
            return {row["question_id"]: row for row in csv.DictReader(handle)}

    def save(self, *nodes: dict, **kwargs) -> dict:
        kwargs.setdefault("expected_revision", self.revision())
        return self.service.save_sop_reviews(self.batch_id, list(nodes), **kwargs)

    def test_imported_preview_preserves_conditions_and_current_sop(self) -> None:
        before = self.revision()
        self.assertIsNone(self.service.get_sop_preview(self.batch_id))
        self.assertFalse(self.service.get_batch(self.batch_id)["sop_preview_available"])

        conditions = [{"field": "care.dressing_change", "test": "present"},
                      {"field": "care.support", "test": "detail_missing"}]
        stored = {
            "model": "Codex", "source_sop_version": "0.1-draft-test",
            "draft": {
                "schema": "sop-comparison/v1", "title": "条件补问试审稿",
                "steps": [{"module": "wound_care", "kind": "detail", "reuse_confirmed": False,
                           "prompts": {"care.support": "谁能协助？"}, "when": conditions}],
                "closing": {"summary_prompt": "有什么遗漏吗？", "complete": "提交核对。",
                            "unresolved": "列出待核项。"},
            },
        }
        write_json(self.root / SOP_PREVIEW, stored)
        preview = self.service.get_sop_preview(self.batch_id)
        self.assertEqual(preview["draft"], stored["draft"])
        self.assertEqual(preview["concept_labels"]["care.support"], "居家照护支持")
        self.assertTrue(self.service.get_batch(self.batch_id)["sop_preview_available"])
        self.assertEqual(before, self.revision())

        conditions[0]["test"] = "invalid"
        write_json(self.root / SOP_PREVIEW, stored)
        with self.assertRaisesRegex(ValueError, "触发条件无效"):
            self.service.get_sop_preview(self.batch_id)
        self.assertEqual(before, self.revision())

    def test_stale_window_cannot_replace_earlier_review(self) -> None:
        original_revision = self.service.get_sop(self.batch_id)["review_revision"]
        first = self.save({"question_id": "Q01", "decision": "approve"})
        first_row = self.reviews()["Q01"]
        self.assertEqual(first["review_revision"], self.revision())
        self.assertEqual(first["review_revision"], self.other_service.get_sop(self.batch_id)["review_revision"])
        with self.assertRaises(SimulationConflict):
            self.other_service.save_sop_reviews(
                self.batch_id, [{"question_id": "Q02", "decision": "approve"}], expected_revision=original_revision,
            )
        result = self.other_service.save_sop_reviews(
            self.batch_id, [{"question_id": "Q02", "decision": "approve"}], expected_revision=first["review_revision"],
        )
        self.assertEqual(result["reviewed_count"], 2)
        self.assertEqual(self.reviews()["Q01"], first_row)
        self.assertEqual(self.reviews()["Q02"]["reviewer"], "reviewer_b")

    def test_revision_tracks_draft_and_no_op_preserves_review_metadata(self) -> None:
        first = self.save({"question_id": "Q01", "decision": "approve"})
        no_op = self.save({"question_id": "Q01", "decision": "approve"}, {"question_id": "Q02", "decision": ""})
        self.assertEqual(no_op, first)
        audit_path = self.root / "review" / "web_workflow_audit.jsonl"
        events = [json.loads(line) for line in audit_path.read_text().splitlines()]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["details"]["changes"][0]["question_id"], "Q01")
        self.draft["nodes"][0]["candidate_question"] = "请描述伤口部位。"
        write_json(self.candidate_path, self.draft)
        with self.assertRaises(SimulationConflict):
            self.save({"question_id": "Q01", "decision": "approve"}, expected_revision=first["review_revision"])

    def test_invalid_question_and_concepts_leave_file_unchanged(self) -> None:
        baseline = self.revision()
        invalid_changes = [
            {"candidate_question": " \t"}, {"concept_ids": []}, {"concept_ids": ["伤口部位"]},
            {"concept_ids": ["unknown"]}, {"concept_ids": ["legacy.onsett"]},
            {"concept_ids": ["wound.location", "wound.location"]},
        ]
        for invalid in invalid_changes:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                self.save({"question_id": "Q02", "decision": "edit", "reason": "校对", **invalid})
        self.assertEqual(self.revision(), baseline)
        self.assertEqual(self.reviews()["Q02"]["decision"], "")

    def test_legacy_field_can_be_preserved_or_replaced_and_approved(self) -> None:
        original = self.service.get_sop(self.batch_id)
        self.assertEqual(original["node_modules"], [
            {"module_id": "wound_basics", "label": "伤口基本信息", "question_ids": ["Q01"]},
            {"module_id": "unassigned", "label": "待归类", "question_ids": ["Q02"]},
        ])
        original_bytes = self.candidate_path.read_bytes()
        self.save({"question_id": "Q02", "decision": "approve"})
        self.save({"question_id": "Q02", "decision": "edit", "reason": "采用目录概念", "concept_ids": ["wound.onset"]})
        self.save({"question_id": "Q02", "decision": "approve"})
        approved = self.reviews()["Q02"]
        self.assertEqual(approved["decision"], "approve")
        self.assertEqual(json.loads(approved["clinician_edit"])["concept_ids"], ["wound.onset"])
        self.assertEqual(self.service.get_sop(self.batch_id)["node_modules"], [
            {"module_id": "wound_basics", "label": "伤口基本信息", "question_ids": ["Q01", "Q02"]},
        ])
        self.assertEqual(self.candidate_path.read_bytes(), original_bytes)
        with self.assertRaisesRegex(ValueError, "未登记"):
            self.save({"question_id": "Q02", "decision": "edit", "reason": "尝试重新添加旧编号", "concept_ids": ["legacy.onset"]})

    def test_missing_question_or_concept_can_still_be_rejected(self) -> None:
        self.draft["nodes"][1].update(candidate_question="", concept_ids=["unknown"])
        write_json(self.candidate_path, self.draft)
        result = self.save({"question_id": "Q02", "decision": "reject", "reason": "问句和概念待核对"})
        self.assertEqual(result["reviewed_count"], 1)
        self.assertEqual(self.reviews()["Q02"]["decision"], "reject")

    def test_source_invalidated_after_page_load_cannot_be_reviewed(self) -> None:
        baseline = self.revision()
        with patch.object(self.service, "_sop_source_state", return_value={"status": "stale"}):
            with self.assertRaisesRegex(SimulationConflict, "来源已变化"):
                self.save({"question_id": "Q01", "decision": "approve"})
        self.assertEqual(self.revision(), baseline)
