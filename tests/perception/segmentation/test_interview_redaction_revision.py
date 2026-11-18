"""Regression coverage for revising a previously approved redaction."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.interviews.offline_sop_pipeline import read_json, read_jsonl, save_manifest, write_json, write_jsonl
from src.perception.segmentation.interview_simulation_state import SimulationConflict
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


class InterviewRedactionRevisionTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.service = InterviewWorkflowService(
            Path(temp.name), llm_config={"base_url": "http://127.0.0.1:8001/v1", "model_name": "test"},
            reviewer="revision_reviewer",
        )
        self.batch = "demo_batch"
        self.demo = "demo_001"
        self.root = self.service._root(self.batch)
        self.manifest = self.root / "corpus_manifest.csv"
        self.rows = [{"demo_id": demo, "authorization_status": "approved", "transcript_status": "approved",
                      "redaction_status": "approved", "redaction_reviewer": "first_reviewer",
                      "redaction_reviewed_at": "2026-01-01T00:00:00+00:00", "annotation_status": "complete"}
                     for demo in (self.demo, "demo_002")]
        save_manifest(self.manifest, self.rows)
        self.redacted = self.root / "redaction" / "demo_001.jsonl"
        self.restricted = self.root / "redaction" / "demo_001_restricted_review.jsonl"
        self.annotation = self.root / "annotations" / "demo_001.json"
        self.other_annotation = self.root / "annotations" / "demo_002.json"
        self.candidate = self.root / "sop_candidates" / "sop_candidate_v0.1.json"
        self.review = self.root / "review" / "sop_review.csv"
        self.simulation = self.root / "review" / "simulations" / ("a" * 32 + ".json")
        self.segment = {"segment_id": "s01", "deidentified_text": "虚构旧稿", "review_status": "reviewed"}
        write_jsonl(self.redacted, [self.segment])
        write_jsonl(self.restricted, [{**self.segment, "restricted_raw_text": "虚构原稿"}])
        write_json(self.annotation, {"items": []})
        write_json(self.other_annotation, {"items": []})
        write_json(self.candidate, {"nodes": []})
        self.review.parent.mkdir(exist_ok=True)
        self.review.write_bytes(b"question_id,decision\r\nQ01,approve\r\n")
        write_json(self.simulation, {"session_id": "a" * 32, "protocol_snapshot": {"nodes": []}})

    def comparison(self):
        return self.service.get_redaction_comparison(self.batch, self.demo)

    def revise(self, comparison, *, approve=False, text="修订内容", reason="补充脱敏", opted_in=True):
        return self.service.save_redaction_review(
            self.batch, self.demo, [{"segment_id": "s01", "deidentified_text": text}], approve,
            expected_revision=comparison["redaction_revision"], revise_approved=opted_in, revision_reason=reason,
        )

    def test_revision_archives_previous_confirmation_and_only_affected_outputs(self):
        dependents = [self.redacted, self.restricted, self.annotation, self.candidate, self.review]
        original = {path.relative_to(self.root): path.read_bytes() for path in dependents}
        result = self.revise(self.comparison())
        self.assertTrue(result["downstream_invalidated"])
        archive = self.root / "review" / "redaction_revisions" / result["archive_id"]
        for name, content in original.items():
            self.assertEqual((archive / name).read_bytes(), content)
            self.assertEqual((archive / name).stat().st_mode & 0o777, 0o600)
        archived_review = read_json(archive / "revision.json")
        self.assertEqual(archived_review["previous_reviewer"], "first_reviewer")
        self.assertEqual(archived_review["reason"], "补充脱敏")
        self.assertEqual(archived_review["reviewer"], "revision_reviewer")
        self.assertFalse(self.annotation.exists())
        self.assertFalse(self.candidate.exists())
        self.assertFalse(self.review.exists())
        self.assertTrue(self.other_annotation.exists())
        self.assertTrue(self.simulation.exists())
        comparison = self.comparison()
        self.assertEqual(comparison["redaction_status"], "review_pending")
        self.assertEqual(comparison["redaction_reviewer"], "")
        self.assertEqual(comparison["segments"][0]["deidentified_text"], "修订内容")
        self.assertEqual(comparison["segments"][0]["original_text"], "虚构原稿")
        self.assertFalse(self.service.get_batch(self.batch)["sop_candidate_ready"])
        with self.assertRaisesRegex(ValueError, "脱敏复核"):
            self.service.start_observation_extract(self.batch)

        confirmed = self.service.save_redaction_review(self.batch, self.demo, comparison["segments"], True,
                                                       expected_revision=comparison["redaction_revision"])
        self.assertEqual(confirmed["redaction_status"], "approved")
        self.assertEqual(self.comparison()["redaction_reviewer"], "revision_reviewer")
        with patch.object(self.service, "_start_job") as start_job:
            self.service.start_observation_extract(self.batch)
        steps = start_job.call_args.args[2]
        self.assertEqual(len(steps), 1)
        self.assertIn(self.demo, steps[0][1])
        self.assertNotIn("demo_002", steps[0][1])

    def test_lock_and_unchanged_revision_preserve_approved_files(self):
        comparison = self.comparison()
        with self.assertRaisesRegex(ValueError, "修订已确认稿"):
            self.revise(comparison, opted_in=False)
        with self.assertRaisesRegex(ValueError, "修订原因"):
            self.revise(comparison, reason="  ")
        with self.assertRaisesRegex(ValueError, "未改动"):
            self.revise(comparison, text=self.segment["deidentified_text"])
        self.assertEqual(self.comparison(), comparison)
        self.assertTrue(self.candidate.exists())
        self.assertFalse((self.root / "review" / "redaction_revisions").exists())

    def test_stale_edit_cannot_overwrite_a_confirmed_revision(self):
        comparison = self.comparison()
        self.revise(comparison, approve=True)
        with self.assertRaises(SimulationConflict):
            self.revise(comparison, text="另一个页面缓存的编辑", approve=True)
        self.assertEqual(read_jsonl(self.redacted)[0]["deidentified_text"], "修订内容")

    def test_failed_revision_archive_leaves_current_approval_intact(self):
        comparison = self.comparison()
        with patch.object(self.service, "_archive_redaction_revision", side_effect=OSError("archive failed")):
            with self.assertRaises(OSError):
                self.revise(comparison)
        self.assertEqual(self.comparison(), comparison)
        self.assertTrue(self.candidate.exists())
