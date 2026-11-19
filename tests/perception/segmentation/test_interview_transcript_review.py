"""Exercise transcript editor revisions with synthetic batches only."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from scripts.interviews.offline_sop_pipeline import read_jsonl, save_manifest, write_jsonl
from src.perception.segmentation.interview_simulation_state import SimulationConflict
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


class TranscriptReviewTests(TestCase):
    demo = "demo_001"

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project_root = Path(temporary.name)
        self.service = InterviewWorkflowService(self.project_root, reviewer="synthetic_review")
        self.segment = {
            "demo_id": self.demo, "segment_id": "demo_001_s0001", "raw_text": "合成初稿",
            "speaker_role": "unknown", "start_ms": 100, "end_ms": 600,
            "review_status": "pending", "speaker_review_status": "pending",
        }
        for batch in ("batch_a", "batch_b"):
            root = self.service._root(batch)
            save_manifest(root / "corpus_manifest.csv", [{
                "demo_id": self.demo, "audio_path": "data/synthetic.wav", "transcript_status": "pending",
            }])
            write_jsonl(root / "asr" / f"{self.demo}.jsonl", [self.segment])
            write_jsonl(root / "transcripts" / f"{self.demo}.jsonl", [self.segment])

    def segments(self, text: str) -> list[dict]:
        return [{"segment_id": self.segment["segment_id"], "raw_text": text, "speaker_role": "patient"}]

    def test_revision_binds_identical_draft_to_its_batch(self) -> None:
        first = self.service.get_transcript("batch_a", self.demo)
        second = self.service.get_transcript("batch_b", self.demo)
        self.assertEqual(first["segments"], second["segments"])
        self.assertNotEqual(first["transcript_revision"], second["transcript_revision"])
        with self.assertRaises(SimulationConflict):
            self.service.save_transcript("batch_b", self.demo, self.segments("A 的校对"), True,
                                         expected_revision=first["transcript_revision"])
        self.assertEqual(self.service.get_transcript("batch_b", self.demo), second)

    def test_stale_draft_does_not_replace_newer_edit_or_approval(self) -> None:
        original = self.service.get_transcript("batch_a", self.demo)
        saved = self.service.save_transcript("batch_a", self.demo, self.segments("新版校对"), False,
                                             expected_revision=original["transcript_revision"])
        draft = self.service.get_transcript("batch_a", self.demo)
        self.assertEqual(draft["transcript_revision"], saved["transcript_revision"])
        self.assertNotEqual(draft["transcript_revision"], original["transcript_revision"])
        with self.assertRaises(SimulationConflict):
            self.service.save_transcript("batch_a", self.demo, self.segments("旧标签页"), True,
                                         expected_revision=original["transcript_revision"])
        self.assertEqual(self.service.get_transcript("batch_a", self.demo), draft)

        self.service.save_transcript("batch_a", self.demo, draft["segments"], True,
                                     expected_revision=draft["transcript_revision"])
        approved = self.service.get_transcript("batch_a", self.demo)
        self.assertEqual(approved["transcript_status"], "approved")
        self.assertEqual(approved["segments"][0]["raw_text"], "新版校对")
        self.assertEqual(approved["segments"][0]["start_ms"], 100)
        with self.assertRaises(SimulationConflict):
            self.service.save_transcript("batch_a", self.demo, draft["segments"], False,
                                         expected_revision=draft["transcript_revision"])
        self.assertEqual(self.service.get_transcript("batch_a", self.demo), approved)
        self.assertEqual(read_jsonl(self.service._root("batch_a") / "asr" / f"{self.demo}.jsonl"), [self.segment])

    def test_separate_service_instances_accept_only_one_competing_revision(self) -> None:
        version = self.service.get_transcript("batch_a", self.demo)["transcript_revision"]
        barrier = Barrier(2, timeout=5)

        def save(text: str):
            service = InterviewWorkflowService(self.project_root)
            barrier.wait()
            try:
                service.save_transcript("batch_a", self.demo, self.segments(text), False, expected_revision=version)
                return text
            except SimulationConflict:
                return None

        with ThreadPoolExecutor(max_workers=2) as pool:
            winners = [result for result in pool.map(save, ("校对 A", "校对 B")) if result]
        self.assertEqual(len(winners), 1)
        self.assertEqual(self.service.get_transcript("batch_a", self.demo)["segments"][0]["raw_text"], winners[0])

    def test_legacy_service_call_can_save_existing_unapproved_draft(self) -> None:
        self.service.save_transcript("batch_a", self.demo, self.segments("兼容调用"), False)
        self.assertEqual(self.service.get_transcript("batch_a", self.demo)["segments"][0]["raw_text"], "兼容调用")

    def test_resume_prepares_only_missing_unapproved_samples(self) -> None:
        batch = "batch_a"
        root = self.service._root(batch)
        save_manifest(root / "corpus_manifest.csv", [
            {"demo_id": self.demo, "authorization_status": "approved", "transcript_status": "approved", "asr_status": "complete"},
            {"demo_id": "demo_002", "authorization_status": "approved", "transcript_status": "pending", "asr_status": "pending"},
            {"demo_id": "demo_003", "authorization_status": "approved", "transcript_status": "pending", "asr_status": "complete"},
        ])
        write_jsonl(root / "asr" / "demo_003.jsonl", [self.segment])
        approved = root / "transcripts" / f"{self.demo}.jsonl"
        original_draft = approved.read_bytes()
        with patch.object(self.service, "_start_job") as start:
            self.service.start_transcription(batch, True)
        steps = [args for _, args, _ in start.call_args.args[2]]
        self.assertEqual([(args[0], args[args.index("--demo-id") + 1]) for args in steps], [
            ("transcribe", "demo_002"), ("prepare-review", "demo_002"), ("prepare-review", "demo_003"),
        ])
        self.assertEqual(approved.read_bytes(), original_draft)
