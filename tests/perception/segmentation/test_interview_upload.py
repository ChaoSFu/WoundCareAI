"""Regression tests for appending audio to existing interview batches."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest import TestCase
from unittest.mock import patch

from scripts.interviews.offline_sop_pipeline import (
    RAW_ROOT,
    PipelineError,
    digest_file,
    read_jsonl,
    read_manifest,
    save_manifest,
    write_json,
    write_jsonl,
)
from src.perception.segmentation.interview_simulation_state import SimulationConflict
from src.perception.segmentation.interview_sop import SOP_CANDIDATE, SOP_REVIEW
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


class InterviewUploadTests(TestCase):
    batch_id = "historical_batch"

    def setUp(self) -> None:
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project_root = Path(temporary.name).resolve()
        self.service = InterviewWorkflowService(self.project_root, reviewer="synthetic_admin")
        self.batch_root = self.service._root(self.batch_id)
        self.manifest = self.batch_root / "corpus_manifest.csv"
        self.audio_dir = self.project_root / RAW_ROOT / self.batch_id
        history_dir = self.project_root / "previous_import"
        history_dir.mkdir()
        self.history_audio = history_dir / "historical-audio.m4a"
        self.history_audio.write_bytes(b"synthetic previous audio")
        other_audio = history_dir / "historical-audio-2.m4a"
        other_audio.write_bytes(b"another synthetic previous audio")
        self.audio_dir.mkdir(parents=True)
        self.orphan = self.audio_dir / "demo_004.wav"
        self.orphan.write_bytes(b"existing unregistered file")
        save_manifest(self.manifest, [
            {
                "demo_id": demo_id,
                "audio_path": str(audio),
                "sha256": digest_file(audio),
                "format": "m4a",
                "encounter_stage": "followup",
                "authorization_status": "approved",
                "authorization_reviewer": "previous_reviewer",
                "authorization_reviewed_at": "2026-01-01T00:00:00+00:00",
                "authorization_note": "历史批次",
                "asr_status": "complete",
                "transcript_status": "approved",
                "transcript_reviewer": "transcript_reviewer",
                "redaction_status": "approved",
                "redaction_reviewer": "redaction_reviewer",
                "annotation_status": "complete",
            }
            for demo_id, audio in (("demo_001", self.history_audio), ("demo_003", other_audio))
        ])
        self.artifacts = [
            self.batch_root / "transcripts/demo_001.jsonl",
            self.batch_root / "redaction/demo_001.jsonl",
            self.batch_root / "annotations/demo_001.json",
            self.batch_root / SOP_CANDIDATE,
            self.batch_root / SOP_REVIEW,
            self.batch_root / "review/simulations" / ("a" * 32 + ".json"),
        ]
        for path in self.artifacts[:2]:
            write_jsonl(path, [{"segment_id": "demo_001_s0001"}])
        write_json(self.artifacts[2], {"items": []})
        write_json(self.artifacts[3], {
            "nodes": [], "version": "0.1-draft", "source_demo_ids": ["demo_001", "demo_003"],
        })
        self.artifacts[4].parent.mkdir()
        self.artifacts[4].write_bytes(b"question_id,decision\r\nQ01,approve\r\n")
        write_json(self.artifacts[5], {"session_id": "a" * 32, "protocol_snapshot": {"nodes": []}})

    def stage(self, name: str, *files: tuple[str, bytes]) -> Path:
        directory = self.project_root / name
        directory.mkdir()
        for filename, content in files:
            (directory / filename).write_bytes(content)
        return directory

    def batch_files(self) -> dict[str, bytes]:
        return {path.name: path.read_bytes() for path in self.audio_dir.iterdir()}

    def test_append_preserves_historical_rows_and_artifacts_and_marks_sop_stale(self) -> None:
        original_rows = read_manifest(self.manifest)
        original_artifacts = {path: path.read_bytes() for path in self.artifacts}
        self.assertTrue(self.service.get_batch(self.batch_id)["sop_candidate_ready"])
        staging = self.stage("upload", ("first.m4a", b"new sample a"), ("second.wav", b"new sample b"))

        result = self.service.append_batch(self.batch_id, staging, 2)

        self.assertEqual(result["batch_id"], self.batch_id)
        self.assertEqual(result["file_count"], 4)
        self.assertEqual(result["added_file_count"], 2)
        rows = read_manifest(self.manifest)
        self.assertEqual(rows[:2], original_rows)
        self.assertEqual([row["demo_id"] for row in rows[2:]], ["demo_005", "demo_006"])
        pending_fields = (
            "authorization_status", "asr_status", "transcript_status", "redaction_status", "annotation_status",
        )
        for row, expected in zip(rows[2:], (b"new sample a", b"new sample b")):
            path = self.project_root / row["audio_path"]
            self.assertEqual(path.parent, self.audio_dir)
            self.assertEqual(path.stem, row["demo_id"])
            self.assertEqual(path.read_bytes(), expected)
            self.assertEqual(path.stat().st_mode & 0o777, 0o600)
            self.assertEqual(digest_file(path), row["sha256"])
            self.assertTrue(all(row[field] == "pending" for field in pending_fields))
        self.assertEqual(self.orphan.read_bytes(), b"existing unregistered file")
        self.assertEqual({path: path.read_bytes() for path in self.artifacts}, original_artifacts)
        self.assertEqual(self.history_audio.read_bytes(), b"synthetic previous audio")
        summary = self.service.get_batch(self.batch_id)
        self.assertEqual(summary["transcript_approved"], 2)
        self.assertEqual(summary["redaction_approved"], 2)
        self.assertEqual(summary["asr_pending"], 2)
        self.assertTrue(summary["sop_needs_rebuild"])
        audit = read_jsonl(self.batch_root / "review/web_workflow_audit.jsonl")
        self.assertEqual(audit[-1]["reviewer"], "synthetic_admin")
        self.assertEqual(audit[-1]["action"], "audio_batch_appended")
        self.assertEqual(audit[-1]["details"]["demo_ids"], ["demo_005", "demo_006"])

    def test_existing_sop_stays_stale_after_review_of_appended_sample(self) -> None:
        stage = self.stage("upload", ("example.wav", b"new audio"))
        self.service.append_batch(self.batch_id, stage, 1)
        rows = read_manifest(self.manifest)
        rows[-1].update({
            "authorization_status": "approved", "asr_status": "complete", "transcript_status": "approved",
            "redaction_status": "approved", "annotation_status": "complete",
        })
        save_manifest(self.manifest, rows)

        summary = self.service.get_batch(self.batch_id)

        self.assertEqual(summary["redaction_approved"], 3)
        self.assertTrue(summary["sop_needs_rebuild"])
        self.assertIn("样本", summary["sop_stale_reason"])

    def test_transcription_requires_reconfirmation_after_append_in_another_tab(self) -> None:
        previous_count = self.service.get_batch(self.batch_id)["file_count"]
        stage = self.stage("upload", ("example.wav", b"new audio"))
        self.service.append_batch(self.batch_id, stage, 1)
        original_manifest = self.manifest.read_bytes()

        with patch.object(self.service, "_start_job") as start_job:
            with self.assertRaises(SimulationConflict):
                self.service.start_transcription(self.batch_id, True, expected_file_count=previous_count)
        start_job.assert_not_called()

        self.assertEqual(self.manifest.read_bytes(), original_manifest)
        self.assertEqual(read_manifest(self.manifest)[-1]["authorization_status"], "pending")

    def test_append_does_not_create_a_missing_batch(self) -> None:
        stage = self.stage("upload", ("example.wav", b"audio"))
        missing = "missing_batch"

        with self.assertRaises((ValueError, PipelineError)):
            self.service.append_batch(missing, stage, 1)

        self.assertFalse(self.service._root(missing).exists())
        self.assertFalse((self.project_root / RAW_ROOT / missing).exists())

    def test_duplicate_audio_is_rejected_without_partially_appending_other_files(self) -> None:
        original_manifest = self.manifest.read_bytes()
        original_audio = self.batch_files()
        stage = self.stage("upload", ("a_new.wav", b"new"), ("b_earlier.wav", self.history_audio.read_bytes()))

        with self.assertRaisesRegex((ValueError, PipelineError), "重复|已存在"):
            self.service.append_batch(self.batch_id, stage, 2)

        self.assertEqual(self.manifest.read_bytes(), original_manifest)
        self.assertEqual(self.batch_files(), original_audio)

    def test_invalid_file_list_leaves_the_batch_intact(self) -> None:
        original_manifest = self.manifest.read_bytes()
        original_audio = self.batch_files()
        stage = self.stage("upload", ("first.wav", b"audio"), ("notes.txt", b"not an audio file"))

        with self.assertRaises((ValueError, PipelineError)):
            self.service.append_batch(self.batch_id, stage, 2)

        self.assertEqual(self.manifest.read_bytes(), original_manifest)
        self.assertEqual(self.batch_files(), original_audio)

    def test_failed_manifest_write_removes_new_audio_and_allows_retry(self) -> None:
        original_manifest = self.manifest.read_bytes()
        original_audio = self.batch_files()
        stage = self.stage("upload", ("one.wav", b"new one"), ("two.wav", b"new two"))

        with patch("scripts.interviews.offline_sop_pipeline.save_manifest", side_effect=OSError("simulated disk failure")):
            with self.assertRaises((OSError, ValueError, PipelineError)):
                self.service.append_batch(self.batch_id, stage, 2)

        self.assertEqual(self.manifest.read_bytes(), original_manifest)
        self.assertEqual(self.batch_files(), original_audio)
        self.assertEqual(self.service.append_batch(self.batch_id, stage, 2)["added_file_count"], 2)

    def test_cannot_append_while_batch_is_processing(self) -> None:
        original_manifest = self.manifest.read_bytes()
        original_audio = self.batch_files()
        stage = self.stage("upload", ("example.wav", b"new audio"))

        with patch.object(self.service, "_active_batch", self.batch_id):
            with self.assertRaisesRegex(ValueError, "任务|运行|处理"):
                self.service.append_batch(self.batch_id, stage, 1)

        self.assertEqual(self.manifest.read_bytes(), original_manifest)
        self.assertEqual(self.batch_files(), original_audio)

    def test_concurrent_appends_receive_distinct_ids(self) -> None:
        stages = (self.stage("first", ("upload.wav", b"first")), self.stage("second", ("upload.wav", b"second")))
        barrier = Barrier(2, timeout=5)

        def append(stage: Path) -> int:
            service = InterviewWorkflowService(self.project_root)
            barrier.wait()
            return service.append_batch(self.batch_id, stage, 1)["file_count"]

        with ThreadPoolExecutor(max_workers=2) as pool:
            self.assertCountEqual(pool.map(append, stages), [3, 4])

        rows = read_manifest(self.manifest)
        self.assertEqual([row["demo_id"] for row in rows], ["demo_001", "demo_003", "demo_005", "demo_006"])
        self.assertCountEqual([(self.project_root / row["audio_path"]).read_bytes() for row in rows[2:]],
                              [b"first", b"second"])
