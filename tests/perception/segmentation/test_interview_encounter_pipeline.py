"""Synthetic checks for keeping separately reviewed encounters apart."""

import json
from argparse import Namespace
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.interviews import offline_sop_pipeline as pipeline


class InterviewEncounterPipelineTests(TestCase):
    batch = "multi_encounter_demo"
    demo = "demo_001"

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name)
        self.root = pipeline.batch_root(self.batch, self.project)
        self.manifest = self.root / "corpus_manifest.csv"
        self.transcript = self.root / "transcripts" / f"{self.demo}.jsonl"
        self.redacted = self.root / "redaction" / f"{self.demo}.jsonl"
        self.restricted = self.root / "redaction" / f"{self.demo}_restricted_review.jsonl"
        self.annotation = self.root / "annotations" / f"{self.demo}.json"
        self.save_status()

    def args(self, **overrides):
        values = {
            "batch_id": self.batch, "project_root": self.project, "demo_id": self.demo,
            "reviewer": "synthetic_reviewer", "llm_base_url": "http://127.0.0.1:8001/v1",
            "model": "synthetic-model", "segments_per_chunk": 40, "timeout": 1, "max_tokens": 500,
        }
        return Namespace(**{**values, **overrides})

    def save_status(self, **overrides):
        pipeline.save_manifest(self.manifest, [{
            "demo_id": self.demo, "authorization_status": "approved", "asr_status": "complete",
            "transcript_status": "pending", "redaction_status": "pending", "annotation_status": "pending",
            **overrides,
        }])

    def segment_id(self, index):
        return f"{self.demo}_s{index:04d}"

    def segment(self, index, text, **extra):
        return {
            "demo_id": self.demo, "segment_id": self.segment_id(index), "speaker_role": "patient",
            "start_ms": index * 2000, "end_ms": index * 2000 + 1500, "raw_text": text, **extra,
        }

    def evidence(self, index, quote):
        return {"demo_id": self.demo, "segment_id": self.segment_id(index), "quote": quote}

    def test_redaction_and_extraction_isolate_encounters_even_at_blank_boundary(self):
        pipeline.write_jsonl(self.transcript, [
            self.segment(1, "第一次复诊"), self.segment(2, "", encounter_start=True),
            self.segment(3, "这一次换药"), self.segment(4, "时间记不清楚"),
        ])
        pipeline.cmd_approve_transcript(self.args())
        with patch.object(pipeline, "local_chat", return_value={"spans": []}) as llm:
            pipeline.cmd_redact(self.args())
        redact_inputs = [json.loads(call.args[2][1]["content"].split("\n", 1)[1]) for call in llm.call_args_list]
        self.assertEqual([[segment["segment_id"] for segment in group] for group in redact_inputs], [
            [self.segment_id(1)], [self.segment_id(3), self.segment_id(4)],
        ])
        encounter_ids = [f"{self.demo}_e001", f"{self.demo}_e002"]
        for path in (self.redacted, self.restricted):
            self.assertEqual([row["encounter_id"] for row in pipeline.read_jsonl(path)], [
                encounter_ids[0], encounter_ids[1], encounter_ids[1],
            ])
        pipeline.cmd_approve_redaction(self.args())

        first = self.evidence(1, "第一次复诊")
        second = self.evidence(3, "这一次换药")
        third = self.evidence(4, "时间记不清楚")
        model_responses = [
            {"items": [{"observation": "第一次", "encounter_id": "model-guess", "evidence": [first]},
                       {"observation": "跨次合并", "evidence": [first, second]}]},
            {"items": [{"observation": "第二次", "evidence": [second]},
                       {"observation": "跨输入引用", "evidence": [second, third]}]},
            {"items": [{"observation": "不确定", "assertion_status": "unknown", "evidence": [third]}]},
        ]
        with patch.object(pipeline, "local_chat", side_effect=model_responses) as llm:
            pipeline.cmd_extract(self.args(segments_per_chunk=1))
        model_inputs = [json.loads(call.args[2][1]["content"]) for call in llm.call_args_list]
        self.assertEqual([payload["encounter_id"] for payload in model_inputs], [
            encounter_ids[0], encounter_ids[1], encounter_ids[1],
        ])
        annotation = pipeline.read_json(self.annotation)
        self.assertEqual(annotation["encounter_ids"], encounter_ids)
        self.assertEqual([(item["encounter_id"], item["observation"], item["evidence"]) for item in annotation["items"]], [
            (encounter_ids[0], "第一次", [first]), (encounter_ids[1], "第二次", [second]),
            (encounter_ids[1], "不确定", [third]),
        ])

    def test_invalid_transcript_boundary_cannot_be_approved(self):
        pipeline.write_jsonl(self.transcript, [
            self.segment(1, "第一次复诊"), self.segment(2, "第二次换药", encounter_start="true"),
        ])
        with self.assertRaises(pipeline.PipelineError):
            pipeline.cmd_approve_transcript(self.args())
        self.assertEqual(pipeline.read_manifest(self.manifest)[0]["transcript_status"], "pending")

    def test_empty_encounter_cannot_be_approved(self):
        pipeline.write_jsonl(self.transcript, [
            self.segment(1, "第一次复诊"), self.segment(2, "", encounter_start=True),
        ])
        with self.assertRaisesRegex(pipeline.PipelineError, "没有可复核"):
            pipeline.cmd_approve_transcript(self.args())

    def test_legacy_redaction_without_encounter_labels_is_one_encounter(self):
        self.save_status(transcript_status="approved", redaction_status="approved")
        pipeline.write_jsonl(self.redacted, [
            {"demo_id": self.demo, "segment_id": self.segment_id(1), "deidentified_text": "第一次复诊"},
            {"demo_id": self.demo, "segment_id": self.segment_id(2), "deidentified_text": "需要换药"},
        ])
        original = self.redacted.read_bytes()
        with patch.object(pipeline, "local_chat", return_value={"items": []}) as llm:
            pipeline.cmd_extract(self.args())
        llm.assert_called_once()
        self.assertEqual(pipeline.read_json(self.annotation)["encounter_ids"], [f"{self.demo}_e001"])
        self.assertEqual(self.redacted.read_bytes(), original)

    def test_redaction_approval_rejects_disagreement_about_encounter(self):
        self.save_status(transcript_status="approved", redaction_status="review_pending")
        public = {"demo_id": self.demo, "segment_id": self.segment_id(1), "encounter_id": f"{self.demo}_e001"}
        pipeline.write_jsonl(self.redacted, [public])
        pipeline.write_jsonl(self.restricted, [{**public, "encounter_id": f"{self.demo}_e002"}])
        with self.assertRaisesRegex(pipeline.PipelineError, "问诊编号不一致"):
            pipeline.cmd_approve_redaction(self.args())

    def test_transcribe_selected_samples_loads_model_once_and_saves_partial_progress(self):
        rows = []
        for index in range(1, 4):
            demo_id = f"demo_{index:03d}"
            audio = self.project / f"{demo_id}.wav"
            audio.write_bytes(b"synthetic sound fixture")
            rows.append({
                "demo_id": demo_id, "audio_path": audio.name, "sha256": pipeline.digest_file(audio),
                "asr_status": "pending", "authorization_status": "approved" if index != 1 else "pending",
            })
        pipeline.save_manifest(self.manifest, rows)
        segment = SimpleNamespace(start=0, end=1, text="测试", avg_logprob=0, no_speech_prob=0)
        model = Mock()
        model.transcribe.side_effect = [([segment], SimpleNamespace(language="zh", duration=1)), RuntimeError("failed")]
        args = self.args(demo_id=None, demo_ids=["demo_002", "demo_003"], asr_backend="faster-whisper", language="zh")
        with patch.object(pipeline, "load_asr_backend", return_value=(model, "fake-model", "")) as load:
            with self.assertRaisesRegex(pipeline.PipelineError, "demo_003 ASR 失败"):
                pipeline.cmd_transcribe(args)
        load.assert_called_once()
        self.assertEqual([Path(call.args[0]).stem for call in model.transcribe.call_args_list], ["demo_002", "demo_003"])
        self.assertEqual([row["asr_status"] for row in pipeline.read_manifest(self.manifest)], ["pending", "complete", "pending"])
