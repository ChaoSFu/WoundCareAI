"""Synthetic checks for keeping separately reviewed encounters apart."""

import hashlib
import json
import urllib.error
from argparse import Namespace
from contextlib import redirect_stdout
from email.message import Message
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.interviews import offline_sop_pipeline as pipeline


class LocalChatRequestDiagnosticTests(TestCase):
    endpoint = "http://127.0.0.1:8001/v1"

    def call(self, response, trace, content, *, seed=None):
        opener = Mock()
        headers = Message()
        headers["X-Request-ID"] = "req-synthetic"
        reply = Mock(status=200, headers=headers, read=Mock(return_value=response))
        opener.open.return_value.__enter__ = Mock(return_value=reply)
        opener.open.return_value.__exit__ = Mock(return_value=False)
        messages = [{"role": "system", "content": "private-system"}, {"role": "user", "content": "private-user"}]
        with patch.object(pipeline.urllib.request, "build_opener", return_value=opener):
            result = pipeline.local_chat(self.endpoint, "synthetic", messages, 1, 50, seed=seed,
                                         request_observer=trace.append, response_content_observer=content.append)
        return result, opener.open.call_args.args[0].data

    def test_diagnostic_hashes_transmitted_request_and_separates_wire_content_and_parsed_output(self):
        first = ' {"text":"private-answer"} '
        second = '```json\n{"text": "private-answer"}\n```'
        traces, contents = [], []
        for index, value in enumerate((first, second)):
            raw = json.dumps({"id": f"chatcmpl-{index}", "choices": [
                {"finish_reason": "stop", "message": {"content": value}},
            ]}).encode()
            result, request = self.call(raw, traces, contents, seed=13)
            sent = json.loads(request)
            self.assertEqual(result, {"text": "private-answer"})
            self.assertEqual(traces[-1]["request_sha256"], hashlib.sha256(request).hexdigest())
            self.assertEqual(traces[-1]["response_sha256"], hashlib.sha256(raw).hexdigest())
            self.assertEqual(traces[-1]["content_sha256"], hashlib.sha256(value.encode()).hexdigest())
            self.assertEqual(traces[-1]["parameters"], {key: val for key, val in sent.items() if key != "messages"})
            self.assertEqual(traces[-1]["parameters"]["seed"], 13)
            self.assertEqual(traces[-1]["parameters"]["temperature"], 0.1)
            self.assertNotIn("top_p", sent)
            self.assertEqual([item["role"] for item in traces[-1]["messages"]], ["system", "user"])
            self.assertEqual(traces[-1]["request_id"], "req-synthetic")
            self.assertEqual(traces[-1]["response_id"], f"chatcmpl-{index}")
            self.assertEqual(traces[-1]["finish_reason"], "stop")
            self.assertEqual(traces[-1]["status"], "success")
        self.assertEqual(contents, [first, second])
        self.assertEqual(traces[0]["request_sha256"], traces[1]["request_sha256"])
        self.assertNotEqual(traces[0]["response_sha256"], traces[1]["response_sha256"])
        self.assertNotEqual(traces[0]["content_sha256"], traces[1]["content_sha256"])
        self.assertEqual(traces[0]["parsed_output_sha256"], traces[1]["parsed_output_sha256"])
        self.assertNotIn("private-", json.dumps(traces))

    def test_content_observer_is_available_for_truncated_unparseable_or_partwise_text(self):
        for finish_reason, stage, error_type in (("length", "finish_reason", "LLMOutputError"),
                                                  ("stop", "assistant_json", "JSONDecodeError")):
            with self.subTest(finish_reason=finish_reason):
                body = json.dumps({"choices": [{"finish_reason": finish_reason,
                                                 "message": {"content": ['{', {"text": '"private-answer'}]}}]}).encode()
                traces, contents = [], []
                with self.assertRaises(pipeline.LLMOutputError):
                    self.call(body, traces, contents)
                self.assertEqual(contents, ['{"private-answer'])
                self.assertEqual(len(traces), 1)
                self.assertEqual(traces[0]["error_stage"], stage)
                self.assertEqual(traces[0]["error_type"], error_type)
                self.assertEqual(traces[0]["finish_reason"], finish_reason)
                self.assertNotIn("seed", traces[0]["parameters"])
                self.assertIsNone(traces[0]["parsed_output_sha256"])
                self.assertNotIn("private-", json.dumps(traces))

    def test_response_decode_and_http_failures_keep_wire_hashes_and_error_codes(self):
        traces, contents = [], []
        bad_envelope = b"invalid private-response JSON"
        with self.assertRaises(pipeline.PipelineError):
            self.call(bad_envelope, traces, contents)
        self.assertEqual(traces[0]["response_sha256"], hashlib.sha256(bad_envelope).hexdigest())
        self.assertEqual(traces[0]["error_stage"], "response_decode")
        self.assertEqual(traces[0]["error_type"], "JSONDecodeError")
        self.assertEqual(contents, [])

        error_body = b"private-error details"
        error = urllib.error.HTTPError(self.endpoint, 503, "unavailable", Message(), BytesIO(error_body))
        opener = Mock()
        opener.open.side_effect = error
        with patch.object(pipeline.urllib.request, "build_opener", return_value=opener):
            with self.assertRaisesRegex(pipeline.PipelineError, "HTTP 503"):
                pipeline.local_chat(self.endpoint, "synthetic", [], 1, 50, request_observer=traces.append)
        self.assertEqual(traces[1]["http_status"], 503)
        self.assertEqual(traces[1]["response_sha256"], hashlib.sha256(error_body).hexdigest())
        self.assertEqual(traces[1]["error_stage"], "http_exchange")
        self.assertEqual(traces[1]["error_type"], "HTTPError")
        self.assertNotIn("private-", json.dumps(traces))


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

    def test_redaction_retries_with_smaller_chunks_and_keeps_exact_spans(self):
        pipeline.write_jsonl(self.transcript, [
            self.segment(1, "测试甲来换药"), self.segment(2, "已经两天"),
        ])
        pipeline.cmd_approve_transcript(self.args())
        replacement = {"segment_id": self.segment_id(1), "type": "PERSON", "text": "测试甲"}
        calls = [pipeline.LLMOutputError("模型输出被截断"), {"spans": [replacement]}, {"spans": []}]
        with patch.object(pipeline, "local_chat", side_effect=calls) as llm:
            pipeline.cmd_redact(self.args(segments_per_chunk=2))
        inputs = [json.loads(call.args[2][1]["content"].split("\n", 1)[1]) for call in llm.call_args_list]
        self.assertEqual([[item["segment_id"] for item in chunk] for chunk in inputs], [
            [self.segment_id(1), self.segment_id(2)], [self.segment_id(1)], [self.segment_id(2)],
        ])
        self.assertEqual([item["deidentified_text"] for item in pipeline.read_jsonl(self.redacted)],
                         ["[PERSON]来换药", "已经两天"])
        self.assertEqual(pipeline.read_manifest(self.manifest)[0]["redaction_status"], "review_pending")

    def test_invalid_redaction_response_leaves_sample_pending(self):
        pipeline.write_jsonl(self.transcript, [self.segment(1, "合成问诊")])
        pipeline.cmd_approve_transcript(self.args())
        with patch.object(pipeline, "local_chat", return_value={}) as llm:
            with self.assertRaisesRegex(pipeline.PipelineError, f"{self.segment_id(1)} 脱敏失败"):
                pipeline.cmd_redact(self.args())
        self.assertEqual([call.args[4] for call in llm.call_args_list], [1500, 3000])
        self.assertEqual(pipeline.read_manifest(self.manifest)[0]["redaction_status"], "pending")
        self.assertFalse(self.redacted.exists())
        self.assertFalse(self.restricted.exists())

    def test_chat_rejects_truncated_json_without_exposing_content(self):
        response = {"choices": [{"finish_reason": "length", "message": {"content": '{"spans":[]}'}}]}
        opener = Mock()
        opener.open.return_value.__enter__ = Mock(return_value=Mock(read=Mock(
            return_value=json.dumps(response).encode(),
        )))
        opener.open.return_value.__exit__ = Mock(return_value=False)
        with patch.object(pipeline.urllib.request, "build_opener", return_value=opener):
            with self.assertRaisesRegex(pipeline.LLMOutputError, "达到生成上限"):
                pipeline.local_chat("http://127.0.0.1:8001/v1", "synthetic", [], 1, 1500)
            response["choices"][0] = {"finish_reason": "stop", "message": {"content": '{"name":"synthetic-secret'}}
            opener.open.return_value.__enter__.return_value.read.return_value = json.dumps(response).encode()
            with self.assertRaises(pipeline.LLMOutputError) as error:
                pipeline.local_chat("http://127.0.0.1:8001/v1", "synthetic", [], 1, 1500)
        self.assertNotIn("synthetic-secret", str(error.exception))

    def test_redaction_transport_error_is_reported_without_chunk_retry(self):
        segments = [{"segment_id": self.segment_id(index), "text": "合成"} for index in (1, 2)]
        opener = Mock()
        opener.open.side_effect = urllib.error.URLError("connection refused")
        with patch.object(pipeline.urllib.request, "build_opener", return_value=opener):
            with self.assertRaisesRegex(pipeline.PipelineError, "URLError"):
                pipeline.redaction_spans(self.args(), f"{self.demo}_e001", segments)
        opener.open.assert_called_once()

    def test_extract_retries_truncation_and_uses_each_actual_input_for_evidence(self):
        self.save_status(transcript_status="approved", redaction_status="approved")
        pipeline.write_jsonl(self.redacted, [
            {"segment_id": self.segment_id(1), "deidentified_text": "合成信息一"},
            {"segment_id": self.segment_id(2), "deidentified_text": "合成信息二"},
        ])
        first = self.evidence(1, "信息一")
        second = self.evidence(2, "信息二")
        results = [
            pipeline.LLMOutputError("达到生成上限"),
            {"items": [{"evidence": [first]}, {"evidence": [first, second]}]},
            {"items": [{"evidence": [second]}]},
        ]
        log = StringIO()
        with patch.object(pipeline, "local_chat", side_effect=results) as llm, redirect_stdout(log):
            pipeline.cmd_extract(self.args(segments_per_chunk=2, max_tokens=5000))
        inputs = [json.loads(call.args[2][1]["content"])["segments"] for call in llm.call_args_list]
        self.assertEqual([[segment["segment_id"] for segment in chunk] for chunk in inputs], [
            [self.segment_id(1), self.segment_id(2)], [self.segment_id(1)], [self.segment_id(2)],
        ])
        self.assertEqual([call.args[4] for call in llm.call_args_list], [5000, 5000, 5000])
        self.assertEqual([item["evidence"] for item in pipeline.read_json(self.annotation)["items"]],
                         [[first], [second]])
        self.assertIn("观察抽取进度：1/2 段", log.getvalue())
        self.assertIn("观察抽取进度：2/2 段", log.getvalue())
        self.assertEqual(pipeline.read_manifest(self.manifest)[0]["annotation_status"], "complete")

    def test_extract_does_not_publish_an_incomplete_sample(self):
        self.save_status(transcript_status="approved", redaction_status="approved")
        pipeline.write_jsonl(self.redacted, [
            {"segment_id": self.segment_id(1), "deidentified_text": "合成信息一"},
            {"segment_id": self.segment_id(2), "deidentified_text": "合成信息二"},
        ])
        with patch.object(pipeline, "local_chat", side_effect=[
            {"items": [{"evidence": [self.evidence(1, "信息一")]}]}, {}, {},
        ]) as llm:
            with self.assertRaisesRegex(pipeline.PipelineError, f"{self.segment_id(2)} 观察抽取失败"):
                pipeline.cmd_extract(self.args(segments_per_chunk=1))
        self.assertEqual(llm.call_count, 3)
        self.assertFalse(self.annotation.exists())
        self.assertEqual(pipeline.read_manifest(self.manifest)[0]["annotation_status"], "pending")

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
