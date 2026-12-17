"""Verify frozen record comparison and separation of grading inputs."""

import copy
import hashlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.interviews import sop_dialogue_record_pilot as pilot
from scripts.interviews.sop_dialogue_runtime import RECORD_EVIDENCE_EXTRACTION


class InterviewSopDialogueRecordPilotTest(unittest.TestCase):
    facts = (
        ("F1", "wound.pain", "伤口疼"),
        ("F2", "patient.goal", "想问能不能拆线"),
    )

    def setUp(self):
        self.checkpoint = {
            "dialogue": {"status": "completed", "turns": [
                {"turn_id": "T001", "role": "doctor", "action": "ask", "text": "今天想解决什么问题？"},
                {"turn_id": "T002", "role": "patient", "action": "reply", "text": "伤口疼，想问能不能拆线。",
                 "disclosures": [{"fact_id": "F2", "quote": "想问能不能拆线"}]},
                {"turn_id": "T003", "role": "doctor", "action": "finish", "text": "历史收尾"},
            ], "final_summary": "历史摘要", "doctor_record": {"summary": "历史摘要"}},
            "field_labels": {field: field for _, field, _ in self.facts},
            "reference_facts": [
                {"id": fact_id, "field": field, "value": quote, "scorable": True,
                 "evidence": [{"quote": f"原录音 {quote}"}]}
                for fact_id, field, quote in self.facts
            ],
            "scoring": {"fact_scores": [
                {"fact_id": fact_id, "dialogue": {"status": "correct"}}
                for fact_id, _, _ in self.facts
            ]},
        }
        self.candidate = {"field": "patient.goal", "turn_id": "T002", "quote": "想问能不能拆线"}

    def doctor(self, messages):
        system, message = messages
        payload = json.loads(message["content"])
        expected_keys = {"fields", "dialogue"}
        guided = "evidence_candidates" in payload
        self.assertEqual(set(payload), expected_keys | ({"evidence_candidates"} if guided else set()))
        self.assertEqual([turn["turn_id"] for turn in payload["dialogue"]], ["T001", "T002"])
        self.assertTrue(all(set(turn) == {"turn_id", "role", "text"} for turn in payload["dialogue"]))
        if system["content"] == RECORD_EVIDENCE_EXTRACTION:
            return {"evidence": [self.candidate, {**self.candidate, "turn_id": "T001"}]}
        if guided:
            self.assertEqual(payload["evidence_candidates"], [self.candidate])
        retained = self.facts if guided else self.facts[:1]
        return {"summary": "", "entries": [
            {"field": field, "value": quote, "state": "present", "scope": "current", "turn_ids": ["T002"]}
            for _, field, quote in retained
        ], "handoff": []}

    def judge(self, messages, *, drift=False):
        payload = json.loads(messages[1]["content"])
        self.assertEqual(set(payload), {"reference_facts", "dialogue", "final_record"})
        self.assertEqual([turn["turn_id"] for turn in payload["dialogue"]], ["T001", "T002"])
        self.assertNotIn("历史摘要", messages[1]["content"])
        records = {record["field"]: record["record_id"] for record in payload["final_record"]}
        missing = {"status": "missing", "evidence": []}
        return {"facts": [
            {"fact_id": fact_id,
             "dialogue": missing if drift and field == "patient.goal" else {
                 "status": "correct", "evidence": [{"turn_id": "T002", "quote": quote}],
             },
             "record": {"status": "correct", "evidence": [{"record_id": records[field], "quote": quote}]}
             if field in records else missing}
            for fact_id, field, quote in self.facts
        ], "patient_claim_issues": [], "record_claim_issues": []}

    def test_frozen_pilot_keeps_a_common_denominator_and_blind_generation(self):
        baseline = copy.deepcopy(self.checkpoint)
        doctor = Mock(side_effect=self.doctor)
        judge = Mock(side_effect=self.judge)
        result = pilot.compare_records(self.checkpoint, doctor, judge)

        self.assertEqual(result["fixed_capture_fact_ids"], ["F1", "F2"])
        self.assertEqual(result["evidence_extraction"], {"candidates": [self.candidate], "rejected": 1})
        self.assertEqual(result["arms"]["direct"]["captured_and_recorded"], 1)
        self.assertEqual(result["arms"]["with_evidence"]["captured_and_recorded"], 2)
        self.assertEqual(result["retention_difference_pp"], 50)
        self.assertEqual(doctor.call_count, 3)
        self.assertEqual(judge.call_count, 2)
        self.assertEqual(self.checkpoint, baseline)

    def test_capture_rating_drift_withholds_the_difference(self):
        judge = Mock(side_effect=lambda messages: self.judge(messages, drift=True))
        result = pilot.compare_records(self.checkpoint, self.doctor, judge)

        self.assertEqual(result["fixed_capture_fact_ids"], ["F1", "F2"])
        self.assertEqual(result["arms"]["with_evidence"]["capture_changed"], ["F2"])
        self.assertIsNone(result["retention_difference_pp"])

    def test_rescore_only_retries_the_saved_unscored_record(self):
        endpoint = hashlib.sha256(pilot.DEFAULT_URL.encode()).hexdigest()
        setup = {"doctor_model": "doctor-fixture", "judge_model": "judge-fixture", "request_timeout_seconds": 30,
                 "max_tokens": {"doctor": 1800, "judge": 9000}, "endpoint_sha256": {"doctor": endpoint, "judge": endpoint}}
        provenance = {"source_report_sha256": "report", "source_run_plan_sha256": "plan",
                      "source_checkpoint_sha256": "checkpoint"}

        def initial_response(url, model, messages, timeout, tokens):
            if model == "doctor-fixture":
                return self.doctor(messages)
            verdict = self.judge(messages)
            if len(json.loads(messages[1]["content"])["final_record"]) == 2:
                verdict["record_claim_issues"] = [
                    {"kind": "unsupported", "fact_id": "F2", "record_id": "T002", "quote": "想问能不能拆线"},
                ]
            return verdict

        def retry_response(url, model, messages, timeout, tokens):
            self.assertEqual((url, model, timeout, tokens), (pilot.DEFAULT_URL, "judge-fixture", 30, 9000))
            self.assertIn('["entry_01", "entry_02"]', messages[0]["content"])
            return self.judge(messages)

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "run"
            original = Path(temp) / "pilot.json"
            output = Path(temp) / "rescore.json"
            args = (source, output, "fixture", "with_sop", 1, pilot.DEFAULT_URL, pilot.DEFAULT_URL)
            with (
                patch.object(pilot, "load_saved_dialogue_run", return_value=(self.checkpoint, setup, provenance)),
                patch.object(pilot, "local_chat", side_effect=initial_response),
            ):
                first = pilot.run_pilot(source, original, *args[2:])
            original_bytes = original.read_bytes()
            self.assertIn("终稿无据或矛盾陈述评分", first["arms"]["with_evidence"]["scoring_error"])
            self.assertIsNone(first["retention_difference_pp"])

            with (
                patch.object(pilot, "load_saved_dialogue_run", return_value=(self.checkpoint, setup, provenance)),
                patch.object(pilot, "local_chat", side_effect=retry_response) as model,
            ):
                recovered = pilot.run_pilot(*args, rescore_from=original)
                model.assert_called_once()
            self.assertEqual(original.read_bytes(), original_bytes)
            self.assertEqual(recovered["arms"]["direct"], first["arms"]["direct"])
            self.assertEqual(recovered["arms"]["with_evidence"]["doctor_record"],
                             first["arms"]["with_evidence"]["doctor_record"])
            self.assertEqual(recovered["retention_difference_pp"], 50)
            self.assertEqual(recovered["rescore"]["source_pilot_sha256"], hashlib.sha256(original_bytes).hexdigest())
            self.assertEqual(recovered["comparison_protocol_status"], "mixed_protocol_engineering")
            attempts = recovered["arms"]["with_evidence"]["scoring_attempts"]
            self.assertEqual([attempt["rescore_attempt"] for attempt in attempts], [0, 1])
            self.assertEqual([attempt["scoring_protocol_version"] for attempt in attempts],
                             [pilot.BASE_PROTOCOL, pilot.REPLAY_PROTOCOL])
            self.assertEqual(attempts[0]["record_sha256"], attempts[1]["record_sha256"])
            self.assertEqual(recovered["pending_manual_review"], [])

            failed = Path(temp) / "failed.json"
            with (
                patch.object(pilot, "load_saved_dialogue_run", return_value=(self.checkpoint, setup, provenance)),
                patch.object(pilot, "local_chat", side_effect=initial_response) as model,
            ):
                unresolved = pilot.run_pilot(source, failed, *args[2:], rescore_from=original)
                self.assertEqual(len(unresolved["pending_manual_review"]), 1)
                self.assertEqual(model.call_count, 2)
                with self.assertRaisesRegex(ValueError, "只进行一次"):
                    pilot.run_pilot(source, Path(temp) / "repeat.json", *args[2:], rescore_from=failed)
                self.assertEqual(model.call_count, 2)

            conflicting = {**provenance, "source_checkpoint_sha256": "different checkpoint"}
            with (
                patch.object(pilot, "load_saved_dialogue_run", return_value=(self.checkpoint, setup, conflicting)),
                patch.object(pilot, "local_chat") as model,
                self.assertRaisesRegex(ValueError, "不符"),
            ):
                pilot.run_pilot(source, Path(temp) / "mismatch.json", *args[2:], rescore_from=original)
            model.assert_not_called()
