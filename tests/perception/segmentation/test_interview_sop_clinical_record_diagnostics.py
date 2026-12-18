"""Verify that format repair preserves previously valid record rows."""

import json
import unittest
from unittest.mock import patch

from scripts.interviews import sop_clinical_record_diagnostics as diagnostic
from scripts.interviews.offline_sop_pipeline import LLMOutputError


class ClinicalRecordDiagnosticsTest(unittest.TestCase):
    def setUp(self):
        self.checkpoint = {
            "case_id": "fixture", "arm": "M3", "seed": 3,
            "dialogue": {"turns": [{"turn_id": "T001", "role": "patient", "action": "opening",
                                     "text": "合成患者答话"}], "initial_chart": []},
            "field_labels": {"wound.pain": "合成字段"},
        }
        self.setup = {"endpoints": {"doctor": "http://localhost/v1"}, "models": {"doctor": "fixture"},
                      "timeout_seconds": 20, "max_tokens": {"record": 1800}}
        self.valid = {"field": "wound.pain", "state": "present", "value": "合成患者答话", "scope": "current",
                      "temporal_status": "current", "turn_ids": ["T001"]}

    def test_localized_repair_preserves_valid_rows(self):
        bad = {**self.valid, "temporal_status": "bad"}
        original = {"summary": "原摘要", "entries": [self.valid, bad], "handoff": []}
        seen = []

        def fake(url, model, messages, timeout, max_tokens, *, seed, request_observer, response_content_observer):
            seen.append(messages)
            response = original if len(seen) == 1 else {"repairs": [{"section": "entries", "index": 1, "item": self.valid}]}
            request_observer({"finish_reason": "stop"})
            response_content_observer(json.dumps(response))
            return response

        with patch.object(diagnostic, "local_chat", side_effect=fake):
            result = diagnostic.diagnose(self.checkpoint, self.setup)
        self.assertTrue(result["generation_success"])
        self.assertEqual(result["record"]["summary"], original["summary"])
        self.assertEqual(result["record"]["entries"][0], self.valid)
        self.assertEqual(result["record"]["entries"][1], self.valid)
        self.assertEqual(result["attempts"][0]["invalid_locations"], [{"section": "entries", "index": 1,
                                                                       "reason": "doctor_record_temporal_shape"}])
        self.assertEqual([m["role"] for m in seen[1]], ["system", "user", "assistant", "user"])
        self.assertIn("仅修复", seen[1][-1]["content"])

    def test_parse_error_retains_raw_and_feedback(self):
        seen = []

        def fake(url, model, messages, timeout, max_tokens, *, seed, request_observer, response_content_observer):
            seen.append(messages)
            response_content_observer("{truncated")
            request_observer({"error_stage": "assistant_json"})
            raise LLMOutputError("fixture malformed")

        with patch.object(diagnostic, "local_chat", side_effect=fake):
            result = diagnostic.diagnose(self.checkpoint, self.setup)
        self.assertFalse(result["generation_success"])
        self.assertEqual(result["failure"], "LLMOutputError")
        self.assertEqual(result["attempts"][0]["raw_assistant_content"], "{truncated")
        self.assertEqual(result["attempts"][1]["repair_request"]["validation_error"], "LLMOutputError")
        self.assertEqual(seen[1][2]["content"], "{truncated")
