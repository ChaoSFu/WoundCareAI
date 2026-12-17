"""Verify frozen record comparison and separation of grading inputs."""

import copy
import json
import unittest
from unittest.mock import Mock

from scripts.interviews.sop_dialogue_record_pilot import compare_records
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
        result = compare_records(self.checkpoint, doctor, judge)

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
        result = compare_records(self.checkpoint, self.doctor, judge)

        self.assertEqual(result["fixed_capture_fact_ids"], ["F1", "F2"])
        self.assertEqual(result["arms"]["with_evidence"]["capture_changed"], ["F2"])
        self.assertIsNone(result["retention_difference_pp"])
