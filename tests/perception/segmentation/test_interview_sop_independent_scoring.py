"""Check source isolation, immutability, and independently failed ratings."""

import copy
import json
import unittest
from unittest.mock import Mock

from scripts.interviews.sop_independent_scoring import revise_capture, score_capture, score_record


class IndependentScoringTest(unittest.TestCase):
    def setUp(self):
        self.case = {"facts": [
            {"id": "F1", "field": "wound.pain", "state": "present", "value": "伤口疼",
             "scope": "current", "temporal_status": "current", "scorable": True,
             "disclosure": "opening"},
            {"id": "F2", "field": "wound.location", "state": "present", "value": "踝部",
             "scope": "current", "scorable": True},
        ]}
        self.dialogue = {
            "arm": "hidden-arm",
            "turns": [
                {"turn_id": "T001", "role": "doctor", "text": "伤口现在疼吗？"},
                {"turn_id": "T002", "role": "patient", "text": "伤口疼", "disclosures": ["hidden"]},
                {"turn_id": "T003", "role": "doctor", "action": "finish", "text": "旧终稿摘要"},
            ],
            "doctor_record": {"summary": "旧终稿"},
            "initial_chart": [
                {"chart_id": "C001", "field": "wound.location", "state": "present", "value": "踝部",
                 "scope": "current", "applicable_to_current_visit": True},
            ],
        }
        self.record = {"summary": "", "handoff": [], "entries": [
            {"field": "wound.pain", "state": "present", "value": "伤口疼",
             "scope": "current", "temporal_status": "current", "turn_ids": ["T002"]},
            {"field": "wound.location", "state": "present", "value": "踝部", "scope": "current", "turn_ids": ["C001"]},
        ]}

    def capture_verdict(self):
        return {"facts": [
            {"fact_id": "F1", "dialogue": {"status": "correct", "evidence": [{"turn_id": "T002", "quote": "伤口疼"}]}},
            {"fact_id": "F2", "dialogue": {"status": "missing", "evidence": []}},
        ], "patient_claim_issues": []}

    def record_verdict(self):
        return {"facts": [
            {"fact_id": "F1", "record": {"status": "correct", "evidence": [{"record_id": "entry_01", "quote": "伤口疼"}]},
             "dialogue_support": [{"record_id": "entry_01", "turn_id": "T002", "quote": "伤口疼"}], "chart_support": []},
            {"fact_id": "F2", "record": {"status": "correct", "evidence": [{"record_id": "entry_02", "quote": "踝部"}]},
             "dialogue_support": [], "chart_support": [{"record_id": "entry_02", "chart_id": "C001", "quote": "踝部"}]},
        ], "record_claim_issues": []}

    def capture(self, verdict=None):
        return score_capture(self.case, self.dialogue, Mock(return_value=verdict or self.capture_verdict()),
                             judge_model="fixture")

    def score(self, capture, verdict=None, record=None):
        return score_record(self.case, self.dialogue, record or self.record, capture,
                            Mock(return_value=verdict or self.record_verdict()), judge_model="fixture")

    def test_capture_model_does_not_receive_terminal_material_or_disclosures(self):
        judge = Mock(return_value=self.capture_verdict())
        first = score_capture(self.case, self.dialogue, judge, judge_model="fixture")
        second = score_capture(self.case, {**self.dialogue, "doctor_record": self.record,
                                           "final_summary": "新终稿"}, judge, judge_model="fixture")

        self.assertEqual(first, second)
        self.assertEqual(judge.call_args_list[0], judge.call_args_list[1])
        payload = json.loads(judge.call_args.args[0][1]["content"])
        self.assertEqual(set(payload), {"dialogue", "reference_facts"})
        self.assertEqual([turn["turn_id"] for turn in payload["dialogue"]], ["T001", "T002"])
        self.assertNotIn("disclosures", payload["dialogue"][1])
        self.assertNotIn("disclosure", payload["reference_facts"][0])
        self.assertEqual(first["review_status"], "automatic")

    def test_two_records_use_the_same_frozen_capture_and_separate_chart_credit(self):
        capture = self.capture()
        original_capture = copy.deepcopy(capture)
        first = self.score(capture)
        variant = self.record_verdict()
        variant["facts"][0] = {
            "fact_id": "F1", "record": {"status": "missing", "evidence": []}, "dialogue_support": [],
        }
        second = self.score(capture, variant, record={**self.record, "summary": "示例摘要"})

        self.assertEqual(capture, original_capture)
        self.assertEqual(first["capture_sha256"], second["capture_sha256"])
        self.assertNotEqual(first["record_sha256"], second["record_sha256"])
        self.assertEqual((first["correct_record"], first["chart_supported_record"], first["evidence_retention"]),
                         (2, 1, 1))
        self.assertEqual(second["documentation_loss"], ["F1"])
        self.assertEqual(second["evidence_retention"], 0)

    def test_source_mismatches_or_changes_to_frozen_grades_rejected_before_judging(self):
        capture = self.capture()
        tampered = copy.deepcopy(capture)
        tampered["fact_ratings"][0]["dialogue"]["status"] = "unknown"
        altered_turns = copy.deepcopy(self.dialogue)
        altered_turns["turns"][1]["text"] = "没疼"
        altered_facts = copy.deepcopy(self.case)
        altered_facts["facts"][0]["value"] = "另一事实"
        judge = Mock()
        for case, dialogue, frozen in ((self.case, self.dialogue, tampered),
                                       (self.case, altered_turns, capture),
                                       (altered_facts, self.dialogue, capture)):
            with self.subTest(case=case, dialogue=dialogue), self.assertRaisesRegex(ValueError, "不符"):
                score_record(case, dialogue, self.record, frozen, judge, judge_model="fixture")
        judge.assert_not_called()

    def test_invalid_claims_preserve_verified_facts_and_leave_claim_score_missing(self):
        capture_response = self.capture_verdict()
        capture_response["patient_claim_issues"] = [
            {"kind": "unsupported", "fact_id": None, "turn_id": "T001", "quote": "伤口现在疼吗？"},
        ]
        capture = self.capture(capture_response)
        self.assertEqual(capture["capture_fact_rating_status"], "complete")
        self.assertEqual(capture["correct_capture"], 1)
        self.assertIsNone(capture["patient_claim_issues"])
        self.assertEqual(capture["status"], "partial")
        verdict = self.record_verdict()
        verdict["record_claim_issues"] = [
            {"kind": "unsupported", "fact_id": None, "record_id": "T002", "quote": "伤口疼"},
        ]
        result = self.score(capture, verdict)
        self.assertEqual((result["record_fact_rating_status"], result["record_claim_issue_status"]), ("complete", "failed"))
        self.assertEqual(result["correct_record"], 2)
        self.assertIsNone(result["unsupported_claims"])
        self.assertEqual(result["capture_sha256"], capture["capture_sha256"])

    def test_bad_record_id_or_failed_fact_rating_cannot_be_converted_to_a_zero(self):
        verdict = self.record_verdict()
        verdict["facts"][0]["record"]["evidence"][0]["record_id"] = "entry_99"
        result = self.score(self.capture(), verdict)
        self.assertEqual(result["record_fact_rating_status"], "partial")
        self.assertNotIn("record", result["fact_ratings"][0])
        self.assertIsNone(result["correct_record"])
        self.assertIsNone(result["evidence_retention"])
        capture_response = self.capture_verdict()
        capture_response["facts"].pop()
        result = self.capture(capture_response)
        self.assertIsNone(result["correct_capture"])
        self.assertEqual(result["fact_ratings"][1]["rating_status"], "failed")
        self.assertNotIn("dialogue", result["fact_ratings"][1])

    def test_confirmed_contradiction_cannot_also_support_capture_credit(self):
        verdict = self.capture_verdict()
        verdict["patient_claim_issues"] = [
            {"kind": "contradiction", "fact_id": "F1", "turn_id": "T002", "quote": "伤口疼"},
        ]
        capture = self.capture(verdict)

        self.assertEqual(capture["capture_fact_rating_status"], "complete")
        self.assertEqual(capture["correct_capture"], 0)
        self.assertEqual(capture["fact_ratings"][0]["dialogue"]["status"], "wrong")
        self.assertEqual(capture["scoring_warnings"], [{"kind": "capture_uses_flagged_patient_claim", "fact_id": "F1"}])

    def test_exact_quotation_does_not_override_incompatible_field_wound_or_time(self):
        for metadata in ({"scope": "other_wound"}, {"temporal_status": "planned"}, {"field": "wound.change"}):
            with self.subTest(metadata=metadata):
                record = copy.deepcopy(self.record)
                record["entries"][0].update(metadata)
                result = self.score(self.capture(), record=record)
                self.assertNotIn("F1", result["retained_fact_ids"] or [])
                self.assertNotEqual(result["fact_ratings"][0].get("supported_record_status"), "correct")

    def test_manual_revision_preserves_parent_links_and_a_distinct_review_state(self):
        capture = self.capture()
        old_capture = copy.deepcopy(capture)
        reviewed = revise_capture(self.case, self.dialogue, capture, self.capture_verdict(), reviewer="fixture-reviewer")
        self.assertEqual(capture, old_capture)
        self.assertNotEqual(capture["capture_sha256"], reviewed["capture_sha256"])
        self.assertEqual(reviewed["parent_capture_sha256"], capture["capture_sha256"])
        self.assertEqual(reviewed["review_status"], "human_reviewed")
        self.assertEqual(self.score(reviewed)["evidence_retention"], 1)

    def test_pending_handoff_does_not_document_a_confirmed_fact(self):
        record = {**self.record, "handoff": [
            {"field": "wound.pain", "note": "伤口疼待核对", "turn_ids": ["T002"]},
        ]}
        verdict = self.record_verdict()
        verdict["facts"][0]["record"]["evidence"][0]["record_id"] = "handoff_01"
        verdict["facts"][0]["dialogue_support"][0]["record_id"] = "handoff_01"
        scored = self.score(self.capture(), verdict, record=record)

        self.assertEqual(scored["fact_ratings"][0]["supported_record_status"], "unsupported")
        self.assertEqual(scored["evidence_retention"], 0)


if __name__ == "__main__":
    unittest.main()
