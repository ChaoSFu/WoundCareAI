"""Check evidence-limited annotations on a saved interview."""

import json
import unittest
from unittest.mock import Mock

from scripts.interviews.sop_case_011_audit import analyze_run


class InterviewSopCase011AuditTest(unittest.TestCase):
    def setUp(self):
        self.run = {
            "field_labels": {"wound.pain": "疼痛", "care.dressing_change": "换药"},
            "reference_facts": [
                {"id": "F1", "field": "wound.pain", "scorable": True},
                {"id": "F2", "field": "care.dressing_change", "scorable": True},
            ],
            "dialogue": {
                "status": "completed", "stop_reason": "budget_forced_close",
                "turns": [
                    {"turn_id": "T001", "role": "patient", "action": "opening", "text": "你好"},
                    {"turn_id": "T002", "role": "doctor", "action": "ask", "text": "换过药吗？"},
                    {"turn_id": "T003", "role": "patient", "action": "reply", "text": "伤口疼"},
                    {"turn_id": "T004", "role": "doctor", "action": "ask", "text": "换过药吗。"},
                    {"turn_id": "T005", "role": "patient", "action": "reply", "text": "我说不准"},
                ],
                "doctor_record": {"summary": "旧终稿"},
            },
            "scoring": {"fact_scores": [
                {"fact_id": "F1", "dialogue": {"status": "correct",
                                               "evidence": [{"turn_id": "T003", "quote": "伤口疼"}]}},
                {"fact_id": "F2", "dialogue": {"status": "missing", "evidence": []}},
            ]},
        }

    def test_missing_rating_stays_unresolved_without_annotation(self):
        summary, questions, facts = analyze_run(self.run, max_turns=3)

        self.assertEqual(summary["annotation_status"], "not_requested")
        self.assertIsNone(summary["new_candidate_fact_question_rate"])
        self.assertEqual(summary["exact_repeats"], 1)
        self.assertEqual(questions[-1]["budget_before_question"], 2)
        self.assertEqual(facts[0]["first_cited_correct_turn"], "T003")
        self.assertEqual(facts[1]["candidate_causes"], ["unresolved"])

    def test_annotations_validate_literals_and_distinguish_spontaneous_information(self):
        judge = Mock(return_value={
            "questions": [
                {"turn_id": turn, "fields": ["care.dressing_change"], "answer_relation": relevance,
                 "repeats_turn_id": repeat}
                for turn, relevance, repeat in (("T002", "unrelated", None), ("T004", "related", "T002"))
            ],
            "facts": [
                {"fact_id": "F1", "asked_turn_ids": [], "followup_needed": None, "candidate_causes": [],
                 "patient_evidence": [{"turn_id": "T003", "quote": "伤口疼", "adequacy": "sufficient"}]},
                {"fact_id": "F2", "asked_turn_ids": ["T002", "T004"], "followup_needed": True,
                 "candidate_causes": ["asked_not_disclosed"],
                 "patient_evidence": [{"turn_id": "T005", "quote": "换过", "adequacy": "sufficient"}]},
            ],
        })

        summary, _, facts = analyze_run(self.run, judge)

        self.assertEqual(summary["annotation_status"], "complete")
        self.assertEqual(summary["new_candidate_fact_question_rate"], 0.5)
        self.assertEqual(summary["unaddressed_reference_fields"], ["wound.pain"])
        self.assertEqual(facts[0]["first_candidate_disclosure"], "after_other_question")
        self.assertEqual(facts[1]["annotation"]["rejected_evidence"], 1)
        self.assertIsNone(facts[1]["first_candidate_sufficient_turn"])
        self.assertNotIn("伤口疼", json.dumps(facts, ensure_ascii=False))
        payload = json.loads(judge.call_args.args[0][1]["content"])
        self.assertNotIn("scoring", payload)
        self.assertNotIn("doctor_record", payload)
