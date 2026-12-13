"""Regression checks for strict quote and field validation in the judge retry."""

import unittest
from unittest.mock import Mock

from scripts.interviews.offline_sop_pipeline import PipelineError
from scripts.interviews.sop_dialogue_scoring import DialogueScoringError, score_dialogue


class InterviewSopDialogueScoringTest(unittest.TestCase):
    def setUp(self):
        self.quote = "走路时伤口疼"
        self.case = {"facts": [{"id": "F1", "field": "wound.pain", "value": self.quote, "scorable": True}]}
        self.dialogue = {
            "turns": [{"turn_id": "T001", "role": "patient", "text": self.quote}],
            "doctor_record": {
                "summary": self.quote,
                "entries": [{"field": "care.dressing_change", "value": self.quote}],
            },
        }

    def rating(self, record_id):
        return {
            "facts": [{
                "fact_id": "F1",
                "dialogue": {"status": "correct", "evidence": [{"turn_id": "T001", "quote": self.quote}]},
                "record": {"status": "correct", "evidence": [{"record_id": record_id, "quote": self.quote}]},
            }],
            "patient_claim_issues": [],
            "record_claim_issues": [],
        }

    def test_wrong_field_can_be_corrected_with_a_supported_summary_quote(self):
        judge = Mock(side_effect=[self.rating("entry_01"), self.rating("summary")])

        scores = score_dialogue(self.case, self.dialogue, judge)

        self.assertEqual(scores["correct_record"], 1)
        self.assertEqual(scores["judge_validation_retries"], 1)
        first, retry = (call.args[0] for call in judge.call_args_list)
        self.assertEqual(first[1], retry[1])
        self.assertIn("结构化记录的 field 必须与该参照事实的 field 一致", first[0]["content"])
        self.assertIn("评分引用了其他字段的结构化记录（entry_01）", retry[0]["content"])

    def test_wrong_field_and_inexact_replacement_quote_are_rejected(self):
        invalid_replacement = self.rating("summary")
        invalid_replacement["facts"][0]["record"]["evidence"][0]["quote"] = "没说过的话"
        judge = Mock(side_effect=[self.rating("entry_01"), invalid_replacement])

        with self.assertRaisesRegex(DialogueScoringError, "评分引文未出现在引用位置 summary") as captured:
            score_dialogue(self.case, self.dialogue, judge)

        self.assertEqual(captured.exception.validation_retries, 1)
        self.assertEqual(judge.call_count, 2)

    def test_valid_response_uses_no_retry(self):
        judge = Mock(return_value=self.rating("summary"))

        self.assertEqual(score_dialogue(self.case, self.dialogue, judge)["judge_validation_retries"], 0)
        judge.assert_called_once()

    def test_model_request_error_is_not_retried_as_validation_failure(self):
        judge = Mock(side_effect=PipelineError("模型服务不可用"))

        with self.assertRaises(PipelineError):
            score_dialogue(self.case, self.dialogue, judge)

        judge.assert_called_once()

        judge = Mock(side_effect=[self.rating("entry_01"), PipelineError("模型服务不可用")])
        with self.assertRaises(PipelineError) as captured:
            score_dialogue(self.case, self.dialogue, judge)
        self.assertEqual(captured.exception.validation_retries, 1)
        self.assertEqual(judge.call_count, 2)
