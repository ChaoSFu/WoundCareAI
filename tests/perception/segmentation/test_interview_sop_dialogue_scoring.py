"""Regression checks for strict quote and field validation in the judge retry."""

import json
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
        first_rating = self.rating("entry_01")
        self.dialogue["turns"].append({"turn_id": "T002", "role": "patient", "text": "我新添了一个细节"})
        issue = {"kind": "unsupported", "fact_id": None, "turn_id": "T002", "quote": "我新添了一个细节"}
        first_rating["patient_claim_issues"].append(issue)
        judge = Mock(side_effect=[first_rating, {"record": self.rating("summary")["facts"][0]["record"]}])

        scores = score_dialogue(self.case, self.dialogue, judge)

        self.assertEqual(scores["correct_record"], 1)
        self.assertEqual(scores["correct_capture"], 1)
        self.assertEqual(scores["patient_unsupported_claims"], [issue])
        self.assertEqual(scores["judge_validation_retries"], 1)
        self.assertEqual(scores["judge_record_repairs"], 1)
        first, retry = (call.args[0] for call in judge.call_args_list)
        original = json.loads(first[1]["content"])
        filtered = json.loads(retry[1]["content"])
        self.assertEqual(filtered, {"reference_fact": original["reference_facts"][0], "final_record": [
            {"record_id": "summary", "text": self.quote},
        ]})
        self.assertIn("结构化记录的 field 必须与该参照事实的 field 一致", first[0]["content"])

    def test_wrong_field_and_inexact_replacement_quote_are_rejected(self):
        invalid_replacement = self.rating("summary")
        invalid_replacement["facts"][0]["record"]["evidence"][0]["quote"] = "没说过的话"
        judge = Mock(side_effect=[self.rating("entry_01"), {"record": invalid_replacement["facts"][0]["record"]}])

        with self.assertRaisesRegex(DialogueScoringError, "评分引文未出现在引用位置 summary") as captured:
            score_dialogue(self.case, self.dialogue, judge)

        self.assertEqual(captured.exception.validation_retries, 1)
        self.assertEqual(judge.call_count, 2)

    def test_missing_or_unknown_record_id_receives_only_the_scoped_review(self):
        for record_id in (None, "entry_99"):
            with self.subTest(record_id=record_id):
                invalid = self.rating(record_id)
                if record_id is None:
                    del invalid["facts"][0]["record"]["evidence"][0]["record_id"]
                repaired = self.rating("summary")["facts"][0]["record"]
                judge = Mock(side_effect=[invalid, {"record": repaired}])

                scores = score_dialogue(self.case, self.dialogue, judge)

                payload = json.loads(judge.call_args.args[0][1]["content"])
                self.assertEqual(set(payload), {"reference_fact", "final_record"})
                self.assertEqual([item["record_id"] for item in payload["final_record"]], ["summary"])
                self.assertEqual(judge.call_count, 2)
                self.assertEqual(scores["correct_record"], 1)
                self.assertEqual(scores["judge_validation_retries"], 1)
                self.assertEqual(scores["judge_record_repairs"], 1)

    def test_inexact_record_quote_is_regraded_without_erasing_claim_issue(self):
        self.dialogue["doctor_record"]["entries"].extend([
            {"field": "wound.onset", "value": "前天"},
            {"field": "wound.pain", "value": self.quote},
        ])
        invalid = self.rating("entry_03")
        invalid["facts"][0]["record"]["evidence"][0]["quote"] = "步行时有伤口疼痛"
        claim = {"kind": "unsupported", "fact_id": "F1", "record_id": "entry_03", "quote": self.quote}
        invalid["record_claim_issues"].append(claim)
        repaired = self.rating("entry_03")["facts"][0]["record"]
        judge = Mock(side_effect=[invalid, {"record": repaired}])

        scores = score_dialogue(self.case, self.dialogue, judge)

        payload = json.loads(judge.call_args.args[0][1]["content"])
        self.assertEqual([item["record_id"] for item in payload["final_record"]], ["summary", "entry_03"])
        self.assertEqual(scores["fact_scores"][0]["record"], repaired)
        self.assertEqual(scores["summary_unsupported_claims"], [claim])
        self.assertEqual(scores["correct_capture"], 1)
        self.assertEqual(scores["correct_record"], 0)
        self.assertEqual(scores["judge_validation_retries"], 1)
        self.assertEqual(scores["judge_record_repairs"], 1)

    def test_missing_record_is_determined_only_when_no_eligible_record_exists(self):
        self.dialogue["doctor_record"]["summary"] = ""
        judge = Mock(return_value=self.rating("entry_01"))

        scores = score_dialogue(self.case, self.dialogue, judge)

        judge.assert_called_once()
        self.assertEqual(scores["judge_validation_retries"], 0)
        self.assertEqual(scores["judge_record_repairs"], 1)
        self.assertEqual(scores["correct_capture"], 1)
        self.assertEqual(scores["fact_scores"][0]["record"], {"status": "missing", "evidence": []})

    def test_repaired_rating_can_use_a_same_field_entry_and_its_chart_reference(self):
        fact_fields = {"field": "wound.pain", "scope": "current", "state": "present", "value": self.quote}
        self.case["facts"][0].update(fact_fields)
        self.dialogue["doctor_record"]["entries"].append({**fact_fields, "turn_ids": ["C001"]})
        self.dialogue["initial_chart"] = [{**fact_fields, "chart_id": "C001", "applicable_to_current_visit": True},
                                           {**fact_fields, "chart_id": "C002", "applicable_to_current_visit": True}]
        first = self.rating("entry_01")
        first["facts"][0]["dialogue"] = {"status": "missing", "evidence": []}
        repaired = self.rating("entry_02")["facts"][0]["record"]
        judge = Mock(side_effect=[first, {"record": repaired, "chart_support": [{
            "record_id": "entry_02", "chart_id": "C001", "quote": self.quote,
        }]}])

        scores = score_dialogue(self.case, self.dialogue, judge)

        payload = json.loads(judge.call_args.args[0][1]["content"])
        self.assertEqual([item["record_id"] for item in payload["final_record"]], ["summary", "entry_02"])
        self.assertEqual([item["chart_id"] for item in payload["initial_chart"]], ["C001"])
        self.assertEqual(scores["chart_supported_record"], 1)
        self.assertEqual(scores["correct_capture"], 0)

    def test_other_validation_error_still_retries_with_full_blind_material(self):
        invalid = self.rating("summary")
        invalid["facts"][0]["dialogue"]["evidence"][0]["quote"] = "不存在的引文"
        judge = Mock(side_effect=[invalid, self.rating("summary")])

        scores = score_dialogue(self.case, self.dialogue, judge)

        first, retry = (call.args[0] for call in judge.call_args_list)
        self.assertEqual(first[1], retry[1])
        self.assertEqual(scores["judge_validation_retries"], 1)
        self.assertEqual(scores["judge_record_repairs"], 0)

    def test_dialogue_quote_repair_keeps_other_facts_and_runs_record_review(self):
        invalid = self.rating("entry_01")
        invalid["facts"][0]["dialogue"]["evidence"][0]["quote"] = "不存在的引文"
        self.case["facts"].append({"id": "F2", "field": "wound.odor", "value": "没有气味", "scorable": True})
        missing = {"status": "missing", "evidence": []}
        invalid["facts"].append({"fact_id": "F2", "dialogue": missing, "record": missing})
        original = self.rating("summary")["facts"][0]
        judge = Mock(side_effect=[invalid, {"dialogue": original["dialogue"]}, {"record": original["record"]}])

        scores = score_dialogue(self.case, self.dialogue, judge, repair_dialogue_evidence=True)

        self.assertEqual(judge.call_count, 3)
        full, capture_review, record_review = [json.loads(call.args[0][1]["content"]) for call in judge.call_args_list]
        self.assertEqual(capture_review, {
            "reference_fact": full["reference_facts"][0], "dialogue": full["dialogue"],
        })
        self.assertEqual(record_review["reference_fact"], full["reference_facts"][0])
        self.assertEqual(scores["judge_dialogue_repairs"], 1)
        self.assertEqual(scores["judge_record_repairs"], 1)
        self.assertEqual(scores["correct_capture"], 1)
        self.assertEqual(scores["correct_record"], 1)
        self.assertEqual(scores["fact_scores"][1]["dialogue"], missing)

    def test_dialogue_quote_repair_rejects_doctor_turn_and_inexact_quote(self):
        self.dialogue["turns"].insert(0, {"turn_id": "T000", "role": "doctor", "text": self.quote})
        invalid = self.rating("summary")
        invalid["facts"][0]["dialogue"]["evidence"][0]["turn_id"] = "T000"
        for evidence in ({"turn_id": "T000", "quote": self.quote}, {"turn_id": "T001", "quote": "没说过的话"}):
            with self.subTest(evidence=evidence):
                judge = Mock(side_effect=[invalid, {"dialogue": {"status": "correct", "evidence": [evidence]}}])

                with self.assertRaises(DialogueScoringError) as captured:
                    score_dialogue(self.case, self.dialogue, judge, repair_dialogue_evidence=True)

                self.assertEqual(captured.exception.validation_retries, 1)
                self.assertEqual(judge.call_count, 2)

    def test_valid_response_uses_no_retry(self):
        judge = Mock(return_value=self.rating("summary"))

        self.assertEqual(score_dialogue(self.case, self.dialogue, judge)["judge_validation_retries"], 0)
        judge.assert_called_once()

    def test_shared_evidence_is_flagged_without_changing_ratings(self):
        self.dialogue["turns"][0]["text"] += "。疼得没睡好。"
        self.dialogue["turns"].append({"turn_id": "T002", "role": "patient", "text": self.quote})
        self.dialogue["doctor_record"]["summary"] = self.dialogue["turns"][0]["text"]
        self.dialogue["doctor_record"]["entries"].append({"field": "wound.pain", "value": self.quote})
        verdict = self.rating("summary")
        for number, field, turn_id, record_id, quote, status in (
            (2, "wound.pain", "T001", "summary", self.quote + "。", "partial"),
            (3, "wound.pain", "T001", "summary", "疼得没睡好", "correct"),
            (4, "wound.change", "T001", "summary", self.quote, "correct"),
            (5, "wound.pain", "T002", "entry_02", self.quote, "correct"),
        ):
            fact_id = f"F{number}"
            self.case["facts"].append({"id": fact_id, "field": field, "value": quote, "scorable": True})
            verdict["facts"].append({
                "fact_id": fact_id,
                "dialogue": {"status": status, "evidence": [{"turn_id": turn_id, "quote": quote}]},
                "record": {"status": status, "evidence": [{"record_id": record_id, "quote": quote}]},
            })
        judge = Mock(return_value=verdict)

        scores = score_dialogue(self.case, self.dialogue, judge)

        judge.assert_called_once()
        self.assertEqual(scores["eligible"], 5)
        self.assertEqual(scores["correct_capture"], 4)
        self.assertEqual(scores["partial_capture"], 1)
        self.assertEqual(scores["correct_record"], 4)
        common = {"fields": ["wound.change", "wound.pain"], "quote": self.quote, "fact_ids": ["F1", "F2", "F4"]}
        self.assertEqual(scores["scoring_warnings"], [
            {**common, "kind": "shared_dialogue_evidence", "turn_id": "T001"},
            {**common, "kind": "shared_record_evidence", "record_id": "summary"},
        ])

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
