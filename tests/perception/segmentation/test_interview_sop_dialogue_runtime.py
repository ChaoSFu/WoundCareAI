"""Exercise dialogue budget and bounded model response correction."""

import json
import unittest
from unittest.mock import Mock

from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError
from scripts.interviews.sop_dialogue_runtime import run_dialogue


class InterviewSopDialogueRuntimeTest(unittest.TestCase):
    def setUp(self):
        self.case = {"case_id": "fixture", "facts": [{"id": "F1", "disclosure": "on_request"}]}
        self.opening = {"text": "您好。", "disclosures": []}
        self.question = {"action": "ask", "text": "什么时候开始的？"}
        self.finish = {"action": "finish", "text": "先记录到这里。",
                       "record": {"summary": "出现时间待核对。", "entries": [], "handoff": []}}

    def test_last_action_budget_and_natural_finish(self):
        for max_turns, expected in ((2, "budget_forced_close"), (3, "doctor_finished")):
            with self.subTest(max_turns=max_turns):
                patient = Mock(side_effect=[self.opening, {"text": "说不准。", "disclosures": []}])
                doctor = Mock(side_effect=[self.question, self.finish])
                dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=max_turns)
                budgets = [json.loads(call.args[0][1]["content"])["doctor_budget"] for call in doctor.call_args_list]
                self.assertEqual(budgets, [{"remaining_actions": max_turns, "finish_only": False},
                                           {"remaining_actions": max_turns - 1, "finish_only": max_turns == 2}])
                self.assertEqual(dialogue["status"], "completed")
                self.assertEqual(dialogue["stop_reason"], expected)
                self.assertEqual(dialogue["doctor_questions"], 1)

    def test_last_action_cannot_ask_another_question(self):
        patient = Mock(return_value=self.opening)
        doctor = Mock(return_value=self.question)
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=1)

        self.assertEqual(dialogue["status"], "turn_limit")
        self.assertEqual(dialogue["stop_reason"], "max_doctor_turns")
        self.assertEqual(dialogue["doctor_questions"], 0)
        self.assertEqual([turn["action"] for turn in dialogue["turns"]], ["opening"])
        patient.assert_called_once()
        doctor.assert_called_once()

    def test_invalid_disclosures_are_discarded_without_rewriting_patient_response(self):
        doctor = Mock(side_effect=[self.question, self.finish])
        valid = {"fact_id": "F1", "quote": "前天"}
        reply = {"text": "前天。", "disclosures": [
            {"fact_id": "F1", "quote": "两天前"}, {"fact_id": "UNAVAILABLE", "quote": "前天"}, valid, valid,
        ]}
        patient = Mock(side_effect=[self.opening, reply])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=2)

        self.assertEqual(patient.call_count, 2)
        self.assertEqual(dialogue["status"], "completed")
        self.assertEqual(dialogue["turns"][2]["text"], reply["text"])
        self.assertEqual(dialogue["turns"][2]["disclosures"], [valid])
        self.assertEqual([turn["action"] for turn in dialogue["turns"]], ["opening", "ask", "reply", "finish"])
        self.assertEqual(dialogue["actor_flags"], [
            {"code": "patient_disclosure_discarded", "stage": "patient_reply", "reason": reason}
            for reason in ("patient_disclosure_quote_mismatch", "patient_disclosure_unavailable", "patient_disclosure_shape")
        ])
        doctor_payload = json.loads(doctor.call_args.args[0][1]["content"])
        self.assertEqual(doctor_payload["dialogue"][2], {"turn_id": "T003", "role": "patient", "text": "前天。"})

    def test_patient_malformed_response_is_retried_once(self):
        doctor = Mock(side_effect=[self.question, self.finish])
        invalid = {"text": " ", "disclosures": []}
        fixed = {"text": "两天前。", "disclosures": [{"fact_id": "F1", "quote": "两天前"}]}
        patient = Mock(side_effect=[self.opening, invalid, fixed])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=2)

        self.assertEqual(patient.call_count, 3)
        self.assertEqual(dialogue["status"], "completed")
        self.assertEqual(dialogue["turns"][2]["text"], fixed["text"])
        self.assertEqual(dialogue["actor_flags"], [{"code": "patient_response_retried", "stage": "patient_reply",
                                                    "reason": "patient_response_shape"}])

    def test_missing_or_malformed_disclosure_container_preserves_valid_text(self):
        for metadata in ({}, {"disclosures": None}, {"disclosures": {"fact_id": "F1", "quote": "您好"}}):
            with self.subTest(metadata=metadata):
                doctor = Mock(return_value=self.finish)
                patient = Mock(return_value={"text": "您好。", **metadata})
                dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=1)

                patient.assert_called_once()
                self.assertEqual(dialogue["status"], "completed")
                self.assertEqual(dialogue["turns"][0]["text"], "您好。")
                self.assertEqual(dialogue["turns"][0]["disclosures"], [])
                self.assertEqual(dialogue["actor_flags"], [{"code": "patient_disclosure_discarded",
                                                            "stage": "patient_opening",
                                                            "reason": "patient_disclosure_shape"}])

    def test_doctor_repairs_invalid_output_with_the_same_remaining_budget(self):
        malformed = {**self.finish, "record": {**self.finish["record"], "handoff": ["无效交接"]}}
        for rejected, reason in ((malformed, "doctor_handoff_shape"), (LLMOutputError("invalid output"), "llm_output_error")):
            with self.subTest(reason=reason):
                doctor = Mock(side_effect=[rejected, self.finish])
                patient = Mock(return_value=self.opening)
                dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=1)

                original, correction = [json.loads(call.args[0][1]["content"]) for call in doctor.call_args_list]
                self.assertEqual(correction.pop("response_correction"), {"reason": reason})
                self.assertEqual(correction, original)
                self.assertEqual(dialogue["doctor_flags"], [{"code": "doctor_response_retried", "stage": "doctor",
                                                             "reason": reason}])
                self.assertEqual(dialogue["status"], "completed")
                self.assertEqual(dialogue["stop_reason"], "budget_forced_close")
                self.assertEqual([turn["action"] for turn in dialogue["turns"]], ["opening", "finish"])
                patient.assert_called_once()

    def test_doctor_does_not_retry_a_transport_failure(self):
        doctor = Mock(side_effect=PipelineError("unreachable"))
        patient = Mock(return_value=self.opening)
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=1)

        doctor.assert_called_once()
        self.assertEqual(dialogue["status"], "failed")
        self.assertEqual(dialogue["stop_reason"], "model_call_failed_PipelineError")
        self.assertEqual(dialogue["doctor_flags"], [])
