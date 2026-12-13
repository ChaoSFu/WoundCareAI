"""Exercise dialogue budget and bounded patient response correction."""

import json
import unittest
from unittest.mock import Mock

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

    def test_patient_quote_correction_preserves_utterance_and_does_not_advance_dialogue(self):
        doctor = Mock(side_effect=[self.question, self.finish])
        bad = {"text": "前天。", "disclosures": [{"fact_id": "F1", "quote": "两天前"}]}
        fixed = {"text": "前天。", "disclosures": [{"fact_id": "F1", "quote": "前天"}]}
        patient = Mock(side_effect=[self.opening, bad, fixed])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=2)

        original, correction = [json.loads(call.args[0][1]["content"]) for call in patient.call_args_list[1:]]
        self.assertEqual(correction.pop("response_correction"), {
            "reason": "patient_disclosure_quote_mismatch", "original_text": "前天。",
        })
        self.assertEqual(correction, original)
        self.assertEqual(dialogue["turns"][2]["disclosures"], fixed["disclosures"])
        self.assertEqual([turn["action"] for turn in dialogue["turns"]], ["opening", "ask", "reply", "finish"])
        self.assertEqual(dialogue["actor_flags"], [{"code": "patient_response_retried", "stage": "patient_reply",
                                                    "reason": "patient_disclosure_quote_mismatch"}])

    def test_patient_retry_cannot_replace_the_original_utterance(self):
        doctor = Mock(return_value=self.question)
        bad = {"text": "前天。", "disclosures": [{"fact_id": "F1", "quote": "两天前"}]}
        changed = {"text": "两天前。", "disclosures": [{"fact_id": "F1", "quote": "两天前"}]}
        patient = Mock(side_effect=[self.opening, bad, changed])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=2)

        self.assertEqual(patient.call_count, 3)
        self.assertEqual(dialogue["status"], "failed")
        self.assertEqual(dialogue["stop_reason"], "patient_disclosure_repair_changed_utterance")
        self.assertEqual([turn["action"] for turn in dialogue["turns"]], ["opening", "ask"])
