"""Check that persistent observed repetition informs only the following doctor action."""

import json
import unittest
from unittest.mock import Mock

from scripts.interviews.offline_sop_pipeline import LLMOutputError
from scripts.interviews.sop_dialogue_runtime import run_dialogue


class InterviewSopDialogueRepeatFollowthroughTest(unittest.TestCase):
    def setUp(self):
        self.case = {"case_id": "fixture", "facts": [{
            "id": "FPRIVATE", "disclosure": "on_request", "value": "内部病例事实",
        }]}
        self.opening = {"text": "您好。", "disclosures": []}
        self.repeat = {"text": "走路的时候伤口有点疼。", "disclosures": [{"fact_id": "FPRIVATE", "quote": "走路"}]}
        self.next_reply = {"text": "具体情况我说不准。", "disclosures": []}
        self.finish = {"action": "finish", "text": "我先记录到这里。",
                       "record": {"summary": "具体情况待核对。", "entries": [], "handoff": []}}

    def test_persisted_repeat_signal_counts_latest_streak_and_only_uses_observed_turns(self):
        doctor = Mock(side_effect=[
            {"action": "ask", "text": "什么时候会疼？"},
            {"action": "ask", "text": "伤口多久了？"},
            {"action": "ask", "text": "记得第一次出现的时候吗？"},
            {"action": "ask", "text": "之前处理过伤口吗？"},
            self.finish,
        ])
        patient = Mock(side_effect=[self.opening, self.repeat, self.repeat, LLMOutputError("unpublished failure"),
                                    self.repeat, self.repeat, self.next_reply])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=5)

        self.assertEqual(dialogue["status"], "completed")
        requests = [json.loads(call.args[0][1]["content"]) for call in doctor.call_args_list]
        self.assertEqual([request.get("observed_repetition") for request in requests], [
            None, None, {"reply_turn_id": "T005", "consecutive_count": 1},
            {"reply_turn_id": "T007", "consecutive_count": 2}, None,
        ])
        self.assertEqual(requests[2]["dialogue"][-1], {"turn_id": "T005", "role": "patient", "text": self.repeat["text"]})
        serialized = json.dumps(requests, ensure_ascii=False)
        for hidden in ("FPRIVATE", "内部病例事实", "unpublished failure", "repeat_repair_failed"):
            self.assertNotIn(hidden, serialized)

    def test_resolved_repeat_does_not_send_warning(self):
        doctor = Mock(side_effect=[{"action": "ask", "text": "什么时候会疼？"},
                                   {"action": "ask", "text": "伤口多久了？"}, self.finish])
        patient = Mock(side_effect=[self.opening, self.repeat, self.repeat, self.next_reply])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=3)

        self.assertEqual(dialogue["status"], "completed")
        last_request = json.loads(doctor.call_args.args[0][1]["content"])
        self.assertNotIn("observed_repetition", last_request)
        self.assertEqual(last_request["dialogue"][-1]["text"], self.next_reply["text"])
