"""Exercise prompt isolation and common dialogue controls."""

from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

from scripts.interviews.sop_core_dialogue import (
    GENERAL_INTERVIEW_STRATEGY,
    PURE_DOCTOR_SYSTEM,
    doctor_system_prompt,
    prepare_patient,
    public_initial_chart,
    run_prompt_dialogue,
)


class TestCoreDialogue(unittest.TestCase):
    def setUp(self):
        self.fields = {"clinical_catalog_marker": "临床字段目录标记"}
        self.guidance = {"steps": [{
            "id": "qwen_step_marker", "kind": "collect",
            "prompts": {"clinical_catalog_marker": "询问标记？"},
            "captures": "记录原话", "reuse_confirmed": False, "when": [],
        }], "closing": {"summary_prompt": "请核对。", "complete": "已完成", "unresolved": "转交复核"}}
        self.chart = public_initial_chart({"initial_chart": [{
            "field": "private_chart_field_marker", "value": "shared_chart_value",
            "state": "present", "scope": "current", "applicable_to_current_visit": True,
            "reference_fact_marker": "omitted from chart",
        }, {
            "field": "other_chart_field", "value": "private_chart_value",
            "applicable_to_current_visit": False,
        }]})
        self.opening = {"text": "我想问一下伤口。", "disclosures": [
            {"fact_id": "hidden_disclosure_marker", "quote": "伤口"},
        ]}

    def test_m0_prompt_has_no_catalog_strategy_sop_or_record_schema_even_on_retry(self):
        doctor = Mock(side_effect=[
            {"action": "finish", "text": "结束", "record": {"fields": ["leaked_note_schema_marker"]}},
            {"action": "ask", "text": "请说说您的情况？"},
        ])
        patient = Mock(return_value={"text": "现在没别的要说了。", "disclosures": []})
        result = run_prompt_dialogue("M0", self.fields, self.guidance, self.chart, doctor, patient,
                                     opening=self.opening, max_questions=1)
        self.assertEqual(result["doctor_questions"], 1)
        self.assertEqual(result["stop_reason"], "budget_exhaustion")
        for index, call in enumerate(doctor.call_args_list):
            messages = call.args[0]
            self.assertEqual(messages[0]["content"], PURE_DOCTOR_SYSTEM)
            self.assertNotIn(GENERAL_INTERVIEW_STRATEGY, messages[0]["content"])
            keys = {"dialogue", "initial_chart", "remaining_questions"}
            if index:
                keys.add("response_correction")
            self.assertEqual(set(json.loads(messages[1]["content"])), keys)
            for marker in ("clinical_catalog_marker", "qwen_step_marker", "private_chart_field_marker",
                           "private_chart_value", "hidden_disclosure_marker", "leaked_note_schema_marker",
                           '"record"', '"summary"', '"entries"', '"handoff"'):
                self.assertNotIn(marker, str(messages))
            self.assertIn("shared_chart_value", str(messages))

    def test_m1_and_m2_only_differ_in_added_sop_guidance(self):
        field_views = {}
        chart_views = {}
        for mode in ("M0", "M1", "M2"):
            doctor = Mock(return_value={"action": "finish", "text": "谢谢您。"})
            run_prompt_dialogue(mode, self.fields, self.guidance, self.chart, doctor, Mock(),
                                opening=self.opening, max_questions=1)
            messages = doctor.call_args.args[0]
            self.assertEqual(messages[0]["content"], doctor_system_prompt(mode))
            payload = json.loads(messages[1]["content"])
            field_views[mode] = payload.get("fields")
            chart_views[mode] = payload.get("initial_chart")
            self.assertEqual(payload.get("sop"), self.guidance if mode == "M2" else None)
        self.assertIsNone(field_views["M0"])
        self.assertEqual(field_views["M1"], self.fields)
        self.assertEqual(field_views["M2"], self.fields)
        self.assertEqual(chart_views["M0"], chart_views["M1"])
        self.assertEqual(chart_views["M1"], chart_views["M2"])

    def test_shared_actor_only_receives_phase_facts_and_public_history(self):
        actor_chat = Mock(side_effect=[
            {"text": "我想问一下伤口。", "disclosures": [
                {"fact_id": "opening-fact", "quote": "伤口"},
                {"fact_id": "later-fact", "quote": "伤口"},
            ]},
            {"text": "有相关这方面的信息。", "disclosures": [
                {"fact_id": "later-fact", "quote": "有相关"},
            ]},
        ])
        actor = prepare_patient({"facts": [
            {"id": "opening-fact", "field": "visit.purpose", "disclosure": "opening",
             "value": "咨询伤口", "scoring": "unavailable"},
            {"id": "later-fact", "field": "wound.pain", "disclosure": "on_request", "value": "患者的相关事实"},
        ]}, actor_chat)
        opening = actor.opening()
        self.assertEqual([item["fact_id"] for item in opening["disclosures"]], ["opening-fact"])
        turns = [{"turn_id": "T001", "role": "patient", "action": "opening", **opening},
                 {"turn_id": "T002", "role": "doctor", "action": "ask", "text": "请描述一下？",
                  "target_field": "hidden_action_marker"}]
        actor.reply(turns)
        opening_payload, reply_payload = [json.loads(call.args[0][1]["content"]) for call in actor_chat.call_args_list]
        self.assertEqual([item["id"] for item in opening_payload["facts"]], ["opening-fact"])
        self.assertEqual([item["id"] for item in reply_payload["facts"]], ["opening-fact", "later-fact"])
        self.assertNotIn("scoring", str(opening_payload))
        self.assertNotIn("hidden_action_marker", str(reply_payload))
        self.assertNotIn("disclosures", str(reply_payload))
        self.assertEqual(actor.flags[0]["reason"], "patient_disclosure_unavailable")

    def test_opening_retry_does_not_receive_on_request_facts(self):
        actor_chat = Mock(side_effect=[{"text": ""}, {"text": "您好。", "disclosures": []}])
        actor = prepare_patient({"facts": [
            {"id": "hidden_on_request", "field": "wound.pain", "disclosure": "on_request", "value": "后续事实"},
        ]}, actor_chat)
        self.assertEqual(actor.opening(), {"text": "您好。", "disclosures": []})
        for call in actor_chat.call_args_list:
            self.assertEqual(json.loads(call.args[0][1]["content"])["facts"], [])
        self.assertEqual(actor.flags[0]["code"], "patient_response_retried")

    def test_finish_question_is_rejected_and_model_budget_is_patient_visible(self):
        doctor = Mock(side_effect=[
            {"action": "finish", "text": "请确认还需要补充吗？"},
            {"action": "ask", "text": "需要补充吗？"},
            {"action": "finish", "text": "已收到您的回答。"},
        ])
        patient = Mock(return_value={"text": "没有了。", "disclosures": []})
        result = run_prompt_dialogue("M1", self.fields, None, self.chart, doctor, patient,
                                     opening=self.opening, max_questions=2)
        self.assertEqual(result["stop_reason"], "natural_finish")
        self.assertEqual(result["doctor_questions"], 1)
        self.assertEqual(patient.call_count, 1)
        self.assertEqual([json.loads(call.args[0][1]["content"])["remaining_questions"]
                          for call in doctor.call_args_list], [2, 2, 1])

    def test_repeat_guard_does_not_emit_an_extra_question(self):
        doctor = Mock(return_value={"action": "ask", "text": "请补充说明？"})
        patient = Mock(return_value={"text": "我说不准。", "disclosures": []})
        result = run_prompt_dialogue("M0", self.fields, self.guidance, self.chart, doctor, patient,
                                     opening=self.opening, max_questions=5)
        self.assertEqual(result["doctor_questions"], 2)
        self.assertEqual(result["stop_reason"], "loop_guard")
        self.assertEqual(patient.call_count, 2)
        self.assertEqual(doctor.call_count, 4)
