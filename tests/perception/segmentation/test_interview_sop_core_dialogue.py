"""Exercise prompt isolation and common dialogue controls."""

from __future__ import annotations

import json
import unittest
from unittest.mock import Mock

from scripts.interviews.sop_core_dialogue import (
    BOUNDED_REPEAT_POLICY,
    DIVERSIFIED_REPEAT_POLICY,
    LEGACY_REPEAT_POLICY,
    GENERAL_INTERVIEW_STRATEGY,
    PURE_DOCTOR_SYSTEM,
    doctor_system_prompt,
    prepare_patient,
    public_initial_chart,
    run_prompt_dialogue,
)
from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError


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
        self.assertEqual(result["repeat_policy"], LEGACY_REPEAT_POLICY)
        self.assertEqual(result["max_correction_attempts"], 1)
        self.assertEqual(json.loads(doctor.call_args_list[-1].args[0][1]["content"])["response_correction"],
                         {"reason": "doctor_repeated_question"})

    def test_bounded_recovery_can_continue_after_rejected_retry_in_all_prompt_arms(self):
        repeated = {"action": "ask", "text": "请补充说明？"}
        different = {"action": "ask", "text": "您还有其他想了解的情况吗？"}
        common_corrections = []
        for mode in ("M0", "M1", "M2"):
            doctor = Mock(side_effect=[repeated, repeated, repeated, repeated, different,
                                       {"action": "finish", "text": "谢谢您。"}])
            patient = Mock(return_value={"text": "我说不准。", "disclosures": []})
            result = run_prompt_dialogue(mode, self.fields, self.guidance, self.chart, doctor, patient,
                                         opening=self.opening, max_questions=5,
                                         repeat_policy=BOUNDED_REPEAT_POLICY)
            self.assertEqual(result["doctor_questions"], 3)
            self.assertEqual(result["stop_reason"], "natural_finish")
            self.assertTrue(result["natural_finish_accepted"])
            self.assertEqual(result["termination_category"], "accepted_natural_finish")
            self.assertEqual(patient.call_count, 3)
            self.assertEqual(doctor.call_count, 6)
            accepted_questions = [turn["text"] for turn in result["turns"] if turn["action"] == "ask"]
            self.assertEqual(accepted_questions, [repeated["text"], repeated["text"], different["text"]])
            requests = [json.loads(call.args[0][1]["content"]) for call in doctor.call_args_list]
            self.assertEqual([request["remaining_questions"] for request in requests], [5, 4, 3, 3, 3, 2])
            self.assertEqual(requests[2]["dialogue"], requests[3]["dialogue"])
            self.assertEqual(requests[3]["dialogue"], requests[4]["dialogue"])
            corrections = [request["response_correction"] for request in requests if "response_correction" in request]
            self.assertEqual(len(corrections), 2)
            self.assertTrue(all(correction["reason"] == "doctor_repeated_question" for correction in corrections))
            self.assertIn("不同的合法动作或结束", corrections[0]["message"])
            self.assertEqual(corrections[0], corrections[1])
            common_corrections.append(corrections)

            if mode == "M0":
                for call, request in zip(doctor.call_args_list, requests):
                    self.assertEqual(call.args[0][0]["content"], PURE_DOCTOR_SYSTEM)
                    self.assertFalse({"fields", "sop"} & request.keys())
                    for marker in ("clinical_catalog_marker", "qwen_step_marker", "private_chart_field_marker",
                                   "hidden_disclosure_marker", "未处理字段", "必要追问", "临床策略"):
                        self.assertNotIn(marker, str(call.args[0]))

            diagnostics = result["doctor_diagnostics"][2:5]
            self.assertEqual([entry["attempt"] for entry in diagnostics], [0, 1, 2])
            self.assertEqual([entry["status"] for entry in diagnostics], ["rejected", "rejected", "accepted"])
            self.assertEqual([entry["model_output"] for entry in diagnostics], [repeated, repeated, different])
            self.assertEqual([entry["response_correction"] for entry in diagnostics], [None, *corrections])
            self.assertTrue(all(entry["model_output_available"] for entry in diagnostics))
            self.assertTrue(all(entry["questions_sent"] == 2 for entry in diagnostics))
            counts = result["doctor_action_counts"]
            self.assertEqual(counts["repeated_question_rejected"], 2)
            self.assertEqual(counts["repeat_recovery_success"], 1)
            self.assertEqual(counts["repeat_recovery_failed"], 0)
            self.assertEqual(counts["model_proposed_finish"], 1)
            self.assertEqual(counts["accepted_natural_finish"], 1)
        self.assertEqual(common_corrections[0], common_corrections[1])
        self.assertEqual(common_corrections[1], common_corrections[2])

    def test_diversified_repeat_feedback_changes_each_attempt_without_new_inputs(self):
        repeat = {"action": "ask", "text": "请补充说明？"}
        distinct = {"action": "ask", "text": "您何时第一次注意到？"}
        all_corrections = []
        for mode in ("M0", "M1", "M2"):
            with self.subTest(mode=mode):
                doctor = Mock(side_effect=[repeat, repeat, repeat, repeat, repeat, distinct])
                patient = Mock(return_value={"text": "我说不准。", "disclosures": []})
                result = run_prompt_dialogue(mode, self.fields, self.guidance, self.chart, doctor, patient,
                                             opening=self.opening, max_questions=3,
                                             repeat_policy=DIVERSIFIED_REPEAT_POLICY)
                self.assertEqual(result["stop_reason"], "budget_exhaustion")
                self.assertEqual(result["doctor_questions"], 3)
                self.assertEqual(result["doctor_action_counts"]["repeat_recovery_success"], 1)
                self.assertEqual(patient.call_count, 3)
                self.assertEqual(doctor.call_count, 6)
                self.assertEqual([turn["text"] for turn in result["turns"] if turn["action"] == "ask"],
                                 [repeat["text"], repeat["text"], distinct["text"]])
                calls = doctor.call_args_list[2:]
                payloads = [json.loads(call.args[0][1]["content"]) for call in calls]
                self.assertEqual([payload["remaining_questions"] for payload in payloads], [1, 1, 1, 1])
                corrections = [payload.pop("response_correction") for payload in payloads[1:]]
                self.assertTrue(all(payload == payloads[0] for payload in payloads))
                self.assertEqual([item["attempt"] for item in corrections], [1, 2, 3])
                self.assertEqual(len({item["message"] for item in corrections}), 3)
                self.assertEqual(len({item["strategy"] for item in corrections}), 3)
                self.assertTrue(all(item["reason"] == "doctor_repeated_question" for item in corrections))
                self.assertTrue(all(item["repeated_question_turn_ids"] == ["T002", "T004"] for item in corrections))
                self.assertEqual([item["response_correction"] for item in result["doctor_diagnostics"]][2:],
                                 [None, *corrections])
                if mode == "M0":
                    self.assertEqual(set(payloads[0]), {"dialogue", "initial_chart", "remaining_questions"})
                    self.assertTrue(all(call.args[0][0]["content"] == PURE_DOCTOR_SYSTEM for call in calls))
                    self.assertNotIn("clinical_catalog_marker", str(calls))
                    self.assertNotIn("qwen_step_marker", str(calls))
                all_corrections.append(corrections)
        self.assertTrue(all(corrections == all_corrections[0] for corrections in all_corrections))

    def test_diversified_policy_preserves_format_only_correction(self):
        format_only = []
        for policy in (BOUNDED_REPEAT_POLICY, DIVERSIFIED_REPEAT_POLICY):
            doctor = Mock(side_effect=[
                {"action": "finish", "text": "还有需要补充的吗？"},
                {"action": "finish", "text": "谢谢您的回答。"},
            ])
            result = run_prompt_dialogue("M0", self.fields, self.guidance, self.chart, doctor, Mock(),
                                         opening=self.opening, max_questions=3, repeat_policy=policy)
            self.assertEqual(result["doctor_diagnostics"][0]["reason"], "doctor_finish_contains_question")
            format_only.append(doctor.call_args.args[0])
        self.assertEqual(format_only[0], format_only[1])

    def test_bounded_recovery_stops_after_configured_attempts_without_new_questions(self):
        for policy in (BOUNDED_REPEAT_POLICY, DIVERSIFIED_REPEAT_POLICY):
            with self.subTest(policy=policy):
                doctor = Mock(return_value={"action": "ask", "text": "请补充说明？"})
                patient = Mock(return_value={"text": "我说不准。", "disclosures": []})
                result = run_prompt_dialogue("M2", self.fields, self.guidance, self.chart, doctor, patient,
                                             opening=self.opening, max_questions=5,
                                             repeat_policy=policy, max_correction_attempts=2)
                self.assertEqual(result["stop_reason"], "loop_guard")
                self.assertEqual(result["termination_category"], "repeat_recovery_failed")
                self.assertFalse(result["natural_finish_accepted"])
                self.assertEqual(result["doctor_questions"], 2)
                self.assertEqual(patient.call_count, 2)
                self.assertEqual(doctor.call_count, 5)
                self.assertEqual(result["doctor_action_counts"]["repeated_question_rejected"], 3)
                self.assertEqual(result["doctor_action_counts"]["repeat_recovery_failed"], 1)
                self.assertEqual(result["doctor_action_counts"]["accepted_natural_finish"], 0)

    def test_distinct_clarification_and_repeated_patient_reply_are_accepted(self):
        doctor = Mock(side_effect=[
            {"action": "ask", "text": "是什么时候出现的？"},
            {"action": "ask", "text": "大概几天或几周？"},
            {"action": "ask", "text": "还记得上个月有没有这个情况？"},
        ])
        patient = Mock(return_value={"text": "我说不准。", "disclosures": []})
        result = run_prompt_dialogue("M1", self.fields, self.guidance, self.chart, doctor, patient,
                                     opening=self.opening, max_questions=3, repeat_policy=BOUNDED_REPEAT_POLICY)
        self.assertEqual(result["doctor_questions"], 3)
        self.assertEqual(result["stop_reason"], "budget_exhaustion")
        self.assertEqual(result["doctor_action_counts"]["budget_exhaustion"], 1)
        self.assertEqual(result["doctor_action_counts"]["repeated_question_rejected"], 0)
        self.assertEqual(patient.call_count, 3)

    def test_format_recovery_traces_unavailable_raw_response_and_invalid_finish(self):
        doctor = Mock(side_effect=[
            LLMOutputError("bad JSON"),
            {"action": "finish", "text": "需要补充吗？"},
            {"action": "finish", "text": "谢谢您。"},
        ])
        result = run_prompt_dialogue("M0", self.fields, self.guidance, self.chart, doctor, Mock(),
                                     opening=self.opening, max_questions=5, repeat_policy=BOUNDED_REPEAT_POLICY)
        self.assertEqual(result["stop_reason"], "natural_finish")
        self.assertEqual(result["doctor_questions"], 0)
        counts = result["doctor_action_counts"]
        self.assertEqual(counts["format_failure"], 2)
        self.assertEqual(counts["model_proposed_finish"], 2)
        self.assertEqual(counts["accepted_natural_finish"], 1)
        first, second, last = result["doctor_diagnostics"]
        self.assertFalse(first["model_output_available"])
        self.assertIsNone(first["model_output"])
        self.assertEqual(first["reason"], "llm_output_error")
        self.assertEqual(second["reason"], "doctor_finish_contains_question")
        self.assertEqual(second["model_output"]["action"], "finish")
        self.assertEqual(last["status"], "accepted")

    def test_exhausted_format_recovery_and_engineering_failure_have_distinct_stops(self):
        invalid = Mock(return_value={"action": "not_an_action", "text": "说明"})
        for doctor, category, calls in ((invalid, "format_failure", 3),
                                        (Mock(side_effect=PipelineError("service unavailable")),
                                         "engineering_failure", 1)):
            patient = Mock()
            result = run_prompt_dialogue("M0", self.fields, self.guidance, self.chart, doctor, patient,
                                         opening=self.opening, max_questions=5,
                                         repeat_policy=BOUNDED_REPEAT_POLICY, max_correction_attempts=2)
            self.assertEqual(result["status"], "failed")
            self.assertEqual(result["termination_category"], category)
            self.assertEqual(result["doctor_action_counts"][category], calls)
            self.assertEqual(doctor.call_count, calls)
            patient.assert_not_called()
