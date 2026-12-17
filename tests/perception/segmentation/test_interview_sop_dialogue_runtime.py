"""Exercise dialogue budget and bounded model response correction."""

import json
import unittest
from unittest.mock import Mock

from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError
from scripts.interviews.sop_dialogue_runtime import prepare_recovery_handoff, run_dialogue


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

    def test_an_unanswered_question_must_be_an_ask_but_a_quotation_can_close(self):
        ambiguous = {**self.finish, "text": "我先记下来。这个伤口具体是什么时候出现的？"}
        quoted = {**self.finish, "text": "您提到‘这个伤口何时开始的？’，我会把这一项留待核对。"}
        doctor = Mock(side_effect=[ambiguous, self.question, quoted])
        patient = Mock(side_effect=[self.opening, {"text": "说不准。", "disclosures": []}])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=3)

        self.assertEqual(dialogue["status"], "completed")
        self.assertEqual(dialogue["stop_reason"], "doctor_finished")
        self.assertEqual([turn["text"] for turn in dialogue["turns"]], [
            self.opening["text"], self.question["text"], "说不准。", quoted["text"],
        ])
        self.assertEqual(dialogue["doctor_flags"], [{"code": "doctor_response_retried", "stage": "doctor",
                                                     "reason": "doctor_finish_contains_question"}])

    def test_period_ending_request_to_confirm_cannot_close(self):
        request = {**self.finish, "text": "其他信息已记录，请确认是否有遗漏或需要更正的地方。"}
        handoff = {**self.finish, "text": "请您稍候，后续医护会核对是否有遗漏。"}
        doctor = Mock(side_effect=[request, handoff])
        patient = Mock(return_value=self.opening)

        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=1)

        self.assertEqual(dialogue["status"], "completed")
        self.assertEqual(dialogue["turns"][-1]["text"], handoff["text"])
        self.assertEqual(dialogue["doctor_flags"][0]["reason"], "doctor_finish_contains_question")
        patient.assert_called_once()

    def test_recovery_handoff_moves_only_unresolved_entries_without_an_eligible_source(self):
        dialogue = {"turns": [{"turn_id": "T001", "role": "doctor", "text": "您记得成因吗？"},
                              {"turn_id": "T002", "role": "patient", "text": "记不清。"}],
                    "initial_chart": [{"chart_id": "C001", "field": "wound.change",
                                       "applicable_to_current_visit": True}]}
        fields = dict.fromkeys(("wound.cause", "wound.onset", "wound.pain", "wound.change"), "")
        entries = [
            {"field": field, "state": state, "value": "模型记录", "scope": "current", "turn_ids": references}
            for field, state, references in (
                ("wound.cause", "uncertain", []),
                ("wound.onset", "unknown", ["T001"]),
                ("wound.pain", "uncertain", ["T002", "T999"]),
                ("wound.change", "uncertain", ["C001"]),
                ("wound.onset", "present", ["T999"]),
            )
        ]
        record = {"summary": "待核查病历", "entries": entries, "handoff": []}
        derived, flags, moved = prepare_recovery_handoff(record, dialogue, fields)

        self.assertEqual(derived["entries"], entries[2:])
        self.assertEqual(derived["summary"], record["summary"])
        self.assertEqual(len(record["entries"]), 5)
        self.assertEqual(record["handoff"], [])
        self.assertEqual([(item["field"], item["turn_ids"]) for item in derived["handoff"]],
                         [("wound.cause", []), ("wound.onset", [])])
        self.assertTrue(all("模型记录" not in item["note"] for item in derived["handoff"]))
        self.assertEqual(moved, [{"entry": 1, "field": "wound.cause", "previous_state": "uncertain"},
                                 {"entry": 2, "field": "wound.onset", "previous_state": "unknown"}])
        self.assertEqual([flag["entry"] for flag in flags], [1, 3])
        self.assertEqual(prepare_recovery_handoff(derived, dialogue, fields), (derived, flags, []))

    def test_third_identical_question_requires_a_repair(self):
        compound = {"action": "ask", "text": "请问目前有没有用药，或者有没有糖尿病、高血压病史？"}
        new_topic = {"action": "ask", "text": "请问这个伤口出现多久了？"}
        doctor = Mock(side_effect=[compound, compound, compound, new_topic, self.finish])
        patient = Mock(side_effect=[self.opening, *[
            {"text": text, "disclosures": []} for text in ("没有。", "这我说不准。", "前天出现的。")
        ]])

        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=4)

        self.assertEqual(dialogue["status"], "completed")
        self.assertEqual(dialogue["stop_reason"], "budget_forced_close")
        self.assertEqual(dialogue["doctor_questions"], 3)
        self.assertEqual([turn["text"] for turn in dialogue["turns"] if turn["action"] == "ask"],
                         [compound["text"], compound["text"], new_topic["text"]])
        self.assertEqual(dialogue["doctor_flags"], [
            {"code": "doctor_response_retried", "stage": "doctor", "reason": "doctor_repeated_question"},
            {"code": "doctor_repeat_replanned", "stage": "doctor", "turn_id": "T006", "blocked_turn_id": "T004"},
        ])
        rejected_call, replan_call = [call.args[0] for call in doctor.call_args_list[2:4]]
        rejected, correction = [json.loads(call[1]["content"]) for call in (rejected_call, replan_call)]
        self.assertNotEqual(rejected_call[0], replan_call[0])
        self.assertEqual(correction.pop("response_correction"), {"reason": "doctor_repeated_question"})
        self.assertEqual(correction.pop("blocked_question"), {"turn_id": "T004", "text": compound["text"]})
        self.assertEqual(correction, rejected)

    def test_repeated_question_recovery_closes_with_preserved_evidence(self):
        entries = [{"field": "wound.onset", "state": "present", "scope": "current",
                    "value": "前天", "turn_ids": ["T003"]}]
        finish = {**self.finish, "record": {**self.finish["record"], "summary": "伤口前天出现。", "entries": entries}}
        for replan_reply, close_reason in ((finish, None), (self.question, "doctor_repeated_question"),
                                           (LLMOutputError("invalid JSON"), "llm_output_error")):
            with self.subTest(close_reason=close_reason):
                replies = [self.question] * 3 + [replan_reply]
                if close_reason:
                    replies.append(finish)
                doctor = Mock(side_effect=replies)
                patient = Mock(side_effect=[self.opening, {"text": "前天。", "disclosures": []},
                                            {"text": "说不准。", "disclosures": []}])

                dialogue = run_dialogue(self.case, {"wound.onset": "出现时间"}, None, doctor, patient,
                                        max_doctor_turns=4)

                self.assertEqual(dialogue["status"], "completed")
                self.assertEqual(dialogue["stop_reason"], "repeat_guard_close")
                self.assertEqual(dialogue["doctor_questions"], 2)
                self.assertEqual(dialogue["doctor_record"], finish["record"])
                self.assertEqual(dialogue["doctor_record_flags"], [])
                self.assertEqual(patient.call_count, 3)
                self.assertEqual(doctor.call_count, len(replies))
                if close_reason:
                    self.assertEqual(dialogue["doctor_flags"][-1], {
                        "code": "doctor_repeat_close_requested", "stage": "doctor", "reason": close_reason,
                        "blocked_turn_id": "T004",
                    })
                    replan, close = [call.args[0] for call in doctor.call_args_list[-2:]]
                    self.assertNotEqual(replan[0], close[0])
                    replan_payload, close_payload = [json.loads(call[1]["content"]) for call in (replan, close)]
                    self.assertEqual(close_payload["doctor_budget"], {"remaining_actions": 2, "finish_only": True})
                    self.assertEqual(close_payload["dialogue"], replan_payload["dialogue"])
                    self.assertNotIn("facts", close_payload)

    def test_repeated_question_with_invalid_close_keeps_partial_dialogue(self):
        for closing in (self.question, {"action": "finish"}, PipelineError("unreachable")):
            with self.subTest(closing=closing):
                doctor = Mock(side_effect=[self.question] * 4 + [closing])
                patient = Mock(side_effect=[self.opening] * 3)

                dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=4)

                self.assertEqual(dialogue["status"], "failed")
                stop_reason = ("model_call_failed_PipelineError" if isinstance(closing, PipelineError)
                               else "doctor_repeat_close_failed")
                self.assertEqual(dialogue["stop_reason"], stop_reason)
                self.assertEqual(dialogue["failure_stage"], "doctor")
                self.assertEqual(dialogue["doctor_questions"], 2)
                self.assertEqual(dialogue["turns"][-1]["action"], "reply")
                self.assertIsNone(dialogue["doctor_record"])
                self.assertEqual(doctor.call_count, 5)
                self.assertEqual(patient.call_count, 3)

    def test_records_flag_shared_short_denial_and_uncertain_anchors_for_review(self):
        fields = {name: name for name in (
            "wound.exudate", "wound.odor", "history.diabetes", "history.hypertension", "medication.current",
        )}
        entries = [
            {"field": name, "state": state, "value": value, "scope": "current", "turn_ids": [turn_id]}
            for name, state, value, turn_id in (
                ("wound.exudate", "absent", "无渗液", "T003"),
                ("wound.odor", "absent", "无异味", "T003"),
                ("history.diabetes", "absent", "否认", "T005"),
                ("history.hypertension", "declined", "拒答", "T005"),
                ("medication.current", "uncertain", "待核对", "T005"),
            )
        ]
        doctor = Mock(side_effect=[
            {"action": "ask", "text": "最近有没有渗液或异味？"},
            {"action": "ask", "text": "用药情况和既往病史能否确认？"},
            {**self.finish, "record": {**self.finish["record"], "entries": entries}},
        ])
        patient = Mock(side_effect=[self.opening, {"text": "没有。", "disclosures": []},
                                    {"text": "这我说不准。", "disclosures": []}])

        dialogue = run_dialogue(self.case, fields, None, doctor, patient, max_doctor_turns=3)

        self.assertEqual(dialogue["status"], "completed")
        self.assertEqual(dialogue["doctor_record"]["entries"], entries)
        self.assertEqual(dialogue["doctor_record_flags"], [
            {"code": "record_denial_or_decline_only_anchored_to_uncertainty", "entry": 3},
            {"code": "record_denial_or_decline_only_anchored_to_uncertainty", "entry": 4},
            {"code": "record_fields_share_bare_denial", "entry": 1, "turn_id": "T003"},
            {"code": "record_fields_share_bare_denial", "entry": 2, "turn_id": "T003"},
        ])

    def test_substantive_reply_repeated_after_a_new_question_is_retried(self):
        ask_pain = {"action": "ask", "text": "疼痛在什么时候出现？"}
        doctor = Mock(side_effect=[ask_pain, self.question, self.finish])
        patient = Mock(side_effect=[self.opening, {"text": "疼了差不多一周。", "disclosures": []},
                                    {"text": "疼了差不多一周！", "disclosures": []},
                                    {"text": "具体时间我记不清了。", "disclosures": []}])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=3)

        self.assertEqual(dialogue["status"], "completed")
        self.assertEqual(dialogue["doctor_questions"], 2)
        self.assertEqual(dialogue["turns"][-2]["text"], "具体时间我记不清了。")
        original, correction = [json.loads(call.args[0][1]["content"]) for call in patient.call_args_list[2:]]
        self.assertEqual(correction.pop("response_correction"), {"reason": "substantive_repeat_after_distinct_ask"})
        self.assertEqual(correction, original)
        self.assertEqual(dialogue["actor_flags"], [{"code": "patient_repeat_retried", "stage": "patient_reply",
                                                    "reason": "substantive_repeat_after_distinct_ask"}])

    def test_an_ineffective_repeat_retry_keeps_valid_response(self):
        ask_pain = {"action": "ask", "text": "疼痛在什么时候出现？"}
        repeat = {"text": "走路的时候伤口有点疼。", "disclosures": [{"fact_id": "F1", "quote": "伤口有点疼"}]}
        for retried, reason in (({**repeat, "disclosures": []}, "repeat_retained"),
                                (LLMOutputError("unusable response"), "repeat_repair_failed")):
            with self.subTest(reason=reason):
                doctor = Mock(side_effect=[ask_pain, self.question, self.finish])
                patient = Mock(side_effect=[self.opening, repeat, repeat, retried])
                dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=3)

                self.assertEqual(dialogue["status"], "completed")
                self.assertEqual(dialogue["turns"][-2]["text"], repeat["text"])
                self.assertEqual(dialogue["turns"][-2]["disclosures"], repeat["disclosures"])
                self.assertEqual(dialogue["actor_flags"][-1], {"code": "patient_repeat_persisted", "stage": "patient_reply",
                                                               "reason": reason})

    def test_repeat_detection_keeps_short_uncertain_or_same_question_replies(self):
        question = {"action": "ask", "text": "疼痛在什么时候出现？"}
        for text, second in (("没有。", self.question), ("这个情况我也不太清楚。", self.question),
                             ("走路的时候伤口有点疼。", {**question, "text": "疼痛在什么时候出现?"})):
            with self.subTest(text=text):
                doctor = Mock(side_effect=[question, second, self.finish])
                response = {"text": text, "disclosures": []}
                patient = Mock(side_effect=[self.opening, response, response])
                dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=3)

                self.assertEqual(dialogue["status"], "completed")
                self.assertEqual(patient.call_count, 3)
                self.assertEqual(dialogue["actor_flags"], [])

    def test_schema_retry_leaves_no_additional_retry_for_a_repeated_reply(self):
        ask_pain = {"action": "ask", "text": "疼痛在什么时候出现？"}
        doctor = Mock(side_effect=[ask_pain, self.question, self.finish])
        repeat = {"text": "走路的时候伤口有点疼。", "disclosures": []}
        patient = Mock(side_effect=[self.opening, repeat, {"text": " "}, repeat])
        dialogue = run_dialogue(self.case, {}, None, doctor, patient, max_doctor_turns=3)

        self.assertEqual(dialogue["status"], "completed")
        self.assertEqual(patient.call_count, 4)
        self.assertEqual([flag["code"] for flag in dialogue["actor_flags"]],
                         ["patient_response_retried", "patient_repeat_persisted"])
