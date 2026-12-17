"""Regression scenarios for the research-only state and action harness."""

import json
import unittest
from dataclasses import asdict, replace
from unittest.mock import Mock

from scripts.interviews.sop_executable_interview import (
    DEFAULT_FIXTURES,
    FieldRule,
    model_callbacks,
    run_executable_interview,
    run_pain_probe,
)
from scripts.interviews.sop_state_tracker import FieldTarget, StateTracker


PAIN = FieldTarget("wound.pain")
CAUSE = FieldTarget("wound.cause")
PAIN_RULE = FieldRule("pain", PAIN, "这处伤口疼吗？", "怎么理解刚才说的疼痛？", "疼痛具体在什么情况下发生？")
CAUSE_RULE = FieldRule("cause", CAUSE, "这处伤口是怎么出现的？")


def observation(target, turn_id, quote, *, assertion="present", completeness="complete",
                applicability="applicable", **extra):
    return {**asdict(target), "turn_id": turn_id, "quote": quote, "assertion": assertion,
            "completeness": completeness, "applicability": applicability, **extra}


def visible_turn(turn_id, text):
    return {"turn_id": turn_id, "role": "patient", "text": text}


class StateTrackerTest(unittest.TestCase):
    def test_assertion_sufficiency_and_applicability_are_separate(self):
        tracker = StateTracker([PAIN])
        tracker.observe(visible_turn("T001", "会疼"), [observation(PAIN, "T001", "会疼", completeness="partial")])
        state = tracker.state(PAIN)
        self.assertEqual(state.assertion, "present")
        self.assertFalse(state.resolved)
        self.assertEqual(state.unresolved_reason, "insufficient_detail")
        tracker.observe(visible_turn("T002", "这个问题不适用"), [
            observation(PAIN, "T002", "不适用", assertion="unknown", applicability="not_applicable",
                        completeness="undetermined", corrects_turn_id="T001"),
        ])
        self.assertEqual(tracker.state(PAIN).applicability, "not_applicable")
        self.assertEqual(tracker.state(PAIN).assertion, "unknown")
        self.assertTrue(tracker.state(PAIN).resolved)

    def test_conflict_and_explicit_correction_preserve_scoped_history(self):
        tracker = StateTracker([PAIN])
        tracker.observe(visible_turn("T001", "会疼"), [observation(PAIN, "T001", "会疼")])
        update = tracker.observe(visible_turn("T002", "没疼"), [
            observation(PAIN, "T002", "没疼", assertion="absent"),
        ])
        self.assertEqual(tracker.state(PAIN).assertion, "conflicting")
        self.assertEqual([ref.turn_id for ref in tracker.state(PAIN).evidence_refs], ["T001", "T002"])
        self.assertEqual(update["accepted"][0]["before"]["assertion"], "present")
        update = tracker.observe(visible_turn("T003", "我更正一下，这处其实没疼"), [
            observation(PAIN, "T003", "这处其实没疼", assertion="absent", corrects_turn_id="T002"),
        ])
        self.assertEqual(tracker.state(PAIN).assertion, "absent")
        self.assertEqual(update["accepted"][0]["before"]["assertion"], "conflicting")
        self.assertEqual(update["accepted"][0]["corrects_turn_id"], "T002")
        self.assertEqual(tracker.state(PAIN).last_updated_turn, "T003")

    def test_non_patient_quote_and_wrong_scoped_correction_do_not_update_state(self):
        other = FieldTarget("wound.pain", wound_scope="other_wound")
        tracker = StateTracker([PAIN, other])
        tracker.observe(visible_turn("T001", "另一处疼"), [observation(other, "T001", "另一处疼")])
        result = tracker.observe(visible_turn("T002", "不清楚"), [
            observation(PAIN, "T001", "另一处疼"),
            observation(PAIN, "T002", "没疼"),
            observation(PAIN, "T002", "不清楚", corrects_turn_id="T001"),
        ])
        self.assertEqual([item["reason"] for item in result["pending"]],
                         ["invalid_patient_quote", "invalid_patient_quote", "correction_has_no_matching_scoped_history"])
        self.assertEqual(tracker.state(PAIN).assertion, "unobserved")


class ExecutableInterviewTest(unittest.TestCase):
    def test_sp01_complete_and_sp02_requires_detail(self):
        cases = {case["id"]: case for case in json.loads(DEFAULT_FIXTURES.read_text())["cases"]}
        for name, expected in (("SP01", ["collect"]), ("SP02", ["collect", "detail_followup"])):
            with self.subTest(case=name):
                run = run_pain_probe(cases[name])
                actions = self.actions(run)
                self.assertEqual(actions, [*expected, "reuse", "finish"])
                self.assertEqual(run["question_count"], len(expected))
                self.assertEqual(run["stop_reason"], "natural_finish")
                self.assertEqual(run["handoff"], [])

    def test_spontaneous_multiple_current_fields_skip_reasking(self):
        def extract(payload):
            turn = payload["dialogue"][-1]
            return [observation(PAIN, turn["turn_id"], "没疼", assertion="absent"),
                    observation(CAUSE, turn["turn_id"], "蹭到了桌角")]

        patient = Mock()
        run = run_executable_interview([PAIN_RULE, CAUSE_RULE], patient, extract, opening="没疼，是蹭到了桌角。")
        self.assertEqual(self.actions(run), ["reuse", "reuse", "finish"])
        self.assertEqual(run["question_count"], 0)
        self.assertEqual(len(run["trace"][0]["state_update"]["accepted"]), 2)
        patient.assert_not_called()

    def test_past_other_wound_and_current_evidence_are_separate(self):
        def extract(payload):
            turn = payload["dialogue"][-1]
            quote = turn["text"]
            targets = [FieldTarget("wound.pain", temporal_scope="past"),
                       FieldTarget("wound.pain", wound_scope="other_wound")] if turn["turn_id"] == "T001" else [PAIN]
            return [observation(target, turn["turn_id"], quote) for target in targets]

        run = run_executable_interview([PAIN_RULE], lambda _: "这处伤口现在才疼。", extract,
                                       opening="以前另一处疼，和这处不是同一个问题。")
        self.assertEqual(self.actions(run), ["collect", "reuse", "finish"])
        self.assertEqual(len(run["states"]), 3)
        self.assertEqual(run["states"][0]["evidence_refs"][0]["turn_id"], "T003")

    def test_unknown_and_declined_lead_to_handoff_without_repeat(self):
        for assertion, answer in (("unknown", "我不知道"), ("declined", "我不想回答")):
            with self.subTest(assertion=assertion):
                def extract(payload):
                    turn = payload["dialogue"][-1]
                    return [observation(PAIN, turn["turn_id"], answer, assertion=assertion,
                                        completeness="undetermined")]

                run = run_executable_interview([PAIN_RULE], lambda _: answer, extract)
                self.assertEqual(run["question_count"], 1)
                self.assertEqual(run["handoff"][0]["reason"], assertion)
                self.assertEqual(run["stop_reason"], "unresolved_handoff")

    def test_topic_loop_and_global_budget_have_distinct_stops(self):
        def extract(payload):
            turn = payload["dialogue"][-1]
            return [observation(PAIN, turn["turn_id"], turn["text"], assertion="uncertain",
                                completeness="undetermined")]

        run = run_executable_interview([PAIN_RULE], lambda _: "说不清是疼还是痒。", extract)
        self.assertEqual(self.actions(run), ["collect", "clarify", "handoff", "finish"])
        self.assertEqual(run["stop_reason"], "loop_guard")
        run = run_executable_interview([PAIN_RULE], lambda _: "说不清是疼还是痒。", extract, max_questions=1)
        self.assertEqual(run["question_count"], 1)
        self.assertEqual(run["stop_reason"], "budget_exhaustion")
        self.assertEqual(run["handoff"][0]["state"]["assertion"], "uncertain")

    def test_configured_priority_orders_deterministic_questions_under_budget(self):
        higher = replace(CAUSE_RULE, priority=2)
        run = run_executable_interview([PAIN_RULE, higher], lambda _: "说不准", lambda _: [],
                                       max_questions=1)

        self.assertEqual(run["trace"][0]["selected_action"]["id"], "cause:collect")
        self.assertEqual(run["stop_reason"], "budget_exhaustion")
        self.assertIn("wound.pain", [item["concept_id"] for item in run["handoff"]])

    def test_configured_confirmation_reopens_a_resolved_field_after_correction(self):
        pain_rule = replace(PAIN_RULE, confirm_corrections=True)

        def patient(action):
            if action["target"]["concept_id"] == "wound.cause":
                return "刚才说错了，是没疼；伤口是蹭到纸箱时出现的。"
            return "确认没疼。"

        def extract(payload):
            turn = payload["dialogue"][-1]
            turn_id, text = turn["turn_id"], turn["text"]
            if turn_id == "T001":
                return [observation(PAIN, turn_id, text)]
            if turn_id == "T003":
                return [observation(PAIN, turn_id, "是没疼", assertion="absent", corrects_turn_id="T001"),
                        observation(CAUSE, turn_id, "蹭到纸箱时出现")]
            return [observation(PAIN, turn_id, text, assertion="absent")]

        run = run_executable_interview([pain_rule, CAUSE_RULE], patient, extract, opening="那处会疼。")
        self.assertEqual(self.actions(run), ["reuse", "collect", "clarify", "reuse", "reuse", "finish"])
        self.assertEqual(run["question_count"], 2)
        self.assertEqual(run["states"][0]["assertion"], "absent")

    def test_scheduler_uses_frozen_template_and_keeps_actor_data_private(self):
        patient_answer = "会疼。"
        hidden_answer = "稍后专门追问时才披露的答话"
        seen = []

        def chat(messages):
            self.assertNotIn(hidden_answer, messages[1]["content"])
            public = json.loads(messages[1]["content"])
            seen.append(public)
            if "eligible_actions" in public:
                self.assertEqual(set(public), {"eligible_actions", "state", "remaining_budget"})
                return {"action_id": public["eligible_actions"][0]["id"]}
            self.assertEqual(set(public), {"dialogue", "fields"})
            turn = public["dialogue"][-1]
            return {"observations": [observation(PAIN, turn["turn_id"], patient_answer)]}

        def patient(action):
            self.assertEqual(action["prompt"], PAIN_RULE.collect_prompt)
            return patient_answer

        extract, select = model_callbacks(chat)
        run = run_executable_interview([PAIN_RULE], patient, extract, select_action=select)
        self.assertEqual(run["stop_reason"], "natural_finish")
        self.assertEqual(len(seen), 3)
        invalid = run_executable_interview([PAIN_RULE], Mock(), extract,
                                           select_action=lambda _: {"action_id": "pain:collect", "prompt": "另一个问题？"})
        self.assertEqual(invalid["stop_reason"], "engineering_failure")
        self.assertEqual(invalid["question_count"], 0)

    @staticmethod
    def actions(run):
        return [entry["selected_action"]["kind"] for entry in run["trace"] if entry.get("selected_action")]
