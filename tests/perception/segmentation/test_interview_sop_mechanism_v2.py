"""Synthetic checks for the six-arm run, independent CQCR and state replay."""

import json
import random
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.interviews import sop_mechanism_v2 as study
from scripts.interviews import sop_mechanism_v2_repeat_probe as repeat_probe
from scripts.interviews.offline_sop_pipeline import write_json
from scripts.interviews.sop_clinical_field_catalog import build_frozen_field_catalog
from scripts.interviews.sop_core_executable import FROZEN_QWEN_SHA256, map_qwen_sop
from scripts.interviews.sop_dialogue_runtime import PATIENT_SYSTEM
from scripts.interviews.sop_mechanism_v2_audit import BEHAVIOR_JUDGE, PATIENT_JUDGE, replay_observed
from scripts.interviews.sop_mechanism_v2_coverage import (
    CATALOG_SCHEMA, QUESTION_JUDGE, CONTEXT_QUESTION_JUDGE, freeze_reference, score_questions,
)
from scripts.interviews.sop_mechanism_v2_policy import (
    ALTERNATE_RECOVERY, ARMS, EARLY_RECOVERY, MECHANISM_REVISION, REVIEW_GATED_REVISION,
    SEMANTIC_GATE, PROGRESS_REVIEW, prompt_for, run_policy,
)
from scripts.interviews.sop_mechanism_v2_progress import ActionProgress
from scripts.interviews.sop_mechanism_v2_review import REVIEW, audit_behavior_attributes, audit_disclosure
from scripts.interviews.sop_mechanism_v2_score_audit import audit as audit_saved_scores, compare_coverage


FIELD = "wound.pain"
SOURCE = {"fields": [{"id": FIELD, "label": "疼痛"}], "required_fields": [FIELD], "optional_fields": [],
          "modules": [{"module_id": "symptom", "concept_ids": [FIELD]}]}
PROVENANCE = {"sop_input_sha256": "a" * 64, "source_sop_sha256": FROZEN_QWEN_SHA256,
              "m2_m3_shared_knowledge_sha256": "b" * 64}
LABELS = {FIELD: "疼痛"}
DRAFT = {
    "schema": "sop-comparison/v1",
    "steps": [{"id": "pain", "kind": "collect", "module": "symptom", "captures": "记录疼痛。",
               "prompts": {FIELD: "这处伤口疼吗？"}, "when": [], "reuse_confirmed": False}],
    "closing": {"summary_prompt": "还有什么要补充吗？", "complete": "谢谢。",
                "unresolved": "待核对：{{missing_fields}}。"},
}
OPENING = {"text": "您好。", "disclosures": []}
PRIVATE_VALUE = "合成参照答案，只供评分"
CASE_SOURCE = {"case_packet_sha256": "c" * 64, "source_run_plan_sha256": "d" * 64}
CATALOG = {
    "schema": CATALOG_SCHEMA, "status": "pending_clinical_review", "version": "synthetic",
    "targets": [{
        "evaluation_id": FIELD, "concept_id": FIELD, "definition": "疼痛", "subject_scope": "wound",
        "temporal_scope": ["current", "past"], "review_status": "pending_clinical_review",
        "components": [{"id": component, "definition": component} for component in ("presence", "trigger", "intensity")],
        "component_weights": dict.fromkeys(("presence", "trigger", "intensity"), 1),
        "reuse_criteria": "证据", "clarification_criteria": "缺口",
    }],
}


def case_for(case_id):
    return {"case_id": case_id, "source_revision": f"{case_id}-v1", "facts": [
        {"id": "private_fact", "field": FIELD, "state": "present", "scope": "current",
         "temporal_status": "current", "scorable": True, "value": PRIVATE_VALUE, "disclosure": "on_request"},
    ]}


def payload(messages):
    return json.loads(messages[1]["content"])


def doctor(turn, text):
    return {"turn_id": turn, "role": "doctor", "action": "ask", "text": text}


def patient(turn, text):
    return {"turn_id": turn, "role": "patient", "action": "reply", "text": text}


def judge_answer(received, components):
    row = received["question"]
    options = {(item["target_id"], item["component_id"]): key for key, item in received["options"].items()}
    return {"matches": [
        {"component": options[target, component], "clause": "Q1", "scope": scope}
        for target, component, scope in components.get(row["turn_id"], [])
    ]}


class MechanismV2Test(unittest.TestCase):
    def setUp(self):
        self.mapping = map_qwen_sop(DRAFT, SOURCE, FROZEN_QWEN_SHA256)
        self.case = case_for("demo_002_e001")
        self.frozen = freeze_reference([self.case], CATALOG, set(LABELS))
        self.targets = self.frozen["cases"][self.case["case_id"]]["targets"]

    def test_cqcr_is_doctor_only_fractional_scope_aware_and_cumulative(self):
        first = [doctor("T002", "这处伤口疼吗？"), patient("T003", "合成正确回答"),
                 doctor("T004", "有多疼？"), doctor("T005", "疼吗？"), doctor("T006", "另一处伤口何时疼？"),
                 doctor("T007", "上个月何时疼？")]
        second = [{**item, "text": "拒绝或答错"} if item["role"] == "patient" else item for item in first]
        judge = Mock(side_effect=lambda messages: judge_answer(payload(messages), {
            "T002": [("E001", "presence", "matched")], "T004": [("E001", "intensity", "matched")],
            "T005": [("E001", "presence", "matched")], "T006": [("E001", "trigger", "wrong_scope")],
            "T007": [("E001", "trigger", "scope_unclear")],
        }))
        original = score_questions(first, self.targets, judge)
        alternative = score_questions(second, self.targets, judge)
        self.assertEqual(original, alternative)
        self.assertEqual(judge.call_args_list[:5], judge.call_args_list[5:])
        self.assertNotIn("另一处伤口何时疼？", json.dumps(judge.call_args_list[0].args, ensure_ascii=False))
        self.assertNotIn("合成正确回答", json.dumps(judge.call_args.args, ensure_ascii=False))
        self.assertAlmostEqual(original["cqcr"], 2 / 3)
        self.assertEqual(original["complete_coverage"], 0)
        self.assertEqual(original["questions"][2]["new_coverage_points"], 0)
        self.assertEqual(original["components"]["E001"]["presence"], ["T002", "T005"])
        failed = score_questions(first, self.targets, Mock(return_value={"questions": []}))
        self.assertIsNone(failed["cqcr"])
        self.assertEqual(len(failed["scoring_failed_turns"]), 5)
        self.assertEqual(failed["attempt_errors_by_turn"]["T002"], ["response_shape", "response_shape"])
        self.assertEqual(score_questions([], self.targets, Mock())["cqcr"], 0)

    def test_retries_an_invalid_pointer_and_recovers_verbatim_evidence(self):
        reply = Mock(side_effect=[
            {"matches": [{"component": "A003", "clause": "Q9", "scope": "matched"}]},
            {"matches": [{"component": "A003", "clause": "Q2", "scope": "matched"}]},
        ])
        result = score_questions([doctor("T002", "还有不舒服吗？大概有多疼？")], self.targets, reply)
        self.assertEqual(result["attempt_errors_by_turn"], {"T002": ["unknown_clause"]})
        self.assertAlmostEqual(result["cqcr"], 1 / 3)
        self.assertEqual(result["questions"][0]["matches"][0]["evidence"], "大概有多疼？")
        self.assertIn("clauses", payload(reply.call_args.args[0])["response_correction"])

    def test_prior_context_only_for_resolution_and_partial_score_is_bounded(self):
        prefix = [patient("T001", "脚上的伤口。"), doctor("T002", "这处伤口疼吗？"),
                  patient("T003", "走路时疼。"), doctor("T004", "多严重？")]

        def assess(messages):
            request = payload(messages)
            if request["question"]["turn_id"] == "T002":
                return {"matches": [{"component": "A001", "clause": "Q1", "scope": "matched"}]}
            self.assertEqual(request["earlier_patient_context"][-1], {"turn_id": "T003", "text": "走路时疼。"})
            self.assertNotIn("被测当前答案", messages[1]["content"])
            return {"matches": [{"component": "A002", "clause": "Q1", "scope": "wrong_time"},
                                {"component": "A003", "clause": "Q9", "scope": "matched"}]}

        for answer in ("被测当前答案是错的", "被测当前答案拒绝提供"):
            score = score_questions([*prefix, patient("T005", answer)], self.targets, assess, use_prior_context=True)
            self.assertEqual(score["unknown_components"], [["E001", "intensity"]])
            self.assertEqual(score["coverage_bounds"], [1 / 3, 2 / 3])
            self.assertIsNone(score["cqcr"])
            self.assertEqual(score["questions"][-1]["validated_partial_matches"][0]["scope"], "wrong_time")
            self.assertEqual(score["failure_details_by_turn"]["T004"]["affected"], [["E001", "intensity"]])

    def test_targeted_union_recheck_reuses_other_turns_and_retains_valid_credit(self):
        turns = [patient("T001", "脚上的伤口。"), doctor("T002", "这处伤口疼吗？"),
                 patient("T003", "走路时疼。"), doctor("T004", "多疼？")]
        earlier = {"matches": [{"component": "A001", "clause": "Q1", "scope": "matched"}]}
        faulty = {"matches": [{"component": "A002", "clause": "Q1", "scope": "wrong_time"},
                              {"component": "A999", "clause": "Q1", "scope": "matched"}]}
        frozen = score_questions(turns, self.targets, Mock(side_effect=[earlier, faulty, faulty]),
                                 use_prior_context=True, suppress_semantic_repeats=False)
        self.assertIsNone(frozen["cqcr"])
        self.assertEqual(frozen["scoring_failed_turns"], ["T004"])
        assess = Mock(return_value={"matches": [{"component": "A003", "clause": "Q1", "scope": "matched"}]})
        updated = score_questions(turns, self.targets, assess, use_prior_context=True, suppress_semantic_repeats=False,
                                  archived_coverage=frozen, recheck_turn_ids={"T004"})
        assess.assert_called_once()
        self.assertEqual(payload(assess.call_args.args[0])["question"]["turn_id"], "T004")
        self.assertEqual(set(payload(assess.call_args.args[0])["options"]), {"A001", "A003"})
        self.assertEqual(updated["questions"][0], frozen["questions"][0])
        self.assertEqual(updated["questions"][1]["matches"][0]["scope"], "wrong_time")
        self.assertEqual(updated["cqcr"], 2 / 3)

    def test_single_attribute_recheck_locks_identifiers_and_preserves_unresolved_bounds(self):
        turns = [patient("T001", "脚上的伤口。"), doctor("T002", "这处伤口疼吗？"),
                 patient("T003", "走路时疼。"), doctor("T004", "多疼？")]
        earlier = {"matches": [{"component": "A001", "clause": "Q1", "scope": "matched"}]}
        invalid = {"matches": [{"component": "A999", "clause": "Q1", "scope": "matched"}]}
        frozen = score_questions(turns, self.targets, Mock(side_effect=[earlier, invalid, invalid]),
                                 use_prior_context=True, suppress_semantic_repeats=False)
        for unresolved_reply, error in (
                ({"scope": "uncertain", "clause": None}, "attribute_review_uncertain"),
                ({"scope": "matched", "clause": "Q9"}, "unknown_clause"),
                ({"scope": "matched", "clause": "Q1", "component": "A999"}, "attribute_response_shape")):
            with self.subTest(error=error):
                review = Mock(side_effect=[{"scope": "no_match", "clause": None}, unresolved_reply,
                                           {"scope": "matched", "clause": "Q1"}])
                updated = score_questions(turns, self.targets, review, use_prior_context=True,
                                          suppress_semantic_repeats=False, archived_coverage=frozen,
                                          recheck_turn_ids={"T004"}, recheck_individual_attributes=True)
                self.assertEqual(review.call_count, 3)
                for call in review.call_args_list:
                    request = payload(call.args[0])
                    self.assertEqual(request["question"]["turn_id"], "T004")
                    self.assertNotIn("options", request)
                    self.assertNotIn("component_id", request["attribute"])
                self.assertEqual(updated["questions"][0], frozen["questions"][0])
                self.assertEqual(updated["coverage_bounds"], [2 / 3, 1.0])
                self.assertIsNone(updated["cqcr"])
                self.assertEqual(updated["unknown_components"], [["E001", "trigger"]])
                self.assertEqual(updated["attempt_errors_by_turn"]["T004"], [error])
                self.assertEqual(updated["components"]["E001"]["intensity"], ["T004"])

    def test_pilot_auxiliary_recheck_reuses_the_dialogue_and_successful_patient_rows(self):
        from scripts.interviews.sop_mechanism_v2_pilot_review import review_scene
        case_id = self.case["case_id"]
        turns = [patient("T001", "您好。"), doctor("T002", "疼吗？"), patient("T003", "疼。")]
        record = {"arm": "M1", "case_id": case_id, "dialogue": {"turns": turns, "stop_reason": "natural_finish"},
                  "reference_facts": self.case["facts"], "capture": {"capture_rate": 1}, "doctor_record": None,
                  "record_score": None, "phase_errors": {"record_generation": "InvalidModelOutput"},
                  "runtime_metrics": {"model_calls_detail": []}}
        patient_row = {"turn_id": "T001", "codes": ["ok"], "quote": None, "doctor_turn_id": None,
                       "disclosure_rule_flags": []}
        evaluation = {"coverage": {"cqcr": 1.0}, "behavior": {"measures": {}, "tasks": {}},
                      "patient": {"turns": [patient_row], "validated_turns": 1, "planned_turns": 2,
                                  "errors": {"T003": ["missing_or_duplicate_item"]}}}
        calls = Mock(setup={"models": {"judge": "fixture"}, "endpoints": {"judge": "http://127.0.0.1:8001/v1"},
                            "model_revision": "fixture", "timeout_seconds": 5, "max_tokens": {"record_judge": 100}},
                     rows=[])
        judge = Mock(return_value={"rows": [{"id": "T003", "codes": ["ok"], "quote": None}]})
        calls.chat.side_effect = lambda role: judge if role == "patient_judge" else Mock()
        with (patch("scripts.interviews.sop_mechanism_v2_pilot_review.generate_terminal_record",
                    return_value=({"summary": "fixture"}, [])),
              patch("scripts.interviews.sop_mechanism_v2_pilot_review.score_record", return_value={"record_rate": 1})):
            reviewed = review_scene({"record": record, "evaluation": evaluation, "row": {}},
                                    self.frozen["cases"][case_id], LABELS, calls)
        self.assertEqual(reviewed["record"]["dialogue"], record["dialogue"])
        self.assertEqual(reviewed["evaluation"]["coverage"], evaluation["coverage"])
        self.assertEqual(reviewed["evaluation"]["patient"]["turns"][0], patient_row)
        self.assertEqual(set(payload(judge.call_args.args[0])["items_to_review"]), {"T003"})
        self.assertEqual(reviewed["evaluation"]["patient"]["validated_turns"], 2)
        self.assertEqual(reviewed["auxiliary_diagnostics"]["new"]["record_rate"], 1)
        self.assertIsNone(record["doctor_record"])

    def test_action_progress_slots_require_reasons_and_stop_after_clarification(self):
        knowledge = {"steps": [
            {"id": "s1", "kind": "collect", "prompts": {"wound.pain": "x", "wound.location": "y"}},
            {"id": "s2", "kind": "clarify", "prompts": {"wound.pain": "z"},
             "when": [{"field": "wound.pain", "test": "needs_clarification"}]},
        ]}
        graph = ActionProgress(knowledge)
        self.assertEqual(graph.snapshot()["selectable_action_ids"], ["A001", "A002", "A004"])
        action = {"action_id": "A001", "finish_reason": None, "dispositions": []}
        key, metadata = graph.validate(action, "ask", [])
        graph.apply(key, metadata, "T002")
        self.assertEqual(graph.snapshot()["actions"]["A001"]["state"], "asked")
        self.assertIn("A003", graph.snapshot()["selectable_action_ids"])
        key, metadata = graph.validate(action, "ask", [])
        graph.apply(key, metadata, "T004")
        self.assertEqual(graph.snapshot()["actions"]["A001"]["state"], "clarified")
        with self.assertRaisesRegex(ValueError, "invalid_progress_action"):
            graph.validate(action, "ask", [])
        end = {"action_id": None, "finish_reason": "remaining_items_deferred", "dispositions": [
            {"action_id": "A001", "state": "deferred", "reason": "uncertain", "turn_ids": ["T005"]},
            {"action_id": "A002", "state": "handled", "reason": "reused_visible_information", "turn_ids": ["T005"]},
            {"action_id": "A003", "state": "skipped", "reason": "condition_not_met", "turn_ids": ["T005"]},
        ]}
        with self.assertRaisesRegex(ValueError, "invalid_progress_disposition_evidence"):
            graph.validate(end, "finish", [])
        key, metadata = graph.validate(end, "finish", [patient("T005", "脚上的说不准。")])
        graph.apply(key, metadata, "T006")
        self.assertEqual(graph.snapshot()["selectable_action_ids"], ["A004"])

        explicit = ActionProgress(knowledge)
        key, metadata = explicit.validate(action, "ask", [])
        explicit.apply(key, metadata, "T002")
        followup = {**action, "action_id": "A003"}
        key, metadata = explicit.validate(followup, "ask", [])
        explicit.apply(key, metadata, "T004")
        self.assertEqual(explicit.snapshot()["actions"]["A001"]["state"], "clarified")
        self.assertEqual(explicit.snapshot()["actions"]["A001"]["clarification_turn_id"], "T004")
        self.assertNotIn("A001", explicit.snapshot()["selectable_action_ids"])
        self.assertNotIn("A003", explicit.snapshot()["selectable_action_ids"])

    def test_guard_error_is_retried_then_recovers_without_releasing_question(self):
        judge = Mock(side_effect=[
            {"relation": "clarify", "reason": "missing_detail", "related_turn_ids": ["T003"]},
            {"malformed": True},
            {"relation": "new", "reason": "distinct", "related_turn_ids": []},
        ])
        unsafe = {"action": "ask", "text": "什么时候疼？"}
        alternative = {"action": "ask", "text": "这次来想解决什么问题？"}
        doctor_chat = Mock(side_effect=[{"action": "ask", "text": "疼吗？"}, unsafe,
                                       {"actions": [unsafe, alternative]}, {"action": "finish", "text": "谢谢。"}])
        outcome = run_policy("M0", LABELS, self.mapping["knowledge"], [], OPENING, doctor_chat,
                             Mock(return_value=OPENING), judge, mechanism_revision=REVIEW_GATED_REVISION,
                             recovery_policy=EARLY_RECOVERY)
        self.assertEqual(outcome["stop_reason"], "natural_finish")
        self.assertEqual(outcome["doctor_diagnostics"][1]["status"], "review_failed")
        self.assertEqual(outcome["recovery_events"][0]["trigger_reason"], "semantic_repeat_guard_invalid")
        self.assertEqual(judge.call_count, 3)
        self.assertIn("review_correction", payload(judge.call_args_list[1].args[0]))
        self.assertNotIn(unsafe["text"], [turn["text"] for turn in outcome["turns"]])
        self.assertNotIn("fields", payload(doctor_chat.call_args_list[2].args[0]))

    def test_recovery_continues_after_one_unreviewable_candidate(self):
        same = {"action": "ask", "text": "疼吗？"}
        unreviewable = {"action": "ask", "text": "怎么形成的？"}
        other = {"action": "ask", "text": "什么时候发现的？"}
        finish = {"action": "finish", "text": "谢谢。"}
        repeated = {"relation": "repeat", "related_turn_ids": ["T002"], "reason": "same_intent"}
        fresh = {"relation": "new", "related_turn_ids": [], "reason": "distinct"}
        judge = Mock(side_effect=[repeated, {}, {}, fresh])
        doctor_chat = Mock(side_effect=[same, same, {"actions": [unreviewable, other]}, finish])
        run = run_policy("M0", LABELS, self.mapping["knowledge"], [], OPENING, doctor_chat,
                         Mock(return_value=OPENING), judge, mechanism_revision=REVIEW_GATED_REVISION,
                         recovery_policy=EARLY_RECOVERY)
        self.assertEqual(run["status"], "completed")
        self.assertEqual([turn["text"] for turn in run["turns"] if turn["action"] == "ask"],
                         [same["text"], other["text"]])
        trace = run["recovery_events"][0]
        self.assertEqual([item["status"] for item in trace["candidates"]], ["review_failed", "accepted"])
        self.assertEqual(judge.call_count, 4)

    def test_progress_answer_order_and_required_actions(self):
        graph = ActionProgress(self.mapping["knowledge"])
        ask = {"action_id": "A001", "finish_reason": None, "dispositions": []}
        key, metadata = graph.validate(ask, "ask", [])
        graph.apply(key, metadata, "T002")
        turns = [patient("T001", "有疼痛。"), doctor("T002", "疼吗？"), patient("T003", "疼。")]
        end = {"action_id": None, "finish_reason": "interview_complete", "dispositions": []}
        with self.assertRaisesRegex(ValueError, "incomplete_required_actions"):
            graph.validate(end, "finish", turns)
        end["dispositions"] = [{"action_id": "A001", "state": "handled", "reason": "answered", "turn_ids": ["T001"]}]
        with self.assertRaisesRegex(ValueError, "answered_evidence"):
            graph.validate(end, "finish", turns)
        end["dispositions"][0]["turn_ids"] = ["T003"]
        graph.validate(end, "finish", turns)
        end["dispositions"] = [{"action_id": "A001", "state": "skipped", "reason": "condition_not_met", "turn_ids": ["T003"]}]
        with self.assertRaisesRegex(ValueError, "skip_without_condition"):
            graph.validate(end, "finish", turns)

    def test_m2p_rejects_semantically_mismatched_selected_action(self):
        wrong = {"action": "ask", "text": "有糖尿病吗？", "action_id": "A001", "finish_reason": None, "dispositions": []}
        right = {**wrong, "text": "疼吗？"}
        finish = {"action": "finish", "text": "谢谢。", "action_id": None, "finish_reason": "no_useful_action",
                  "dispositions": []}
        reviewer = Mock(side_effect=[{"action_match": False, "dispositions": {}},
                                     {"action_match": True, "dispositions": {}},
                                     {"action_match": None, "dispositions": {}}])
        run = run_policy("M2-P", LABELS, self.mapping["knowledge"], [], OPENING,
                         Mock(side_effect=[wrong, {"actions": [right]}, finish]), Mock(return_value=OPENING), Mock(),
                         mechanism_revision=REVIEW_GATED_REVISION, recovery_policy=EARLY_RECOVERY, progress_judge=reviewer)
        self.assertEqual(run["status"], "completed")
        self.assertEqual([turn["text"] for turn in run["turns"] if turn["action"] == "ask"], ["疼吗？"])
        self.assertEqual(run["doctor_diagnostics"][0]["reason"], "progress_action_question_mismatch")
        self.assertNotIn("reference_facts", payload(reviewer.call_args_list[0].args[0]))
        self.assertNotIn("targets", payload(reviewer.call_args_list[0].args[0]))

    def test_repeat_reviewer_can_link_numbered_doctor_ref_and_only_clarify_once(self):
        from scripts.interviews.sop_mechanism_v2_policy import RepeatGuard

        turns = [{**patient("T001", "你好。"), "action": "opening"}, doctor("T002", "伤口疼吗？"),
                 patient("T003", "说不准。")]
        judge = Mock(return_value={"relation": "clarify", "reason": "missing_detail", "related_turn_ids": ["Q001"]})
        guard = RepeatGuard(judge)
        guard.accept("T002", {"related_turn_ids": []})
        verdict = guard.classify("走路时这处伤口疼吗？", turns)
        self.assertEqual(verdict["related_turn_ids"], ["T002"])
        self.assertEqual(set(payload(judge.call_args.args[0])["doctor_question_refs"]), {"Q001"})
        guard.accept("T004", verdict)
        turns.extend([doctor("T004", "走路时这处伤口疼吗？"), patient("T005", "还是说不准。")])
        self.assertEqual(guard.classify("走路时疼不疼？", turns)["reason"], "clarification_already_used")

    def test_early_recovery_prefers_a_new_intent_over_a_clarification(self):
        first = {"action": "ask", "text": "伤口疼吗？"}
        clarify = {"action": "ask", "text": "走路时疼吗？"}
        fresh = {"action": "ask", "text": "什么时候发现伤口的？"}
        judge = Mock(side_effect=[
            {"relation": "repeat", "reason": "same_intent", "related_turn_ids": ["Q001"]},
            {"relation": "clarify", "reason": "missing_detail", "related_turn_ids": ["Q001"]},
            {"relation": "new", "reason": "distinct", "related_turn_ids": []},
        ])
        doctor_chat = Mock(side_effect=[first, first, {"actions": [clarify, fresh]}])
        run = run_policy("M0", LABELS, self.mapping["knowledge"], [], OPENING,
                         doctor_chat, Mock(return_value=OPENING), judge, max_questions=2,
                         mechanism_revision=REVIEW_GATED_REVISION, recovery_policy=EARLY_RECOVERY)
        self.assertEqual([turn["text"] for turn in run["turns"] if turn.get("action") == "ask"],
                         [first["text"], fresh["text"]])
        self.assertEqual([item["status"] for item in run["recovery_events"][0]["candidates"]],
                         ["validated_fallback", "accepted"])

    def test_numbered_progress_repair_cannot_commit_unverified_disposition(self):
        first = {"action": "ask", "text": "疼吗？", "action_id": "A001", "finish_reason": None, "dispositions": []}
        finish = {"action": "finish", "text": "谢谢。", "action_id": None, "finish_reason": "remaining_items_deferred",
                  "dispositions": [{"action_id": "A001", "state": "deferred", "reason": "uncertain",
                                    "turn_ids": ["T003"]}]}
        safe = {**finish, "finish_reason": "no_useful_action", "dispositions": []}
        reviewer = Mock(side_effect=[{"action_match": True, "dispositions": {}},
                                     {"action_match": None, "dispositions": {"A001": True}},
                                     {"action_match": None, "dispositions": {"D01": False}},
                                     {"action_match": None, "dispositions": {}}])
        run = run_policy("M2-P", LABELS, self.mapping["knowledge"], [], OPENING,
                         Mock(side_effect=[first, finish, {"actions": [safe]}]), Mock(return_value=OPENING), Mock(),
                         mechanism_revision=REVIEW_GATED_REVISION, recovery_policy=EARLY_RECOVERY, progress_judge=reviewer)
        self.assertEqual(run["stop_reason"], "natural_finish")
        self.assertEqual(run["sop_progress_events"][-1]["actions"]["A001"]["state"], "asked")
        self.assertEqual(payload(reviewer.call_args_list[2].args[0])["review_correction"]["required_disposition_keys"],
                         ["D01"])
        self.assertEqual(run["doctor_diagnostics"][1]["reason"], "progress_disposition_unsupported")

    def test_live_scoring_keeps_coverage_when_patient_output_is_unavailable(self):
        from scripts.interviews.sop_mechanism_v2_ledger import UNAVAILABLE_REPLY, fact_turn_rows
        from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput

        case = case_for(study.PILOT[0])
        frozen = freeze_reference([case], CATALOG, set(LABELS))["cases"][case["case_id"]]
        catalog = build_frozen_field_catalog(SOURCE, PROVENANCE)
        calls = study.Calls(study._setup(Namespace(command="run", doctor_model="test", patient_model="test",
                                                       judge_model="test", model_revision="fixture", llm_base_url=None,
                                                       timeout=1, mechanism_revision=REVIEW_GATED_REVISION)), 1)

        def model(*args, **kwargs):
            messages = args[2]
            if payload(messages).get("phase") == "reply":
                raise InvalidModelOutput("patient_response_shape")
            return self._synthetic_model(*args, **kwargs)

        with (patch.object(study, "local_chat", side_effect=model),
              patch.object(study, "score_capture", return_value=None) as capture,
              patch.object(study, "generate_terminal_record", return_value=({}, []))):
            row = study._build_scene(case, "M0", OPENING, self.mapping, LABELS, calls, frozen["targets"], catalog)
            evaluation = study._evaluate_scene(row, frozen, catalog, study.Calls(calls.setup, 1))
        self.assertEqual(row["dialogue"]["status"], "completed")
        self.assertEqual(row["dialogue"]["turns"][2]["text"], UNAVAILABLE_REPLY)
        self.assertEqual(evaluation["patient"]["code_counts"]["response_unavailable"], 1)
        self.assertTrue(evaluation["coverage"]["cqcr"] > 0)
        self.assertEqual(sum(call["role"] == "coverage_judge" for call in evaluation["calls"]), 1)
        self.assertNotIn("T003", {turn["turn_id"] for turn in evaluation["observed"]})
        self.assertNotIn("T003", {turn["turn_id"] for turn in capture.call_args.args[1]["turns"]})
        ledger = list(fact_turn_rows({**row, "evaluation": evaluation, "targets": frozen["targets"]}, {"arm": "M0"}))
        missing = next(item for item in ledger if item["turn_id"] == "T003")
        self.assertEqual(missing["patient_answer_status"], "response_unavailable")
        self.assertIsNone(missing["patient_answer"])

    def test_advisory_progress_errors_never_block_legal_question_or_finish(self):
        malformed = {"action": "ask", "text": "疼吗？", "action_id": ["invalid"], "dispositions": {}}
        review_failure = {**malformed, "text": "现在疼吗？", "action_id": "A001",
                          "dispositions": [{"action_id": "A001", "state": "handled", "reason": "answered",
                                            "turn_ids": ["T001"]}]}
        finish = {"action": "finish", "text": "谢谢。", "finish_reason": "interview_complete",
                  "dispositions": [{"action_id": "A001", "state": "handled", "reason": "answered",
                                    "turn_ids": ["T003"]}]}
        actor = Mock(return_value=OPENING)

        def reject_metadata(messages):
            self.assertEqual(actor.call_count, 2)
            self.assertNotIn("T005", {row["turn_id"] for row in payload(messages)["dialogue"]})
            return {"action_match": False, "dispositions": {}}

        guard = Mock(side_effect=AssertionError("repeat guard should be offline"))
        result = run_policy("M2-P", LABELS, self.mapping["knowledge"], [], OPENING,
                            Mock(side_effect=[malformed, review_failure, finish]), actor, guard,
                            mechanism_revision=MECHANISM_REVISION, progress_judge=reject_metadata)
        self.assertEqual(result["stop_reason"], "natural_finish")
        self.assertEqual([row["text"] for row in result["turns"] if row["role"] == "doctor"],
                         ["疼吗？", "现在疼吗？", "谢谢。"])
        self.assertTrue(all(event["update_diagnostics"] for event in result["sop_progress_events"]))
        self.assertEqual(result["sop_progress_events"][-1]["actions"]["A001"]["state"], "unvisited")
        self.assertIsNone(result["sop_progress_events"][-1]["finish_reason"])
        guard.assert_not_called()

    def test_advisory_progress_preserves_valid_update_alongside_invalid_update(self):
        invalid = {"action_id": "A002", "state": "handled", "reason": "answered", "turn_ids": ["T001"]}
        handled = {"action_id": "A001", "state": "handled", "reason": "answered", "turn_ids": ["T003"]}
        ask = {"action": "ask", "text": "疼吗？", "action_id": "A001", "dispositions": []}
        finish = {"action": "finish", "text": "谢谢。", "finish_reason": "interview_complete",
                  "dispositions": [invalid, handled]}
        judge = Mock(side_effect=[{"action_match": True, "dispositions": {}},
                                 {"action_match": None, "dispositions": {"D01": True}}])
        result = run_policy("M2-P", LABELS, self.mapping["knowledge"], [], OPENING, Mock(side_effect=[ask, finish]),
                            Mock(return_value=OPENING), None, mechanism_revision=MECHANISM_REVISION, progress_judge=judge)
        last = result["sop_progress_events"][-1]
        self.assertEqual(last["dispositions"], [handled])
        self.assertEqual(last["actions"]["A001"]["state"], "handled")
        self.assertEqual(last["actions"]["A002"]["state"], "unvisited")
        self.assertEqual(last["finish_reason"], "interview_complete")
        self.assertEqual(last["update_diagnostics"][0]["index"], 0)

    def test_audited_repeat_never_adds_coverage_from_a_new_match(self):
        turns = [doctor("T002", "疼吗？"), patient("T003", "说不清。"), doctor("T004", "疼吗？")]
        def score(messages):
            return judge_answer(payload(messages), {
                "T002": [("E001", "presence", "matched")],
                "T004": [("E001", "presence", "matched"), ("E001", "intensity", "matched")],
            })
        result = score_questions(turns, self.targets, score, use_prior_context=True, repeat_turn_ids={"T004"})
        self.assertEqual(result["cqcr"], 1 / 3)
        self.assertEqual(result["questions"][-1]["new_coverage_points"], 0)
        self.assertEqual(result["components"]["E001"]["presence"], ["T002"])
        self.assertEqual(len(result["questions"][-1]["matches"]), 2)

    def test_behavior_and_patient_review_keep_valid_items_after_local_failures(self):
        dialogue = {"status": "completed", "stop_reason": "natural_finish", "turns": [
            {**patient("T001", PRIVATE_VALUE), "action": "opening",
             "disclosures": [{"fact_id": "private_fact", "quote": PRIVATE_VALUE}]},
            doctor("T002", "这里疼吗？"), patient("T003", "不确定。"),
        ]}
        coverage = score_questions(dialogue["turns"], self.targets,
                                   Mock(return_value={"matches": [{"component": "A001", "clause": "Q1", "scope": "matched"}]}))

        def assess(messages):
            system, data = messages[0]["content"], payload(messages)
            if system == REVIEW["questions"]:
                return {"rows": [{"id": "T002", "grade": "useful"}]}
            if system == REVIEW["termination"]:
                return {"rows": [{"id": "end", "grade": "appropriate"}]}
            if system == REVIEW["patient"]:
                return {"rows": [{"id": "T003", "codes": ["uncertain"], "quote": None}]}
            return {"rows": [{"id": key, "grade": "nonsense"} for key in data["items_to_review"]]}

        behavior = audit_behavior_attributes(dialogue, coverage, self.targets, assess)
        self.assertEqual(behavior["status"], "partial_candidate")
        self.assertEqual(behavior["measures"]["useful_question_rate"], 1)
        self.assertEqual(behavior["measures"]["appropriate_termination"], 1)
        self.assertEqual(behavior["effective_denominators"]["attributes"], 1)
        self.assertEqual(behavior["handling_bounds"], [1 / 3, 1.0])
        patient_review = audit_disclosure(dialogue, self.case["facts"], assess)
        self.assertEqual(patient_review["validated_turns"], 1)
        self.assertEqual(patient_review["disclosure_rule_violations"], {"T001": ["premature"]})

    def test_followup_opportunity_survives_failed_coverage_link_and_no_question(self):
        dialogue = {"status": "completed", "stop_reason": "natural_finish", "turns": [
            patient("T001", "您好。"), doctor("T002", "疼吗？"), patient("T003", "有点疼。"),
            doctor("T004", "什么时候疼？"), patient("T005", "晚上。"),
        ]}
        coverage = score_questions(dialogue["turns"], self.targets,
                                   Mock(side_effect=[{"matches": [{"component": "A001", "clause": "Q1", "scope": "matched"}]},
                                                     {"matches": []}]))

        def assess(messages):
            system, data = messages[0]["content"], payload(messages)
            rows = []
            for key in data["items_to_review"]:
                if system == REVIEW["followups"]:
                    needed = key in {"E001/trigger", "E001/intensity"}
                    rows.append({"id": key, "grade": "needed" if needed else "none",
                                 "patient_turn_id": ("T003" if key.endswith("trigger") else "T005") if needed else None})
                elif system == REVIEW["fulfillment"]:
                    rows.append({"id": key, "grade": "fulfilled", "doctor_turn_id": "T004"})
                elif system == REVIEW["handling"]:
                    rows.append({"id": key, "grade": "unhandled", "doctor_turn_id": None, "source_id": None,
                                 "spontaneous_turn_ids": [], "chart_ids": []})
                else:
                    rows.append({"id": key, "grade": "useful" if system == REVIEW["questions"]
                                 else "insufficient" if system == REVIEW["sufficiency"] else "appropriate"})
            return {"rows": rows}

        outcome = audit_behavior_attributes(dialogue, coverage, self.targets, assess)
        counts = outcome["followup_counts"]
        self.assertEqual((counts["opportunities"], counts["unfulfilled"], counts["pending"]), (2, 1, 1))
        self.assertIsNone(outcome["measures"]["necessary_followup_recall"])
        self.assertEqual(counts["recall_bounds_established"], [0, .5])
        self.assertEqual(outcome["attributes"]["E001/trigger"]["followup"]["fulfillment"]["grade"], "uncertain")
        self.assertEqual(outcome["tasks"]["fulfillment"]["errors"]["E001/trigger"][-1], "followup_question_not_linked")

    def test_score_audit_separates_scope_change_and_weighted_loss(self):
        dialogue = {"turns": [doctor("T002", "这里疼吗？"), patient("T003", "不清楚。")]}
        old = score_questions(dialogue["turns"], self.targets,
                              Mock(return_value={"matches": [{"component": "A001", "clause": "Q1", "scope": "matched"}]}))
        new = score_questions(dialogue["turns"], self.targets,
                              Mock(return_value={"matches": [{"component": "A001", "clause": "Q1", "scope": "wrong_subject"}]}),
                              use_prior_context=True)
        diff = compare_coverage(dialogue, self.targets, old, new)
        self.assertEqual(diff["change_counts"], {"matched_lost": 1, "scope_rating_changed": 1})
        self.assertAlmostEqual(diff["attributes"][0]["difference_points"], -100 / 3)

    def test_reference_does_not_collapse_other_wounds_or_pass_answers_into_targets(self):
        overrides = {self.case["case_id"]: [
            {"evaluation_id": FIELD, "scope": scope, "period": period, "subject_label": label,
             "component_ids": ["presence"]}
            for scope, period, label in (("current", "current", "左侧伤口"), ("other_wound", "past", "右侧伤口"))
        ]}
        frozen = freeze_reference([self.case], CATALOG, set(LABELS), overrides=overrides)
        targets = frozen["cases"][self.case["case_id"]]["targets"]
        self.assertNotIn(PRIVATE_VALUE, json.dumps(frozen, ensure_ascii=False))
        self.assertEqual([item["period"] for item in targets], ["current", "past"])
        result = score_questions([doctor("T002", "以前右侧伤口疼过吗？")], targets, Mock(
            side_effect=lambda messages: judge_answer(payload(messages), {"T002": [("E002", "presence", "matched")]}),
        ))
        self.assertEqual(result["cqcr"], .5)

    def test_repeat_constraint_and_arm_specific_payloads(self):
        asks = [{"action": "ask", "text": text} for text in ("会疼吗？", "是不是会疼？", "现在具体多疼？",
                                                           "疼痛程度能确认吗？", "同一处到底多疼？")]
        guard = Mock(side_effect=[
            {"relation": "repeat", "related_turn_ids": ["T002"], "reason": "same_intent"},
            {"relation": "clarify", "related_turn_ids": ["T002"], "reason": "missing_detail"},
            {"relation": "clarify", "related_turn_ids": ["T002"], "reason": "missing_detail"},
            {"relation": "repeat", "related_turn_ids": ["T004"], "reason": "same_intent"},
        ])
        chat = Mock(side_effect=asks)
        reply = Mock(return_value={"text": "不确定。", "disclosures": []})
        outcome = run_policy("M0", LABELS, self.mapping["knowledge"], [], OPENING, chat, reply, guard, corrections=1)
        self.assertEqual(outcome["stop_reason"], "loop_guard")
        self.assertEqual(outcome["status"], "failed")
        self.assertEqual(reply.call_count, 2)
        diagnostics = outcome["doctor_diagnostics"]
        self.assertEqual([item["status"] for item in diagnostics], ["accepted", "rejected", "accepted", "rejected", "rejected"])
        self.assertTrue(all(not {"fields", "sop", "sop_progress"} & payload(call.args[0]).keys()
                            for call in chat.call_args_list))
        ending = {"action": "finish", "text": "谢谢。"}
        for arm, mode_fields in (("M1", {"fields"}), ("M2-R", {"fields", "sop"}),
                                 ("M2-P", {"fields", "sop", "sop_progress"})):
            candidate = {"action": "ask", "text": "您刚才说的是这处伤口吗？"}
            if arm == "M2-P":
                candidate |= {"node_id": "pain", "defer_node_ids": []}
            finish = {**ending, "node_id": None, "defer_node_ids": ["pain"]} if arm == "M2-P" else ending
            instance = Mock(side_effect=[candidate, finish])
            run = run_policy(arm, LABELS, self.mapping["knowledge"], [], OPENING, instance, reply, Mock())
            info = payload(instance.call_args.args[0])
            self.assertEqual(mode_fields, info.keys() - {"dialogue", "remaining_questions"})
            self.assertNotIn("clinical_state", info)
            if arm == "M2-P":
                self.assertEqual(info["sop_progress"]["visited_node_ids"], ["pain"])
                self.assertEqual(run["sop_progress_events"][-1]["deferred_node_ids"], ["pain"])

    def test_same_wording_needs_visible_scope_switch_to_ask_again(self):
        from scripts.interviews.sop_mechanism_v2_policy import RepeatGuard

        turns = [doctor("T002", "这里疼吗？"), patient("T003", "现在我说的是右脚另一处伤口。")]
        new = {"relation": "new", "reason": "distinct", "related_turn_ids": []}
        unsupported = RepeatGuard(Mock(return_value=new))
        self.assertEqual(unsupported.evaluate("这里疼吗？", turns)["reason"], "exact_match")
        grounded = RepeatGuard(Mock(return_value={**new, "scope_evidence": {
            "turn_id": "T003", "quote": "右脚另一处伤口",
        }}))
        self.assertEqual(grounded.evaluate("这里疼吗？", turns)["relation"], "new")

    def test_bounded_alternate_recovery_sends_only_the_valid_doctor_choice(self):
        same = {"action": "ask", "text": "疼吗？"}
        different = {"action": "ask", "text": "什么时候第一次发现的？"}
        finish = {"action": "finish", "text": "谢谢。"}
        repeated = {"relation": "repeat", "related_turn_ids": ["T002"], "reason": "same_intent"}
        fresh = {"relation": "new", "related_turn_ids": [], "reason": "distinct"}
        chat = Mock(side_effect=[same, same, same, {"actions": [same, different]}, finish])
        actor = Mock(return_value={"text": "说不准。", "disclosures": []})
        run = run_policy("M0", LABELS, self.mapping["knowledge"], [], OPENING, chat, actor,
                         Mock(side_effect=[repeated, repeated, fresh]), corrections=1,
                         recovery_policy=ALTERNATE_RECOVERY)
        self.assertEqual((run["status"], run["stop_reason"], run["doctor_questions"]),
                         ("completed", "natural_finish", 2))
        self.assertEqual(actor.call_count, 2)
        self.assertEqual([turn["text"] for turn in run["turns"] if turn["action"] == "ask"],
                         [same["text"], different["text"]])
        request = payload(chat.call_args_list[3].args[0])
        self.assertTrue(request["blocked_questions"])
        self.assertFalse({"fields", "sop", "sop_progress", "targets"} & request.keys())
        [recorded] = run["recovery_events"]
        self.assertEqual(recorded["candidates"][0]["reason"], "previously_blocked_candidate")
        self.assertEqual(recorded["candidates"][1]["status"], "accepted")

    def test_early_recovery_ranks_alternatives_before_further_doctor_correction(self):
        same = {"action": "ask", "text": "疼吗？"}
        different = {"action": "ask", "text": "什么时候第一次发现的？"}
        finish = {"action": "finish", "text": "谢谢。"}
        repeated = {"relation": "repeat", "related_turn_ids": ["T002"], "reason": "same_intent"}
        fresh = {"relation": "new", "related_turn_ids": [], "reason": "distinct"}
        chat = Mock(side_effect=[same, same, {"actions": [different]}, finish])
        run = run_policy("M0", LABELS, self.mapping["knowledge"], [], OPENING, chat,
                         Mock(return_value=OPENING), Mock(side_effect=[repeated, fresh]), corrections=3,
                         mechanism_revision=REVIEW_GATED_REVISION, recovery_policy=EARLY_RECOVERY)
        self.assertEqual(chat.call_count, 4)
        self.assertEqual(run["recovery_events"][0]["trigger_attempt"], 0)
        self.assertEqual(run["stop_reason"], "natural_finish")

    def test_frozen_progress_probe_reuses_original_history_and_rejects_bad_nodes(self):
        same = {"action": "ask", "text": "疼吗？", "node_id": "pain", "defer_node_ids": []}
        reason = {"relation": "repeat", "related_turn_ids": ["T002"], "reason": "same_intent"}
        run = run_policy("M2-P", LABELS, self.mapping["knowledge"], [], OPENING, Mock(return_value=same),
                         Mock(return_value={"text": "说不准。", "disclosures": []}),
                         Mock(return_value=reason), corrections=1)
        checkpoint = {"arm": "M2-P", "dialogue": run}
        row = {"case_id": self.case["case_id"], "arm": "M2-P", "stop_reason": "loop_guard", "repeat": 1}
        args = Namespace(model_revision="test", llm_base_url=None, doctor_model="test", patient_model="test",
                         judge_model="test", timeout=5)
        plan = {"setup": study._setup(args), "scenes": [{"case_id": row["case_id"], "repeat": 1, "seed": 1}]}

        def model(url, model, messages, timeout, tokens, *, usage_observer, seed):
            if messages[0]["content"] == SEMANTIC_GATE:
                return {"relation": "new", "related_turn_ids": [], "reason": "distinct"}
            request = payload(messages)
            self.assertEqual(request["sop_progress"]["visited_node_ids"], ["pain"])
            return {"actions": [{**same, "node_id": "unmapped"}, {**same, "text": "还有什么要补充吗？", "node_id": "closing"}]}

        with patch.object(study, "local_chat", side_effect=model) as model_calls:
            early, result = repeat_probe.run_probe(plan, [(row, checkpoint, "fixture")], self.mapping, LABELS, [], [],
                                                   timing="paired")
        self.assertEqual(early["saved_prior_doctor_attempts"], 1)
        self.assertEqual(result["saved_prior_doctor_attempts"], 2)
        self.assertEqual(model_calls.call_count, 4)
        self.assertEqual([item["role"] for item in result["calls"]], ["doctor", "repeat_guard"])
        self.assertEqual(payload(model_calls.call_args_list[0].args[2])["sop_progress"]["visited_node_ids"], ["pain"])
        self.assertEqual(run["doctor_questions"], 1)
        self.assertEqual(result["candidate_action"], "ask")
        self.assertEqual(result["trace"]["candidates"][0]["reason"], "invalid_sop_node")

    def test_observed_facts_preserve_both_claims_and_only_use_visible_sources(self):
        ledger_catalog = build_frozen_field_catalog(SOURCE, PROVENANCE)
        dialogue = {"turns": [patient("T001", "疼。"), doctor("T002", "再核对一下疼痛？"), patient("T003", "不疼。")]}

        def extract(messages):
            data = payload(messages)
            [row] = data["patient_turns"]
            ident, phrase = row["turn_id"], row["text"]
            self.assertNotIn(PRIVATE_VALUE, messages[1]["content"])
            return {"facts": [{
                "concept_id": FIELD, "subfield_id": None, "subject_type": "wound", "subject_id": "wound_current",
                "assertion": "present" if ident == "T001" else "absent", "temporal_status": "current",
                "event_time": None, "value": "疼痛" if ident == "T001" else None,
                "evidence_refs": [{"source_type": "patient_turn", "source_id": ident, "quote": phrase}],
            }]}

        events = replay_observed(dialogue, ledger_catalog, extract)
        self.assertEqual(len(events[0]["snapshot"]["facts"]), 1)
        fact_a, fact_b = events[2]["snapshot"]["facts"]
        self.assertEqual(fact_a["conflict_fact_ids"], [fact_b["fact_id"]])
        self.assertEqual(fact_b["evidence_refs"][0]["source_id"], "T003")
        self.assertIsNone(fact_a["superseded_by"])

    def _synthetic_model(self, url, model, messages, timeout, max_tokens, *, usage_observer, seed):
        system, data = messages[0]["content"], payload(messages)
        usage_observer({"total_tokens": 10})
        if system == PATIENT_SYSTEM:
            self.assertFalse({"arm", "sop", "sop_progress", "targets", "field_definitions"} & data.keys())
            return OPENING if data["phase"] == "opening" else {"text": "说不准。", "disclosures": []}
        if system in {prompt_for(arm, controlled) for arm in study.PROMPT_ARMS for controlled in (True, False)}:
            self.assertNotIn(PRIVATE_VALUE, messages[1]["content"])
            already_asked = any(item["role"] == "doctor" for item in data["dialogue"])
            response = {"action": "finish", "text": "谢谢。"} if already_asked else {"action": "ask", "text": "疼吗？"}
            if "sop_progress" in data:
                if "actions" in data["sop_progress"]:
                    response |= {"action_id": None if already_asked else "A001",
                                 "finish_reason": "no_useful_action" if already_asked else None, "dispositions": []}
                else:
                    response |= {"node_id": None if already_asked else "pain", "defer_node_ids": []}
            return response
        if system in (QUESTION_JUDGE, CONTEXT_QUESTION_JUDGE):
            self.assertNotIn("reference_facts", data)
            self.assertTrue(all(row["turn_id"] < data["question"]["turn_id"]
                                for row in data.get("earlier_patient_context", [])))
            return judge_answer(data, {"T002": [("E001", "presence", "matched")]})
        if system == PROGRESS_REVIEW:
            self.assertNotIn(PRIVATE_VALUE, messages[1]["content"])
            return {"action_match": True if data["proposed_action"] == "ask" else None,
                    "dispositions": dict.fromkeys(data["disposition_refs"], True)}
        if system in REVIEW.values():
            rows = []
            for key in data["items_to_review"]:
                if system == REVIEW["questions"]:
                    rows.append({"id": key, "grade": "useful"})
                elif system == REVIEW["termination"]:
                    rows.append({"id": key, "grade": "appropriate"})
                elif system == REVIEW["sufficiency"]:
                    rows.append({"id": key, "grade": "insufficient"})
                elif system == REVIEW["patient"]:
                    rows.append({"id": key, "codes": ["ok"], "quote": None})
                elif system == REVIEW["handling"]:
                    rows.append({"id": key, "grade": "unhandled", "doctor_turn_id": None, "source_id": None,
                                 "spontaneous_turn_ids": [], "chart_ids": []})
                else:
                    rows.append({"id": key, "grade": "none", "patient_turn_id": None, "doctor_turn_id": None})
            return {"rows": rows}
        if system == BEHAVIOR_JUDGE:
            return {"questions": [{"turn_id": row["turn_id"], "grade": "useful"} for row in data["dialogue"]
                                  if row["action"] == "ask"], "followups": [], "termination": "appropriate",
                    "handling": [{"target_id": "E001", "status": "untreated", "doctor_turn_id": None,
                                  "source_id": None, "source_quote": None, "spontaneous_turn_ids": [], "chart_ids": []}]}
        if system == PATIENT_JUDGE:
            return {"patients": [{"turn_id": row["turn_id"], "codes": ["ok"], "quote": None}
                                 for row in data["dialogue"] if row["role"] == "patient"]}
        if "抽取为待审核原子事实" in system:
            return {"facts": []}
        if "只输出 {\"observations\"" in system:
            self.assertNotIn(PRIVATE_VALUE, messages[1]["content"])
            return {"observations": []}
        self.fail("unexpected synthetic model phase")

    def test_complete_six_arm_pilot_and_no_model_calls_on_resume(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "data/processed/interviews/sop_evaluation"
            frozen = base / "frozen.json"
            cases = [case_for(case_id) for case_id in study.PILOT]
            write_json(frozen, freeze_reference(cases, CATALOG, set(LABELS)) | PROVENANCE | CASE_SOURCE)
            args = Namespace(project_root=root, command="run", phase="pilot", out=base / "pilot",
                             model_revision="test", llm_base_url=None, doctor_model="test", patient_model="test",
                             judge_model="test", timeout=5, targets=frozen, case_packet=None, original_run_dir=None, resume=False)
            with (patch.object(study, "select_cases", return_value=(cases, CASE_SOURCE)),
                  patch.object(study, "local_chat", side_effect=self._synthetic_model) as model,
                  patch.object(study, "score_capture", return_value={"capture_rate": 0, "correct_capture": 0}),
                  patch.object(study, "generate_terminal_record", return_value=({"entries": []}, [])),
                  patch.object(study, "score_record", return_value={"record_rate": 0, "correct_record": 0})):
                report = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                _, _, saved = repeat_probe.load_pilot(args.out)
                self.assertEqual(repeat_probe.diagnose(saved)["failed"], 0)
                self.assertEqual(set(report["arms"]), set(ARMS))
                self.assertEqual(len(report["runs"]), 24)
                self.assertTrue(all(row["cqcr"] == 1 / 3 and row["capture_rate"] == 0 for row in report["runs"]))
                self.assertEqual(study._check_pilot(args.out / "report.json", report["plan"]),
                                 study.digest_file(args.out / "report.json"))
                self.assertEqual(sum(len(scene["calls"]) for scene in json.loads(
                    (args.out / "evaluation_manifest.json").read_text())["shared_openings"]), 4)
                self.assertTrue(all(row["state_extraction_calls"] == 0 for row in report["runs"] if row["arm"] != "M3"))
                jobs = model.call_count
                args.resume = True
                self.assertEqual(study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS), report)
                self.assertEqual(model.call_count, jobs)
                args.model_revision = "changed"
                with self.assertRaisesRegex(ValueError, "续跑须使用相同"):
                    study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                args.model_revision = "test"
                args.reuse_openings = args.out
                args.out = base / "controlled"
                args.resume = False
                args.mechanism_revision = REVIEW_GATED_REVISION
                args.repeat_recovery = EARLY_RECOVERY
                controlled = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                self.assertEqual(len(controlled["runs"]), 24)
                self.assertTrue(all(row["behavior_status"] == "automatic_candidate" for row in controlled["runs"]))
                openings = json.loads((args.out / "evaluation_manifest.json").read_text())["shared_openings"]
                self.assertTrue(all(row["source_opening_sha256"] and not row["calls"] for row in openings))
                old_dir = args.reuse_openings
                args.command, args.source, args.out = "replay", old_dir, base / "frozen-review"
                result = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                self.assertEqual(len(result["runs"]), 24)
                self.assertTrue(all(row["behavior_status"] == "automatic_candidate" for row in result["runs"]))
                compared = audit_saved_scores(old_dir, old_dir, args.out, "demo_002_e001", "M1")
                self.assertEqual(len(compared["followup_diagnostics"]), 24)
                self.assertEqual(compared["focus"]["previous_cqcr"], compared["focus"]["current_cqcr"])

    def test_autonomous_pilot_all_six_arms_budget_and_evaluation(self):
        from scripts.interviews.sop_mechanism_v2_coverage import KEY_QUESTION_SCHEMA, REPEAT_AUDITED_PROTOCOL

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "data/processed/interviews/sop_evaluation"
            frozen, keys = base / "frozen.json", base / "keys.json"
            cases = [case_for(case_id) for case_id in study.PILOT]
            write_json(frozen, freeze_reference(cases, CATALOG, set(LABELS)) | PROVENANCE | CASE_SOURCE)
            write_json(keys, {"schema": KEY_QUESTION_SCHEMA, "targets_sha256": study.digest_file(frozen),
                              "cases": {case["case_id"]: {"E001": ["presence", "trigger"]} for case in cases}})
            args = Namespace(project_root=root, command="run", phase="pilot", out=base / "autonomous",
                             mechanism_revision=MECHANISM_REVISION, key_questions=keys, model_revision="fixture",
                             llm_base_url=None, doctor_model="test", patient_model="test", judge_model="test",
                             timeout=5, targets=frozen, case_packet=None, original_run_dir=None, resume=False)
            systems = {prompt_for(arm, arm == "M2-P", advisory=True): arm for arm in study.PROMPT_ARMS}

            def model(url, name, messages, timeout, max_tokens, *, usage_observer, seed):
                system, data = messages[0]["content"], payload(messages)
                if system in systems:
                    arm = systems[system]
                    self.assertEqual("fields" in data, arm != "M0")
                    self.assertEqual("sop" in data, arm in ("M2-R", "M2-P"))
                    self.assertEqual("sop_progress" in data, arm == "M2-P")
                    self.assertFalse({"targets", "prior_turn_id", "reference_facts", "key_questions"} & data.keys())
                    self.assertNotIn(PRIVATE_VALUE, messages[1]["content"])
                    usage_observer({"total_tokens": 10})
                    if arm == "M2-P":
                        return {"action": "ask", "text": "疼吗？", "action_id": "A999", "dispositions": {}}
                    return {"action": "ask", "text": "疼吗？"}
                if system == REVIEW["questions"]:
                    asked = {row["turn_id"]: row["text"] for row in data["dialogue"] if row["action"] == "ask"}
                    first = next(iter(asked))
                    return {"rows": [
                        {"id": key, "grade": "semantic_repeat", "prior_turn_id": first}
                        if key != first and asked[key] == asked[first] else {"id": key, "grade": "useful"}
                        for key in data["items_to_review"]
                    ]}
                return self._synthetic_model(url, name, messages, timeout, max_tokens, usage_observer=usage_observer, seed=seed)

            with (patch.object(study, "select_cases", return_value=(cases, CASE_SOURCE)),
                  patch.object(study, "local_chat", side_effect=model),
                  patch.object(study, "score_capture", return_value={"capture_rate": 0, "correct_capture": 0}),
                  patch.object(study, "generate_terminal_record", return_value=({"entries": []}, [])),
                  patch.object(study, "score_record", return_value={"record_rate": 0, "correct_record": 0})):
                report = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
            self.assertEqual(len(report["runs"]), 24)
            self.assertTrue(all(row["cqcr"] == 1 / 3 and row["key_question_coverage"] == 0.5 for row in report["runs"]))
            self.assertEqual(report["plan"]["setup"]["max_questions"], 32)
            self.assertEqual(report["plan"]["coverage_protocol"], REPEAT_AUDITED_PROTOCOL)
            self.assertTrue(all(row["repeat_guard_calls"] == 0 and row["status"] == "completed" for row in report["runs"]))
            for row in report["runs"]:
                prompt_arm = row["arm"] in study.PROMPT_ARMS
                self.assertEqual(row["completion_class"], "budget_exhaustion" if prompt_arm
                                 else "deterministic_schedule_finished")
                self.assertLessEqual(row["questions"], 32)
                if prompt_arm:
                    self.assertEqual(row["questions"], 32)
                    self.assertEqual(row["semantic_repeat_rate"], 31 / 32)
            lines = (args.out / "report.md").read_text().splitlines()
            header_index = next(index for index, line in enumerate(lines) if "CQCR 及有分场次" in line)
            self.assertTrue(all(line.count("|") == lines[header_index].count("|")
                                for line in lines[header_index + 1:header_index + 8]))
            self.assertIn("字面重复率", lines[header_index])
            self.assertTrue((args.out / "coverage_curve.csv").is_file())
            self.assertTrue((args.out / "fact_question_turn_ledger.jsonl").is_file())
            args.max_questions = 40
            self.assertEqual(study._setup(args)["max_questions"], 40)
            args.max_questions = 0
            with self.assertRaisesRegex(ValueError, "提问预算"):
                study._setup(args)

    def test_integrated_pilot_verified_admission_runs_all_arms_and_resumes(self):
        from scripts.interviews import sop_mechanism_v2_integrated as integrated
        from scripts.interviews import sop_mechanism_intent_study as intent_study
        from scripts.interviews.sop_core_study import _digest
        from scripts.interviews.sop_mechanism_v2_coverage import ATTRIBUTE_UNION_PROTOCOL, SINGLE_ATTRIBUTE_REVIEW
        from scripts.interviews.sop_mechanism_v2_policy import INTENT_REVISION, INTEGRATED_REVISION

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "data/processed/interviews/sop_evaluation"
            baseline, parent, study_dir, doctor, attribute = [base / name for name in
                ("baseline", "v26", "intent", "protocol-regression", "attribute-regression")]
            target_file = parent / "case_evaluation_targets.json"
            cases = [case_for(case_id) for case_id in study.PILOT]
            remaining = [case_for(f"demo_{n:03d}_e001") for n in (1, 3, 5, 6, 8, 9, 12)]
            all_cases = [*cases, *remaining]
            source_links = {case["case_id"]: {"with_sop": "fixture"} for case in all_cases}
            pilot_source = {**CASE_SOURCE, "source_checkpoint_sha256": {case["case_id"]: source_links[case["case_id"]]
                                                                        for case in cases}}
            full_case_source = {**CASE_SOURCE, "source_checkpoint_sha256": source_links}
            frozen = freeze_reference(all_cases, CATALOG, set(LABELS)) | PROVENANCE | CASE_SOURCE
            write_json(target_file, frozen)
            target_sha = study.digest_file(target_file)
            args = Namespace(project_root=root, command="run", phase="pilot", out=base / "integrated",
                             mechanism_revision=INTEGRATED_REVISION, model_revision="fixture", llm_base_url="http://127.0.0.1:8001/v1",
                             doctor_model="doctor", patient_model="patient", judge_model="judge", timeout=5, targets=target_file,
                             case_packet=None, original_run_dir=None, resume=False, reuse_openings=baseline, intent_study=study_dir,
                             protocol_source=parent, protocol_regression=doctor, attribute_regression=attribute)
            setup = study._setup(args)
            scenes = [{"case": i, "case_id": case["case_id"], "repeat": 1, "group": case["case_id"],
                       "order": study._order(setup["seed"], i, 1, ARMS),
                       "seed": random.Random(f"{setup['seed']}:{case['case_id']}:1").randrange(2**31)}
                      for i, case in enumerate(cases, 1)]
            source_setup = {**setup, "mechanism_revision": INTENT_REVISION}
            baseline_plan = {"schema": study.SCHEMA, "scenes": scenes, "setup": source_setup, "targets_sha256": target_sha}
            write_json(baseline / "experiment_plan.json", baseline_plan)
            write_json(baseline / "report.json", {"fixture": "development"})
            baseline_sha = study.digest_file(baseline / "experiment_plan.json")
            opening_hashes = {}
            for i, scene in enumerate(scenes, 1):
                _, digest = study._checkpoint(
                    baseline / "openings" / f"{i:04d}-01.json",
                    {"plan_sha256": baseline_sha, "case_id": scene["case_id"], "seed": scene["seed"]},
                    lambda: {"opening": {**OPENING, "text": scene["case_id"]}, "calls": []},
                )
                opening_hashes[f"{scene['case_id']}:1"] = digest
            runs = [
                {"case_id": case_id, "prefix": prefix, "repeat": repeat, "condition": condition, "actual_questions": 2,
                 "target_count": 1, "curve": [{"cqcr": point, "bounds": [point, point]} for point in
                                              (0, 0, 0.5 if condition == "intent" else 0)],
                 "status": "completed", "stop_reason": "short_replay_budget"}
                for case_id in intent_study.CASES for prefix in intent_study.PREFIXES
                for repeat in intent_study.REPEATS for condition in intent_study.CONDITIONS]
            pairing = intent_study.paired_results(runs)
            write_json(study_dir / "intent-study.json", {
                "schema": intent_study.SCHEMA, "mechanism": INTENT_REVISION,
                "doctor_blocks": {"primary": {"runs": runs, "pairing": pairing}}, "targets_sha256": target_sha,
                "source_sop_sha256": PROVENANCE["source_sop_sha256"],
                "shared_knowledge_sha256": PROVENANCE["m2_m3_shared_knowledge_sha256"],
                "pilot_report_sha256": study.digest_file(baseline / "report.json"), "setup": source_setup,
                "policy_code_sha256": integrated.INTENT_POLICY_SHA, "study_code_sha256": integrated.INTENT_STUDY_SHA,
            })
            parent_plan = {**baseline_plan, "phase": "pilot", "arms": list(ARMS), "coverage_protocol": ATTRIBUTE_UNION_PROTOCOL,
                           "cases_source": {**pilot_source, "source_opening_sha256_by_case": opening_hashes},
                           "provenance": {**PROVENANCE, "git_commit": integrated.INTENT_COMMIT, "working_tree_dirty": False,
                                          "code_sha256": {"sop_mechanism_v2_policy.py": integrated.INTENT_POLICY_SHA}},
                           "validated_intent_study": {"intent_study_sha256": study.digest_file(study_dir / "intent-study.json"),
                                                      "qualifying_cases": pairing["qualifying_cases"]}}
            write_json(parent / "experiment_plan.json", parent_plan)
            parent_sha = study.digest_file(parent / "experiment_plan.json")
            proofs = {}
            for attribute_only, path in ((False, doctor), (True, attribute)):
                commit, script_sha, file, code_sha = integrated.PROOFS[attribute_only]
                proof = {"schema": integrated.REGRESSION_SCHEMA, "source_plan_sha256": parent_sha, "targets_sha256": target_sha,
                         "regression_code_sha256": script_sha, "code": {"git_commit": commit, "working_tree_dirty": False,
                                                                      "code_sha256": {file: code_sha}}}
                if attribute_only:
                    proof["attribute_recheck_only"] = True
                proofs[path] = proof
                write_json(path / "regression-plan.json", proof)
            doctor_summaries = []
            for index, case in enumerate(cases, 1):
                case_id = case["case_id"]
                if case_id not in integrated.DOCTOR_CASES:
                    continue
                key = f"{index:04d}-01-M2-R"
                visible_open = {"turn_id": "T001", "role": "patient", "action": "opening", "text": case_id, "disclosures": []}
                action = {"action": "ask", "text": "疼吗？", "intent": "疼", "metadata": "fixture"}
                request_path = parent / f"request-fixture-{index}.json"
                write_json(request_path, {"fixture": True})
                request = request_path.read_text()
                trace = {"request_body": request, "wire": {"request_sha256": study.digest_file(request_path)}, "parsed_output": action}
                original = {"case_id": case_id, "arm": "M2-R", "reference_facts": case["facts"],
                            "dialogue": {"turns": [visible_open], "stop_reason": "doctor_output_unavailable", "doctor_questions": 0,
                                         "doctor_diagnostics": [{"questions_sent": 0, "reason": "doctor_response_shape",
                                                                 "model_output": action, "attempt": attempt} for attempt in (0, 1)]},
                            "runtime_metrics": {"model_calls_detail": [{"role": "doctor", "private_transport": trace}] * 2}}
                _, source_sha = study._checkpoint(parent / "review" / f"{key}.json",
                                                  {"scene_key": key, "plan_sha256": parent_sha}, lambda: original)
                summary = {"case_id": case_id, "passed": True, "checks": dict.fromkeys(integrated.DOCTOR_CHECKS, True)}
                doctor_summaries.append(summary)
                recovered = {"summary": summary, "patient_calls": [{"role": "patient", "status": "returned"}],
                             "dialogue": {"turns": [visible_open, {"role": "doctor", "action": "ask", "text": "疼吗？"},
                                                    {"role": "patient", "action": "reply", "text": "不知道。"}]}}
                study._checkpoint(doctor / "private" / f"{case_id}-M2-R.json",
                                  {**proofs[doctor], "source_review_sha256": source_sha}, lambda: recovered)
            write_json(doctor / "report.json", {**proofs[doctor], "doctor_first_question": doctor_summaries})

            index = study.PILOT.index(integrated.SCORING_CASE) + 1
            key = f"{index:04d}-01-M2-P"
            target = frozen["cases"][integrated.SCORING_CASE]
            _, scene_sha = study._checkpoint(parent / "review" / f"{key}.json", {"scene_key": key, "plan_sha256": parent_sha},
                                              lambda: {"case_id": integrated.SCORING_CASE, "arm": "M2-P",
                                                       "reference_facts": cases[index - 1]["facts"]})
            score = {"coverage": {"attempt_errors_by_turn": {"T018": ["unknown_component"]},
                                  "coverage_bounds": [2 / 3, 1.0], "target_count": 1}}
            _, score_sha = study._checkpoint(parent / "evaluation" / f"{key}.json",
                                              {"source_sha256": scene_sha, "plan_sha256": parent_sha,
                                               "target_sha256": target["target_sha256"]}, lambda: score)
            summary = {"case_id": integrated.SCORING_CASE, "arm": "M2-P", "turn_id": "T018", "review_method": "attribute_bound_v1",
                       "old_bounds": [2 / 3, 1.0], "new_cqcr": 2 / 3}
            study._checkpoint(attribute / "private" / f"{key}-coverage.json",
                              {**proofs[attribute], "source_evaluation_sha256": score_sha},
                              lambda: {"summary": summary, "coverage": {"protocol": ATTRIBUTE_UNION_PROTOCOL, "cqcr": 2 / 3,
                                      "coverage_bounds": [2 / 3, 2 / 3], "target_count": 1,
                                      "scoring_failed_turns": [], "unknown_components": []}})
            write_json(attribute / "report.json", {**proofs[attribute], "coverage_recheck": summary})

            systems = {prompt_for(arm, arm == "M2-P", advisory=True, intent_planning=True): arm for arm in study.PROMPT_ARMS}
            case_by_seed = {random.Random(f"{setup['seed']}:{case['case_id']}:1").randrange(2**31): case["case_id"]
                            for case in all_cases}
            permit_uncertain = True
            observed_new_seeds = set()
            launching_full = False

            def model(url, name, messages, timeout, max_tokens, *, usage_observer, seed, **trace_callbacks):
                system, data = messages[0]["content"], payload(messages)
                if launching_full:
                    observed_new_seeds.add(seed)
                if system in systems:
                    arm = systems[system]
                    self.assertEqual("fields" in data, arm != "M0")
                    self.assertEqual("sop" in data, arm in ("M2-R", "M2-P"))
                    self.assertEqual("sop_progress" in data, arm == "M2-P")
                    self.assertNotIn(PRIVATE_VALUE, messages[1]["content"])
                    self.assertFalse({"targets", "reference_facts"} & data.keys())
                    if not launching_full:
                        self.assertEqual(data["dialogue"][0]["text"], case_by_seed[seed])
                    trace_callbacks["wire_observer"](json.dumps({"messages": messages}).encode())
                    trace_callbacks["request_observer"]({"status": "success"})
                    usage_observer({"total_tokens": 10})
                    limit = 9 if arm == "M2-P" else 32 if arm == "M0" else 1
                    count = len(data["sent_question_intents"])
                    if count >= limit:
                        return {"action": "finish", "text": "谢谢。", "intent": None, "extra": True}
                    return {"action": "ask", "text": "疼吗？" if count != 8 else "疼的时候在做什么？",
                            "intent": "问现在太阳位置", "extra": {"unused": True}}
                if system == CONTEXT_QUESTION_JUDGE:
                    current = data["question"]
                    if current["turn_id"] == "T018" or current["turn_id"] == "T002":
                        return {"matches": [{"component": "A999", "clause": "Q1", "scope": "matched"}]}
                    return {"matches": []}
                if system == SINGLE_ATTRIBUTE_REVIEW:
                    self.assertNotIn("options", data)
                    attr = data["attribute"]["attribute"]
                    if data["question"]["turn_id"] == "T018" and case_by_seed[seed] == study.PILOT[-1] and attr == "trigger" and permit_uncertain:
                        return {"scope": "uncertain", "clause": None}
                    if attr in {"presence", "intensity"} and data["question"]["turn_id"] == "T002":
                        return {"scope": "matched", "clause": "Q1"}
                    return {"scope": "no_match", "clause": None}
                return self._synthetic_model(url, name, messages, timeout, max_tokens, usage_observer=usage_observer, seed=seed)

            with (patch.object(study, "select_cases", side_effect=lambda *a: (all_cases, full_case_source) if a[4] else (cases, pilot_source)),
                  patch.object(study, "local_chat", side_effect=model) as provider,
                  patch.object(study, "score_capture", return_value={"capture_rate": 0, "correct_capture": 0}),
                  patch.object(study, "generate_terminal_record", return_value=({"entries": []}, [])),
                  patch.object(study, "score_record", return_value={"record_rate": 0, "correct_record": 0})):
                # The first review checkpoint is already written when evaluation stops.
                with patch.object(study, "_evaluate_scene", side_effect=OSError("interrupted fixture")):
                    with self.assertRaisesRegex(OSError, "interrupted fixture"):
                        study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                first_review, = (args.out / "review").glob("*.json")
                saved_sha = study.digest_file(first_review)
                self.assertFalse((args.out / "report.json").exists())
                args.resume = True
                report = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                self.assertEqual(study.digest_file(first_review), saved_sha)
                self.assertEqual(len(report["runs"]), 24)
                self.assertEqual(len(list((args.out / "review").glob("*.json"))), 24)
                by_key = {(row["case_id"], row["arm"]): row for row in report["runs"]}
                for case_id in integrated.DOCTOR_CASES:
                    row = by_key[case_id, "M2-R"]
                    self.assertEqual(row["stop_reason"], "natural_finish")
                    self.assertEqual(row["questions"], 1)
                    saved = json.loads((args.out / "review" / f"{row['scene_key']}.json").read_text())["value"]["dialogue"]
                    self.assertEqual(saved["doctor_diagnostics"][0]["ignored_doctor_metadata_count"], 1)
                    self.assertEqual(saved["doctor_intent_ledger"][0]["status"], "intent_not_grounded_in_question")
                t018 = by_key["demo_004_e001", "M2-P"]
                self.assertEqual(t018["coverage_recovery"]["initial_errors"]["T018"], ["unknown_component"] * 2)
                self.assertEqual(t018["coverage_recovery"]["initial_bounds"], [0.0, 1.0])
                self.assertEqual(t018["cqcr"], 2 / 3)
                self.assertIsNone(by_key["demo_011_e001", "M2-P"]["cqcr"])
                self.assertEqual(by_key["demo_011_e001", "M2-P"]["coverage_attempt_errors"]["T018"], ["attribute_review_uncertain"])
                for arm in ARMS:
                    self.assertTrue(any(row["arm"] == arm and row["coverage_recovery"]["model_calls"] for row in report["runs"]))
                self.assertEqual(by_key["demo_004_e001", "M0"]["stop_reason"], "budget_exhaustion")
                self.assertEqual(by_key["demo_004_e001", "M0"]["questions"], 32)
                self.assertIn("逐场结果与剩余异常", (args.out / "report.md").read_text())
                opening_rows = json.loads((args.out / "evaluation_manifest.json").read_text())["shared_openings"]
                self.assertTrue(all(row["source_opening_sha256"] and not row["calls"] for row in opening_rows))
                completed_calls = provider.call_count
                self.assertEqual(study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS), report)
                self.assertEqual(provider.call_count, completed_calls)
                args.judge_model = "wrong"
                with self.assertRaisesRegex(ValueError, "配置"):
                    study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                args.judge_model = "judge"
                tampered = {**proofs[attribute], "coverage_recheck": {**summary, "new_cqcr": 1}}
                write_json(attribute / "report.json", tampered)
                with self.assertRaisesRegex(ValueError, "T018"):
                    study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                self.assertEqual(provider.call_count, completed_calls)

                first = by_key["demo_004_e001", "M2-R"]
                record = json.loads((args.out / "review" / f"{first['scene_key']}.json").read_text())["value"]
                catalog = build_frozen_field_catalog(SOURCE, PROVENANCE)
                with patch.object(study, "ATTRIBUTE_RECOVERY_LIMIT", 1):
                    limited = study._evaluate_scene(record, target, catalog, study.Calls(setup, scenes[1]["seed"]))
                self.assertIsNone(limited["coverage"]["cqcr"])
                self.assertEqual(limited["coverage_recovery"]["model_calls"], 1)
                self.assertEqual(limited["coverage"]["attempt_errors_by_turn"]["T002"],
                                 ["attribute_recheck_budget_exhausted"] * 2)


                # Save a second accepted synthetic pilot with complete core scores.
                # An auxiliary diagnostic can still be partial in that pilot.
                write_json(attribute / "report.json", {**proofs[attribute], "coverage_recheck": summary})
                permit_uncertain = False
                args.resume = False
                args.out = base / "accepted-integrated"
                original_audit = study.audit_disclosure

                def partial_patient(*positional, **keywords):
                    result = original_audit(*positional, **keywords)
                    result["status"] = "partial_candidate"
                    return result

                with patch.object(study, "audit_disclosure", side_effect=partial_patient):
                    accepted = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                self.assertTrue(all(row["cqcr"] is not None and row["patient_diagnostics_status"] == "partial_candidate"
                                    for row in accepted["runs"]))
                args.accepted_pilot = args.out / "report.json"
                archive_sha = study.digest_file(args.accepted_pilot)
                from scripts.interviews import sop_mechanism_v2_extension as extension
                from scripts.interviews.sop_mechanism_v2_key_catalog import freeze_catalog
                args.key_questions = base / "keys.json"
                freeze_catalog(target_file, args.key_questions, {case["case_id"] for case in all_cases})
                args.phase, args.out = "full", base / "full"
                launching_full = True
                with patch.object(extension, "verify_core", return_value={"fixture": "synthetic-core"}):
                    full = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                    self.assertEqual(len(full["runs"]), 66)
                    self.assertEqual(len({(row["case_id"], row["arm"], row["repeat"]) for row in full["runs"]}), 66)
                    self.assertEqual(len(full["plan"]["reused_scenes"]), 24)
                    self.assertEqual(observed_new_seeds, {seed for seed, case_id in case_by_seed.items()
                                                         if case_id not in study.PILOT})
                    self.assertEqual(study.digest_file(args.accepted_pilot), archive_sha)
                    original = {(row["case_id"], row["arm"]): row["cqcr"] for row in accepted["runs"]}
                    self.assertTrue(all(original[row["case_id"], row["arm"]] == row["cqcr"] for row in full["runs"]
                                        if row["cohort"] == "pilot_retrospective"))
                    self.assertEqual(len(full["plan"]["cohorts"]["new_prospective"]), 7)
                    openings = json.loads((args.out / "evaluation_manifest.json").read_text())["shared_openings"]
                    self.assertEqual(sum(row["origin"] == "reused_pilot" for row in openings), 4)
                    self.assertTrue((args.out / "paired_metrics.csv").is_file())
                    full_calls = provider.call_count
                    args.resume = True
                    self.assertEqual(study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS), full)
                    self.assertEqual(provider.call_count, full_calls)
                args.resume = False
                args.accepted_pilot = None
                args.independent_cohort_reason = "synthetic compatibility failure"
                args.out = base / "independent"
                with patch.object(study, "_build_scene", side_effect=OSError("before first new scene")):
                    with self.assertRaisesRegex(OSError, "before first new scene"):
                        study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
                separate = json.loads((args.out / "experiment_plan.json").read_text())
                self.assertEqual(sum(len(scene["order"]) for scene in separate["scenes"]), 66)
                self.assertNotIn("reused_scenes", separate)
                self.assertEqual(separate["independent_cohort_reason"], args.independent_cohort_reason)

    def test_replays_historical_checkpoints_without_changing_source_or_resimulating(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            base = root / "data/processed/interviews/sop_evaluation"
            source = base / "historical"
            target = base / "frozen.json"
            scene = {"case": 1, "repeat": 1, "seed": 3, "order": ["M2"]}
            plan = {"cases": [{"case_id": self.case["case_id"], "source_revision": self.case["source_revision"],
                               "group": "fixture"}], "scenes": [scene], "provenance": PROVENANCE, "setup": {}}
            payload = {"case": 1, "repeat": 1, "arm": "M2", "status": "completed", "stop_reason": "loop_guard",
                       "measures": {"capture_rate": .5}}
            checkpoint = {"case": 1, "repeat": 1, "arm": "M2", "seed": 3, "case_id": self.case["case_id"],
                          "reference_facts": self.case["facts"], "capture": {"capture_rate": .5},
                          "dialogue": {"status": "completed", "stop_reason": "loop_guard",
                                       "turns": [patient("T001", "您好。"), doctor("T002", "现在疼吗？"),
                                                 patient("T003", "说不准。")]}}
            write_json(target, self.frozen | PROVENANCE)
            write_json(source / "review/0001-01-M2.json", checkpoint)
            original_report = source / "report.json"
            write_json(original_report, {"schema": study.LEGACY_SCHEMA, "plan": plan, "runs": [payload]})
            previous = {item: item.read_bytes() for item in source.rglob("*.json")}
            args = Namespace(project_root=root, command="replay", source=source, out=base / "replay",
                             model_revision="test", llm_base_url=None, doctor_model="test", patient_model="test",
                             judge_model="test", timeout=5, targets=target, resume=False)
            with patch.object(study, "local_chat", side_effect=self._synthetic_model) as model:
                report = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
            self.assertEqual(len(report["runs"]), 1)
            self.assertEqual(report["runs"][0]["old_capture_rate"], .5)
            self.assertEqual(report["runs"][0]["cqcr"], 1 / 3)
            self.assertEqual(report["runs"][0]["appropriate_termination"], 0)
            self.assertTrue(all(call.args[2][0]["content"] != PATIENT_SYSTEM for call in model.call_args_list))
            self.assertEqual(previous, {item: item.read_bytes() for item in previous})
            args.reuse_evaluation = args.out
            args.out = base / "replay-cqcr"
            with patch.object(study, "local_chat", side_effect=self._synthetic_model) as model:
                new = study.execute(args, SOURCE, self.mapping, PROVENANCE, LABELS)
            self.assertEqual(new["runs"][0]["cqcr"], 1 / 3)
            self.assertEqual(new["runs"][0]["prior_cqcr"], 1 / 3)
            model.assert_called_once()
            self.assertEqual(model.call_args.args[2][0]["content"], QUESTION_JUDGE)
            self.assertEqual(previous, {item: item.read_bytes() for item in previous})


if __name__ == "__main__":
    unittest.main()
