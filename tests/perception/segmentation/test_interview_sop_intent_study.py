"""Regression coverage for grounded intents and paired frozen-prefix validation."""

from copy import deepcopy
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.interviews import sop_mechanism_intent_study as study
from scripts.interviews import sop_mechanism_intent_regression as regression
from scripts.interviews.offline_sop_pipeline import LLMOutputError, PipelineError, write_json
from scripts.interviews.sop_core_dialogue import doctor_decision_payload
from scripts.interviews.sop_dialogue_runtime import _messages
from scripts.interviews.sop_mechanism_v2 import ROLES
from scripts.interviews.sop_mechanism_v2_policy import INTENT_REVISION, grounded_intent, prompt_for, run_autonomous, run_policy


FIELDS = {"visit.purpose": "就诊目的", "wound.location": "伤口部位"}
SOP = {"steps": [
    {"id": study.FIRST_STEP, "kind": "collect", "prompts": {"visit.purpose": "今天想解决什么问题？"},
     "when": [], "reuse_confirmed": False},
    {"id": "location", "kind": "collect", "prompts": {"wound.location": "伤口在哪个部位？"},
     "when": [], "reuse_confirmed": False},
], "closing": {"complete": "结束采集。"}, "required_fields": ["visit.purpose"], "optional_fields": ["wound.location"]}
OPENING = {"text": "您好。", "disclosures": []}
HISTORY = [
    {"turn_id": "T001", "role": "patient", "action": "opening", **OPENING},
    {"turn_id": "T002", "role": "doctor", "action": "ask", "text": "今天想解决什么问题？"},
    {"turn_id": "T003", "role": "patient", "action": "reply", "text": "我说不准。", "disclosures": []},
]


def original_body():
    return {"model": "local", "messages": _messages(prompt_for("M2-R", advisory=True),
             doctor_decision_payload("M2", FIELDS, SOP, [], HISTORY, 31)), "temperature": 0.1, "max_tokens": 1800,
            "response_format": {"type": "json_object"}, "chat_template_kwargs": {"enable_thinking": False}, "seed": 9}


def planned_rows():
    return [{"case_id": case, "prefix": prefix, "repeat": repeat, "condition": condition,
             "actual_questions": 2, "target_count": 2,
             "curve": [{"cqcr": v, "bounds": [v, v]} for v in (0, 0, 0.5 if condition == "intent" else 0)],
             "status": "completed", "stop_reason": "short_replay_budget"}
            for case in study.CASES for prefix in study.PREFIXES for repeat in study.REPEATS for condition in study.CONDITIONS]


class IntentStudyTest(TestCase):
    def test_protocol_projection_keeps_action_validation_and_ignores_advisory_metadata(self):
        valid = {"action": "ask", "intent": "哪个部位", "text": "伤口在哪个部位？", "metadata": {"private": "unused"}}
        for implementation, status in ((False, "failed"), (True, "completed")):
            patient = Mock(return_value={"text": "不知道。"})
            result = run_autonomous("M2-R", FIELDS, SOP, [], OPENING, Mock(return_value=valid), patient,
                                    max_questions=32, corrections=0, normalize_finish=True, intent_planning=True,
                                    project_intent_action=implementation, replay_question_limit=1)
            self.assertEqual(result["status"], status)
            self.assertEqual(patient.call_count, int(implementation))
            if implementation:
                self.assertEqual(result["doctor_diagnostics"][0]["ignored_doctor_metadata_count"], 1)
                self.assertEqual(result["turns"][1]["text"], valid["text"])
                self.assertNotIn("private", json.dumps(result["turns"]))
        for raw in ({"action": "ask", "intent": "调查内容", "metadata": "ignored"},
                    {**valid, "text": ""}, {**valid, "action": "unknown"}):
            patient = Mock()
            result = run_autonomous("M2-R", FIELDS, SOP, [], OPENING, Mock(return_value=raw), patient,
                                    max_questions=32, corrections=0, normalize_finish=True, intent_planning=True,
                                    project_intent_action=True, replay_question_limit=1)
            self.assertEqual(result["stop_reason"], "doctor_output_unavailable")
            patient.assert_not_called()

    def test_real_reply_probe_uses_the_archived_first_action_and_original_prompt(self):
        opening = HISTORY[0]
        body = original_body()
        payload = doctor_decision_payload("M2", FIELDS, SOP, [], [opening], 32)
        payload["sent_question_intents"] = []
        body["messages"] = _messages(prompt_for("M2-R", advisory=True, intent_planning=True), payload)
        raw = {"action": "ask", "intent": "哪个部位", "text": "伤口在哪个部位？", "metadata": {}}
        wire = json.dumps(body)
        trace = {"request_body": wire, "parsed_output": raw, "wire": {"request_sha256": sha256(wire.encode()).hexdigest()}}
        record = {"case_id": "case", "reference_facts": [],
                  "runtime_metrics": {"model_calls_detail": [{"role": "doctor", "private_transport": trace} for _ in range(2)]},
                  "dialogue": {"doctor_questions": 0, "stop_reason": "doctor_output_unavailable", "turns": [opening],
                               "initial_chart": [], "doctor_diagnostics": [
                                   {"questions_sent": 0, "attempt": attempt, "reason": "doctor_response_shape", "model_output": raw}
                                   for attempt in range(2)]}}
        actor = Mock(reply=Mock(return_value={"text": "脚踝。", "disclosures": []}))
        with patch.object(regression, "prepare_patient", return_value=actor):
            result = regression.doctor_regression(record, {}, 9, FIELDS, SOP)
        self.assertTrue(result["summary"]["passed"])
        self.assertEqual([row["new"] for row in result["summary"]["candidates"]], ["ask", "ask"])
        actor.reply.assert_called_once()
        self.assertEqual(result["dialogue"]["turns"][-1]["text"], "脚踝。")

    def test_policy_keeps_group_boundaries_and_valid_actions(self):
        for arm in ("M0", "M1", "M2-R", "M2-P"):
            with self.subTest(arm=arm):
                doctor = Mock(side_effect=[
                    {"action": "ask", "intent": "天气", "text": "伤口在哪个部位？"},
                    {"action": "ask", "intent": "哪个部位", "text": "伤口在哪个部位？"},
                    {"action": "finish", "intent": None, "text": "谢谢。"},
                ])
                patient = Mock(return_value={"text": "我说不准。", "disclosures": []})
                repeat_guard = Mock(side_effect=AssertionError("no online repeat guard"))
                result = run_policy(arm, FIELDS, SOP, [], OPENING, doctor, patient, repeat_guard,
                                    max_questions=32, corrections=1, mechanism_revision=INTENT_REVISION)
                initial, second, last = [json.loads(call.args[0][-1]["content"]) for call in doctor.call_args_list]
                self.assertEqual("fields" in initial, arm != "M0")
                self.assertEqual("sop" in initial, arm.startswith("M2"))
                self.assertEqual("sop_progress" in initial, arm == "M2-P")
                self.assertNotIn("评价目标", doctor.call_args_list[0].args[0][0]["content"])
                self.assertEqual(initial["sent_question_intents"], [])
                self.assertIsNone(second["sent_question_intents"][0]["intent"])
                self.assertEqual(last["sent_question_intents"][1]["intent"], "哪个部位")
                self.assertEqual(result["doctor_questions"], 2)
                self.assertEqual(result["stop_reason"], "natural_finish")
                self.assertEqual(result["doctor_intent_ledger"][0]["status"], "intent_not_grounded_in_question")
                self.assertEqual(result["doctor_intent_ledger"][1]["status"], "literal_question_span")
                self.assertEqual(patient.call_count, 2)
                repeat_guard.assert_not_called()

    def test_normalized_finish_to_ask_and_progress_metadata_failure(self):
        doctor = Mock(return_value={"action": "finish", "text": "请问伤口在哪个部位？", "intent": "哪个部位",
                                    "action_id": "nonexistent", "dispositions": "invalid"})
        result = run_policy("M2-P", FIELDS, SOP, [], OPENING, doctor,
                            Mock(return_value={"text": "未知。"}), None, max_questions=1,
                            corrections=0, mechanism_revision=INTENT_REVISION)
        self.assertEqual(result["stop_reason"], "budget_exhaustion")
        self.assertEqual(result["doctor_diagnostics"][0]["normalized_action"], "ask")
        self.assertEqual(result["doctor_intent_ledger"][0]["intent"], "哪个部位")
        self.assertTrue(result["sop_progress_events"])
        self.assertEqual(grounded_intent({"intent": "？"}, "继续？", "ask")[1], "intent_not_grounded_in_question")

    def test_diagnostic_conditions_change_only_intended_sop_attribute(self):
        body = original_body()
        original = deepcopy(body)
        changed, _ = study.diagnostic_body(body, "swap_collect_positions")
        payload = json.loads(changed["messages"][1]["content"])
        self.assertEqual(payload["sop"]["steps"], SOP["steps"][::-1])
        payload["sop"]["steps"].reverse()
        self.assertEqual(payload, json.loads(body["messages"][1]["content"]))
        reuse, _ = study.diagnostic_body(body, "reuse_first_confirmed")
        payload = json.loads(reuse["messages"][1]["content"])
        self.assertTrue(payload["sop"]["steps"][0]["reuse_confirmed"])
        payload["sop"]["steps"][0]["reuse_confirmed"] = False
        self.assertEqual(payload, json.loads(body["messages"][1]["content"]))
        self.assertEqual(body, original)
        for variant in (changed, reuse):
            self.assertEqual(variant["messages"][0], body["messages"][0])
            self.assertEqual(variant | {"messages": body["messages"]}, body)

    def test_recheck_separates_reference_semantics_shape_and_service_errors(self):
        setup = {"endpoints": {"judge": "local"}, "models": {"judge": "judge"}, "timeout_seconds": 1,
                 "max_tokens": {"behavior_judge": 900}}
        cases = [
            ({"relation": "uncertain", "prior_question_ref": None, "topic_changed": None}, "semantic_uncertain"),
            ({"relation": "repeat", "prior_question_ref": "T003", "topic_changed": False}, "prior_turn_id_error"),
            ({"relation": "repeat", "prior_question_ref": "Q999", "topic_changed": False}, "prior_turn_id_error"),
            ({"relation": "repeat"}, "json_format_error"),
            ({"relation": "repeat", "prior_question_ref": "Q001", "topic_changed": False}, None),
        ]
        for payload, error in cases:
            with patch.object(study, "local_chat", return_value=payload):
                result = study.review_intent(HISTORY, "今天想解决什么问题？", setup, 9)
            self.assertEqual(result["error"], error)
            if error is None:
                self.assertEqual(result["prior_turn_id"], "T002")

        def invalid_json(*args, **kwargs):
            kwargs["request_observer"]({"error_stage": "assistant_json"})
            raise LLMOutputError("malformed")

        for side_effect, error in ((invalid_json, "json_format_error"),
                                   (PipelineError("network"), "review_service_or_provider_error")):
            with patch.object(study, "local_chat", side_effect=side_effect):
                self.assertEqual(study.review_intent(HISTORY, "还有吗？", setup, 9)["error"], error)

    def test_promotion_uses_common_budgets_and_both_prefixes_without_regression(self):
        rows = planned_rows()
        self.assertTrue(study.paired_results(rows)["passed"])
        self.assertEqual(len(study.paired_results(rows)["qualifying_cases"]), 3)
        for row in rows:
            if row["prefix"] == "sustained_repeat" and row["case_id"] != study.CASES[0] and row["condition"] == "intent":
                row["actual_questions"] = 1
                row["curve"].pop()
        self.assertFalse(study.paired_results(rows)["passed"])
        rows = planned_rows()
        rows[0]["curve"][-1] = {"cqcr": 0.9, "bounds": [0.9, 0.9]}
        self.assertEqual(study.paired_results(rows)["regression_cases"], [study.CASES[0]])
        self.assertFalse(study.paired_results(rows)["passed"])
        rows = planned_rows()
        rows[1]["status"] = "failed"
        self.assertFalse(study.paired_results(rows)["passed"])

    def test_promotion_requires_a_matching_frozen_source(self):
        setup = dict.fromkeys(study.SHARED_SETUP, "frozen")
        provenance = {"source_sop_sha256": "sop-hash", "m2_m3_shared_knowledge_sha256": "shared"}
        rows = planned_rows()
        with TemporaryDirectory() as path:
            root = Path(path)
            write_json(root / "report.json", {"pilot": "archive"})
            data = {"schema": study.SCHEMA, "mechanism": INTENT_REVISION, "setup": setup,
                    "targets_sha256": "targets", "source_sop_sha256": "sop-hash", "shared_knowledge_sha256": "shared",
                    "pilot_report_sha256": study.digest_file(root / "report.json"),
                    "policy_code_sha256": study.digest_file(Path(study.__file__).with_name("sop_mechanism_v2_policy.py")),
                    "study_code_sha256": study.digest_file(Path(study.__file__)),
                    "doctor_blocks": {"primary": {"runs": rows, "pairing": study.paired_results(rows)}}}
            write_json(root / "intent-study.json", data)
            self.assertEqual(len(study.validate_promotion(root, root, setup, "targets", provenance)["qualifying_cases"]), 3)
            with self.assertRaisesRegex(ValueError, "晋级"):
                study.validate_promotion(root, root, setup, "different-targets", provenance)
            rows[1]["status"] = "failed"
            write_json(root / "intent-study.json", data)
            with self.assertRaisesRegex(ValueError, "晋级"):
                study.validate_promotion(root, root, setup, "targets", provenance)

    def test_replay_preserves_wire_budget_and_scores_actual_questions(self):
        case = study.CASES[0]
        original = original_body()
        setup = {"endpoints": dict.fromkeys(("doctor", "patient", "judge"), "local"),
                 "models": {"doctor": "local", "patient": "patient", "judge": "judge"}, "timeout_seconds": 1,
                 "max_tokens": {role: spec[1] for role, spec in ROLES.items()}}
        target = {"target_id": "test", "components": [{"id": "dim", "weight": 1}]}
        inputs = {"knowledge": SOP, "labels": FIELDS, "targets": {case: {"targets": [target]}},
                  "records": {(case, "M2-R"): ({}, {"reference_facts": [], "dialogue": {"initial_chart": []}}, "source")}}
        for intent in (False, True):
            doctor_payloads = []
            scored = []

            def provider(endpoint, model, messages, timeout, tokens, **options):
                self.assertEqual(model, "local")
                body = {**original, "messages": messages}
                options["wire_observer"](json.dumps(body).encode())
                options["usage_observer"]({"total_tokens": 50})
                doctor_payloads.append(json.loads(messages[-1]["content"]))
                return {"action": "ask", "text": "伤口在哪个部位？"} | ({"intent": "错误意图"} if intent else {})

            def score(turns, targets, judge, **kwargs):
                scored.extend(turns)
                self.assertFalse(kwargs["suppress_semantic_repeats"])
                count = len(study.ask_turns(turns))
                snapshots = [{"coverage_points": float(i > 1), "covered_components": [["test", "dim"]] if i > 1 else []}
                             for i in range(count + 1)]
                return {"snapshots": snapshots, "target_count": 1, "scoring_failed_turns": {}}

            actor = Mock(reply=Mock(return_value={"text": "未知。", "disclosures": []}), flags=[])
            with (patch("scripts.interviews.sop_mechanism_v2.local_chat", side_effect=provider),
                  patch.object(study, "prepare_patient", return_value=actor),
                  patch.object(study, "score_questions", side_effect=score),
                  patch.object(study, "review_question_behavior", return_value=({}, {}, []))):
                result = study.evaluate_replay((original, HISTORY, "source"), case, inputs, setup, intent=intent,
                                               prefix_cache={})

            self.assertEqual([row["remaining_questions"] for row in doctor_payloads], list(range(31, 25, -1)))
            self.assertEqual(result["summary"]["stop_reason"], "short_replay_budget")
            self.assertEqual(result["summary"]["actual_questions"], 6)
            self.assertEqual(result["summary"]["cqcr_gain"], 1)
            self.assertEqual(result["summary"]["cost"]["doctor"]["tokens_reported"], 300)
            self.assertTrue(all(turn["text"] != "错误意图" for turn in scored))
