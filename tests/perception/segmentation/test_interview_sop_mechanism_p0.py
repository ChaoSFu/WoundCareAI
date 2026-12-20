"""P0 transport, P0 normalization, controlled probe and score tests."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.interviews import offline_sop_pipeline as provider
from scripts.interviews import sop_mechanism_p0 as p0
from scripts.interviews.sop_core_dialogue import TEXTUAL_SOP_INSTRUCTION, _doctor_action, normalize_doctor_action
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput
from scripts.interviews.sop_mechanism_v2_coverage import score_questions
from scripts.interviews.sop_mechanism_v2_policy import P0_REVISION, run_policy
from scripts.interviews.sop_mechanism_v2_wire import safe_wire


def history(pairs=32):
    turns = [{"turn_id": "T001", "role": "patient", "action": "opening", "text": "匿名合成病例。"}]
    for _ in range(pairs):
        p0.append_turn(turns, "doctor", "ask", "这个伤口还痛吗？")
        p0.append_turn(turns, "patient", "reply", "说不准。")
    return turns


class MechanismP0Test(TestCase):
    def test_closing_intent_uses_meaning_and_retains_historical_validator(self):
        examples = {
            "明白了，您现在还痛不痛？": "ask",
            "请您核对我刚才记录的信息。": "ask",
            "上次换药是哪天？谢谢。": "ask",
            "谢谢，今天先这样，好吗？": "finish",
            "医护后续会问“这里疼吗？”今天先到这里。": "finish",
            "如果有遗漏，下次挂号时可以再说明。谢谢。": "finish",
            "这？": None,
            "难道不是这样吗？": None,
        }
        for text, target in examples.items():
            with self.subTest(text=text):
                source = {"action": "finish", "text": text}
                trace = {}
                if target is None:
                    with self.assertRaisesRegex(InvalidModelOutput, "doctor_finish_intent_ambiguous"):
                        normalize_doctor_action(source, trace)
                    self.assertEqual(trace["validation_error_code"], "doctor_finish_intent_ambiguous")
                else:
                    self.assertEqual(normalize_doctor_action(source, trace), (target, text))
                    self.assertEqual(trace["normalized_action"], target)
                self.assertEqual(trace["original_action"], "finish")
        with self.assertRaisesRegex(InvalidModelOutput, "doctor_finish_contains_question"):
            _doctor_action({"action": "finish", "text": "谢谢，今天先这样，好吗？"}, [])

    def test_after_31_questions_finish_with_a_question_spends_final_budget(self):
        response = {"action": "ask", "text": "具体是什么时候开始的？"}
        closing = {"action": "finish", "text": "您最近一次换药是哪天？"}
        doctor = Mock(side_effect=[*[response] * 31, closing])
        actor = Mock(return_value={"text": "说不准。", "disclosures": []})
        run = run_policy("M1", {}, {}, [], {"text": "你好。"}, doctor, actor, None, mechanism_revision=P0_REVISION)
        self.assertEqual((run["status"], run["stop_reason"], run["doctor_questions"]), ("completed", "budget_exhaustion", 32))
        self.assertEqual(actor.call_count, 32)
        final = run["doctor_diagnostics"][-1]
        self.assertEqual((final["original_action"], final["normalized_action"]), ("finish", "ask"))
        self.assertEqual(final["normalization_reason"], "finish_requests_patient_response")
        self.assertIsNone(final["validation_error_code"])

    def test_technical_service_failure_is_distinct_from_ambiguous_action(self):
        actor = Mock()
        for error, expected in ((provider.PipelineError("unavailable"), "doctor_service_unavailable"),
                                (provider.LLMOutputError("invalid output"), "doctor_output_unavailable")):
            with self.subTest(expected=expected):
                run = run_policy("M1", {}, {}, [], {"text": "你好。"}, Mock(side_effect=error), actor, None,
                                 corrections=1, mechanism_revision=P0_REVISION)
                self.assertEqual(run["stop_reason"], expected)
                self.assertEqual(len(run["doctor_diagnostics"]), 2)
                self.assertEqual(run["doctor_diagnostics"][-1]["response_correction"]["reason"], type(error).__name__)

    def test_frozen_prefixes_and_single_factor_message_transformations(self):
        turns = history()
        prefixes = p0.select_prefixes(turns)
        self.assertEqual([len(p0.ask_turns(rows)) for rows in prefixes.values()], [1, 26])
        system = "基础角色\n" + TEXTUAL_SOP_INSTRUCTION
        kwargs = (system, {"wound.pain": "疼痛"}, {"steps": [{"id": "frozen"}]}, [], prefixes["sustained_repeat"])
        base = p0.decision_messages(*kwargs)
        for name in ("D0", "D2", "D3", "D6"):
            self.assertEqual(base, p0.decision_messages(*kwargs, condition=name))
        multi = p0.decision_messages(*kwargs, condition="D1")
        self.assertEqual(len(multi), 54)
        self.assertEqual([item["role"] for item in multi[1:5]], ["user", "assistant", "user", "assistant"])
        residual = json.loads(multi[-1]["content"])
        original_context = json.loads(base[-1]["content"])
        self.assertEqual(json.loads(multi[1]["content"]), original_context["dialogue"][0])
        self.assertEqual(residual.pop("turn"), original_context.pop("dialogue")[-1])
        self.assertEqual(residual, original_context)
        for name in ("D4", "D5"):
            changed = p0.decision_messages(*kwargs, condition=name)
            self.assertEqual(base[1], changed[1])
            self.assertNotEqual(base[0], changed[0])

    def test_wire_is_exact_and_public_statistics_exclude_content(self):
        turns = history(1)
        messages = p0.decision_messages("原提示", {}, {"steps": []}, [], turns, condition="D1")
        raw = b'{"action":"ask","text":"private-answer"}'
        body = json.dumps({"model": "served-test", "system_fingerprint": "runtime", "usage": {
            "prompt_tokens": 98, "completion_tokens": 12, "total_tokens": 110,
            "prompt_tokens_details": {"cached_tokens": 17}},
            "choices": [{"finish_reason": "stop", "message": {"content": raw.decode()}}]}).encode()
        opener = Mock()
        opener.open.return_value.__enter__ = Mock(return_value=Mock(status=200, headers={}, read=Mock(return_value=body)))
        opener.open.return_value.__exit__ = Mock(return_value=False)
        setup = {"endpoints": {"doctor": "http://127.0.0.1:8001/v1"}, "models": {"doctor": "test"},
                 "timeout_seconds": 1, "max_tokens": {"doctor": 1800}}
        with patch.object(provider, "_llm_opener", return_value=opener):
            result = p0.invocation(setup, p0.Condition("D3", "D3-temp-0.5", 333, 0.5, 1), messages, turns)
        request = opener.open.call_args.args[0].data
        self.assertEqual(result["wire"]["request_sha256"], hashlib.sha256(request).hexdigest())
        self.assertTrue(result["wire"]["sampling_and_model_match_plan"])
        self.assertEqual(result["wire"]["response_model"], "served-test")
        self.assertEqual(result["wire"]["usage"]["cached_prompt_tokens"], 17)
        self.assertEqual(result["wire"]["last_patient_turn_id"], "T003")
        self.assertTrue(result["wire"]["history_matches_expected"])
        self.assertTrue(result["wire"]["message_roles_match"])
        self.assertNotIn("private-answer", json.dumps(safe_wire(result["private_transport"], turns)))
        self.assertEqual(result["private_transport"]["raw_model_output"], raw.decode())

    def test_attribute_union_counts_new_attribute_on_an_audited_repeat_and_preserves_failures(self):
        turns = history(2)
        targets = [{"target_id": "E001", "definition": "疼痛", "subject_label": "本次伤口", "scope": "current",
                    "period": "current", "components": [{"id": key, "definition": key, "weight": 1}
                                                       for key in ("presence", "intensity")]}]
        judge = Mock(side_effect=[{"matches": [{"component": identifier, "clause": "Q1", "scope": "matched"}]}
                                  for identifier in ("A001", "A002")])
        old = score_questions(turns, targets, judge, use_prior_context=True, repeat_turn_ids={"T004"})
        self.assertEqual(old["cqcr"], 0.5)
        self.assertEqual(p0.saved_attribute_union(old, targets)["cqcr"], 1)
        judge.reset_mock(side_effect=True)
        judge.side_effect = [{"matches": [{"component": item, "clause": "Q1", "scope": "matched"}]}
                             for item in ("A001", "A002")]
        result = score_questions(turns, targets, judge,
            use_prior_context=True, repeat_turn_ids={"T004"}, suppress_semantic_repeats=False)
        self.assertTrue(result["questions"][-1]["audited_semantic_repeat"])
        self.assertEqual(result["questions"][-1]["new_coverage_points"], 0.5)
        self.assertEqual(result["cqcr"], 1)

    def test_d6_edits_only_validated_adjacent_patient_turn(self):
        turns = history(1)
        facts = [{"id": "f1", "scope": "current", "scorable": True, "disclosure": "on_request", "state": "present",
                  "value": "有疼痛。", "evidence": [{"quote": "有疼痛。"}]}]
        judge = Mock(return_value={"replacement": {"fact_id": "f1", "patient_turn_id": "T003"}})
        revised, result = p0.standardized_prefix(turns, facts, judge)
        self.assertEqual(result["status"], "case_evidence_candidate")
        self.assertEqual(revised[:2], turns[:2])
        self.assertEqual(revised[-1]["text"], "有疼痛。")
        self.assertNotEqual(revised[-1], turns[-1])
        judge.return_value["replacement"]["patient_turn_id"] = "T002"
        self.assertEqual(p0.standardized_prefix(turns, facts, judge)[1]["status"], "replacement_unavailable")

    def test_m1_frozen_closing_audit_replays_identical_requests_for_old_and_new_validation(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            out = root / "new"
            source = root / "original"
            source.mkdir()
            (source / "doctor_prompt_M1.txt").write_text("原始医生提示\n", encoding="utf-8")
            case, arm, key = "demo_004_e001", "M1", "0002-01-M1"
            turns = history(31)
            final = {"action": "finish", "text": "您最近什么时候换药？"}
            label = {"scene_key": key, "cqcr": None, "prefix_cqcr": 0.5667}
            record = {"dialogue": {"turns": turns, "initial_chart": [], "status": "failed",
                                   "stop_reason": "doctor_output_unavailable", "doctor_diagnostics": [
                                       {"questions_sent": 31, "attempt": index, "model_output": final,
                                        "reason": "doctor_finish_contains_question"} for index in range(2)
                                   ]}}
            coverage = {"questions": [], "failure_details_by_turn": {}}
            value = {"coverage": coverage}
            provider.write_json(source / "evaluation" / f"{key}.json", {"identity": {"source_sha256": "revision",
                                                                                      "target_sha256": "target"},
                                "value_sha256": p0._digest(value), "value": value})
            inputs = {"source_directory": source, "source_sha256": "source", "records": {(case, arm): (
                          label | {"case_id": case}, record, "revision")}, "targets": {case: {"target_sha256": "target",
                                                                                           "targets": []}},
                      "temperature": 0.1, "seeds": {case: 3}, "labels": {}, "knowledge": {},
                      "setup": {"endpoints": {"doctor": "local"}, "models": {"doctor": "qwen"},
                                "timeout_seconds": 1}}
            p0.offline_inspection(inputs, out)
            private = json.loads((out / "private" / "m1_historical_decision.json").read_text())["attempts"]
            self.assertIsNone(private[0]["original_finish_reason"])
            self.assertEqual(private[0]["new_local_validation"]["normalized_action"], "ask")
            self.assertNotIn(final["text"], (out / "inspection.json").read_text())
            corrected = json.loads(private[1]["reconstructed_messages"][-1]["content"])
            self.assertEqual(corrected["remaining_questions"], 1)
            self.assertEqual(corrected["response_correction"]["reason"], "doctor_finish_contains_question")

            def replay(_setup, _condition, messages, prefix):
                self.assertEqual(len(prefix), 63)
                self.assertEqual(json.loads(messages[-1]["content"])["dialogue"][-1]["turn_id"], "T063")
                return {"legacy_accepted": False, "legacy_validation_error": "doctor_finish_contains_question",
                        "error_code": None, "action": "ask", "wire": {"finish_reason": "stop"}}

            with (patch.object(p0, "invocation", side_effect=replay) as doctor,
                  patch.object(p0, "local_model_context", return_value={"status": "reported"})):
                p0.closing_regression(inputs, out)
                p0.closing_regression(inputs, out)
            self.assertEqual(doctor.call_count, 2)
            results = json.loads((out / "m1-closing-regression.json").read_text())
            self.assertIsNone(results["old_first_valid_index"])
            self.assertEqual(results["new_first_valid_index"], 0)
            self.assertEqual(results["original_prefix_cqcr"], 0.5667)

    def test_d2_changes_only_doctor_seed(self):
        setup = {"timeout_seconds": 1}
        point = {"turns": history(1), "baseline_seed": 12, "system": "原提示", "facts": [], "chart": []}
        condition = p0.Condition("D2", "D2-seed-31", 31, 0.1, 1)
        with (patch.object(p0, "invocation", return_value={"action": "finish", "text": "谢谢。"}) as doctor,
              patch.object(p0, "Calls", wraps=p0.Calls) as other_roles):
            p0.run_path(point, condition, setup, {}, {}, [], {})
        self.assertEqual(doctor.call_args.args[1].seed, 31)
        self.assertEqual(other_roles.call_args.args[1], 12)

    def test_probe_keeps_all_conditions_and_continues_only_multicase_gain(self):
        with TemporaryDirectory() as directory:
            out = Path(directory)
            (out / "doctor_prompt_M2-R.txt").write_text(TEXTUAL_SOP_INSTRUCTION, encoding="utf-8")
            records = {(case_id, "M2-R"): ({}, {"dialogue": {"turns": history(), "initial_chart": []},
                                               "reference_facts": []}, case_id) for case_id in p0.CASES}
            inputs = {"setup": {"endpoints": {"doctor": "test"}, "models": {"doctor": "test"}, "timeout_seconds": 1,
                                "model_revision": "synthetic"},
                      "source_directory": out, "source_sha256": "x", "records": records,
                      "seeds": dict.fromkeys(p0.CASES, 77), "temperature": 0.1,
                      "labels": {}, "knowledge": {}, "targets": {case: {"targets": []} for case in p0.CASES}}

            def path(point, condition, *args, first=None):
                intent = {"relation": "new" if condition.name == "D4" else "repeat",
                          "topic_changed": condition.name == "D4", "literal_repeat": condition.name != "D4"}
                row = {"action": "ask", "text": "private-example", "intent": intent,
                       "wire": {}, "elapsed_seconds": 0, "private_transport": {"raw_model_output": "private-example"}}
                return {"decisions": [row], "verified_new_components": 1, "verified_added_weight": 1,
                        "coverage_scoring_incomplete": False, "new_intents_after_next": 0, "unique_intents_after_next": 0,
                        "reviewed_intents_after_next": 0, "distinct_literal_after_next": 0, "calls": []}

            with (patch.object(p0, "run_path", side_effect=path),
                  patch.object(p0, "local_model_context", return_value={"status": "unavailable"}),
                  patch.object(p0, "standardized_prefix", side_effect=lambda turns, *_: (
                      turns, {"status": "case_evidence_candidate"}))):
                p0.run_probes(inputs, out, {"schema": "test"})
            public = json.loads((out / "repeat-root-cause.json").read_text())
            self.assertEqual(len(public["rows"]), len(p0.conditions(77, 0.1)) * 6)
            self.assertEqual(public["continuation_variants"], ["D4"])
            self.assertNotIn("private-example", json.dumps(public))
            self.assertIn("private-example", next((out / "private").glob("*-D0-1.json")).read_text())
