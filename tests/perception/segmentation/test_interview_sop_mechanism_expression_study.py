"""Regression tests for frozen SOP expression, scope-safe judgement and 31→32 continuation."""

import json
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.interviews import sop_mechanism_expression_study as study
from scripts.interviews import sop_mechanism_v2 as runtime
from scripts.interviews.offline_sop_pipeline import PipelineError, write_json
from scripts.interviews.sop_core_dialogue import TEXTUAL_SOP_INSTRUCTION
from scripts.interviews.sop_core_executable import FROZEN_QWEN_SHA256, map_qwen_sop
from scripts.interviews.sop_core_study import _digest
from scripts.interviews.sop_dialogue_runtime import DOCTOR_RECORD_RECOVERY, PATIENT_SYSTEM, _dialogue, _messages
from scripts.interviews.sop_independent_scoring import CAPTURE_PROMPT, RECORD_PROMPT
from scripts.interviews.sop_mechanism_sop_expression import render_expression
from scripts.interviews.sop_mechanism_v2_coverage import CONTEXT_QUESTION_JUDGE
from scripts.interviews.sop_mechanism_v2_policy import run_autonomous
from scripts.interviews.sop_mechanism_v2_review import REVIEW


FIELD = "wound.pain"
LABELS = {FIELD: "疼痛"}
SOURCE = {"fields": [{"id": FIELD, "label": "疼痛"}], "required_fields": [FIELD], "optional_fields": [],
          "modules": [{"module_id": "symptom", "concept_ids": [FIELD]}]}
DRAFT = {
    "schema": "sop-comparison/v1",
    "steps": [
        {"id": "pain", "module": "symptom", "kind": "collect", "captures": "记录当前疼痛。",
         "prompts": {FIELD: "请问这处伤口现在有没有疼痛或不适？"}, "when": [], "reuse_confirmed": False},
        {"id": "check", "module": "symptom", "kind": "clarify", "captures": "核对不确定的疼痛信息。",
         "prompts": {FIELD: "现在的疼痛能再确认吗？"}, "when": [{"field": FIELD, "test": "needs_clarification"}],
         "reuse_confirmed": False},
    ],
    "closing": {"summary_prompt": "还有需要更正的吗？", "complete": "信息已收集。", "unresolved": "复核{{missing_fields}}。"},
}
MAPPING = map_qwen_sop(DRAFT, SOURCE, FROZEN_QWEN_SHA256)
PROVENANCE = {"sop_input_sha256": "a" * 64, "source_sop_sha256": FROZEN_QWEN_SHA256,
              "m2_m3_shared_knowledge_sha256": _digest(MAPPING["knowledge"])}
OPENING = {"text": "您好。", "disclosures": []}


def history(count):
    turns = [{"turn_id": "T001", "role": "patient", "action": "opening", **OPENING}]
    for _ in range(count):
        study.append_turn(turns, "doctor", "ask", "还有哪些问题？")
        study.append_turn(turns, "patient", "reply", "说不准。").update(disclosures=[])
    return turns


class ExpressionStudyTest(TestCase):
    def test_render_preserves_canonical_knowledge_and_conditions(self):
        original = MAPPING["knowledge"]
        snapshot = deepcopy(original)
        s2, m2 = render_expression(original, FROZEN_QWEN_SHA256, "S2")
        s3, m3 = render_expression(original, FROZEN_QWEN_SHA256, "S3")
        self.assertEqual(original, snapshot)
        self.assertIn(original["steps"][0]["prompts"][FIELD], s2)
        self.assertIn("needs_clarification", s2)
        self.assertIn(original["closing"]["unresolved"], s2)
        self.assertEqual([row["step_id"] for row in m2["steps"]], ["pain", "check"])
        for raw, changed in zip(original["steps"], s3["steps"]):
            self.assertEqual({**changed, "prompts": raw["prompts"]}, raw)
        self.assertEqual(s3["closing"], original["closing"])
        self.assertEqual(m3["steps"][0]["changes"][FIELD]["source_wording"], original["steps"][0]["prompts"][FIELD])
        self.assertNotIn("gold", s2)

    def test_presentations_preserve_history_budget_and_common_fields(self):
        base = {"messages": _messages("通用\n\n" + TEXTUAL_SOP_INSTRUCTION + "\n\n结束",
                                      {"dialogue": _dialogue(history(2)), "fields": LABELS, "remaining_questions": 30,
                                       "sop": MAPPING["knowledge"]}), "seed": 4, "temperature": 0.1}
        renderings = {key: render_expression(MAPPING["knowledge"], FROZEN_QWEN_SHA256, key)[0]
                      for key in ("S2", "S3")}
        self.assertIs(study.rendered_body(base, "S1", renderings), base)
        expected = json.loads(base["messages"][1]["content"])
        for key in ("S0", "S2", "S3"):
            body = study.rendered_body(base, key, renderings)
            payload = json.loads(body["messages"][1]["content"])
            if key == "S0":
                self.assertNotIn("sop", payload)
            else:
                self.assertEqual(payload["sop"], renderings[key])
                self.assertEqual(body["messages"][0], base["messages"][0])
            self.assertEqual(payload | {"sop": expected["sop"]}, expected)
            self.assertEqual({**body, "messages": base["messages"]}, base)

    def test_abstention_and_invalid_evidence_are_distinct(self):
        for result, expected in [
            ({"relation": "uncertain", "prior_turn_id": None, "topic_changed": None}, None),
            ({"relation": "repeat", "prior_turn_id": "T999", "topic_changed": False}, "intent_review_invalid_prior_turn"),
            ({"relation": "repeat"}, "intent_review_response_shape"),
        ]:
            with self.subTest(result=result):
                self.assertEqual(study.judge_intent(history(1), "疼吗？", Mock(return_value=result))["error_code"],
                                 expected)

    def test_stability_groups_by_case_and_refuses_a_negative_matched_gain(self):
        rows = []
        for case in study.CASES[:2]:
            for repeat in (1, 2):
                for condition in ("S1", "S2"):
                    curve = [{"cqcr": value, "bounds": [value, value]} for value in
                             (0, 0.2, 0.3 if condition == "S1" else 0.4)]
                    rows.append({"case_id": case, "prefix": "first_repeat", "repeat": repeat, "condition": condition,
                                 "intent": {"relation": "repeat" if condition == "S1" else "new"},
                                 "continuation": {"curve": curve, "new_questions": 2, "technical_failure": False}})
        self.assertTrue(study.stable_candidates(rows)["S2"]["passed"])
        self.assertFalse(study.stable_candidates(rows[:4])["S2"]["passed"])
        rows[-1]["continuation"]["curve"][-1] = {"cqcr": 0.2, "bounds": [0.2, 0.2]}
        self.assertFalse(study.stable_candidates(rows)["S2"]["passed"])

    def test_validated_guidance_changes_only_eligible_doctor_inputs(self):
        guidance, _ = render_expression(MAPPING["knowledge"], FROZEN_QWEN_SHA256, "S2")
        for arm in ("M0", "M1", "M2-R", "M2-P"):
            with self.subTest(arm=arm):
                model = Mock(return_value={"action": "finish", "text": "谢谢。"})
                result = run_autonomous(arm, LABELS, MAPPING["knowledge"], [], OPENING, model,
                                        Mock(), max_questions=32, corrections=0, normalize_finish=True,
                                        doctor_guidance=guidance)
                payload = json.loads(model.call_args.args[0][-1]["content"])
                self.assertEqual(payload.get("sop"), guidance if arm in {"M2-R", "M2-P"} else None)
                self.assertEqual("sop_progress" in payload, arm == "M2-P")
                self.assertEqual(payload.get("fields"), None if arm == "M0" else LABELS)
                self.assertEqual(result["stop_reason"], "natural_finish")

    def test_resumed_policy_finish_ambiguity_and_service_failure(self):
        prefix = history(31)
        for reply, expected in [
            ({"action": "finish", "text": "那今天就到这里吧。"}, "natural_finish"),
            ({"action": "finish", "text": "这？"}, "doctor_output_unavailable"),
            (PipelineError("offline"), "doctor_service_unavailable"),
        ]:
            with self.subTest(reply=reply):
                doctor = Mock(side_effect=[reply, reply])
                patient = Mock()
                result = run_autonomous("M1", {}, {}, [], OPENING, doctor, patient, max_questions=32,
                                        corrections=1, normalize_finish=True, resume_turns=prefix)
                self.assertEqual(result["stop_reason"], expected)
                self.assertEqual(result["turns"][:len(prefix)], prefix)
                patient.assert_not_called()
                self.assertEqual(doctor.call_count, 1 if expected == "natural_finish" else 2)

    def test_probe_runs_48_decisions_and_matched_short_paths_without_leaking_reference(self):
        source = {"messages": _messages("通用\n\n" + TEXTUAL_SOP_INSTRUCTION,
                                       {"dialogue": _dialogue(history(1)), "fields": LABELS, "remaining_questions": 31,
                                        "sop": MAPPING["knowledge"]}),
                  "seed": 5, "model": "fixture", "temperature": 0.1}
        inputs = {"source_sha256": "source", "setup": {"model_revision": "fixture", "endpoints": {"doctor": "loopback"}},
                  "plan": {"targets_sha256": "targets"}, "provenance": PROVENANCE,
                  "targets": {case: {"targets": []} for case in study.CASES}}
        representations, mappings = {}, {}
        for variant in study.EXPRESSIONS:
            representations[variant], mappings[variant] = render_expression(
                MAPPING["knowledge"], FROZEN_QWEN_SHA256, variant)

        def doctor(_endpoint, body, _enforced):
            payload = json.loads(body["messages"][1]["content"])
            self.assertNotIn("reference_facts", payload)
            is_prose = isinstance(payload.get("sop"), str)
            return {"outcome": "different_wording" if is_prose else "literal_repeat",
                    "private_transport": {"parsed_output": {"text": "疼吗？" if is_prose else "还有哪些问题？"}}}

        def review(result, *_args):
            return {"relation": "new" if result["outcome"] == "different_wording" else "repeat", "topic_changed": True}

        def short(_point, _result, condition, *_args):
            values = (0, .2, .5 if condition == "S2" else .2)
            return {"stop_reason": "followup_budget", "new_questions": 2,
                    "curve": [{"cqcr": value, "bounds": [value, value]} for value in values],
                    "following_five": {"cqcr_gain": values[-1] - values[1]}, "next_plus_five": {"cqcr_gain": values[-1]},
                    "coverage": {"questions": [], "unknown_components": [], "scoring_failed_turns": []},
                    "patient_errors": [], "patient_actor_flags": [], "patient_fidelity": {"status": "complete"}}

        with TemporaryDirectory() as directory:
            root = Path(directory)
            with (patch.object(study, "read_point", return_value=(source, history(1), "revision")),
                  patch.object(study, "run_request", side_effect=doctor) as requests,
                  patch.object(study, "next_judgement", side_effect=review),
                  patch.object(study, "continuation", side_effect=short) as followups):
                result = study.probe_expressions(inputs, root, None, representations, mappings, root, {"test": True})
            self.assertEqual(requests.call_count, 48)
            self.assertEqual(followups.call_count, 24)
            self.assertEqual(result["selected_expression"], "S2")
            self.assertTrue((root / "short-attribute-ledger.csv").is_file())
            self.assertIn("后五问", (root / "sop-expression.md").read_text())

    def test_alternative_requires_m1_success_and_identical_provenance(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            setup = {"models": {"doctor": "fixture"}, "endpoints": {"doctor": "loopback"},
                     "model_revision": "fixture", "sampling": {}, "seed": 1}
            _, s2 = render_expression(MAPPING["knowledge"], FROZEN_QWEN_SHA256, "S2")
            write_json(root / "sop-expression.json", {
                "schema": study.SCHEMA, "selected_expression": "S2",
                "stability": {"S2": {"passed": True, "qualifying_cases": list(study.CASES[:2]), "regression_cases": []}},
                "setup": setup, "source_provenance": PROVENANCE, "maximum_questions": 32,
                "input_source_sha256": "source", "targets_sha256": "target", "sop_expression_mappings": {"S2": s2},
            })
            m1 = {"passed": True, "case_id": study.M1_CASE, "questions": 32, "stop_reason": "budget_exhaustion",
                  "checks": {"actual_patient_reply": True}, "input_source_sha256": "source", "targets_sha256": "target"}
            write_json(root / "m1-end-to-end.json", m1)
            guidance, proof = runtime.validated_expression(root, setup, MAPPING, PROVENANCE, "target")
            self.assertIsInstance(guidance, str)
            self.assertEqual(proof["arm_presentations"]["M3"], "canonical_executable")
            write_json(root / "m1-end-to-end.json", {**m1, "passed": False})
            with self.assertRaisesRegex(ValueError, "验收"):
                runtime.validated_expression(root, setup, MAPPING, PROVENANCE, "target")

    def test_m1_resume_exercises_patient_terminal_scoring_and_full_report(self):
        prefix = history(31)
        payload = {"dialogue": _dialogue(prefix), "remaining_questions": 1, "fields": LABELS}
        recorded = {"action": "finish", "text": "请问现在伤口还疼吗？"}
        body = {"messages": _messages("原 M1 提示", payload)}
        target = {"targets": [{"target_id": "E001", "concept_id": FIELD, "definition": "疼痛",
                               "subject_label": "本次伤口", "scope": "current", "period": "current",
                               "components": [{"id": "presence", "definition": "疼痛存在性", "weight": 1}]}],
                  "target_sha256": "target-case", "reference_sha256": "case"}
        reference = {"id": "f1", "field": FIELD, "value": "疼", "state": "present", "scope": "current",
                     "temporal_status": "current", "scorable": True, "disclosure": "on_request"}
        setup = {"max_questions": 32, "seed": 5, "model_revision": "fixture", "timeout_seconds": 1,
                 "models": dict.fromkeys(("doctor", "judge", "patient"), "fixture"),
                 "endpoints": dict.fromkeys(("doctor", "judge", "patient"), "http://127.0.0.1:8001/v1"),
                 "max_tokens": {role: tokens for role, (_, tokens) in runtime.ROLES.items()}}
        inputs = {"source_sha256": "source-m1", "plan": {"targets_sha256": "targets"},
                  "setup": setup, "seeds": {study.M1_CASE: 5}, "knowledge": MAPPING["knowledge"],
                  "sop_input": SOURCE, "provenance": PROVENANCE, "targets": {study.M1_CASE: target},
                  "records": {(study.M1_CASE, "M1"): (
                      {"group": "fixture", "prefix_cqcr": 0.0},
                      {"dialogue": {"turns": prefix, "status": "failed", "initial_chart": []},
                       "reference_facts": [reference]}, "revision")}}
        patient_calls = []

        def model(_url, _model, messages, _timeout, _max_tokens, *, usage_observer, seed, **transport):
            from scripts.interviews.sop_mechanism_v2_review import REVIEW
            system, data = messages[0]["content"], json.loads(messages[1]["content"])
            usage_observer({"total_tokens": 5})
            if system == PATIENT_SYSTEM:
                patient_calls.append(data["dialogue"][-1]["turn_id"])
                return {"text": "疼。", "disclosures": [{"fact_id": "f1", "quote": "疼"}]}
            if system.startswith(DOCTOR_RECORD_RECOVERY):
                self.assertEqual(data["dialogue"][-1]["turn_id"], "T065")
                return {"summary": "患者自述疼痛。", "handoff": [],
                        "entries": [{"field": FIELD, "state": "present", "value": "疼", "scope": "current",
                                     "temporal_status": "current", "turn_ids": ["T065"]}]}
            if system == CAPTURE_PROMPT:
                return {"facts": [{"fact_id": "f1", "dialogue": {"status": "correct",
                                   "evidence": [{"turn_id": "T065", "quote": "疼"}]}}], "patient_claim_issues": []}
            if system == RECORD_PROMPT:
                return {"facts": [{"fact_id": "f1", "record": {"status": "correct",
                                   "evidence": [{"record_id": "entry_01", "quote": "疼"}]},
                                   "dialogue_support": [{"record_id": "entry_01", "turn_id": "T065", "quote": "疼"}],
                                   "chart_support": []}], "record_claim_issues": []}
            if system == CONTEXT_QUESTION_JUDGE:
                return {"matches": [{"component": "A001", "clause": "Q1", "scope": "matched"}]
                        if data["question"]["turn_id"] == "T064" else []}
            if system in REVIEW.values():
                options = {
                    "questions": {"grade": "useful"},
                    "handling": {"grade": "unhandled", "doctor_turn_id": None, "source_id": None,
                                 "spontaneous_turn_ids": [], "chart_ids": []},
                    "followups": {"grade": "none", "patient_turn_id": None},
                    "sufficiency": {"grade": "insufficient"},
                    "termination": {"grade": "uncertain"},
                    "patient": {"codes": ["ok"], "quote": None},
                }
                kind = next(key for key in options if REVIEW[key] == system)
                return {"rows": [{"id": key, **options[kind]} for key in data["items_to_review"]]}
            if "抽取为待审核原子事实" in system:
                return {"facts": []}
            self.fail("unexpected model stage")

        with TemporaryDirectory() as directory:
            root = Path(directory)
            p0, out = root / "p0", root / "study"
            write_json(p0 / "m1-closing-regression.json", {"source_sha256": "revision", "new_first_valid_index": 0})
            value = {"private_transport": {"request_body": json.dumps(body), "parsed_output": recorded}}
            write_json(p0 / "private" / "m1-replay-0.json",
                       {"identity": {"source_sha256": "revision"}, "value": value, "value_sha256": _digest(value)})
            with patch.object(runtime, "local_chat", side_effect=model):
                result = study.m1_episode(inputs, LABELS, p0, out, {"test": True})
            self.assertTrue(result["passed"], result)
            self.assertEqual(patient_calls, ["T064"])
            self.assertEqual(result["cqcr"], 1)
            self.assertEqual(result["record_scoring_status"], "complete")
            ledger = (out / "m1-ledgers" / "question_level_scores.csv").read_text()
            self.assertIn("T064", ledger)
            self.assertTrue((out / "m1-ledgers" / "component_level_scores.csv").is_file())
