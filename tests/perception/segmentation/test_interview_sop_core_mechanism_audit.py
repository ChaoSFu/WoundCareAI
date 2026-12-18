import json
import tempfile
import unittest
from pathlib import Path

from scripts.interviews import sop_core_mechanism_audit as audit
from scripts.interviews.sop_independent_scoring import _digest, score_capture
from scripts.interviews.sop_evaluation import read_frozen


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


class CoreMechanismAuditTest(unittest.TestCase):
    def setUp(self):
        self.fact = {"id": "fixture_fact", "field": "wound.pain", "scorable": True, "state": "present",
                     "value": "合成病例疼痛", "scope": "current", "temporal_status": "current", "evidence": []}
        self.mapping = {"source_sop_sha256": "synthetic", "knowledge": {"steps": []}, "rules": [
            {"source_step_id": "P1", "executable_rule_id": "S01.01", "kind": "collect",
             "field": "wound.pain", "original_prompt": "您疼吗？", "reuse_confirmed": False}],
            "closing_rule": {"source_step_id": "closing", "executable_rule_id": "CLOSE.CONFIRM",
                             "original_prompt": "还有补充吗？"}}
        self.dialogue = {"status": "completed", "stop_reason": "loop_guard", "initial_chart": [],
                         "turns": [
                             {"turn_id": "T001", "role": "patient", "action": "opening", "text": "您好"},
                             {"turn_id": "T002", "role": "doctor", "action": "ask", "text": "您疼吗？"},
                             {"turn_id": "T003", "role": "patient", "action": "reply", "text": "合成病例疼痛"},
                             {"turn_id": "T004", "role": "doctor", "action": "ask", "text": "您疼吗？"},
                             {"turn_id": "T005", "role": "patient", "action": "reply", "text": "合成病例疼痛"}],
                         "doctor_flags": [{"code": "doctor_response_retried", "reason": "doctor_repeated_question"}]}
        self.row = {"case": 1, "repeat": 1, "arm": "M2", "status": "completed", "stop_reason": "loop_guard",
                    "reference_sha256": _digest([self.fact]), "measures": {"correct_capture": 1, "questions": 2,
                    "eligible": 1}, "cumulative_capture": [0, 1, 1],
                    "questions": [{"turn_id": "T002", "question_number": 1},
                                  {"turn_id": "T004", "question_number": 2}],
                    "facts": [{"number": 1, "field": "wound.pain", "automatic_capture_grade": "correct",
                               "first_cited_at_question": 1, "scorer_evidence_turns": ["T003"]}]}
        cap = score_capture({"facts": [self.fact]}, self.dialogue, lambda _: {"facts": [{
            "fact_id": self.fact["id"], "dialogue": {"status": "correct", "evidence": [
                {"turn_id": "T003", "quote": "合成病例疼痛"}]}}], "patient_claim_issues": []}, judge_model="fixture")
        self.run = {"case": 1, "repeat": 1, "arm": "M2", "seed": 3, "case_id": "fixture",
                    "dialogue": self.dialogue, "reference_facts": [self.fact], "capture": cap}
        self.plan = {"cases": [{"case_id": "fixture"}], "setup": {"max_questions": 25},
                     "scenes": [{"case": 1, "repeat": 1, "order": ["M2"], "seed": 3}]}

    def source(self, root):
        write(root / "run_plan.json", self.plan)
        write(root / "report.json", {"plan": self.plan, "runs": [self.row]})
        write(root / "sop_mapping.json", self.mapping)
        write(root / "knowledge_consistency.json", {"source_sop_sha256": "synthetic",
                                                   "m2_m3_shared_knowledge_sha256": _digest(self.mapping["knowledge"])})
        write(root / "review/0001-01-M2.json", self.run)

    def test_historical_loop_audit_and_missing_record(self):
        with tempfile.TemporaryDirectory() as temp:
            source, out = Path(temp) / "original", Path(temp) / "audit"
            self.source(source)
            original_sha = read_frozen(source / "review/0001-01-M2.json")[1]
            report = audit.audit(source, out)
            self.assertEqual(read_frozen(source / "review/0001-01-M2.json")[1], original_sha)
            self.assertEqual(report["scenes"], 1)
            self.assertEqual(report["stop_reason_counts"]["M2"], {"loop_guard": 1})
            self.assertEqual(report["carry_forward_auc_facts_times_questions"]["M2"], 24.5)
            point = next(item for item in report["budget_points"] if item["budget"] == 5)
            self.assertEqual(point["carry_forward_mean_correct"], 1)
            self.assertIsNone(point["observed_conditional_mean_correct"])
            self.assertEqual(point["carried_scored_runs"], 1)
            self.assertEqual(report["record"]["arms"]["M2"]["supported_coverage_worst_best_all_plan"], [0, 1])
            denominators = report["denominators"]
            self.assertEqual(denominators["arms"]["M2"]["capture_coverage_scored_runs"], 1)
            self.assertEqual(denominators["all_arm_record_coverage_scored"]["case_rounds"], 0)
            self.assertEqual(denominators["all_arm_program_completed_and_double_scored"]["case_rounds"], 0)
            self.assertIn("所有计划组证据支持终稿覆盖均有分 0/1", (out / "mechanism_audit.md").read_text(encoding="utf-8"))
            case = read_frozen(out / "loop_failure_analysis.json")[0]["runs"][0]
            self.assertEqual(case["rejected_output_availability"], "not_saved_in_checkpoint")
            self.assertTrue(case["last_two_accepted_exact_repeat"])
            self.assertEqual(case["questions"][0]["source_template_exact_matches"][0]["source_step_id"], "P1")
            self.assertEqual(case["remaining_questions"], 23)
            self.assertEqual(case["attempts"], None)
            loss = read_frozen(out / "record_loss_detail.json")[0]["facts"][0]
            self.assertEqual(loss["candidate_loss_codes"], ["unresolved_requires_review"])
            self.assertIsNone(loss["retained"])
            self.assertIsNone(loss["capture_turn_not_linked_in_cited_record"])

    def test_replay_disallows_mutating_original_capture_or_record(self):
        with tempfile.TemporaryDirectory() as temp:
            source, replay, out = [Path(temp) / name for name in ("source", "replay", "out")]
            self.source(source)
            write(replay / "report.json", {"plan": self.plan, "runs": [self.row], "record_replay": {
                "source_report_sha256": read_frozen(source / "report.json")[1],
                "source_run_plan_sha256": read_frozen(source / "run_plan.json")[1]}})
            record_run = {**self.run, "reference_facts": [], "record_replay": {
                "source_checkpoint_sha256": read_frozen(source / "review/0001-01-M2.json")[1]}}
            write(replay / "review/0001-01-M2.json", record_run)
            with self.assertRaisesRegex(ValueError, "修改了冻结内容"):
                audit.audit(source, out, replay)
            self.assertFalse(out.exists())

    def test_state_contribution_and_handoff_are_candidates(self):
        state = {"concept_id": "wound.pain", "wound_scope": "current", "applicability": "applicable",
                 "assertion": "present", "completeness": "complete", "evidence_refs": [{"turn_id": "T003"}]}
        turn = {**self.dialogue["turns"][1], "source_step_id": "P1", "executable_rule_id": "S01.01",
                "target_field": "wound.pain"}
        dialogue = {**self.dialogue, "turns": [self.dialogue["turns"][0], turn, *self.dialogue["turns"][2:]],
                    "states": [state], "trace": [{"action": "ask", "turn_id": "T002", "target_field": "wound.pain",
                                                  "executable_rule_id": "S01.01", "state_before": [state]}],
                    "handoff": [{"field": "wound.pain", "reason": "required_capture_unresolved"}]}
        detail = audit.execution_detail({**self.row, "arm": "M3"}, {**self.run, "dialogue": dialogue}, self.mapping)
        self.assertEqual(detail["first_cited_correct_facts_by_question_kind"], {"collect": 1})
        self.assertEqual(detail["confirmed_field_questions"][0]["source_reuse_confirmed"], False)
        self.assertTrue(detail["handoff"][0]["captured_but_handed_off_candidate"])


    def test_static_state_is_unassessed(self):
        dialogue = {**self.dialogue, "states": None, "handoff": None, "trace": [
            {"action": "ask", "turn_id": "T002", "target_field": "wound.pain", "executable_rule_id": "S01.01"}]}
        detail = audit.execution_detail({**self.row, "arm": "M3_static"},
                                        {**self.run, "dialogue": dialogue}, self.mapping)
        self.assertFalse(detail["state_assessed"])
        self.assertIsNone(detail["handoff"])
        self.assertIsNone(detail["final_states"])
        self.assertEqual(detail["asked_by_kind"], {"collect": 1})

    def test_wrong_scope_and_missing_evidence_are_review_candidates(self):
        record = {"summary": "", "entries": [{"field": "wound.pain", "state": "present",
                  "value": "合成病例疼痛", "scope": "other_wound", "temporal_status": "current", "turn_ids": []}]}
        score = {"fact_ratings": [{"fact_id": self.fact["id"], "record": {"status": "correct",
                 "evidence": [{"record_id": "entry_01", "quote": "合成病例疼痛"}]},
                 "rating_status": "complete", "supported_record_status": "unsupported", "dialogue_support": []}]}
        fact = audit._record_loss(self.run, {**self.run, "doctor_record": record, "record_score": score})[0]
        self.assertEqual(fact["candidate_loss_codes"], ["wrong_scope", "missing_evidence_reference"])
        self.assertFalse(fact["retained"])

    def test_state_mismatch_and_capture_link_are_independent_diagnostics(self):
        cases = [
            ("uncertain", "T003", "unsupported", ["reference_state_mismatch"], False),
            ("present", "T005", "correct", [], True),
        ]
        for state, referenced_turn, supported, codes, unlinked in cases:
            with self.subTest(state=state):
                record = {"summary": "", "entries": [{"field": self.fact["field"], "state": state,
                          "value": self.fact["value"], "scope": "current", "temporal_status": "current",
                          "turn_ids": [referenced_turn]}]}
                score = {"fact_ratings": [{"fact_id": self.fact["id"], "record": {"status": "correct",
                         "evidence": [{"record_id": "entry_01", "quote": self.fact["value"]}]},
                         "rating_status": "complete", "supported_record_status": supported,
                         "dialogue_support": [{"record_id": "entry_01", "turn_id": referenced_turn,
                                               "quote": self.fact["value"]}]}]}
                result = audit._record_loss(self.run, {**self.run, "doctor_record": record,
                                                       "record_score": score})[0]
                self.assertEqual(result["candidate_loss_codes"], codes)
                self.assertIs(result["capture_turn_not_linked_in_cited_record"], unlinked)
                self.assertEqual(result["supported_record_status"], supported)
                self.assertEqual(result["retained"], supported == "correct")

    def test_denominators_keep_scored_failure_and_partial_record_distinct(self):
        cases = [{"case_id": name} for name in ("paired", "failed_but_scored", "partial_record")]
        plan = {"cases": cases, "setup": {"seed": 5}, "scenes": [
            {"case": case, "repeat": 1, "order": ["M2", "M3"]} for case in range(1, 4)
        ]}
        runs = []
        for case, arm, status, record_rate in (
                (1, "M2", "completed", .5), (1, "M3", "completed", .8),
                (2, "M2", "failed", 0), (2, "M3", "completed", 0),
                (3, "M2", "completed", None), (3, "M3", "completed", .5)):
            row = {**self.row, "case": case, "arm": arm, "status": status}
            capture = {**self.run["capture"], "patient_claim_issue_status": "partial"}
            record = {"doctor_record": {}, "record_score": {"record_rate": record_rate,
                      "record_fact_rating_status": "complete" if record_rate is not None else "partial",
                      "record_claim_issue_status": "complete", "record_support_complete": record_rate is not None}}
            runs.append((row, {**self.run, "capture": capture}, record, "digest"))

        report = audit.denominator_summary(plan, runs)
        common = report["all_arm_record_coverage_scored"]
        self.assertEqual([(r["case_id"], r["repeat"]) for r in common["members"]], [("paired", 1), ("failed_but_scored", 1)])
        completed = report["all_arm_program_completed_and_double_scored"]
        self.assertEqual(completed["members"], [{"case": 1, "case_id": "paired", "repeat": 1}])
        self.assertEqual(report["arms"]["M2"]["planned_cases"], 3)
        self.assertEqual(report["arms"]["M2"]["attempted_runs"], 3)
        self.assertEqual(report["arms"]["M2"]["program_completed_runs"], 2)
        stages = report["arms"]["M2"]["scoring_stage_status_counts"]
        self.assertEqual(stages["record_facts"], {"complete": 2, "partial": 1, "failed": 0, "unavailable": 0})
        self.assertEqual(stages["record_claims"]["complete"], 3)
        self.assertEqual(stages["patient_claims"]["partial"], 3)
        comparison = report["paired_contrasts"]["M3_minus_M2"]
        self.assertEqual(comparison["capture_rate"]["paired_cohort"]["case_rounds"], 3)
        effect = comparison["record_rate"]
        self.assertEqual(effect["paired_cohort"], common)
        self.assertEqual(effect["unavailable_pair_cohort"]["members"][0]["case_id"], "partial_record")
        self.assertAlmostEqual(effect["difference_pp"], 15)
        self.assertAlmostEqual(effect["bounded_difference_pp"][0], -20 / 3)
        self.assertAlmostEqual(effect["bounded_difference_pp"][1], 80 / 3)

    def test_phase_cost_only_reports_archived_role_detail(self):
        call_log = [
            {"role": "doctor", "usage": {"total_tokens": 3}, "elapsed_seconds": 1},
            {"role": "extractor", "usage": None, "elapsed_seconds": .5},
            {"role": "record", "usage": {"total_tokens": 7}, "elapsed_seconds": .5},
            {"role": "capture_judge", "usage": {"total_tokens": 100}, "elapsed_seconds": 5},
            {"role": "case_judge", "usage": {"total_tokens": 200}, "elapsed_seconds": 4},
            {"role": "patient", "usage": {"total_tokens": 300}, "elapsed_seconds": 3},
        ]
        archived = {**self.run, "runtime_metrics": {"model_calls_detail": call_log}}
        old = {**self.run, "runtime_metrics": {"total_tokens": 9_999}}
        runs = [(self.row, archived, archived, "new"), ({**self.row, "arm": "M3"}, old, old, "old")]
        report = audit.phase_inference_cost(runs)
        phases = report["M2"]["phases"]
        self.assertEqual(phases["deployment_inference_proxy"], {"calls_in_saved_details": 3,
            "calls_reporting_total_tokens": 2, "observed_total_tokens": 10,
            "complete_total_tokens": None, "complete_elapsed_call_seconds": 2})
        self.assertEqual(phases["capture_scoring"]["complete_total_tokens"], 100)
        self.assertEqual(phases["case_annotation"]["complete_total_tokens"], 200)
        self.assertEqual(phases["simulated_patient_reply"]["complete_total_tokens"], 300)
        self.assertEqual(phases["record_scoring"]["complete_total_tokens"], 0)
        self.assertIsNone(report["M3"]["phases"]["deployment_inference_proxy"]["complete_total_tokens"])
        self.assertIsNone(report["M3"]["phases"]["deployment_inference_proxy"]["calls_in_saved_details"])
