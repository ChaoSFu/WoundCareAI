"""Check paired natural-dialogue input isolation and evidence-based scoring."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.interviews.sop_dialogue_adjudication import export_blind_review
from scripts.interviews.sop_dialogue_evaluation import run_experiment, run_paired, study_arms, summarize
from scripts.interviews.sop_dialogue_runtime import run_dialogue
from scripts.interviews.sop_dialogue_scoring import DialogueScoringError, score_dialogue


class InterviewSopDialogueEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.case = {
            "case_id": "fixture01", "source_revision": "fixture-only", "facts": [{
                "id": "F1", "field": "wound.pain", "state": "present", "value": "走路的时候疼",
                "scope": "current", "temporal_status": "current", "disclosure": "on_request", "scorable": True,
                "evidence": [{"segment_id": "source-2", "quote": "走路的时候疼"}],
            }],
        }
        self.source = {"fields": [{"id": "wound.pain", "label": "疼痛"}]}
        self.draft = {"steps": [], "closing": {"summary_prompt": "复述核对"}}

    def patient(self, messages):
        request = json.loads(messages[1]["content"])
        self.assertNotIn("sop", request)
        if request["phase"] == "opening":
            self.assertEqual(request["facts"], [])
            return {"text": "您好。", "disclosures": []}
        self.assertEqual(request["facts"][0]["value"], "走路的时候疼")
        self.assertNotIn("evidence", request["facts"][0])
        return {"text": "走路的时候疼。", "disclosures": [{"fact_id": "F1", "quote": "走路的时候疼"}]}

    def doctor(self, messages):
        request = json.loads(messages[1]["content"])
        self.assertNotIn("facts", request)
        self.assertNotIn("source-2", messages[1]["content"])
        self.assertNotIn("disclosures", messages[1]["content"])
        if "sop" in request and len(request["dialogue"]) == 1:
            return {"action": "ask", "text": "这处伤口在什么情况下疼？"}
        summary = "走路的时候疼" if len(request["dialogue"]) > 1 else "疼痛尚未确认"
        return {"action": "finish", "text": "我先记录到这里。",
                "record": {"summary": summary, "entries": [], "handoff": []}}

    def judge(self, messages):
        request = json.loads(messages[1]["content"])
        self.assertEqual(set(request), {"reference_facts", "dialogue", "final_record"})
        self.assertNotIn("disclosures", messages[1]["content"])
        missing = {"status": "missing", "evidence": []}
        with_evidence = any(turn["turn_id"] == "T003" and turn["role"] == "patient" for turn in request["dialogue"])
        dialogue = {"status": "correct", "evidence": [{"turn_id": "T003", "quote": "走路的时候疼"}]}
        record = {"status": "correct", "evidence": [{"record_id": "summary", "quote": "走路的时候疼"}]}
        return {"facts": [{"fact_id": "F1", "dialogue": dialogue if with_evidence else missing,
                           "record": record if with_evidence else missing}],
                "patient_claim_issues": [], "record_claim_issues": []}

    def test_pipeline_counts_both_arms_and_leaves_source_quotes_out_of_summary(self):
        initial_closing_questions = []

        def doctor(messages):
            result = self.doctor(messages)
            request = json.loads(messages[1]["content"])
            if "sop" in request and result["action"] == "finish" and not initial_closing_questions:
                result["text"] = "还有哪里不舒服吗？"
                initial_closing_questions.append(True)
            return result

        def patient(messages):
            result = self.patient(messages)
            if result["disclosures"]:
                result["disclosures"].append({"fact_id": "unavailable", "quote": "走路的时候疼"})
            return result

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = run_paired([self.case], self.source, self.draft,
                                {"doctor": doctor, "patient": patient, "judge": self.judge}, root,
                                {"repeats": 1, "max_turns": 2, "source_independence": "same_generation_batch"})
            self.assertEqual(report["arms"]["without_sop"]["capture_rate"], 0)
            self.assertEqual(report["arms"]["with_sop"]["capture_rate"], 1)
            self.assertEqual(report["arms"]["without_sop"]["natural_finishes"], 1)
            self.assertEqual(report["arms"]["with_sop"]["budget_finishes"], 1)
            self.assertEqual(report["arms"]["with_sop"]["dialogues_completed"], 1)
            self.assertEqual(report["arms"]["with_sop"]["completed_and_scored"], 1)
            self.assertEqual(report["paired"]["capture_rate"]["difference_pp"], 100)
            with (root / "run_metrics.csv").open(encoding="utf-8-sig", newline="") as file:
                rows = {row["arm"]: row for row in csv.DictReader(file)}
            self.assertEqual(rows["with_sop"]["stop_reason"], "budget_forced_close")
            self.assertEqual(rows["with_sop"]["patient_validation_retries"], "0")
            self.assertEqual(rows["with_sop"]["judge_validation_retries"], "0")
            self.assertEqual(rows["with_sop"]["patient_disclosures_discarded"], "1")
            self.assertEqual(rows["with_sop"]["doctor_validation_retries"], "1")
            self.assertEqual(rows["with_sop"]["doctor_finish_question_retries"], "1")
            self.assertEqual(rows["with_sop"]["questions"], "1")
            self.assertNotIn("走路的时候疼", (root / "report.json").read_text())
            self.assertIn("走路的时候疼", (root / "review/0001-01-with_sop.json").read_text())

    def test_scoring_refuses_doctor_quote_as_patient_evidence(self):
        dialogue = run_dialogue(self.case, {"wound.pain": "疼痛"}, self.draft, self.doctor, self.patient)

        def bad_judge(messages):
            result = self.judge(messages)
            result["facts"][0]["dialogue"]["evidence"] = [{"turn_id": "T002", "quote": "这处伤口"}]
            return result

        with self.assertRaises(DialogueScoringError):
            score_dialogue(self.case, dialogue, bad_judge)

    def test_repeat_guard_finishes_are_counted_separately(self):
        row = {"status": "completed", "stop_reason": "repeat_guard_close", "questions": 2,
               "scoring_failure": False, "doctor_repeat_close_attempts": 1,
               "measures": {"capture_rate": 0.5, "record_rate": 0.5,
                            "patient_unsupported": 0, "summary_unsupported": 0}}
        report = summarize([row])
        self.assertEqual(report["dialogues_completed"], 1)
        self.assertEqual(report["completed_and_scored"], 1)
        self.assertEqual(report["repeat_guard_finishes"], 1)
        self.assertEqual(report["natural_finishes"], 0)
        self.assertEqual(report["budget_finishes"], 0)
        self.assertEqual(report["doctor_repeat_close_attempts"], 1)

    def test_study_shares_opening_and_removes_only_conditions(self):
        draft = {**self.draft, "steps": [{"id": "follow", "kind": "detail", "prompts": {"wound.pain": "哪里疼？"},
                                         "reuse_confirmed": True, "when": [{"field": "wound.pain", "test": "present"}]}]}
        arms, contrasts = study_arms({"qwen": draft, "codex": self.draft, "fixed_checklist": self.draft}, "qwen", "study")
        self.assertEqual({key: value for key, value in draft["steps"][0].items() if key != "when"},
                         arms["qwen_without_conditions"]["steps"][0])
        self.assertIn("when", draft["steps"][0])
        openings = []

        def patient(messages):
            if json.loads(messages[1]["content"])["phase"] == "opening":
                openings.append(1)
            return self.patient(messages)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            report = run_experiment([self.case], self.source, arms, contrasts,
                                    {"doctor": self.doctor, "patient": patient, "judge": self.judge}, root / "run",
                                    {"repeats": 1, "max_turns": 3, "source_independence": "standardized_fixture"})
            self.assertEqual(len(openings), 1)
            self.assertEqual(len(report["arms"]), 5)
            self.assertEqual(report["contrasts"]["conditions"]["capture_rate"]["paired_runs"], 1)
            self.assertEqual(export_blind_review(root / "run", root / "blind", 123)["runs"], 5)

    def test_resume_reuses_finished_rows_and_same_initial_utterance(self):
        arms, contrasts = study_arms({"qwen": self.draft}, "qwen", "pair")
        setup = {"repeats": 1, "max_turns": 3, "source_independence": "standardized_fixture"}
        calls = []

        def judge(messages):
            calls.append(1)
            if len(calls) == 2:
                raise KeyboardInterrupt
            return self.judge(messages)

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            with self.assertRaises(KeyboardInterrupt):
                run_experiment([self.case], self.source, arms, contrasts,
                               {"doctor": self.doctor, "patient": self.patient, "judge": judge}, root, setup)
            private, = (root / "review").glob("*.json")
            old_checkpoint = private.read_bytes()
            report = json.loads((root / "report.json").read_text())
            self.assertEqual(report["paired"]["capture_rate"]["missing_pairs"], 1)

            def patient(messages):
                self.assertEqual(json.loads(messages[1]["content"])["phase"], "reply")
                return self.patient(messages)

            report = run_experiment([self.case], self.source, arms, contrasts,
                                    {"doctor": self.doctor, "patient": patient, "judge": judge}, root, setup,
                                    resume=True)
            self.assertEqual(private.read_bytes(), old_checkpoint)
            self.assertEqual(len(calls), 3)
            self.assertEqual(report["phase"], "finished")
            self.assertEqual(report["paired"]["capture_rate"]["paired_runs"], 1)
            with self.assertRaisesRegex(ValueError, "续跑须使用"):
                run_experiment([self.case], self.source, arms, contrasts, {}, root, {**setup, "max_turns": 4},
                               resume=True)

    def test_applicable_chart_counts_as_record_only(self):
        def doctor(messages):
            chart, = json.loads(messages[1]["content"])["initial_chart"]
            self.assertNotIn("applicable_to_current_visit", chart)
            return {"action": "finish", "text": "我先记录到这里。", "record": {
                "summary": "走路的时候疼", "entries": [{"field": "wound.pain", "state": "present",
                "value": "走路的时候疼", "scope": "current", "temporal_status": "current", "turn_ids": ["C001"]}],
                "handoff": [],
            }}

        def judge(messages):
            payload = json.loads(messages[1]["content"])
            self.assertNotIn("applicable_to_current_visit", payload["initial_chart"][0])
            return {"facts": [{"fact_id": "F1", "dialogue": {"status": "missing", "evidence": []},
                               "record": {"status": "correct", "evidence": [{"record_id": "entry_01", "quote": "走路的时候疼"}]},
                               "chart_support": [{"chart_id": "C001", "record_id": "entry_01", "quote": "走路的时候疼"}]}],
                    "patient_claim_issues": [], "record_claim_issues": []}

        for applicable in (True, False):
            with self.subTest(applicable=applicable):
                case = {**self.case, "initial_chart": [{"field": "wound.pain", "state": "present", "value": "走路的时候疼",
                        "scope": "current" if applicable else "other_wound", "temporal_status": "current",
                        "applicable_to_current_visit": applicable}]}
                dialogue = run_dialogue(case, {"wound.pain": "疼痛"}, self.draft, doctor, self.patient)
                scores = score_dialogue(case, dialogue, judge)
                self.assertEqual(scores["correct_capture"], 0)
                self.assertEqual(scores["chart_supported_record"], int(applicable))
                self.assertEqual(scores["correct_record"], int(applicable))


if __name__ == "__main__":
    unittest.main()
