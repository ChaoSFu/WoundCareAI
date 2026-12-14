"""Check that retrying an invalid judge rating reuses the frozen interview."""

import hashlib
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

from scripts.interviews import sop_dialogue_evaluation as evaluation
from scripts.interviews.offline_sop_pipeline import PipelineError
from scripts.interviews.sop_dialogue_evaluation import rescore_saved_dialogues, run_paired


class InterviewSopDialogueRescoreTest(unittest.TestCase):
    quote = "走路的时候疼"
    reviewed_name = "review/0001-01-with_sop.json"
    scored_name = "review/0001-01-without_sop.json"

    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        output = Path(temporary.name)
        self.source = output / "original"
        self.output = output / "rescored"
        self.case = {
            "case_id": "fixture01", "source_revision": "fixture-v1", "facts": [{
                "id": "F1", "field": "wound.pain", "state": "present", "value": self.quote,
                "scope": "current", "temporal_status": "current", "disclosure": "on_request", "scorable": True,
                "evidence": [{"segment_id": "source-2", "quote": self.quote}],
            }],
        }
        source_fields = {"fields": [{"id": "wound.pain", "label": "疼痛"}]}
        draft = {"steps": [], "closing": {"summary_prompt": "复述核对"}}
        client = Path(evaluation.__file__).with_name("offline_sop_pipeline.py")
        setup = {
            "repeats": 1, "max_turns": 3, "source_independence": "standardized_fixture",
            "judge_model": "fixture-judge", "request_timeout_seconds": 40, "max_tokens": {"judge": 3000},
            "endpoint_sha256": {"judge": hashlib.sha256(evaluation.DEFAULT_URL.encode()).hexdigest()},
            "code_sha256": {"offline_sop_pipeline.py": hashlib.sha256(client.read_bytes()).hexdigest(),
                            "sop_dialogue_scoring.py": "old-scoring-protocol"},
        }
        run_paired([self.case], source_fields, draft,
                   {"doctor": self.doctor, "patient": self.patient, "judge": self.initial_judge}, self.source, setup)
        self.before = {name: (self.source / name).read_bytes()
                       for name in ("run_plan.json", "report.json", "report.md", "run_metrics.csv",
                                    self.reviewed_name, self.scored_name)}

    def doctor(self, messages):
        request = json.loads(messages[1]["content"])
        has_answer = len(request["dialogue"]) > 1
        if "sop" in request and not has_answer:
            return {"action": "ask", "text": "伤口什么时候疼？"}
        return {"action": "finish", "text": "我先记到这里。", "record": {
            "summary": self.quote if has_answer else "疼痛待核实", "entries": [], "handoff": [],
        }}

    def patient(self, messages):
        request = json.loads(messages[1]["content"])
        if request["phase"] == "opening":
            return {"text": "您好。", "disclosures": []}
        return {"text": self.quote, "disclosures": [{"fact_id": "F1", "quote": self.quote}]}

    def initial_judge(self, messages):
        request = json.loads(messages[1]["content"])
        if any(turn["text"] == self.quote for turn in request["dialogue"]):
            raise PipelineError("初次评分失败")
        missing = {"status": "missing", "evidence": []}
        return {"facts": [{"fact_id": "F1", "dialogue": missing, "record": missing}],
                "patient_claim_issues": [], "record_claim_issues": []}

    def replacement_judge(self, messages):
        request = json.loads(messages[1]["content"])
        answer = next(turn for turn in request["dialogue"] if turn["role"] == "patient" and turn["text"] == self.quote)
        self.assertNotIn("arm", request)
        self.assertNotIn("scoring_error", request)
        return {"facts": [{"fact_id": "F1",
                           "dialogue": {"status": "correct", "evidence": [
                               {"turn_id": answer["turn_id"], "quote": self.quote}]},
                           "record": {"status": "correct", "evidence": [
                               {"record_id": "summary", "quote": self.quote}]}}],
                "patient_claim_issues": [], "record_claim_issues": []}

    def assert_source_unchanged(self):
        for name, original in self.before.items():
            self.assertEqual((self.source / name).read_bytes(), original, name)

    def test_rescores_only_failed_judge_and_preserves_original_dialogues(self):
        judge = Mock(side_effect=self.replacement_judge)

        report = rescore_saved_dialogues(self.source, self.output, judge)

        judge.assert_called_once()
        self.assert_source_unchanged()
        self.assertEqual(report, json.loads((self.output / "report.json").read_text()))
        self.assertEqual(report["paired"]["capture_rate"]["paired_runs"], 1)
        self.assertEqual(report["paired"]["capture_rate"]["difference_pp"], 100)
        self.assertEqual(json.loads((self.output / self.scored_name).read_text()),
                         json.loads(self.before[self.scored_name]))
        self.assertFalse((self.output / "run_plan.json").exists())
        self.assertEqual(report["rescore"]["attempted"], 1)
        self.assertEqual(report["rescore"]["recovered"], 1)
        original = json.loads(self.before[self.reviewed_name])
        review = json.loads((self.output / self.reviewed_name).read_text())
        for key in ("dialogue", "reference_facts", "field_labels", "source_revision"):
            self.assertEqual(review[key], original[key], key)
        for key in ("status", "stop_reason", "failure_stage", "questions", "run_seconds"):
            self.assertEqual(review["metrics"][key], original["metrics"][key], key)
        self.assertIsNone(review["scoring_error"])
        self.assertEqual(review["scoring"]["correct_capture"], 1)

    def test_failed_rescore_keeps_missing_score_and_records_new_diagnostic(self):
        judge = Mock(side_effect=PipelineError("本次复评仍失败"))

        report = rescore_saved_dialogues(self.source, self.output, judge)

        judge.assert_called_once()
        self.assert_source_unchanged()
        review = json.loads((self.output / self.reviewed_name).read_text())
        self.assertIsNone(review["scoring"])
        self.assertTrue(review["metrics"]["scoring_failure"])
        self.assertIsNone(review["metrics"]["measures"])
        self.assertIn("本次复评仍失败", review["scoring_error"])
        self.assertEqual(review["original_scoring_error"], "初次评分失败")
        self.assertEqual(report["paired"]["capture_rate"]["paired_runs"], 0)

    def test_checkpoint_metrics_must_match_the_source_report_before_any_rescore(self):
        checkpoint = self.source / self.scored_name
        original = json.loads(checkpoint.read_text())
        original["metrics"]["run_seconds"] += 1
        checkpoint.write_text(json.dumps(original, ensure_ascii=False))
        judge = Mock()

        with self.assertRaises(ValueError):
            rescore_saved_dialogues(self.source, self.output, judge)

        judge.assert_not_called()

    def test_revised_protocol_scores_all_saved_dialogues(self):
        def new_judge(messages):
            request = json.loads(messages[1]["content"])
            if any(turn["text"] == self.quote for turn in request["dialogue"]):
                return self.replacement_judge(messages)
            return self.initial_judge(messages)

        judge = Mock(side_effect=new_judge)
        report = rescore_saved_dialogues(self.source, self.output, judge, all_dialogues=True)

        self.assert_source_unchanged()
        self.assertEqual(judge.call_count, 2)
        self.assertEqual(report["rescore"]["scope"], "all")
        self.assertEqual(report["rescore"]["attempted"], 2)
        self.assertEqual(report["rescore"]["scored"], 2)
        self.assertEqual(report["rescore"]["recovered"], 1)

    def test_cli_requires_all_to_use_a_revised_scorer(self):
        args = ["evaluation", "rescore", "--report-dir", str(self.source), "--out", str(self.output),
                "--llm-base-url", evaluation.DEFAULT_URL]

        def judge(url, model, messages, timeout, max_tokens):
            self.assertEqual((url, model, timeout, max_tokens), (evaluation.DEFAULT_URL, "fixture-judge", 40, 3000))
            request = json.loads(messages[1]["content"])
            if any(turn["text"] == self.quote for turn in request["dialogue"]):
                return self.replacement_judge(messages)
            return self.initial_judge(messages)

        with patch.object(evaluation, "local_chat", side_effect=judge) as model:
            with patch.object(sys, "argv", args), self.assertRaises(SystemExit):
                evaluation.main()
            model.assert_not_called()
            with patch.object(sys, "argv", [*args, "--all"]):
                evaluation.main()
            self.assertEqual(model.call_count, 2)
        self.assert_source_unchanged()
