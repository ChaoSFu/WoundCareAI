"""Check that retrying an invalid judge rating reuses the frozen interview."""

import csv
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
from scripts.interviews.sop_dialogue_reference import export_reference_review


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

    def test_reviewed_reference_applies_to_each_arm_without_regenerating_dialogue(self):
        reference_review = self.output.parent / "reference_review.csv"
        export_reference_review(reference_review, [self.case])
        with reference_review.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        rows[0].update(decision="context", reviewer="R01")
        with reference_review.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)

        def judge(messages):
            payload = json.loads(messages[1]["content"])
            self.assertEqual([(fact["id"], fact["scorable"]) for fact in payload["reference_facts"]], [("F1", False)])
            return {"facts": [], "patient_claim_issues": [], "record_claim_issues": []}

        blind_judge = Mock(side_effect=judge)
        report = rescore_saved_dialogues(self.source, self.output, blind_judge, all_dialogues=True,
                                         reference_review=reference_review)

        self.assert_source_unchanged()
        self.assertEqual(blind_judge.call_count, 2)
        self.assertEqual(report["rescore"]["reference_review"], {
            "sha256": hashlib.sha256(reference_review.read_bytes()).hexdigest(), "cases_without_core": 1,
        })
        self.assertEqual(report["rescore"]["scored"], 0)
        self.assertEqual(report["paired"]["capture_rate"]["planned_pairs"], 1)
        for name in (self.reviewed_name, self.scored_name):
            review = json.loads((self.output / name).read_text())
            self.assertEqual(review["dialogue"], json.loads(self.before[name])["dialogue"])
            self.assertEqual(review["reference_review"]["context"], 1)
            self.assertFalse(review["reference_facts"][0]["scorable"])
            self.assertEqual(review["metrics"]["measures"]["eligible"], 0)
        self.assertIn("话轮来自原病例包运行", (self.output / "report.md").read_text())

    def test_revised_reference_requires_all_arms_to_share_source_facts(self):
        reference_review = self.output.parent / "reference_review.csv"
        export_reference_review(reference_review, [self.case])
        judge = Mock()
        with self.assertRaisesRegex(ValueError, "须加 --all"):
            rescore_saved_dialogues(self.source, self.output, judge, reference_review=reference_review)

        checkpoint = self.source / self.scored_name
        record = json.loads(checkpoint.read_text())
        record["reference_facts"][0]["value"] = "不同事实"
        checkpoint.write_text(json.dumps(record), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "各场的原参考事实不一致"):
            rescore_saved_dialogues(self.source, self.output, judge, all_dialogues=True,
                                     reference_review=reference_review)

        judge.assert_not_called()
        self.assertFalse(self.output.exists())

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

    def test_cli_dialogue_evidence_repair_only_rescores_the_failed_session(self):
        args = ["evaluation", "rescore", "--report-dir", str(self.source), "--out", str(self.output),
                "--llm-base-url", evaluation.DEFAULT_URL, "--repair-dialogue-evidence"]
        initial = None

        def judge(url, model, messages, timeout, max_tokens):
            nonlocal initial
            self.assertEqual((url, model, timeout, max_tokens), (evaluation.DEFAULT_URL, "fixture-judge", 40, 3000))
            request = json.loads(messages[1]["content"])
            if "reference_facts" in request:
                verdict = self.replacement_judge(messages)
                initial = verdict["facts"][0]["dialogue"]
                verdict["facts"][0]["dialogue"] = {"status": "correct", "evidence": [
                    {"turn_id": initial["evidence"][0]["turn_id"], "quote": "不存在的引文"},
                ]}
                return verdict
            self.assertEqual(set(request), {"reference_fact", "dialogue"})
            self.assertEqual(request["reference_fact"]["id"], "F1")
            return {"dialogue": initial}

        with patch.object(evaluation, "local_chat", side_effect=judge) as model, patch.object(sys, "argv", args):
            evaluation.main()
            self.assertEqual(model.call_count, 2)

        self.assert_source_unchanged()
        report = json.loads((self.output / "report.json").read_text())
        self.assertEqual(report["rescore"]["attempted"], 1)
        self.assertEqual(report["rescore"]["recovered"], 1)
        self.assertTrue(report["rescore"]["repair_dialogue_evidence"])
        self.assertEqual(report["rescore"]["repaired_dialogue_ratings"], 1)
        self.assertEqual(json.loads((self.output / self.scored_name).read_text()),
                         json.loads(self.before[self.scored_name]))

    def test_closing_recovery_generates_only_the_record_from_saved_dialogue(self):
        source = self.output.parent / "interrupted"
        setup = json.loads(self.before["run_plan.json"])["setup"]
        setup.update(doctor_model="fixture-doctor", max_tokens={**setup["max_tokens"], "doctor": 1800})
        setup["endpoint_sha256"]["doctor"] = setup["endpoint_sha256"]["judge"]
        fields = {"fields": [{"id": "wound.pain", "label": "疼痛"}]}
        draft = {"steps": [], "closing": {"summary_prompt": "复述核对"}}

        def doctor(messages):
            reply = self.doctor(messages)
            request = json.loads(messages[1]["content"])
            if reply["action"] == "finish" and "sop" in request:
                return {**reply, "text": "请您确认一下还有哪里疼？"}
            return reply

        run_paired([self.case], fields, draft, {"doctor": doctor, "patient": self.patient,
                                              "judge": self.initial_judge}, source, setup)
        originals = {name: (source / name).read_bytes()
                     for name in ("report.json", "run_plan.json", self.reviewed_name, self.scored_name)}
        checkpoint = json.loads(originals[self.reviewed_name])
        self.assertEqual(checkpoint["metrics"]["stop_reason"], "doctor_finish_contains_question")
        self.assertIsNone(checkpoint["dialogue"]["doctor_record"])
        recovered_record = {"summary": self.quote, "entries": [{
            "field": "wound.pain", "state": "present", "value": self.quote, "scope": "current", "turn_ids": ["T003"],
        }], "handoff": []}
        result_path = self.output.with_suffix(".json")
        args = ["evaluation", "recover-closing", "--report-dir", str(source), "--out", str(result_path),
                "--case-id", "fixture01", "--arm", "with_sop", "--llm-base-url", evaluation.DEFAULT_URL]
        with patch.object(evaluation, "local_chat", return_value=recovered_record) as model, patch.object(sys, "argv", args):
            evaluation.main()
            model.assert_called_once()
            url, model_name, messages, timeout, tokens = model.call_args.args
            self.assertEqual((url, model_name, timeout, tokens), (evaluation.DEFAULT_URL, "fixture-doctor", 40, 1800))
            payload = json.loads(messages[1]["content"])
            self.assertEqual(set(payload), {"fields", "dialogue"})
            self.assertEqual(payload["dialogue"], [
                {key: turn[key] for key in ("turn_id", "role", "text")} for turn in checkpoint["dialogue"]["turns"]
            ])
            with self.assertRaises(SystemExit):
                evaluation.main()
            model.assert_called_once()
        result = json.loads(result_path.read_text())
        self.assertEqual(result["original"]["status"], "failed")
        self.assertEqual(result["source_checkpoint_sha256"], hashlib.sha256(originals[self.reviewed_name]).hexdigest())
        self.assertEqual(result["recovery"], {
            "status": "record_validated", "doctor_record": recovered_record, "record_flags": [],
        })
        first_recovery = result_path.read_bytes()
        derived_path = result_path.with_name("handoff.json")
        derived_args = [*args, "--from-recovery", str(result_path), "--out", str(derived_path)]
        with patch.object(evaluation, "local_chat") as model, patch.object(sys, "argv", derived_args):
            evaluation.main()
            model.assert_not_called()
        derived = json.loads(derived_path.read_text())
        self.assertEqual(derived["source_recovery_sha256"], hashlib.sha256(first_recovery).hexdigest())
        self.assertEqual(derived["recovery"], result["recovery"])
        self.assertEqual(derived["unresolved_entries_moved"], [])
        self.assertEqual(result_path.read_bytes(), first_recovery)
        for name, original in originals.items():
            self.assertEqual((source / name).read_bytes(), original, name)
