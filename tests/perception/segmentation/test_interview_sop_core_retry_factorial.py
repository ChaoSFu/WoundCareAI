"""Verify the independently controlled retry message and seed factors."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_interview_sop_core_study as study_fixtures
from scripts.interviews import sop_core_study as core
from scripts.interviews import sop_core_retry_factorial as factorial
from scripts.interviews.sop_core_dialogue import doctor_system_prompt


class RetryFactorialTest(unittest.TestCase):
    def setUp(self):
        self.rejection = {"action": "ask", "text": "合成重复问题？"}
        self.turns = [{"turn_id": f"T{i:03d}", "role": "doctor" if i % 2 == 0 else "patient",
                       "action": "ask" if i % 2 == 0 else "reply",
                       "text": self.rejection["text"] if i % 2 == 0 else "合成患者回答"}
                      for i in range(1, 6)]
        self.checkpoint = {"seed": 12, "field_labels": {"example.field": "合成字段"},
                           "dialogue": {"turns": self.turns, "initial_chart": [], "doctor_questions": 2}}
        self.setup = {"models": {"doctor": "fixture"}, "endpoints": {"doctor": "http://127.0.0.1/v1"},
                      "timeout_seconds": 10, "max_tokens": {"doctor": 1800}, "max_questions": 25,
                      "max_correction_attempts": 3}

    def test_fixed_and_independent_seeds_cross_the_same_two_message_formats(self):
        sent = {}
        raw = '  {"action":"ask","text":"合成重复问题？"}  '
        for condition in factorial.CONDITIONS:
            sent[condition] = []

            def doctor(url, model, messages, timeout, max_tokens, *, seed, request_observer, response_content_observer):
                sent[condition].append((messages, seed))
                response_content_observer(raw)
                request_observer({"request_sha256": factorial._digest({"messages": messages, "seed": seed})})
                return self.rejection

            with patch.object(factorial, "local_chat", side_effect=doctor) as client:
                result = factorial.run_cell(self.checkpoint, self.setup, {}, self.rejection, condition)
            self.assertEqual(result["outcome"], "repeat_exhausted")
            self.assertEqual(client.call_count, 3)

        self.assertEqual([seed for _, seed in sent["R0"]], [12] * 3)
        self.assertEqual([seed for _, seed in sent["R2"]], [12] * 3)
        self.assertEqual([seed for _, seed in sent["R1"]], [12 + i * 1_000_003 for i in (1, 2, 3)])
        self.assertEqual([seed for _, seed in sent["R3"]], [seed for _, seed in sent["R1"]])
        for fixed, varied in (("R0", "R1"), ("R2", "R3")):
            self.assertEqual([msg for msg, _ in sent[fixed]], [msg for msg, _ in sent[varied]])
        self.assertEqual([item["role"] for item in sent["R0"][0][0]], ["system", "user"])
        explicit = sent["R2"][0][0]
        self.assertEqual([item["role"] for item in explicit], ["system", "user", "assistant", "user"])
        self.assertEqual(json.loads(explicit[2]["content"]), self.rejection)
        self.assertEqual(sent["R2"][1][0][2]["content"], raw)
        common = json.loads(explicit[1]["content"])
        control = json.loads(sent["R0"][0][0][1]["content"])
        control.pop("response_correction")
        self.assertEqual(common, control)
        self.assertEqual(common["remaining_questions"], 23)

    def test_human_review_distinguishes_new_intent_from_accepted_form(self):
        with tempfile.TemporaryDirectory() as temp:
            run, output = Path(temp) / "run", Path(temp) / "review.json"
            run.mkdir()
            source = run / "retry_probe_factorial_report.json"
            source.write_text(json.dumps({"schema": factorial.SCHEMA, "runs": [
                {"condition": "R0", "review_id": None, "outcome": "repeat_exhausted"},
                {"condition": "R0", "review_id": "A", "outcome": "candidate_ask"},
                {"condition": "R2", "review_id": "B", "outcome": "candidate_finish"},
            ]}))
            decisions = run / "intent.csv"
            decisions.write_text("review_id,decision,reviewer\nA,paraphrase,fixture\nB,reasonable_finish,fixture\n")
            reviewed = factorial.review_intents(run, decisions, output)
            self.assertEqual(reviewed["conditions"]["R0"]["planned"], 2)
            self.assertEqual(reviewed["conditions"]["R0"]["success_rate"], 0)
            self.assertEqual(reviewed["conditions"]["R2"]["success_rate"], 1)
            decisions.write_text("review_id,decision,reviewer\nA,reasonable_finish,fixture\nB,reasonable_finish,fixture\n")
            with self.assertRaisesRegex(ValueError, "动作类型"):
                factorial.review_intents(run, decisions, Path(temp) / "invalid.json")

    def test_factorial_uses_all_four_frozen_cases_and_saves_only_hash_summaries(self):
        fixture = study_fixtures.InterviewSopCoreStudyTest()
        fixture.setUp()
        config, _ = factorial.read_frozen(core.MECHANISM_CONFIG)
        cases = [{**fixture.cases[0], "case_id": case_id} for case_id in config["case_ids"]]
        setup = {**fixture.setup, **{key: config[key] for key in ("max_questions", "repeats", "seed", "repeat_policy",
                                                                 "max_correction_attempts")},
                 "study_kind": "mechanism"}

        def archive_model(url, model, messages, timeout, max_tokens, **kwargs):
            if messages[0]["content"] in {doctor_system_prompt(mode) for mode in ("M0", "M1", "M2")}:
                return self.rejection
            return fixture.model(url, model, messages, timeout, max_tokens, **kwargs)

        def retry_model(url, model, messages, timeout, max_tokens, *, seed, request_observer, response_content_observer):
            self.assertEqual(messages[0]["content"], doctor_system_prompt("M2"))
            request_observer({"request_sha256": factorial._digest({"messages": messages, "seed": seed}),
                              "parsed_output_sha256": factorial._digest(self.rejection)})
            response_content_observer(json.dumps(self.rejection))
            return self.rejection

        with tempfile.TemporaryDirectory() as temp:
            source, out = Path(temp) / "archive", Path(temp) / "factorial"
            with patch.object(core, "local_chat", side_effect=archive_model):
                core.run_study(source, cases, fixture.labels, fixture.mapping, setup, {})
            original = (source / "report.json").read_bytes()
            with patch.object(factorial, "local_chat", side_effect=retry_model) as model:
                report = factorial.run_factorial(source, out)
                self.assertEqual(model.call_count, 48)
                self.assertEqual(report, factorial.run_factorial(source, out, resume=True))
                self.assertEqual(model.call_count, 48)
            self.assertEqual(len(report["runs"]), 16)
            self.assertEqual(set(report["outcome_counts"]), set(factorial.CONDITIONS))
            self.assertTrue(all(counts == {"repeat_exhausted": 4} for counts in report["outcome_counts"].values()))
            self.assertEqual(len(json.loads((out / "retry_request_diagnostics.json").read_text())["requests"]), 48)
            self.assertNotIn(self.rejection["text"], (out / "retry_probe_factorial_report.md").read_text())
            self.assertEqual((source / "report.json").read_bytes(), original)
