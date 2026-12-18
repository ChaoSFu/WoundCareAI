"""Exercise the retry contrast using actual saved mechanism-study artifacts."""

import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

import test_interview_sop_core_study as fixtures
from scripts.interviews import sop_core_retry_probe as probe
from scripts.interviews import sop_core_study as core
from scripts.interviews.sop_core_dialogue import doctor_system_prompt


class InterviewSopCoreRetryProbeTest(unittest.TestCase):
    def test_retries_use_same_frozen_prefix_budget_and_seed_without_patient_calls(self):
        fixture = fixtures.InterviewSopCoreStudyTest()
        fixture.setUp()
        config, _ = probe.read_frozen(core.MECHANISM_CONFIG)
        cases = [{**fixture.cases[0], "case_id": case_id} for case_id in config["case_ids"]]
        setup = {**fixture.setup, **{key: config[key] for key in ("max_questions", "repeats", "seed", "repeat_policy",
                                                                 "max_correction_attempts")},
                 "study_kind": "mechanism"}
        repeated = {"action": "ask", "text": "模拟问句一？"}

        def create_archive(url, model, messages, timeout, max_tokens, **kwargs):
            prompts = {doctor_system_prompt(mode) for mode in ("M0", "M1", "M2")}
            if messages[0]["content"] in prompts:
                return repeated
            return fixture.model(url, model, messages, timeout, max_tokens, **kwargs)

        observed = []

        def next_action(url, model, messages, timeout, max_tokens, *, usage_observer, seed):
            self.assertEqual(messages[0]["content"], doctor_system_prompt("M2"))
            self.assertEqual(model, setup["models"]["doctor"])
            payload = json.loads(messages[1]["content"])
            correction = payload.pop("response_correction")
            self.assertEqual(payload["remaining_questions"], 23)
            self.assertEqual(len(payload["dialogue"]), 5)
            observed.append((seed, payload, correction))
            usage_observer({"total_tokens": 10})
            return {"action": "ask", "text": "模拟问句二？"} if correction.get("strategy") else repeated

        with tempfile.TemporaryDirectory() as temp:
            source, out = Path(temp) / "old", Path(temp) / "probe"
            with patch.object(core, "local_chat", side_effect=create_archive):
                core.run_study(source, cases, fixture.labels, fixture.mapping, setup, {})
            archived = (source / "report.json").read_bytes()
            with patch.object(core, "local_chat", side_effect=next_action) as calls:
                report = probe.run_probe(source, out)
                self.assertEqual(calls.call_count, 16)
                self.assertEqual(report, probe.run_probe(source, out, resume=True))
                self.assertEqual(calls.call_count, 16)
            self.assertEqual((source / "report.json").read_bytes(), archived)
            self.assertEqual(Counter(item[0] for item in observed), {item[0]: 4 for item in observed})
            for seed, count in Counter(item[0] for item in observed).items():
                payloads = [item[1] for item in observed if item[0] == seed]
                self.assertEqual(payloads, [payloads[0]] * count)
            baseline, diversified = probe.POLICIES
            self.assertEqual(report["outcome_counts"], {baseline: {"repeat_exhausted": 4},
                                                       diversified: {"accepted_ask": 4}})
            self.assertNotIn(repeated["text"], (out / "report.json").read_text())
            self.assertNotIn("模拟问句二", (out / "report.md").read_text())
            self.assertEqual(len(list((out / "review").glob("*.json"))), 8)
