"""Controls for the P0 one-decision context factorial."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.interviews import offline_sop_pipeline as provider
from scripts.interviews import sop_mechanism_p0_context as context
from scripts.interviews.sop_core_dialogue import TEXTUAL_SOP_INSTRUCTION
from scripts.interviews.sop_core_study import _digest
from scripts.interviews.sop_dialogue_runtime import _messages


def body(prefix, repeat=True):
    texts = [("patient", "PRIVATE_OPENING"), ("doctor", "哪里疼？"), ("patient", "不知道。")]
    if prefix == "sustained_repeat":
        texts += [("doctor", "哪里疼？"), ("patient", "不知道。" if repeat else "一处伤口。"),
                  ("doctor", "哪里疼？"), ("patient", "运动时疼。"),
                  ("doctor", "哪里疼？"), ("patient", "不知道。" if repeat else "现在说不清。")]
    turns = [{"turn_id": f"T{i:03d}", "role": role, "text": text} for i, (role, text) in enumerate(texts, 1)]
    return {"model": "test", "messages": _messages(
        "共同策略\n\n" + TEXTUAL_SOP_INSTRUCTION + "\n\n避免重复。",
        {"dialogue": turns, "initial_chart": [], "remaining_questions": 6,
         "fields": {"wound.pain": "疼痛"}, "sop": {"steps": [{"id": "source"}]}}),
        "temperature": 0.1, "max_tokens": 1800, "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False}, "seed": 3}


def save(source, case_id, prefix, request):
    wire = json.dumps(request)
    value = {"decisions": [{"private_transport": {"request_body": wire,
                                                "wire": {"request_sha256": hashlib.sha256(wire.encode()).hexdigest()}}}]}
    provider.write_json(source / "private" / f"{case_id}-{prefix}-D0-1.json", {
        "identity": {"source_sha256": "digest", "condition": "D0", "replicate": 1, "prefix": prefix},
        "value_sha256": _digest(value), "value": value,
    })


class ContextControlTests(TestCase):
    def test_compacts_exact_middle_exchange_only_and_does_not_change_budget_or_sop(self):
        original = body("sustained_repeat")
        old = json.loads(original["messages"][1]["content"])
        compact = context.variant_body(original, sop=True, compact=True)
        revised = json.loads(compact["messages"][1]["content"])
        turns = revised.pop("dialogue")
        self.assertEqual([turn["turn_id"] for turn in turns], ["T001", "T002", "T003", "T006", "T007", "T008", "T009"])
        self.assertEqual(turns[-1], old["dialogue"][-1])
        self.assertIn("运动时疼。", [turn["text"] for turn in turns])
        del old["dialogue"]
        self.assertEqual(revised, old)
        self.assertEqual(compact["messages"][0], original["messages"][0])
        self.assertEqual({**compact, "messages": original["messages"]}, original)

    def test_sop_factor_removes_only_explicit_sop_package(self):
        original = body("first_repeat")
        changed = context.variant_body(original, sop=False, compact=False)
        self.assertEqual(changed["messages"][0]["content"], "共同策略\n\n避免重复。")
        changed_payload = json.loads(changed["messages"][1]["content"])
        expected = json.loads(original["messages"][1]["content"])
        del expected["sop"]
        self.assertEqual(changed_payload, expected)
        self.assertEqual({**changed, "messages": original["messages"]}, original)
        self.assertIs(context.variant_body(original, sop=True, compact=False), original)

    def test_frozen_factorial_skips_unchanged_compaction_and_reviews_against_full_history(self):
        with TemporaryDirectory() as directory:
            source, out = Path(directory) / "p0", Path(directory) / "context"
            provider.write_json(source / "repeat-root-cause.json", {"source_sha256": "digest"})
            for case in context.CASES:
                for prefix in context.PREFIXES:
                    save(source, case, prefix, body(prefix, repeat=case != context.CASES[-1]))

            def request(_endpoint, body, enforced):
                self.assertTrue(enforced)
                payload = json.loads(body["messages"][1]["content"])
                retained_sop = "sop" in payload
                return {"outcome": "literal_repeat" if retained_sop else "different_wording",
                        "private_transport": {"parsed_output": {"action": "ask",
                                                               "text": "哪里疼？" if retained_sop else "何时疼？"}}}

            def review(_endpoint, original, history, text):
                self.assertEqual(len(history), len(json.loads(original["messages"][1]["content"])["dialogue"]))
                return {"relation": "new" if text == "何时疼？" else "repeat", "topic_changed": False}

            with (patch.object(context, "run_request", side_effect=request) as doctor,
                  patch.object(context, "review_intent", side_effect=review) as judge):
                report = context.diagnose(source, out, "http://127.0.0.1:8001/v1")
                self.assertEqual(report, context.diagnose(source, out, "http://127.0.0.1:8001/v1"))
                self.assertEqual(doctor.call_count, 32)
                self.assertEqual(judge.call_count, 12)
            self.assertEqual(sum(row["outcome"] == "no_redundant_exchange" for row in report["runs"]), 4)
            early = next(item for item in report["paired_intent"] if item["prefix"] == "first_repeat")
            self.assertEqual((early["eligible_cases"], early["gains"]), (3, 6))
            self.assertNotIn("PRIVATE", (out / "context-control.json").read_text())
