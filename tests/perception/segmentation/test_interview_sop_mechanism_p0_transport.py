"""Tests for the request-format control and text-free phase report."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from scripts.interviews import offline_sop_pipeline as provider
from scripts.interviews import sop_mechanism_p0_transport as transport
from scripts.interviews.sop_core_study import _digest


def request_body():
    return {
        "model": "test", "messages": [
            {"role": "system", "content": "FROZEN_PRIVATE_SYSTEM"},
            {"role": "user", "content": json.dumps({"dialogue": [
                {"role": "doctor", "turn_id": "T002", "text": "疼吗？"},
                {"role": "patient", "turn_id": "T003", "text": "PRIVATE_REPLY"},
            ]})},
        ],
        "temperature": 0.1, "max_tokens": 1800, "response_format": {"type": "json_object"},
        "chat_template_kwargs": {"enable_thinking": False}, "seed": 31,
    }


def save_trace(source, case, condition, attempt, parsed):
    body = json.dumps(request_body())
    value = {"decisions": [{"private_transport": {
        "request_body": body,
        "wire": {"request_sha256": hashlib.sha256(body.encode()).hexdigest()}, "parsed_output": parsed,
    }}]}
    provider.write_json(source / "private" / f"{case}-sustained_repeat-{condition}-{attempt}.json", {
        "identity": {"source_sha256": "source-digest", "prefix": "sustained_repeat",
                     "condition": condition, "replicate": attempt},
        "value": value, "value_sha256": _digest(value),
    })


class P0TransportTest(TestCase):
    def test_transport_diff_only_changes_response_format_and_preserves_default_bytes(self):
        body = request_body()
        reply = {"choices": [{"finish_reason": "stop", "message": {
            "content": json.dumps({"action": "ask", "text": "疼吗？"})
        }}]}
        opener = Mock()
        response = Mock(status=200, headers={}, read=Mock(return_value=json.dumps(reply).encode()))
        opener.open.return_value.__enter__ = Mock(return_value=response)
        opener.open.return_value.__exit__ = Mock(return_value=False)
        with patch.object(provider, "_llm_opener", return_value=opener):
            a = transport.run_request("http://127.0.0.1:8001/v1", body, True)
            b = transport.run_request("http://127.0.0.1:8001/v1", body, False)
        first, second = [entry.args[0].data for entry in opener.open.call_args_list]
        self.assertEqual(first, json.dumps(body).encode())
        self.assertEqual(json.loads(second) | {"response_format": {"type": "json_object"}}, body)
        self.assertEqual(a["outcome"], "literal_repeat")
        self.assertEqual(b["outcome"], "literal_repeat")
        self.assertTrue(a["same_as_expected_wire"])
        self.assertTrue(b["same_as_expected_wire"])

    def test_d1_schema_summary_preserves_counts_and_excludes_values_and_extra_key_names(self):
        parsed = {"PRIVATE_FIELD": "PRIVATE_VALUE", "action": "ask"}
        shape = transport.response_shape({"parsed_output": parsed})
        self.assertEqual(shape["missing_action_or_text"], ["text"])
        self.assertEqual(shape["extra_keys_count"], 1)
        self.assertNotIn("PRIVATE", str(shape))
        self.assertEqual(transport.response_shape({"parsed_output": []}), {"top_level": "list"})

    def test_diagnostics_runs_twenty_paired_requests_and_resumes_without_calls(self):
        with TemporaryDirectory() as directory:
            source, out = Path(directory) / "source", Path(directory) / "out"
            for case in transport.CASES:
                save_trace(source, case, "D0", 1, {"action": "ask", "text": "疼吗？"})
            for index in (1, 2):
                save_trace(source, transport.CASES[-1], "D1", index, {"text": "PRIVATE_BAD_OUTPUT"})
            provider.write_json(source / "repeat-root-cause.json", {
                "source_sha256": "source-digest", "transport": {"observed_calls": 102}, "rows": [
                    {"condition": "D1", "prefix": "sustained_repeat", "case_id": transport.CASES[-1], "replicate": index}
                    for index in (1, 2)
                ],
            })

            def invoke(_endpoint, body, enforced, *, expected_token):
                if expected_token is not None:
                    self.assertEqual(body["messages"][-1]["content"], expected_token)
                    outcome = "control_correct"
                else:
                    self.assertEqual(body, request_body())
                    outcome = "literal_repeat" if enforced else "different_wording"
                return {"outcome": outcome, "private_transport": {"secret": "PRIVATE_RESULT"}}

            with patch.object(transport, "run_request", side_effect=invoke) as run:
                result = transport.diagnose(source, out, "http://127.0.0.1:8001/v1")
                self.assertEqual(result, transport.diagnose(source, out, "http://127.0.0.1:8001/v1"))
                self.assertEqual(run.call_count, 20)
            self.assertEqual(len(result["d1_invalid_shapes"]), 2)
            self.assertEqual(sum(row["outcome"] == "different_wording" for row in result["runs"]), 6)
            self.assertNotIn("PRIVATE", (out / "transport-control.json").read_text())
            self.assertTrue((out / "transport-control.md").is_file())
