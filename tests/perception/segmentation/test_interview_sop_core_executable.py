"""Checks for the frozen-source mapping and M3 question budget."""

import json
import unittest
from unittest.mock import Mock, patch

from scripts.interviews.sop_core_executable import (
    FROZEN_QWEN_SHA256, map_qwen_sop, map_qwen_static, run_qwen_executable, run_qwen_static,
)
from scripts.interviews.sop_evaluation import DEFAULT_COMPARISON, read_frozen


class FrozenQwenExecutableTest(unittest.TestCase):
    def setUp(self):
        self.fields = {"wound.pain": "疼痛"}
        self.source = {
            "fields": [{"id": "wound.pain", "label": "疼痛"}],
            "modules": [{"module_id": "wound_status", "concept_ids": list(self.fields)}],
            "required_fields": list(self.fields),
            "optional_fields": [],
        }
        self.draft = {
            "schema": "sop-comparison/v1",
            "steps": [
                {"id": step_id, "module": "wound_status", "kind": kind, "prompts": {"wound.pain": prompt},
                 "when": condition, "reuse_confirmed": False, "captures": "记录自述疼痛情况。"}
                for step_id, kind, prompt, condition in (
                    ("pain", "collect", "伤口疼吗？具体是什么情况？", []),
                    ("pain-check", "clarify", "可以再确认一下疼痛情况吗？",
                     [{"field": "wound.pain", "test": "needs_clarification"}]),
                )
            ],
            "closing": {"summary_prompt": "请确认是否需要更正。", "complete": "结束。",
                        "unresolved": "请核对：{{missing_fields}}。"},
        }

    def test_preserves_related_multiclause_question_and_closing_budget(self):
        mapping = map_qwen_sop(self.draft, self.source, FROZEN_QWEN_SHA256)
        self.assertTrue(mapping["ready_for_run"])
        self.assertEqual(mapping["knowledge"]["steps"], self.draft["steps"])

        def extract(messages):
            received = json.loads(messages[1]["content"])
            self.assertTrue(all("disclosures" not in turn and "target_field" not in turn
                                for turn in received["dialogue"]))
            turn = received["dialogue"][-1]
            if turn["text"] not in {"有时说不准", "会疼"}:
                return {"observations": []}
            return {"observations": [{
                "concept_id": "wound.pain", "subfield_id": None, "temporal_scope": "current",
                "wound_scope": "current", "applicability": "applicable",
                "assertion": "uncertain" if turn["text"] == "有时说不准" else "present",
                "completeness": "complete", "turn_id": turn["turn_id"], "quote": turn["text"],
            }]}

        patient = Mock(side_effect=[
            {"text": "有时说不准", "disclosures": []},
            {"text": "会疼", "disclosures": []},
            {"text": "没有遗漏", "disclosures": []},
        ])
        run = run_qwen_executable(mapping, self.fields, [], extract, patient,
                                  opening={"text": "会疼", "disclosures": [{"fact_id": "private-answer"}]},
                                  max_questions=3)
        # The known opening is not reused when the source has reuse_confirmed=false.
        # The later uncertainty does not override sufficiently grounded prior information.
        questions = [turn["text"] for turn in run["turns"] if turn["action"] == "ask"]
        self.assertEqual(questions, ["伤口疼吗？具体是什么情况？", "请确认是否需要更正。"])
        self.assertEqual(run["doctor_questions"], 2)
        self.assertEqual(run["stop_reason"], "natural_finish")
        self.assertEqual(run["handoff"], [])
        [first, _] = [call.args[0] for call in patient.call_args_list]
        self.assertTrue(all("disclosures" not in turn and "executable_rule_id" not in turn for turn in first))

        stopped = run_qwen_executable(mapping, self.fields, [], extract,
                                       lambda _: {"text": "有时说不准"}, opening={"text": "您好"}, max_questions=1)
        self.assertEqual(stopped["stop_reason"], "budget_exhaustion")
        self.assertEqual(stopped["doctor_questions"], 1)
        self.assertEqual(stopped["handoff"][0]["field"], "wound.pain")

        followed = run_qwen_executable(mapping, self.fields, [], extract, Mock(side_effect=[
            {"text": "有时说不准"}, {"text": "会疼"}, {"text": "没有遗漏"},
        ]), opening={"text": "您好"}, max_questions=3)
        self.assertEqual([turn["text"] for turn in followed["turns"] if turn["action"] == "ask"],
                         ["伤口疼吗？具体是什么情况？", "可以再确认一下疼痛情况吗？", "请确认是否需要更正。"])

    def test_blocks_untranslated_conditions_and_unverified_versions(self):
        self.draft["steps"][1]["when"][0]["test"] = "new_condition"
        mapping = map_qwen_sop(self.draft, self.source, "a" * 64)
        self.assertFalse(mapping["ready_for_run"])
        self.assertEqual(mapping["rules"][1]["mapping_status"], "needs_review")
        self.assertEqual(mapping["closing_rule"]["mapping_status"], "needs_review")
        with self.assertRaises(ValueError):
            run_qwen_executable(mapping, self.fields, [], Mock(), Mock(),
                                opening={"text": "您好"}, max_questions=3)
        with self.assertRaises(ValueError):
            map_qwen_static(mapping)

    def test_static_asks_collect_despite_known_state_and_skips_all_clarifications(self):
        self.draft["steps"][0]["reuse_confirmed"] = True
        dynamic = map_qwen_sop(self.draft, self.source, FROZEN_QWEN_SHA256)
        mapping = map_qwen_static(dynamic)
        self.assertEqual(mapping["knowledge"], dynamic["knowledge"])
        self.assertEqual(mapping["source_sop_sha256"], dynamic["source_sop_sha256"])
        self.assertTrue(dynamic["rules"][0]["reuse_confirmed"])
        self.assertEqual([row["executable_rule_id"] for row in mapping["rules"]],
                         [row["executable_rule_id"] for row in dynamic["rules"]])
        self.assertEqual(mapping["scheduled_prompt_counts"], {"collect": 1, "clarify": 0, "closing": 1})
        self.assertNotIn("static_action", dynamic["rules"][0])
        chart = [{"chart_id": "C001", "value": "有疼痛", "state": "present"}]
        patient = Mock(side_effect=[{"text": "我不确定"}, {"text": "没有遗漏"}])
        with (patch("scripts.interviews.sop_core_executable.StateTracker") as tracker,
              patch("scripts.interviews.sop_core_executable.model_callbacks") as extractor):
            run = run_qwen_static(mapping, self.fields, chart, patient,
                                  opening={"text": "有疼痛"}, max_questions=3)
        tracker.assert_not_called()
        extractor.assert_not_called()
        self.assertEqual([turn["text"] for turn in run["turns"] if turn["action"] == "ask"],
                         ["伤口疼吗？具体是什么情况？", "请确认是否需要更正。"])
        self.assertEqual(run["initial_chart"], chart)
        self.assertEqual(run["status"], "completed")
        self.assertEqual(run["stop_reason"], "static_schedule_completed")
        self.assertEqual(run["trace"][2]["reason"], "static_ablation_no_conditions")
        self.assertIsNone(run["states"])
        self.assertIsNone(run["handoff"])
        self.assertFalse(run["clinical_completion_assessed"])
        self.assertEqual(patient.call_count, 2)
        for call in patient.call_args_list:
            self.assertTrue(all(set(turn) == {"turn_id", "role", "action", "text"} for turn in call.args[0]))

    def test_static_preserves_budget_and_failure_stage(self):
        mapping = map_qwen_static(map_qwen_sop(self.draft, self.source, FROZEN_QWEN_SHA256))
        patient = Mock(return_value={"text": "我不确定"})
        short = run_qwen_static(mapping, self.fields, [], patient, opening={"text": "您好"}, max_questions=1)
        self.assertEqual(short["doctor_questions"], 1)
        self.assertEqual(short["stop_reason"], "budget_exhaustion")
        self.assertEqual(short["trace"][-2]["executable_rule_id"], "CLOSE.CONFIRM")
        self.assertEqual(patient.call_count, 1)
        failed = run_qwen_static(mapping, self.fields, [], Mock(side_effect=ValueError("failed")),
                                 opening={"text": "您好"}, max_questions=3)
        self.assertEqual(failed["status"], "failed")
        self.assertEqual(failed["failure_stage"], "patient_reply")
        self.assertEqual(failed["doctor_questions"], 1)
        self.assertEqual(failed["trace"][-2]["error_type"], "ValueError")

    @unittest.skipUnless((DEFAULT_COMPARISON / "qwen_sop.json").is_file()
                         and (DEFAULT_COMPARISON / "sop_input.json").is_file(), "冻结材料仅存在于已授权工作区")
    def test_full_frozen_draft_reaches_original_summary_confirmation(self):
        draft, digest = read_frozen(DEFAULT_COMPARISON / "qwen_sop.json")
        packet, _ = read_frozen(DEFAULT_COMPARISON / "sop_input.json")
        source = packet["input"]
        fields = {row["id"]: row["label"] for row in source["fields"]}
        mapping = map_qwen_sop(draft, source, digest)
        self.assertTrue(mapping["ready_for_run"])
        self.assertEqual(mapping["source_step_count"], 22)
        self.assertEqual(mapping["mapped_prompt_counts"], {"collect": 16, "clarify": 8})
        prompts = [prompt for step in draft["steps"] if step["kind"] == "collect" for prompt in step["prompts"].values()]
        run = run_qwen_executable(
            mapping, fields, [], Mock(return_value={"observations": []}), Mock(return_value={"text": "我不确定"}),
            opening={"text": "您好"}, max_questions=24,
        )
        self.assertEqual([turn["text"] for turn in run["turns"] if turn["action"] == "ask"],
                         [*prompts, draft["closing"]["summary_prompt"]])
        self.assertEqual(run["doctor_questions"], 17)
        self.assertEqual(run["stop_reason"], "unresolved_handoff")

        static = run_qwen_static(map_qwen_static(mapping), fields, [], Mock(return_value={"text": "我不确定"}),
                                 opening={"text": "您好"}, max_questions=25)
        self.assertEqual([turn["text"] for turn in static["turns"] if turn["action"] == "ask"],
                         [*prompts, draft["closing"]["summary_prompt"]])
        self.assertEqual(static["doctor_questions"], 17)
        self.assertEqual(sum(row.get("reason") == "static_ablation_no_conditions" for row in static["trace"]), 8)

        fields_by_prompt = {
            prompt: field for step in draft["steps"] for field, prompt in step["prompts"].items()
        }

        def extract(messages):
            turns = json.loads(messages[1]["content"])["dialogue"]
            if len(turns) < 2 or turns[-2]["text"] not in fields_by_prompt:
                return {"observations": []}
            return {"observations": [{
                "concept_id": fields_by_prompt[turns[-2]["text"]], "subfield_id": None,
                "temporal_scope": "current", "wound_scope": "current", "applicability": "applicable",
                "assertion": "uncertain", "completeness": "undetermined",
                "turn_id": turns[-1]["turn_id"], "quote": turns[-1]["text"],
            }]}

        with_clarifications = run_qwen_executable(
            mapping, fields, [], extract, Mock(return_value={"text": "答复不确定"}),
            opening={"text": "您好"}, max_questions=25,
        )
        self.assertEqual([turn["text"] for turn in with_clarifications["turns"] if turn["action"] == "ask"],
                         [*fields_by_prompt, draft["closing"]["summary_prompt"]])
        self.assertEqual(with_clarifications["doctor_questions"], 25)
