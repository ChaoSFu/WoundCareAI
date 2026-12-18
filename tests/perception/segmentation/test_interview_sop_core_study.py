"""Exercise the four arms through shared opening, recording, and independent scoring."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.interviews import sop_core_record_replay as replay
from scripts.interviews import sop_core_study as core
from scripts.interviews.sop_core_dialogue import doctor_system_prompt
from scripts.interviews.sop_core_executable import FROZEN_QWEN_SHA256, map_qwen_sop
from scripts.interviews.sop_dialogue_runtime import DOCTOR_RECORD_RECOVERY, PATIENT_SYSTEM
from scripts.interviews.sop_independent_scoring import CAPTURE_PROMPT, RECORD_PROMPT, _digest


class InterviewSopCoreStudyTest(unittest.TestCase):
    def setUp(self):
        self.field = "wound.pain"
        self.answer = "合成病例答话：伤口会疼"
        self.opening = "合成病例开场"
        source = {
            "fields": [{"id": self.field}], "required_fields": [self.field], "optional_fields": [],
            "modules": [{"module_id": "wound_status", "concept_ids": [self.field]}],
        }
        draft = {
            "schema": "sop-comparison/v1",
            "steps": [{
                "id": "pain", "kind": "collect", "module": "wound_status", "captures": "记录是否有疼痛。",
                "prompts": {self.field: "现在伤口疼吗？"}, "when": [], "reuse_confirmed": False,
            }],
            "closing": {"summary_prompt": "需要补充吗？", "complete": "采集结束。",
                        "unresolved": "待核对：{{missing_fields}}。"},
        }
        self.mapping = map_qwen_sop(draft, source, FROZEN_QWEN_SHA256)
        self.labels = {self.field: "疼痛"}
        self.cases = [{
            "case_id": "fixture", "source_revision": "fixture-v1", "facts": [{
                "id": "private_F1", "field": self.field, "state": "present", "value": self.answer,
                "scope": "current", "temporal_status": "current", "scorable": True,
                "evidence": [{"quote": self.answer}], "disclosure": "on_request",
            }],
        }]
        self.setup = {
            "models": {"doctor": "test-doctor", "patient": "test-patient", "judge": "test-judge"},
            "model_revision": "synthetic-test", "endpoints": dict.fromkeys(("doctor", "patient", "judge"), "http://localhost"),
            "max_questions": 1, "repeats": 1, "timeout_seconds": 10, "seed": 1, "annotate": False,
            "max_tokens": dict.fromkeys(core.ROLE_MODELS, 900),
        }
        self.openings = 0
        self.recorder_inputs = []

    def model(self, url, model, messages, timeout, max_tokens, *, usage_observer, seed):
        system, payload = messages[0]["content"], json.loads(messages[1]["content"])
        usage_observer({"prompt_tokens": 7, "completion_tokens": 3, "total_tokens": 10})
        if system == PATIENT_SYSTEM:
            self.assertNotIn("arm", payload)
            if payload["phase"] == "opening":
                self.openings += 1
                return {"text": self.opening, "disclosures": []}
            return {"text": self.answer, "disclosures": [{"fact_id": "private_F1", "quote": self.answer}]}
        if system == doctor_system_prompt("M0"):
            self.assertEqual(set(payload), {"dialogue", "remaining_questions"})
            self.assertNotIn("private_F1", messages[1]["content"])
        if system in {doctor_system_prompt(mode) for mode in ("M0", "M1", "M2")}:
            return {"action": "ask", "text": "今天有什么不舒服？"}
        if "只输出 {\"observations\"" in system:
            self.assertNotIn("private_F1", messages[1]["content"])
            return {"observations": []}
        if system == DOCTOR_RECORD_RECOVERY:
            self.recorder_inputs.append(set(payload))
            return {"summary": "", "handoff": [], "entries": [{
                "field": self.field, "value": self.answer, "scope": "current", "state": "present",
                "temporal_status": "current", "turn_ids": ["T003"],
            }]}
        if system == CAPTURE_PROMPT:
            self.assertEqual(set(payload), {"reference_facts", "dialogue"})
            return {"facts": [{"fact_id": "private_F1", "dialogue": {
                "status": "correct", "evidence": [{"turn_id": "T003", "quote": self.answer}],
            }}], "patient_claim_issues": []}
        if system == RECORD_PROMPT:
            return {"facts": [{
                "fact_id": "private_F1", "record": {
                    "status": "correct", "evidence": [{"record_id": "entry_01", "quote": self.answer}],
                }, "dialogue_support": [{"record_id": "entry_01", "turn_id": "T003", "quote": self.answer}],
                "chart_support": [],
            }], "record_claim_issues": []}
        self.fail("unrecognized model stage")

    def test_four_arm_run_reuses_opening_and_keeps_model_costs_and_analysis(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(core, "local_chat", side_effect=self.model) as model:
            output = Path(temp) / "pilot"
            report = core.run_study(output, self.cases, self.labels, self.mapping, self.setup, {"fixture": "v1"})
            self.assertEqual(self.openings, 1)
            self.assertEqual(len(report["runs"]), 4)
            self.assertEqual(len({row["arm"] for row in report["runs"]}), 4)
            self.assertEqual(len(report["contrasts"]), 4)
            self.assertEqual(self.recorder_inputs, [{"dialogue", "fields"}] * 4)
            for row in report["runs"]:
                self.assertEqual(row["measures"]["correct_capture"], 1)
                self.assertEqual(row["measures"]["correct_record"], 1)
                self.assertEqual(row["cumulative_capture"], [0, 1])
                self.assertEqual(row["measures"]["total_tokens"], row["measures"]["model_calls"] * 10)
            m3 = next(row for row in report["runs"] if row["arm"] == "M3")
            self.assertEqual(m3["measures"]["state_extraction_calls"], 2)
            self.assertEqual((output / "m0_doctor_prompt.txt").read_text().strip(), doctor_system_prompt("M0"))
            controls = json.loads((output / "knowledge_consistency.json").read_text())
            self.assertEqual(controls["m2_m3_shared_knowledge_sha256"], core._digest(self.mapping["knowledge"]))
            self.assertNotIn(self.answer, (output / "report.json").read_text())
            self.assertTrue((output / "cumulative_capture.csv").is_file())
            self.assertEqual(len(core.verify_smoke(output / "report.json", self.setup, {})), 64)
            with self.assertRaisesRegex(ValueError, "配置须一致"):
                core.verify_smoke(output / "report.json", {**self.setup, "max_questions": 2}, {})
            count = model.call_count
            resumed = core.run_study(output, self.cases, self.labels, self.mapping, self.setup,
                                    {"fixture": "v1"}, resume=True)
            self.assertEqual(model.call_count, count)
            self.assertEqual(resumed, report)

    def test_opening_failure_is_retained_for_all_four_groups(self):
        def broken_opening(url, model, messages, timeout, max_tokens, **kwargs):
            raise core.PipelineError("fixture outage")

        with tempfile.TemporaryDirectory() as temp, patch.object(core, "local_chat", side_effect=broken_opening) as model:
            report = core.run_study(Path(temp) / "failed", self.cases, self.labels, self.mapping, self.setup, {})
        model.assert_called_once()
        self.assertEqual(len(report["runs"]), 4)
        self.assertTrue(all(row["status"] == "failed" and row["shared_opening_failed"] for row in report["runs"]))
        self.assertTrue(all(row["macro"]["capture_rate"]["mean"] is None for row in report["arms"].values()))

    def test_record_replay_preserves_capture_and_only_builds_the_missing_note(self):
        current = core.core_code_hashes()
        old_codes = {**current, "sop_core_study.py": "older-runner",
                     "sop_independent_scoring.py": "older-scoring"}
        old_codes.pop("sop_core_record_replay.py")

        def legacy_record_judge(case, dialogue, record, capture, judge_chat, **kwargs):
            return {"record_sha256": _digest(record), "record_fact_rating_status": "failed",
                    "record_claim_issue_status": "complete", "errors": {
                        "facts": [{"reason": "unverified record pointer"}],
                    }}

        generate = core.generate_terminal_record
        generated = 0

        def legacy_recorder(*args):
            nonlocal generated
            generated += 1
            if generated == 2:
                raise core.PipelineError("fixture missing record")
            return generate(*args)

        def record_phase_only(url, model, messages, timeout, max_tokens, **kwargs):
            self.assertIn(messages[0]["content"], (DOCTOR_RECORD_RECOVERY, RECORD_PROMPT))
            return self.model(url, model, messages, timeout, max_tokens, **kwargs)

        with tempfile.TemporaryDirectory() as temp:
            source = Path(temp) / "original"
            out = Path(temp) / "replay"
            with (
                patch.object(core, "local_chat", side_effect=self.model),
                patch.object(core, "score_record", side_effect=legacy_record_judge),
                patch.object(core, "generate_terminal_record", side_effect=legacy_recorder),
            ):
                legacy = core.run_study(source, self.cases, self.labels, self.mapping, self.setup,
                                        {"code_sha256": old_codes})
            self.assertTrue(all(row["measures"]["record_rate"] is None for row in legacy["runs"]))
            original = {path.name: path.read_bytes() for path in (source / "review").glob("*.json")}
            source_report = (source / "report.json").read_bytes()
            with patch.object(core, "local_chat", side_effect=record_phase_only) as model:
                result = replay.run_replay(source, out)
                self.assertEqual(model.call_count, 5)
                self.assertEqual(result, replay.run_replay(source, out, resume=True))
                self.assertEqual(model.call_count, 5)
            self.assertEqual((source / "report.json").read_bytes(), source_report)
            for name, original_bytes in original.items():
                original_path = source / "review" / name
                self.assertEqual(original_path.read_bytes(), original_bytes)
                previous = json.loads(original_bytes)
                updated = json.loads((out / "review" / name).read_text())
                self.assertEqual(previous["dialogue"], updated["dialogue"])
                self.assertEqual(previous["capture"], updated["capture"])
                if previous["doctor_record"] is not None:
                    self.assertEqual(previous["doctor_record"], updated["doctor_record"])
            self.assertTrue(all(row["measures"]["record_rate"] == 1 for row in result["runs"]))
            self.assertEqual(len(core.verify_smoke(out / "report.json", self.setup, {"code_sha256": current})), 64)

    def test_record_replay_incomplete_only_reuses_complete_v2_scores(self):
        with tempfile.TemporaryDirectory() as temp:
            source, out = Path(temp) / "original", Path(temp) / "replay"
            with patch.object(core, "local_chat", side_effect=self.model):
                core.run_study(source, self.cases, self.labels, self.mapping, self.setup,
                               {"code_sha256": core.core_code_hashes()})
            with patch.object(core, "local_chat") as model:
                result = replay.run_replay(source, out, incomplete_only=True)
                model.assert_not_called()
            self.assertTrue(all(row["record_replay"]["preserved_complete_score"] for row in result["runs"]))
            for path in (source / "review").glob("*.json"):
                old = json.loads(path.read_text())
                new = json.loads((out / "review" / path.name).read_text())
                self.assertEqual(old["record_score"], new["record_score"])

    def test_mechanism_study_shares_opening_across_five_arms(self):
        setup = {**self.setup, "study_kind": "mechanism", "repeat_policy": "bounded_repeat_recovery",
                 "max_correction_attempts": 3}
        with tempfile.TemporaryDirectory() as temp, patch.object(core, "local_chat", side_effect=self.model) as model:
            output = Path(temp) / "mechanism"
            report = core.run_study(output, self.cases, self.labels, self.mapping, setup, {})
            self.assertEqual(self.openings, 1)
            self.assertEqual(set(report["arms"]), set(core.MECHANISM_ARMS))
            self.assertEqual(set(report["contrasts"]), set(core.MECHANISM_CONTRASTS))
            self.assertEqual(len(report["runs"]), 5)
            self.assertEqual(self.recorder_inputs, [{"dialogue", "fields"}] * 5)
            for row in report["runs"]:
                self.assertEqual(row["measures"]["correct_capture"], 1)
                self.assertEqual(row["measures"]["correct_record"], 1)
                self.assertEqual(row["measures"]["doctor_correction_calls"], 0)
            static = next(row for row in report["runs"] if row["arm"] == "M3_static")
            self.assertEqual(static["measures"]["state_extraction_calls"], 0)
            self.assertEqual(static["measures"]["doctor_model_calls"], 0)
            self.assertTrue((output / "sop_static_mapping.json").is_file())
            before = model.call_count
            self.assertEqual(report, core.run_study(output, self.cases, self.labels, self.mapping, setup, {}, resume=True))
            self.assertEqual(model.call_count, before)

    def test_mechanism_setup_freezes_four_cases_and_original_service_configuration(self):
        setup = {**self.setup, "max_questions": 25, "seed": 20261216}
        cases = [{**self.cases[0], "case_id": f"fixture_{i}"} for i in range(11)]
        provenance = {"source_sop_sha256": "sop", "sop_input_sha256": "input",
                      "m2_m3_shared_knowledge_sha256": "knowledge"}
        plan = core._run_plan(cases, setup, provenance)
        runs = [{"case": scene["case"], "repeat": scene["repeat"], "arm": arm}
                for scene in plan["scenes"] for arm in scene["order"]]
        with tempfile.TemporaryDirectory() as temp:
            report = Path(temp) / "report.json"
            report.write_text(json.dumps({"schema": core.SCHEMA, "plan": plan, "runs": runs}))
            result, config, lineage = core.mechanism_setup(report, provenance)
            self.assertEqual(len(config["case_ids"]), 4)
            self.assertEqual(result["endpoints"], setup["endpoints"])
            self.assertEqual(result["model_revision"], setup["model_revision"])
            self.assertEqual(result["repeat_policy"], "bounded_repeat_recovery")
            self.assertEqual(len(lineage["mechanism_baseline_report_sha256"]), 64)
            with self.assertRaisesRegex(ValueError, "冻结 Qwen SOP"):
                core.mechanism_setup(report, {**provenance, "source_sop_sha256": "other"})
            report.write_text(json.dumps({"schema": core.SCHEMA, "plan": plan, "runs": runs[:-1]}))
            with self.assertRaisesRegex(ValueError, "完整 11 例"):
                core.mechanism_setup(report, provenance)
