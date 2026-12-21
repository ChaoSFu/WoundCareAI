"""Regression checks for the separate terminal and auxiliary repair path."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from scripts.interviews import sop_mechanism_v2_auxiliary_repair as repair
from scripts.interviews.offline_sop_pipeline import LLMOutputError, digest_file, write_json
from scripts.interviews.sop_core_study import _digest, generate_terminal_record
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput
from scripts.interviews.sop_independent_scoring import score_capture, score_record


FIELD = "wound.location"
LABELS = {FIELD: "伤口部位"}
ENTRY = {"field": FIELD, "state": "present", "value": "脚踝", "scope": "current", "turn_ids": ["T001"]}
OPENING = {"role": "patient", "action": "opening", "text": "伤口在脚踝"}
DIALOGUE = {"turns": [{"turn_id": "T001", **OPENING}], "status": "completed"}
FACTS = [{"id": "private-reference", "field": FIELD, "state": "present", "value": "脚踝",
          "scope": "current", "scorable": True}]
CAPTURE = {"facts": [{"fact_id": "private-reference", "dialogue": {
    "status": "correct", "evidence": [{"turn_id": "T001", "quote": "脚踝"}]}}], "patient_claim_issues": []}
RECORD = {"summary": "", "entries": [ENTRY], "handoff": []}
RECORD_SCORE = {"facts": [{"fact_id": "private-reference",
                           "record": {"status": "correct", "evidence": [{"record_id": "entry_01", "quote": "脚踝"}]},
                           "dialogue_support": [{"record_id": "entry_01", "turn_id": "T001", "quote": "脚踝"}],
                           "chart_support": []}], "record_claim_issues": []}


class AuxiliaryRepairTest(unittest.TestCase):
    def test_terminal_indexed_repair_uses_only_observed_turns_and_preserves_good_entries(self):
        second = {**ENTRY, "temporal_status": "yesterdays", "value": "虚构文字"}
        bad = {"record": {**RECORD, "summary": "无证据结论", "entries": [ENTRY, second]}}
        calls = Mock(side_effect=[bad, {"repairs": [{"section": "entries", "index": 2, "replacement": None}]}])
        attempts = []

        result, flags = generate_terminal_record({**DIALOGUE, "reference_facts": FACTS}, LABELS, calls, attempts=attempts)

        self.assertEqual(result["entries"], [ENTRY])
        self.assertNotIn("无证据结论", result["summary"])
        self.assertEqual(result["handoff"][0]["field"], FIELD)
        self.assertEqual(flags, [])
        self.assertEqual(attempts[0]["structural_repairs"], ["unwrap_record_object"])
        payload = json.loads(calls.call_args.args[0][1]["content"])
        self.assertNotIn("private-reference", str(payload))
        error = payload["validation_errors"][0]
        self.assertEqual((error["index"], error["field"], error["current"]), (2, FIELD, "yesterdays"))
        self.assertIn("past", error["required"])

    def test_only_confirmed_truncation_expands_budget_and_unsupported_entry_exhausts_recovery(self):
        calls = []
        attempts = []

        def invoke(messages, transport, increase):
            calls.append(increase)
            if len(calls) == 1:
                transport["finish_reason"] = "length"
                transport["raw_assistant_text"] = '{"entries":['
                raise LLMOutputError("truncated")
            if len(calls) == 2:
                return {**RECORD, "entries": [{**ENTRY, "value": "无证据"}]}
            return {"repairs": [{"section": "entries", "index": 1, "replacement": {**ENTRY, "value": "无证据"}}]}

        with self.assertRaisesRegex(InvalidModelOutput, "record_value_not_grounded"):
            generate_terminal_record(DIALOGUE, LABELS, Mock(), attempts=attempts, traced_chat=invoke)
        self.assertEqual(calls, [False, True, True, True])
        self.assertEqual(attempts[0]["transport"]["raw_assistant_text"], '{"entries":[')
        self.assertEqual(attempts[-1]["validation_errors"][0]["index"], 1)

    def test_frozen_scene_capture_repair_recomputes_retention_and_reuses_completed_stages(self):
        frozen_case = {"facts": FACTS}
        capture = score_capture(frozen_case, DIALOGUE, Mock(return_value={"facts": [], "patient_claim_issues": []}),
                                judge_model="fixture")
        final = score_record(frozen_case, DIALOGUE, RECORD, capture, Mock(return_value=RECORD_SCORE), judge_model="fixture")
        original = {"dialogue": DIALOGUE, "reference_facts": FACTS, "capture": capture, "doctor_record": RECORD,
                    "record_score": final, "phase_errors": {}}
        item = {"record": original, "row": {"scene_key": "0008-01-M2-R", "cqcr": 0.5}, "seed": 123}
        setup = {"models": {"judge": "fixture"}, "endpoints": {"judge": "http://127.0.0.1:8001/v1"},
                 "timeout_seconds": 120, "model_revision": "fixture",
                 "max_tokens": {"capture_judge": 9000, "record_judge": 9000}}
        old_hash = _digest(original)
        with TemporaryDirectory() as folder, patch.object(repair, "auxiliary_model_call", return_value=CAPTURE) as chat:
            out = Path(folder)
            after = repair.repair_scene(out, item, LABELS, setup, {"source": "fixture"})
            self.assertEqual(after, repair.repair_scene(out, item, LABELS, setup, {"source": "fixture"}))
        chat.assert_called_once()
        self.assertEqual(chat.call_args.args[2], "capture_judge")
        self.assertEqual(after["record"]["record_score"]["evidence_retention"], 1)
        self.assertEqual(repair.outcomes({**original, **after["record"]})["status"]["record_rate"], "valid")
        self.assertEqual(repair.outcomes(original)["status"]["record_rate"], "partial_evaluation")
        self.assertEqual(_digest(original), old_hash)
        self.assertEqual(item["row"]["cqcr"], 0.5)

    def test_no_captured_facts_is_not_applicable_for_retention(self):
        missing = {"facts": [{"fact_id": "private-reference", "dialogue": {"status": "missing", "evidence": []}}],
                   "patient_claim_issues": []}
        captured = score_capture({"facts": FACTS}, DIALOGUE, Mock(return_value=missing), judge_model="fixture")
        values = repair.outcomes({"reference_facts": FACTS, "capture": captured, "doctor_record": None})
        self.assertEqual(values["capture_rate"], 0)
        self.assertEqual(values["status"], {"capture_rate": "valid", "record_rate": "generation_failed",
                                           "evidence_retention": "not_applicable"})

    def test_entire_frozen_bundle_is_checked_and_checkpoint_tampering_is_rejected(self):
        def save_checkpoint(path, identity, value):
            write_json(path, {"identity": identity, "value": value, "value_sha256": _digest(value)})
            return digest_file(path)

        with TemporaryDirectory() as folder:
            directory = Path(folder)
            key = directory / "keys.json"
            ids = [f"demo_{case:03d}_e001" for case in (*range(1, 7), *range(8, 13))]
            frozen = {"targets": [], "reference_sha256": _digest(FACTS), "target_sha256": _digest([])}
            targets = {"cases": dict.fromkeys(ids, frozen)}
            target_file = directory / "case_evaluation_targets.json"
            write_json(target_file, targets)
            target_sha = digest_file(target_file)
            dimensions = {case: {"some-target": ["A001"]} for case in ids}
            write_json(key, {"cases": dimensions})
            plan = {"schema": repair.SCHEMA, "phase": "full", "coverage_protocol": repair.ATTRIBUTE_UNION_PROTOCOL,
                    "setup": {"mechanism_revision": repair.INTEGRATED_REVISION, "max_questions": 32, "repeats": 1},
                    "validated_integrated_repairs": {"valid": True}, "arms": list(repair.ARMS), "provenance": {},
                    "targets_sha256": target_sha, "key_questions": {"sha256": digest_file(key), "cases": dimensions},
                    "scenes": [{"case": ix, "case_id": case, "repeat": 1, "seed": ix, "order": list(repair.ARMS)}
                               for ix, case in enumerate(ids, 1)]}
            path = directory / "experiment_plan.json"
            write_json(path, plan)
            plan_sha = digest_file(path)
            stamp = {"plan_sha256": plan_sha, "targets_sha256": target_sha}
            ledger_sha = save_checkpoint(directory / "reference_fact_ledger.json", stamp,
                                         {case: {"facts": FACTS, **frozen} for case in ids})
            rows, opening_hashes = [], []
            for index, case in enumerate(ids, 1):
                prefix = f"{index:04d}-01"
                opening_sha = save_checkpoint(directory / "openings" / f"{prefix}.json",
                                              {"plan_sha256": plan_sha, "case_id": case, "seed": index}, {"opening": OPENING})
                opening_hashes.append({"case_id": case, "opening_sha256": opening_sha})
                for arm in repair.ARMS:
                    identifier = f"{prefix}-{arm}"
                    review_path = directory / "review" / f"{identifier}.json"
                    review_sha = save_checkpoint(review_path, {"plan_sha256": plan_sha, "opening_sha256": opening_sha,
                                                               "scene_key": identifier},
                                                 {"case_id": case, "arm": arm, "dialogue": DIALOGUE, "reference_facts": FACTS})
                    stamp = {"plan_sha256": plan_sha, "source_sha256": review_sha, "target_sha256": frozen["target_sha256"]}
                    save_checkpoint(directory / "evaluation" / f"{identifier}.json", stamp, {"coverage": {
                        "cqcr": 0.5, "protocol": repair.ATTRIBUTE_UNION_PROTOCOL, "unknown_components": []}})
                    rows.append({"scene_key": identifier, "case_id": case, "arm": arm, "repeat": 1, "status": "completed",
                                 "cqcr": 0.5, **dict.fromkeys(repair.METRICS)})
            write_json(directory / "evaluation_manifest.json", {"experiment_plan_sha256": plan_sha,
                "frozen_targets_sha256": target_sha, "reference_fact_ledger_sha256": ledger_sha,
                "shared_openings": opening_hashes})
            write_json(directory / "report.json", {"plan": plan, "runs": rows})
            with (patch.object(repair, "load_source", return_value=({"fields": [{"id": FIELD, "label": LABELS[FIELD]}]}, {}, {})),
                  patch.object(repair, "validate_key_questions", return_value=dimensions)):
                _, _, bundle, identity = repair.load_bundle(directory, key, directory)
                self.assertEqual(len(bundle), 66)
                self.assertEqual(len(identity["scenes"]), 66)
                self.assertEqual(sum(repair._priority(item) is not None for item in bundle), 12)
                tampered = json.loads(review_path.read_text())
                tampered["value"]["dialogue"]["turns"][0]["text"] = "不可修改"
                write_json(review_path, tampered)
                with self.assertRaisesRegex(ValueError, "检查点内容校验失败"):
                    repair.load_bundle(directory, key, directory)
