"""Run the record experiment against a generated frozen 44-scene archive."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import test_interview_sop_core_study as fixtures
from scripts.interviews import sop_clinical_record_study as study
from scripts.interviews import sop_core_study as core
from scripts.interviews.offline_sop_pipeline import LLMOutputError
from scripts.interviews.sop_clinical_record_methods import G1_ASSEMBLY, G2_SUMMARY, LEDGER_EXTRACTION
from scripts.interviews.sop_independent_scoring import RECORD_PROMPT


class ClinicalRecordStudyTest(unittest.TestCase):
    def test_five_frozen_cases_three_methods_and_shared_extraction(self):
        fixture = fixtures.InterviewSopCoreStudyTest()
        fixture.setUp()
        config = study.read_frozen(study.CONFIG)[0]
        case_ids = [*config["case_ids"], *(f"fixture_{i}" for i in range(6))]
        cases = [{**fixture.cases[0], "case_id": case_id} for case_id in case_ids]
        field_source = {"fields": [{"id": fixture.field, "label": "疼痛合成字段", "definition": "合成定义"}]}
        provenance = {"sop_input_sha256": "1" * 64, "source_sop_sha256": fixture.mapping["source_sop_sha256"],
                      "m2_m3_shared_knowledge_sha256": study._digest(fixture.mapping["knowledge"])}
        opened = []

        def model(url, model, messages, timeout, max_tokens, *, usage_observer, seed):
            system, payload = messages[0]["content"], json.loads(messages[1]["content"])
            self.assertIn(system, (LEDGER_EXTRACTION, G1_ASSEMBLY, G2_SUMMARY, RECORD_PROMPT))
            if system == RECORD_PROMPT:
                self.assertNotIn("summary", {item["record_id"] for item in payload["final_record"]})
                return fixture.model(url, model, messages, timeout, max_tokens, usage_observer=usage_observer, seed=seed)
            self.assertNotIn("private_F1", messages[1]["content"])
            usage_observer({"total_tokens": 10})
            if system == LEDGER_EXTRACTION:
                opened.append(seed)
                self.assertEqual(max_tokens, config["extractor_max_tokens"])
                self.assertEqual(payload["question_context"]["T003"]["doctor_turn_id"], "T002")
                return {"facts": [{"concept_id": fixture.field, "subfield_id": None, "subject_type": "wound",
                                   "subject_id": "wound_current", "value": fixture.answer, "assertion": "present",
                                   "temporal_status": "current", "event_time": None,
                                   "evidence_refs": [{"source_type": "patient_turn", "source_id": "T003", "quote": fixture.answer}]}]}
            ids = [fact["fact_id"] for fact in payload["facts"]]
            return ({"record_fact_ids": ids, "summary_fact_ids": ids} if system == G1_ASSEMBLY else {"summary_fact_ids": ids})

        with tempfile.TemporaryDirectory() as temp:
            source, out = Path(temp) / "archive", Path(temp) / "study"
            with patch.object(core, "local_chat", side_effect=fixture.model):
                core.run_study(source, cases, fixture.labels, fixture.mapping, fixture.setup, provenance)
            original = (source / "report.json").read_bytes()
            original_checkpoints = {path.name: path.read_bytes() for path in (source / "review").glob("*.json")}
            with (patch.object(study, "load_source", return_value=(field_source, fixture.mapping, provenance)),
                  patch.object(core, "local_chat", side_effect=model) as calls):
                report = study.run_study(source, Path(temp) / "comparison", out)
                self.assertEqual(calls.call_count, 30)
                self.assertEqual(report, study.run_study(source, Path(temp) / "comparison", out, resume=True))
                self.assertEqual(calls.call_count, 30)
            self.assertEqual(len(opened), 5)
            self.assertEqual(len(report["runs"]), 15)
            self.assertEqual(report["all_methods_scored_cases"], config["case_ids"])
            for method, arm in report["arms"].items():
                self.assertEqual(arm["metrics"]["record_rate"]["mean"], 1)
                self.assertEqual(arm["allocated_record_generation_cost"]["total_tokens"], 50 if method == "G0" else 100)
            self.assertEqual(report["shared_extraction_cost"]["calls"], 5)
            self.assertNotIn(fixture.answer, (out / "report.json").read_text())
            self.assertEqual(original, (source / "report.json").read_bytes())
            self.assertEqual(original_checkpoints, {path.name: path.read_bytes() for path in (source / "review").glob("*.json")})

    def test_extraction_error_is_not_converted_into_a_successful_empty_record(self):
        from scripts.interviews.sop_clinical_field_catalog import build_frozen_field_catalog

        checkpoint = {"seed": 2, "dialogue": {"turns": [], "initial_chart": []}}
        catalog = build_frozen_field_catalog({"fields": [{"id": "wound.pain", "label": "疼痛"}]},
                                            {"sop_input_sha256": "1" * 64, "source_sop_sha256": "2" * 64,
                                             "m2_m3_shared_knowledge_sha256": "3" * 64})
        fixture = fixtures.InterviewSopCoreStudyTest()
        fixture.setUp()
        with patch.object(core, "local_chat", side_effect=LLMOutputError("fixture")) as calls:
            ledger, extraction = study._extract(checkpoint, fixture.setup, catalog)
            self.assertEqual(extraction["state"], "failed")
            self.assertEqual(study._restore_ledger(checkpoint, catalog, extraction).snapshot(), ledger.snapshot())
            for method in ("G1", "G2"):
                result = study._generate(method, checkpoint, fixture.setup, ledger, extraction)
                self.assertFalse(result["generation_success"])
                self.assertEqual(result["error"], "shared_extraction_failed")
            self.assertEqual(calls.call_count, 1)
