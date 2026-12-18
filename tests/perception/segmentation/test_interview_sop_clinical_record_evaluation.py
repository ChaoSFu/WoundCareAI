"""Common structured record scoring must preserve clinical uncertainty and frozen capture."""

import copy
import json
import unittest
from unittest.mock import Mock

from scripts.interviews.sop_clinical_fact_ledger import ClinicalFactLedger, FactDefinition
from scripts.interviews.sop_clinical_record_evaluation import evaluate_record, project_record
from scripts.interviews.sop_clinical_record_methods import generate_g1_record, generate_g2_record
from scripts.interviews.sop_independent_scoring import score_capture


class ClinicalRecordEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.field = "medication.current"
        self.dialogue = {"turns": [
            {"turn_id": "T001", "role": "patient", "text": "以前用过甲药"},
            {"turn_id": "T002", "role": "patient", "text": "现在使用乙药"},
        ], "initial_chart": []}
        self.case = {"facts": [
            {"id": "past", "field": self.field, "state": "present", "value": "甲药", "scope": "current",
             "temporal_status": "past", "scorable": True},
            {"id": "current", "field": self.field, "state": "present", "value": "乙药", "scope": "current",
             "temporal_status": "current", "scorable": True},
        ]}
        self.scopes = {"patient": {"patient1": "current"}}
        self.ledger = ClinicalFactLedger([FactDefinition(self.field, "用药合成字段", "fixture", "approved",
                                                         subject_types=("patient", "unknown"))],
                                         subjects={"patient": ["patient1"]})
        self.ledger.register_turns(self.dialogue["turns"])
        self.proposals = [{"concept_id": self.field, "subfield_id": None, "subject_type": "patient",
                           "subject_id": "patient1", "value": value, "assertion": "present",
                           "temporal_status": period, "event_time": None,
                           "evidence_refs": [{"source_type": "patient_turn", "source_id": turn, "quote": quote}]}
                          for value, period, turn, quote in (("甲药", "past", "T001", "以前用过甲药"),
                                                               ("乙药", "current", "T002", "现在使用乙药"))]
        self.assertEqual(len(self.ledger.ingest(self.proposals)["accepted"]), 2)
        self.ids = [fact["fact_id"] for fact in self.ledger.snapshot()["facts"]]

    def capture(self):
        verdict = {"facts": [{"fact_id": key, "dialogue": {"status": "correct", "evidence": [
            {"turn_id": turn, "quote": quote}]}}
            for key, turn, quote in (("past", "T001", "甲药"), ("current", "T002", "乙药"))], "patient_claim_issues": []}
        return score_capture(self.case, self.dialogue, Mock(return_value=verdict), judge_model="fixture")

    def verdict(self):
        return {"facts": [{"fact_id": key, "record": {"status": "correct", "evidence": [
            {"record_id": record_id, "quote": quote}]}, "dialogue_support": [
                {"record_id": record_id, "turn_id": turn, "quote": quote}], "chart_support": []}
            for key, record_id, quote, turn in (("past", "entry_01", "甲药", "T001"),
                                                ("current", "entry_02", "乙药", "T002"))],
                "record_claim_issues": []}

    def score(self, generation, capture, verdict=None, scopes=None):
        judge = Mock(return_value=self.verdict() if verdict is None else verdict)
        result = evaluate_record(self.case, self.dialogue, generation, capture, judge,
                                 judge_model="fixture", subject_scopes=scopes)
        request = json.loads(judge.call_args_list[0].args[0][1]["content"])
        self.assertNotIn("summary", {item["record_id"] for item in request["final_record"]})
        return result

    def test_common_schema_retains_distinct_periods_and_candidate_status(self):
        g2 = generate_g2_record(self.ledger)
        g1 = generate_g1_record(self.ledger, lambda _: {"record_fact_ids": self.ids,
                                                       "summary_fact_ids": self.ids[:1]})
        before = copy.deepcopy(g2)
        projection = project_record("G2", g2, dialogue=self.dialogue, subject_scopes=self.scopes)
        self.assertEqual([row["temporal_status"] for row in projection["scoring_record"]["entries"]], ["past", "current"])
        self.assertEqual([row["scope"] for row in projection["scoring_record"]["entries"]], ["current", "current"])
        self.assertEqual(projection["verification_counts"], {"candidate": 2})
        self.assertEqual(projection["record_id_map"]["entry_01"]["verification_status"], "semantic_review_pending")
        frozen = self.capture()
        frozen_before = copy.deepcopy(frozen)
        for generated in (g1, g2):
            with self.subTest(method=generated["method"]):
                score = self.score(generated, frozen, scopes=self.scopes)
                self.assertEqual(score["record_rate"], 1)
                self.assertEqual(score["semantic_record_coverage"], 1)
                self.assertEqual(score["evidence_retention"], 1)
                self.assertEqual(score["correct_record"], 2)
                self.assertEqual(score["projection"]["verification_counts"], {"candidate": 2})
                self.assertEqual(score["capture_sha256"], frozen["capture_sha256"])
        self.assertEqual(frozen, frozen_before)
        self.assertEqual(g2, before)

    def test_missing_metadata_rule_applies_to_legacy_and_atomic_equally(self):
        legacy = {"method": "G0", "record": {"summary": "既往甲药、当前乙药", "handoff": [], "entries": [
            {"field": self.field, "state": "present", "value": "甲药", "scope": "current",
             "temporal_status": "unspecified", "turn_ids": ["T001"]},
            {"field": self.field, "state": "present", "value": "乙药", "scope": "current",
             "temporal_status": "current", "turn_ids": ["T002"]}]}}
        atomic = generate_g2_record(self.ledger)
        atomic["record"]["candidate_facts"][0]["temporal_status"] = "unspecified"
        for generation in (legacy, atomic):
            with self.subTest(method=generation["method"]):
                score = self.score(generation, self.capture(), scopes=self.scopes)
                self.assertEqual(score["raw_independent_score"]["record_rate"], 1)
                self.assertEqual(score["record_rate"], 0.5)
                self.assertEqual(score["temporal_error_rate"], 0)
                self.assertEqual(score["temporal_missing_rate"], 0.5)
                self.assertEqual(score["retained_fact_ids"], ["current"])
                self.assertEqual(score["fact_ratings"][0]["supported_record_status"], "unsupported")

    def test_unmapped_atomic_scope_never_becomes_current_and_explicit_errors_are_counted(self):
        g2 = generate_g2_record(self.ledger)
        score = self.score(g2, self.capture())
        self.assertEqual(score["subject_scope_missing_rate"], 1)
        self.assertEqual(score["record_rate"], 0)
        scopes = {"patient": {"patient1": "other_wound"}}
        with self.assertRaisesRegex(ValueError, "范围映射"):
            project_record("G2", g2, dialogue=self.dialogue, subject_scopes=scopes)
        g2["record"]["candidate_facts"][0]["temporal_status"] = "current"
        score = self.score(g2, self.capture(), scopes=self.scopes)
        self.assertEqual(score["temporal_error_rate"], 0.5)
        self.assertEqual(score["temporal_missing_rate"], 0)
        self.assertEqual(score["missing_fact_rate"], 0)

    def test_any_missing_qualifier_in_cited_rows_withholds_supported_credit(self):
        legacy = {"method": "G0", "record": {"summary": "", "handoff": [], "entries": [
            {"field": self.field, "state": "present", "value": "甲药", "scope": "current",
             "temporal_status": "past", "turn_ids": ["T001"]},
            {"field": self.field, "state": "present", "value": "乙药", "scope": "current",
             "temporal_status": "unspecified", "turn_ids": ["T002"]}]}}
        verdict = self.verdict()
        verdict["facts"][0]["record"]["evidence"].append({"record_id": "entry_02", "quote": "乙药"})
        score = self.score(legacy, self.capture(), verdict)
        self.assertEqual(score["raw_independent_score"]["record_rate"], 1)
        self.assertEqual(score["record_rate"], 0)
        self.assertEqual(score["temporal_missing_count"], 2)

    def test_malformed_evidence_rejected_instead_of_granted_credit(self):
        g2 = generate_g2_record(self.ledger)
        g2["record"]["candidate_facts"][0]["evidence_refs"][0]["quote"] = "不在原文"
        judge = Mock()
        with self.assertRaisesRegex(ValueError, "证据不符"):
            evaluate_record(self.case, self.dialogue, g2, self.capture(), judge, judge_model="fixture",
                            subject_scopes=self.scopes)
        judge.assert_not_called()

    def test_incomplete_scoring_does_not_turn_missing_grade_into_zero(self):
        g2 = generate_g2_record(self.ledger)
        partial = self.verdict()
        partial["facts"][1]["record"]["evidence"][0]["record_id"] = "entry_99"
        score = self.score(g2, self.capture(), partial, scopes=self.scopes)
        self.assertIsNone(score["record_rate"])
        self.assertIsNone(score["semantic_record_coverage"])
        self.assertIsNone(score["missing_fact_rate"])
        self.assertEqual(score["fact_rating_missing_count"], 1)
        self.assertIsNone(score["temporal_error_rate"])
        self.assertIsNone(score["evidence_retention"])
