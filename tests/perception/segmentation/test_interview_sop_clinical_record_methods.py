"""Test candidate record assembly without treating extracted claims as confirmed facts."""

import json
import unittest

from scripts.interviews.offline_sop_pipeline import PipelineError
from scripts.interviews.sop_clinical_fact_ledger import ClinicalFactLedger, FactDefinition
from scripts.interviews.sop_clinical_record_methods import (
    extract_ledger_candidates, generate_g1_record, generate_g2_record,
)
from scripts.interviews.sop_dialogue_runtime import InvalidModelOutput


class ClinicalRecordMethodsTest(unittest.TestCase):
    def setUp(self):
        self.ledger = ClinicalFactLedger([
            FactDefinition("medication.current", "合成用药字段", "synthetic_fixture", "approved",
                           subject_types=("patient",)),
        ], subjects={"patient": ["patient1"]})
        self.ledger.register_turns([
            {"turn_id": "T001", "role": "patient", "text": "以前服用甲药。",
             "disclosures": [{"fact_id": "PRIVATE_REFERENCE"}]},
            {"turn_id": "T002", "role": "patient", "text": "现在服用乙药。"},
        ])

        def propose(messages):
            payload = json.loads(messages[1]["content"])
            self.assertNotIn("PRIVATE_REFERENCE", str(payload))
            self.assertEqual(set(payload), {"field_definitions", "subjects", "patient_turns", "initial_chart"})
            return {"facts": [{"concept_id": "medication.current", "subfield_id": None,
                               "subject_type": "patient", "subject_id": "patient1", "value": value,
                               "assertion": "present", "temporal_status": period, "event_time": None,
                               "evidence_refs": [{"source_type": "patient_turn", "source_id": turn_id, "quote": quote}]}
                              for value, period, turn_id, quote in (("甲药", "past", "T001", "以前服用甲药"),
                                                                   ("乙药", "current", "T002", "现在服用乙药"))]}

        self.assertEqual(len(extract_ledger_candidates(self.ledger, propose)["accepted"]), 2)
        self.ids = [fact["fact_id"] for fact in self.ledger.snapshot()["facts"]]

    def test_g2_keeps_all_scoped_facts_even_when_summary_only_selects_one(self):
        result = generate_g2_record(self.ledger, lambda _: {"summary_fact_ids": [self.ids[0]]})
        record = result["record"]
        self.assertEqual(result["record_fact_ids"], self.ids)
        self.assertEqual(len(record["candidate_facts"]), 2)
        self.assertEqual(record["reviewed_facts"], [])
        self.assertEqual(result["omitted_fact_ids"], [])
        self.assertEqual({fact["temporal_status"] for fact in record["candidate_facts"]}, {"past", "current"})
        self.assertIn("待核实", record["summary"])
        self.assertEqual(record["summary_fact_ids"], [self.ids[0]])

    def test_g1_selection_is_a_distinct_omission_mechanism(self):
        result = generate_g1_record(self.ledger, lambda _: {"record_fact_ids": [self.ids[1]], "summary_fact_ids": []})
        self.assertEqual(result["omitted_fact_ids"], [self.ids[0]])
        self.assertEqual(len(result["record"]["candidate_facts"]), 1)
        with self.assertRaises(InvalidModelOutput):
            generate_g1_record(self.ledger, lambda _: {"record_fact_ids": self.ids, "summary_fact_ids": ["unknown"]})

    def test_g2_hallucinated_id_or_unavailable_summary_cannot_erase_facts(self):
        invalid = generate_g2_record(self.ledger, lambda _: {"summary_fact_ids": ["made_up"]})
        self.assertEqual(invalid["summary_selection_status"], "invalid_summary_used_ledger_order")

        def broken(_):
            raise PipelineError("fixture outage")

        offline = generate_g2_record(self.ledger, broken)
        self.assertEqual(offline["summary_selection_status"], "summary_service_failed_used_ledger_order")
        self.assertEqual(offline["record"], invalid["record"])
        self.assertEqual(offline["record_fact_ids"], self.ids)

    def test_review_status_survives_selection(self):
        self.ledger.review(self.ids[0], decision="accept", reviewer="fixture reviewer")
        result = generate_g2_record(self.ledger)
        self.assertEqual([fact["fact_id"] for fact in result["record"]["reviewed_facts"]], [self.ids[0]])
        self.assertEqual([fact["fact_id"] for fact in result["record"]["candidate_facts"]], [self.ids[1]])
