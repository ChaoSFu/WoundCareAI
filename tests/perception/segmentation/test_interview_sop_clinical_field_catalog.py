"""Research field typing and evidence boundaries of the frozen extraction catalog."""

import json
import unittest

from scripts.interviews.sop_clinical_fact_ledger import ClinicalFactLedger
from scripts.interviews.sop_clinical_field_catalog import build_frozen_field_catalog, catalog_definitions


class InterviewSopClinicalFieldCatalogTest(unittest.TestCase):
    def setUp(self):
        self.source = {
            "fields": [
                {"id": "wound.location", "label": "合成伤口部位", "definition": "合成字段定义"},
                {"id": "history.diabetes", "label": "合成病史字段"},
                {"id": "unregistered.ambiguous", "label": "合成对象未明字段"},
            ],
            "reference_facts": ["not an extraction definition"],
            "required_fields": ["wound.location"],
        }
        self.provenance = {
            "sop_input_sha256": "a" * 64,
            "source_sop_sha256": "b" * 64,
            "m2_m3_shared_knowledge_sha256": "c" * 64,
            "reference_facts": "not extraction provenance",
        }
        self.catalog = build_frozen_field_catalog(self.source, self.provenance)
        self.definitions = catalog_definitions(self.catalog)

    def ledger(self):
        return ClinicalFactLedger(self.definitions, subjects=self.catalog["subjects"], allow_engineering_fields=True)

    def test_frozen_catalog_registers_extraction_only_scope_and_requires_opt_in(self):
        self.assertEqual(self.catalog["clinical_review_status"], "pending")
        fields = {item.concept_id: item for item in self.definitions}
        self.assertEqual(fields["wound.location"].definition, "合成字段定义")
        self.assertEqual(fields["wound.location"].subject_types, ("wound", "unknown"))
        self.assertEqual(fields["history.diabetes"].subject_types, ("patient", "unknown"))
        self.assertEqual(fields["unregistered.ambiguous"].subject_types, ("unknown",))
        self.assertTrue(all(item.review_status == "engineering_frozen" for item in self.definitions))
        self.assertEqual(self.catalog["subject_scopes"], {
            "patient": {"patient_current": "current"}, "wound": {"wound_current": "current"},
        })
        self.assertNotIn("reference_facts", json.dumps(self.catalog))
        self.assertNotIn("required_fields", json.dumps(self.catalog))
        self.assertEqual(self.catalog, json.loads(json.dumps(self.catalog)))
        with self.assertRaises(ValueError):
            ClinicalFactLedger(self.definitions, subjects=self.catalog["subjects"])

    def test_optional_question_context_never_becomes_citable(self):
        ledger = self.ledger()
        ledger.register_turns([
            {"turn_id": "T001", "role": "doctor", "action": "ask", "text": "第一条合成问题",
             "disclosures": ["not public 1"]},
            {"turn_id": "T002", "role": "patient", "action": "reply", "text": "没有。",
             "reference_facts": ["not public 2"]},
            {"turn_id": "T003", "role": "doctor", "action": "ask", "text": "第二条合成问题"},
        ], include_question_context=True)
        ledger.register_turns([{"turn_id": "T004", "role": "patient", "action": "reply", "text": "有一处。"}],
                              include_question_context=True)
        payload = ledger.extraction_input()
        self.assertEqual(payload["question_context"], {
            "T002": {"doctor_turn_id": "T001", "text": "第一条合成问题"},
            "T004": {"doctor_turn_id": "T003", "text": "第二条合成问题"},
        })
        self.assertNotIn("not public", json.dumps(payload, ensure_ascii=False))
        fact = {"concept_id": "history.diabetes", "subfield_id": None, "subject_type": "patient",
                "subject_id": "patient_current", "value": None, "assertion": "absent", "temporal_status": "unspecified",
                "event_time": None, "evidence_refs": [{"source_type": "patient_turn", "source_id": "T002", "quote": "没有"}]}
        result = ledger.ingest([
            {**fact, "evidence_refs": [{"source_type": "patient_turn", "source_id": "T001", "quote": "第一条合成问题"}]},
            {**fact, "evidence_refs": [{"source_type": "patient_turn", "source_id": "T002", "quote": "第一条合成问题"}]},
            {**fact, "subject_type": "wound", "subject_id": "wound_current"},
            fact,
        ])
        self.assertEqual([item["reason"] for item in result["rejected"]],
                         ["invalid_evidence_quote", "invalid_evidence_quote", "unregistered_or_incompatible_subject"])
        self.assertEqual(ledger.snapshot()["facts"][0]["verification_status"], "semantic_review_pending")

    def test_provenance_and_duplicate_fields_are_rejected(self):
        with self.assertRaises(ValueError):
            build_frozen_field_catalog(self.source, {**self.provenance, "sop_input_sha256": "missing"})
        with self.assertRaises(ValueError):
            build_frozen_field_catalog({**self.source, "fields": self.source["fields"] * 2}, self.provenance)
        self.catalog["field_definitions"][1]["subject_types"] = ["wound"]
        with self.assertRaises(ValueError):
            catalog_definitions(self.catalog)

    def test_re_registering_history_does_not_attach_future_context(self):
        ledger = self.ledger()
        history = [
            {"turn_id": "T001", "role": "patient", "action": "opening", "text": "合成开场。"},
            {"turn_id": "T002", "role": "doctor", "action": "ask", "text": "合成后续提问"},
        ]
        ledger.register_turns(history, include_question_context=True)
        ledger.register_turns(history, include_question_context=True)
        self.assertEqual(ledger.extraction_input()["question_context"], {})
