"""Deterministic validation for evidence-scoped research facts."""

import json
import unittest

from scripts.interviews.sop_clinical_fact_ledger import ClinicalFactLedger, FactDefinition


def definition(concept, subjects, *, subfield=None, cardinality="multiple"):
    return FactDefinition(concept, concept, "synthetic-test", "approved", subfield, subjects, cardinality)


def proposal(concept, subject_type, subject_id, value, citation, *, subfield=None, temporal="current",
             assertion="present", event_time=None, correction=None):
    item = {"concept_id": concept, "subfield_id": subfield, "subject_type": subject_type, "subject_id": subject_id,
            "value": value, "assertion": assertion, "temporal_status": temporal, "event_time": event_time,
            "evidence_refs": [citation]}
    if correction is not None:
        item["corrects_fact_id"] = correction
    return item


class InterviewSopClinicalFactLedgerTest(unittest.TestCase):
    def setUp(self):
        patient_only = ("patient",)
        wound_or_unknown = ("wound", "unknown")
        self.ledger = ClinicalFactLedger([
            definition("medication.current", patient_only),
            definition("medication.current", patient_only, subfield="dose"),
            definition("history.diabetes", patient_only),
            definition("history.allergies", patient_only),
            definition("history.allergies", patient_only, subfield="reaction"),
            definition("care.current_treatment", wound_or_unknown),
            definition("wound.location", wound_or_unknown, cardinality="single"),
        ], subjects={"patient": ("P01",), "wound": ("W01", "W02")})

    def evidence(self, turn_id, text, **extra):
        self.ledger.register_turns([{"turn_id": turn_id, "role": "patient", "text": text, **extra}])
        return {"source_type": "patient_turn", "source_id": turn_id, "quote": text}

    def test_medication_periods_and_unknown_dose_coexist(self):
        old = self.evidence("T001", "去年春天用过药甲。")
        current = self.evidence("T003", "现在用药乙，多少剂量不清楚。")
        self.assertFalse(self.ledger.ingest([
            proposal("medication.current", "patient", "P01", "药甲", old, temporal="past", event_time="去年春天"),
            proposal("medication.current", "patient", "P01", "药乙", current),
            proposal("medication.current", "patient", "P01", None, current, subfield="dose", assertion="unknown"),
        ])["rejected"])
        facts = self.ledger.snapshot()["facts"]
        self.assertEqual([(x["value"], x["subfield_id"], x["assertion"], x["temporal_status"], x["event_time"])
                          for x in facts], [("药甲", None, "present", "past", "去年春天"),
                                           ("药乙", None, "present", "current", None),
                                           (None, "dose", "unknown", "current", None)])

    def test_diabetes_is_patient_scoped_and_unknown_time_stays_unspecified(self):
        citation = self.evidence("T001", "有糖尿病史。")
        result = self.ledger.ingest([
            proposal("history.diabetes", "wound", "W01", "糖尿病", citation, temporal=None),
            proposal("history.diabetes", "patient", "P01", "糖尿病", citation, temporal=None),
        ])
        self.assertEqual(result["rejected"], [{"index": 1, "reason": "unregistered_or_incompatible_subject"}])
        self.assertEqual(self.ledger.snapshot()["facts"][0]["temporal_status"], "unspecified")

    def test_known_allergy_and_unknown_detail_stay_separate(self):
        known = self.evidence("T001", "我对药甲过敏。")
        detail = self.evidence("T003", "具体是什么反应想不起来。")
        self.ledger.ingest([
            proposal("history.allergies", "patient", "P01", "药甲", known, temporal="past"),
            proposal("history.allergies", "patient", "P01", None, detail, subfield="reaction", temporal="past",
                     assertion="unknown"),
        ])
        self.assertEqual([(f["value"], f["assertion"]) for f in self.ledger.snapshot()["facts"]],
                         [("药甲", "present"), (None, "unknown")])

    def test_two_wounds_and_an_unresolved_identity_are_separate(self):
        first = self.evidence("T001", "一处由医护处理，另一处自己处理。")
        unresolved = self.evidence("T003", "不记得哪处之前包过。")
        result = self.ledger.ingest([
            proposal("care.current_treatment", "wound", "W01", "医护处理", first),
            proposal("care.current_treatment", "wound", "W02", "自己处理", first),
            proposal("care.current_treatment", "unknown", None, "包扎", unresolved, temporal=None),
            proposal("care.current_treatment", "wound", "W03", "包扎", unresolved),
        ])
        self.assertEqual(result["rejected"], [{"index": 4, "reason": "unregistered_or_incompatible_subject"}])
        self.assertEqual([f["subject_id"] for f in self.ledger.snapshot()["facts"]], ["W01", "W02", None])

    def test_reinforcement_merges_citations_without_adding_a_fact(self):
        first = self.evidence("T001", "现在用药乙。")
        second = self.evidence("T003", "还在用药乙。")
        template = proposal("medication.current", "patient", "P01", "药乙", first)
        self.ledger.ingest([template])
        result = self.ledger.ingest([{**template, "evidence_refs": [second]}, template])
        self.assertEqual([x["operation"] for x in result["accepted"]], ["merged_evidence", "duplicate"])
        self.assertEqual(self.ledger.snapshot()["facts"][0]["evidence_refs"], [first, second])

    def test_explicit_new_correction_is_candidate_until_reviewed(self):
        prior = self.evidence("T001", "是在左足。")
        new = self.evidence("T003", "说错了，是右足。")
        fact_id = self.ledger.ingest([proposal("wound.location", "wound", "W01", "左足", prior)])["accepted"][0]["fact_id"]
        self.ledger.review(fact_id, decision="accept", reviewer="fixture reviewer")
        update = self.ledger.ingest([proposal("wound.location", "wound", "W01", "右足", new, correction=fact_id)])
        corrected_id = update["accepted"][0]["fact_id"]
        before, after = self.ledger.snapshot()["facts"]
        self.assertIsNone(before["superseded_by"])
        self.assertEqual(after["verification_status"], "semantic_review_pending")
        self.assertEqual(before["conflict_fact_ids"], [corrected_id])
        self.assertEqual(before["pending_correction_fact_ids"], [corrected_id])
        self.ledger.review(corrected_id, decision="accept", reviewer="fixture reviewer")
        snapshot = self.ledger.snapshot()
        self.assertEqual(snapshot["facts"][0]["superseded_by"], corrected_id)
        self.assertEqual(snapshot["facts"][0]["evidence_refs"], [prior])
        self.assertEqual(snapshot["facts"][0]["pending_correction_fact_ids"], [])
        self.assertEqual(snapshot["facts"][1]["conflict_fact_ids"], [])
        self.assertEqual(snapshot["history"][-1]["superseded_fact_id"], fact_id)

    def test_conflict_and_unconfirmed_replacement_are_not_silently_resolved(self):
        first = self.evidence("T001", "有糖尿病。")
        second = self.evidence("T003", "没有糖尿病。")
        old = self.ledger.ingest([proposal("history.diabetes", "patient", "P01", "糖尿病", first)])["accepted"][0]
        change = proposal("history.diabetes", "patient", "P01", None, second, assertion="absent", correction=old["fact_id"])
        self.assertEqual(self.ledger.ingest([change])["rejected"][0]["reason"], "correction_without_explicit_new_evidence")
        change.pop("corrects_fact_id")
        self.ledger.ingest([change])
        facts = self.ledger.snapshot()["facts"]
        self.assertEqual([x["assertion"] for x in facts], ["present", "absent"])
        self.assertEqual(facts[0]["conflict_fact_ids"], [facts[1]["fact_id"]])
        self.assertEqual(facts[1]["conflict_fact_ids"], [facts[0]["fact_id"]])

    def test_hidden_fields_never_leave_projected_evidence_and_invalid_references_are_rejected(self):
        source = self.evidence("T001", "公开患者话轮", disclosures=[{"value": "hidden disclosure"}],
                               reference_facts=[{"value": "hidden reference"}])
        self.ledger.register_turns([{"turn_id": "T002", "role": "doctor", "text": "doctor text"}])
        self.ledger.register_chart([
            {"chart_id": "C001", "field": "history.diabetes", "value": "公开病历原文", "scope": "current",
             "applicable_to_current_visit": True, "reference_facts": ["hidden chart reference"]},
            {"chart_id": "C002", "field": "history.diabetes", "value": "inapplicable chart",
             "applicable_to_current_visit": False},
        ])
        message = json.dumps(self.ledger.extraction_input(), ensure_ascii=False)
        self.assertIn("公开患者话轮", message)
        self.assertIn("公开病历原文", message)
        for marker in ("hidden", "disclosures", "reference_facts", "doctor text", "inapplicable chart"):
            self.assertNotIn(marker, message)
        candidate = proposal("history.diabetes", "patient", "P01", "糖尿病", source)
        result = self.ledger.ingest([
            {**candidate, "verification_status": "semantically_verified"},
            {**candidate, "evidence_refs": [{**source, "quote": "hidden disclosure"}]},
            {**candidate, "evidence_refs": [{**source, "source_id": "T002", "quote": "doctor text"}]},
            {**candidate, "event_time": "三天前"},
            {**candidate, "evidence_refs": [{"source_type": "chart", "source_id": "C001", "quote": "公开病历原文"}]},
        ])
        self.assertEqual([row["reason"] for row in result["rejected"]],
                         ["invalid_fact_shape", "invalid_evidence_quote", "invalid_evidence_quote",
                          "event_time_without_literal_evidence"])
        self.assertEqual(self.ledger.snapshot()["facts"][0]["source_type"], "chart")

    def test_unapproved_definition_is_rejected(self):
        with self.assertRaises(ValueError):
            FactDefinition("history.diabetes", "糖尿病史", "unreviewed", "draft")
