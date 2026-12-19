"""Synthetic tests for the standalone concept audit and privacy-gated re-extraction."""

from __future__ import annotations

import argparse
import csv
import json
import shutil
import stat
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.interviews.offline_sop_pipeline import digest_file, save_manifest, write_json, write_jsonl
from scripts.interviews.sop_concept_audit import CURRENT, LEGACY, audit_corpus, write_audit
from scripts.interviews.sop_concept_catalog import CATALOG_PATH, V1_PATH
from scripts.interviews.sop_concept_reextract import _load_plan, _run, _verify_clearance
from src.perception.segmentation.interview_observations import load_concept_catalog, stable_observation_id


ROOT = Path(__file__).resolve().parents[3]
BATCH = "synthetic_concept_batch"


def observation(demo, index, concept, quote, *, kind="answer", source="patient_report", **fields):
    return {
        "concept_id": concept, "kind": kind, "source_type": source,
        "evidence": [{"demo_id": demo, "segment_id": f"{demo}_s{index:04d}", "quote": quote}],
        **fields,
    }


class ConceptAuditTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.project = Path(folder.name)
        self.research = self.project / "data/processed/interviews/sop_evaluation"
        self.source = self.research.parent / BATCH
        (self.project / "configs").mkdir()
        for path in (V1_PATH, CATALOG_PATH):
            shutil.copyfile(ROOT / path, self.project / path)
        self.catalog = self.project / CATALOG_PATH
        self.out = self.research / "review_run"
        legacy, current = "demo_001", "demo_002"
        save_manifest(self.source / "corpus_manifest.csv", [
            {"demo_id": demo, **dict.fromkeys(("authorization_status", "transcript_status", "redaction_status"), "approved")}
            for demo in (current, legacy)
        ])
        self.legacy_items = [
            observation(legacy, 1, "visit_purpose", "为何来？", kind="question", source="clinician_statement",
                        assertion_status="present", value=True),
            observation(legacy, 2, "unknown", "不清楚", assertion_status="unknown"),
            observation(legacy, 3, "other_format", "随便一条"),
        ]
        write_json(self.source / f"annotations/{legacy}.json", {"items": self.legacy_items})
        write_jsonl(self.source / f"redaction/{legacy}.jsonl", [
            {"segment_id": f"{legacy}_s{index:04d}", "deidentified_text": text, "speaker_role": role}
            for index, (text, role) in enumerate((("为何来？", "clinician"), ("不清楚", "patient"), ("随便一条", "unknown")), 1)
        ])
        self.current_items = [
            observation(current, 1, "history.diabetes", "以前有糖尿病吗？", kind="question", source="clinician_statement"),
            observation(current, 2, "diabetes_history", "没有", assertion_status="absent"),
            observation(current, 3, "history.diabetes", "血糖偏高", assertion_status="present"),
            observation(current, 3, "lab.blood_glucose", "血糖偏高"),
            observation(current, 4, "medication.current", "用了某种药", temporal_status="past"),
            observation(current, 5, "care.current_treatment", "打算下次换药", kind="plan", temporal_status="planned"),
            observation(current, 6, "wound.location", "右脚", subject_id="wound_001"),
            observation(current, 6, "wound.location", "右脚", subject_id="wound_001"),
            observation(current, 6, "wound.location", "右脚", subject_id="wound_002"),
            observation(current, 7, "wound.opening_count", "一个伤口有两个开口"),
            observation(current, 8, "wound.numbness", "还有点麻"),
            observation(current, 9, "care.support", "手机号 13800000001"),
            observation(current, 10, "appointment", "先挂号"),
            observation(current, 11, "wound.pain+wound.odor", "疼，有气味"),
            observation(current, 12, "history.hypertension", "没有", assertion_status="absent"),
            observation(current, 11, "wound.pain", "引文不存在"),
            observation(current, 8, "wound.location", "还有点麻", source="clinician_statement"),
            observation(current, 12, "alex.private_name", "没有"),
        ]
        self.current_items[0]["observation_id"] = stable_observation_id(current, 0, self.current_items[0])
        for index, item in enumerate(self.current_items):
            item["encounter_id"] = f"{current}_e{1 if index < 12 else 2:03d}"
        write_json(self.source / f"annotations/{current}.json",
                   {"items": self.current_items, "encounter_ids": [f"{current}_e001", f"{current}_e002"], "schema_version": "1.2"})
        texts = ["以前有糖尿病吗？", "没有", "血糖偏高", "用了某种药", "打算下次换药", "右脚", "一个伤口有两个开口",
                 "还有点麻", "手机号 13800000001", "先挂号", "疼，有气味", "没有"]
        write_jsonl(self.source / f"redaction/{current}.jsonl", [
            {"segment_id": f"{current}_s{index:04d}", "deidentified_text": text, "speaker_role": "clinician" if index == 1 else "patient",
             "encounter_id": f"{current}_e{1 if index <= 9 else 2:03d}"}
            for index, text in enumerate(texts, 1)
        ])

    def audit(self, review=None):
        return audit_corpus(self.project, BATCH, self.catalog, review)

    def test_format_registration_alias_provenance_and_boundaries(self):
        stats, rows, quality, extra = self.audit()
        old, newer = rows[:3], rows[3:]
        self.assertEqual(stats["by_annotation_format"][LEGACY]["unregistered"], 3)
        self.assertEqual(stats["by_annotation_format"][CURRENT]["observation_count"], len(self.current_items))
        self.assertIsNone(stats["independent_clinical_facts"])
        self.assertIsNone(stats["independent_patients"])
        self.assertEqual((stats["declared_transcript_encounters"], stats["projected_transcript_encounters"]), (2, 1))
        self.assertEqual(old[0]["candidate_targets"], ["visit.purpose"])
        self.assertEqual(old[0]["classification_reason"], "explicit_versioned_alias")
        self.assertIsNone(old[0]["assertion_status"])
        self.assertIsNone(old[0]["normalized_fact"])
        self.assertEqual(old[0]["raw_assertion_status"], "present")
        self.assertEqual(old[1]["raw_concept_id"], "unknown")
        self.assertEqual(old[1]["assertion_status"], "unknown")
        self.assertIsNone(old[2]["assertion_status"])
        self.assertEqual(old[2]["classification_reason"], "unmatched_identifier")
        self.assertEqual(old[0]["observation_id"], stable_observation_id("demo_001", 0, self.legacy_items[0]))
        self.assertEqual(old[0]["annotation_sha256"], digest_file(self.source / "annotations/demo_001.json"))
        self.assertEqual(newer[0]["original_observation_id"], self.current_items[0]["observation_id"])
        self.assertEqual(newer[0]["registered_v1_concept_id"], "history.diabetes")
        self.assertIsNone(newer[1]["registered_v1_concept_id"])
        self.assertEqual(newer[1]["nearby_question_candidate_ids"], [newer[0]["observation_id"]])
        self.assertEqual(newer[2]["candidate_category"], "REVIEW_REQUIRED")
        self.assertEqual(newer[3]["candidate_category"], "CLINICAL_OBSERVATION")
        self.assertEqual(newer[4]["classification_reason"], "field_time_conflict")
        self.assertEqual(newer[5]["candidate_category"], "CLINICAL_WORKFLOW")
        self.assertEqual(newer[9]["classification_reason"], "opening_count_and_wound_identity_distinct")
        self.assertEqual(newer[10]["candidate_targets"], ["wound.associated_symptoms"])
        self.assertEqual(newer[12]["candidate_category"], "ADMINISTRATIVE")
        self.assertEqual(newer[13]["candidate_targets"], ["wound.odor", "wound.pain"])
        self.assertIn("short_reply_context_unverified", newer[14]["quality_flags"])
        self.assertIn("evidence_quote_not_found", newer[15]["quality_flags"])
        self.assertIn("source_speaker_role_mismatch", newer[16]["quality_flags"])
        self.assertIsNone(newer[17]["raw_concept_id"])
        self.assertEqual(newer[6]["possible_duplicate_group"], newer[7]["possible_duplicate_group"])
        self.assertNotIn("possible_duplicate_group", newer[8])
        self.assertEqual(newer[6]["evidence"][0]["literal_status"], "literal_match")
        self.assertEqual(newer[6]["semantic_support"], "pending_clinical_review")
        self.assertEqual(quality["privacy"]["potential_risk_segments"], 1)
        self.assertEqual(len(extra["catalog"]["fields"]), 24)
        original = load_concept_catalog(self.project)
        self.assertEqual(extra["catalog"]["base_catalog_revision"], original["revision"])
        for v1, derived in zip(original["concepts"], extra["catalog"]["fields"][:16], strict=True):
            self.assertEqual(v1, {key: derived[key] for key in v1})
        self.assertTrue(all(field["mandatory"] is None for field in extra["catalog"]["fields"]))

    def test_deterministic_report_protects_sources_and_never_exports_original_text(self):
        before = {file: digest_file(file) for file in self.source.rglob("*") if file.is_file()}
        historical = self.research / "historic" / "report.json"
        write_json(historical, {"frozen": True})
        other = self.research / "review_second"
        for output in (self.out, other):
            write_audit(self.project, BATCH, self.catalog, output, sample_per_field=1)
            self.assertEqual(stat.S_IMODE(output.stat().st_mode), 0o700)
            for file in output.iterdir():
                self.assertEqual(stat.S_IMODE(file.stat().st_mode), 0o600)
                text = file.read_text()
                for sensitive in ("13800000001", "手机号", "以前有糖尿病吗？", "alex.private_name"):
                    self.assertNotIn(sensitive, text)
        self.assertEqual({f.name: digest_file(f) for f in self.out.iterdir()},
                         {f.name: digest_file(f) for f in other.iterdir()})
        self.assertEqual(before, {file: digest_file(file) for file in before})
        self.assertEqual(json.loads(historical.read_text()), {"frozen": True})
        with self.assertRaises(ValueError):
            write_audit(self.project, BATCH, self.catalog, historical.parent)
        with self.assertRaises(ValueError):
            write_audit(self.project, BATCH, self.catalog, self.source / "annotations" / "study")

    def test_csv_import_is_separate_and_requires_valid_locator(self):
        review = self.project / "exploratory.csv"
        review.write_text("demo_id,annotation_item,candidate_category,candidate_concept_id,review_status,reviewer\n"
                          "demo_001,3,MAP_EXISTING,visit.purpose,approved,example reviewer\n", encoding="utf-8")
        stats, rows, _, extra = self.audit(review)
        self.assertEqual(rows[2]["exploratory_input"]["category"], "MAP_EXISTING")
        self.assertEqual(rows[2]["candidate_category"], "REVIEW_REQUIRED")
        self.assertEqual(rows[2]["review_status"], "pending_clinical_review")
        self.assertEqual(extra["manifest"]["exploratory_review"]["imported_candidates"], 1)
        self.assertIsNone(stats["clinical_review"]["expert_mapping_accuracy"])
        review.write_text(review.read_text().replace("demo_001,3", "demo_001,200"))
        with self.assertRaisesRegex(ValueError, "第 2 行"):
            self.audit(review)

    def test_missing_and_bad_files_keep_partial_audit_and_valid_observations(self):
        (self.source / "redaction/demo_001.jsonl").unlink()
        write_json(self.source / "annotations/demo_002.json", {"items": [True]})
        stats, rows, _, _ = self.audit()
        self.assertEqual(stats["status"], "partial")
        self.assertEqual(stats["source_issues"], {"transcript_missing": 1, "annotation_invalid": 1})
        self.assertEqual(len(rows), 3)
        self.assertIn("evidence_transcript_unavailable", rows[1]["quality_flags"])

    def test_legacy_reextraction_requires_version_bound_clearance_and_preserves_lineage(self):
        write_audit(self.project, BATCH, self.catalog, self.out)
        args = argparse.Namespace(project_root=self.project, batch_id=BATCH, audit_dir=self.out, demo_id=None,
                                  segments_per_chunk=40, max_tokens=5000, model="mock", model_revision="local-check")
        plan, batches, catalog = _load_plan(args)
        clearance = self.project / "clearance.csv"
        header = "demo_id,transcript_sha256,privacy_status,reviewer,reviewed_at\n"
        clearance.write_text(header)
        with self.assertRaisesRegex(ValueError, "尚未全部"):
            _verify_clearance(clearance, plan, batches)
        demo = "demo_001"
        source = plan["sources"][demo]
        clearance.write_text(header + f"{demo},{source['transcript_sha256']},approved_for_local_reextraction,Reviewer,2026-12-01\n")
        plan["privacy_clearance_sha256"] = _verify_clearance(clearance, plan, batches)
        candidate = observation(demo, 3, "wound.new_discovery", "随便一条")
        with patch("scripts.interviews.sop_concept_reextract.extract_observation_chunks",
                   side_effect=lambda args, demo, encounter, concepts, chunk: [(chunk, [candidate])]):
            _run(args, self.research / "reextracted", plan, batches, catalog)
        result = json.loads((self.research / "reextracted/annotations/demo_001.json").read_text())
        self.assertEqual(result["items"][0]["concept_id"], "wound.new_discovery")
        self.assertEqual(result["legacy_source"]["legacy_annotation_sha256"],
                         digest_file(self.source / "annotations/demo_001.json"))
        self.assertEqual(result["status"], "candidate")
        with (self.out / "unmapped_concept_audit.csv").open(encoding="utf-8-sig") as handle:
            review_rows = list(csv.DictReader(handle))
        self.assertTrue(all(row["reviewer"] == "" and row["review_status"] == "pending_clinical_review" for row in review_rows))


if __name__ == "__main__":
    unittest.main()
