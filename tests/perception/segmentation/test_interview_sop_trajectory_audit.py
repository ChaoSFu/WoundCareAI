"""Audit archived observation inputs without modifying the baseline or exporting quotations."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.interviews.sop_dialogue_cases import APPROVALS
from scripts.interviews.sop_trajectory_audit import write_audit


class SopTrajectoryAuditTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.project = Path(temporary.name)
        self.batch = self.project / "data/processed/interviews/example"
        (self.batch / "redaction").mkdir(parents=True)
        (self.batch / "annotations").mkdir()
        self.rows = []

    def add_recording(self, number, *, encounter_metadata, approved=True):
        demo = f"demo_{number:03}"
        encounter = f"{demo}_e001"
        self.rows.append({"demo_id": demo, "annotation_status": "complete",
                          **{key: "approved" if approved else "pending" for key in APPROVALS}})
        segments, items = [], []
        for index, (kind, field, role, source, assertion) in enumerate([
            ("question", "wound.pain", "clinician", "clinician_statement", None),
            ("answer", "wound.pain", "patient", "patient_report", "present" if encounter_metadata else None),
            ("answer", "wound.pain.severity", "patient", "patient_report", "present"),
        ], 1):
            segment_id = f"{demo}_seg_{index:03}"
            quote = f"SYNTHETIC-PRIVATE-{demo}-{index}"
            segment = {"segment_id": segment_id, "deidentified_text": quote, "speaker_role": role}
            item = {"kind": kind, "concept_id": field, "source_type": source, "assertion_status": assertion,
                    "evidence": [{"demo_id": demo, "segment_id": segment_id, "quote": quote}],
                    "observation": quote}
            if encounter_metadata:
                segment["encounter_id"] = encounter
                item["encounter_id"] = encounter
            segments.append(segment)
            items.append(item)
        (self.batch / "redaction" / f"{demo}.jsonl").write_text("".join(json.dumps(s) + "\n" for s in segments))
        (self.batch / "annotations" / f"{demo}.json").write_text(json.dumps({"items": items}))

    def run_audit(self):
        manifest_path = self.batch / "corpus_manifest.csv"
        with manifest_path.open("w") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(self.rows[0]))
            writer.writeheader()
            writer.writerows(self.rows)
        out = self.project / "audit"
        before = {file: file.read_bytes() for file in self.batch.rglob("*") if file.is_file()}
        result = write_audit(self.project, "example", out)
        self.assertEqual(before, {file: file.read_bytes() for file in self.batch.rglob("*") if file.is_file()})
        self.assertTrue(all("SYNTHETIC-PRIVATE" not in file.read_text() for file in out.iterdir()))
        return result, out

    def test_audit_reports_schema_strata_and_exports_pending_review_rows(self):
        self.add_recording(1, encounter_metadata=False)
        self.add_recording(2, encounter_metadata=True)
        result, out = self.run_audit()

        self.assertEqual(result["status"], "computed")
        self.assertEqual(result["qualifier_replay"]["status"], "computed_from_stored_annotations_only")
        legacy = result["groups"]["legacy_without_encounter_metadata"]["raw_annotation_trace"]
        current = result["groups"]["with_encounter_metadata"]["raw_annotation_trace"]
        self.assertEqual(legacy["first_exclusions_by_observation"]["answer_invalid_assertion"], 1)
        self.assertEqual(legacy["denominators_and_results"]["paired_answer_count"], 0)
        self.assertEqual(current["denominators_and_results"]["paired_answer_count"], 1)
        with (out / "concept_discovery_review.csv").open(encoding="utf-8-sig") as handle:
            items = list(csv.DictReader(handle))
        self.assertEqual(len(items), 2)
        self.assertTrue(all(item["candidate_category"] == "possible_subfield" for item in items))
        self.assertTrue(all(item["suggested_registered_field"] == "wound.pain" for item in items))
        with (out / "clinical_field_review.csv").open(encoding="utf-8-sig") as handle:
            fields = list(csv.DictReader(handle))
        self.assertEqual(len(fields), 16)
        self.assertTrue(all(field["review_status"] == "pending" and not field["sufficient_answer"] for field in fields))

    def test_audit_skips_unapproved_sources(self):
        self.add_recording(1, encounter_metadata=True, approved=False)
        self.add_recording(2, encounter_metadata=True)
        result, _ = self.run_audit()
        self.assertEqual(result["status"], "partial")
        self.assertEqual(result["source_file_issues"], {"source_approval_missing": 1})
        self.assertNotIn("demo_001", result["source_hashes_by_recording"])
