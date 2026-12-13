"""Regression checks for expert review of transcript case facts."""

import csv
import tempfile
import unittest
from pathlib import Path

from scripts.interviews.sop_dialogue_reference import apply_reference_review, export_reference_review


def fact(identifier, *, scorable=True):
    return {
        "id": identifier, "field": "visit.purpose", "state": "present", "scope": "current",
        "temporal_status": "current", "disclosure": "on_request", "value": "来问这次的情况",
        "evidence": [{"segment_id": "demo_001_s001", "quote": "来问这次的情况"}],
        "scorable": scorable,
    }


class InterviewSopDialogueReferenceTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.path = Path(temporary.name) / "reference.csv"
        self.cases = [
            {"case_id": "demo_001_e001", "source_revision": "source-a",
             "facts": [fact("keep"), fact("ask"), fact("remove", scorable=False)]},
            {"case_id": "demo_002_e001", "source_revision": "source-b",
             "facts": [fact("other")]},
        ]
        export_reference_review(self.path, self.cases)

    def modify(self, update=None):
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns = reader.fieldnames
            rows = list(reader)
        choices = {"keep": "core", "ask": "context", "remove": "remove", "other": "context"}
        for row in rows:
            row.update(reviewer="R01", decision=choices[row["fact_id"]])
        if update is not None:
            update(rows)
        with self.path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_requires_review_and_preserves_original_reference(self):
        self.assertEqual(self.path.stat().st_mode & 0o777, 0o600)
        with self.assertRaises(ValueError):
            apply_reference_review(self.path, self.cases)
        self.modify()
        reviewed = apply_reference_review(self.path, self.cases)
        self.assertEqual([(item["id"], item["scorable"]) for item in reviewed[0]["facts"]],
                         [("keep", True), ("ask", False)])
        self.assertEqual(reviewed[0]["reference_review"]["removed"], 1)
        self.assertEqual(reviewed[1]["reference_review"]["core"], 0)
        self.assertEqual(len(self.cases[0]["facts"]), 3)
        self.assertTrue(self.cases[0]["facts"][1]["scorable"])
        self.assertEqual(apply_reference_review(self.path, self.cases[:1]), reviewed[:1])

    def test_cannot_modify_source_or_promote_rejected_candidate(self):
        self.modify(lambda rows: rows[0].update(reference_value="改写原话"))
        with self.assertRaisesRegex(ValueError, "原始列已改动"):
            apply_reference_review(self.path, self.cases)
        self.path.unlink()
        export_reference_review(self.path, self.cases)
        self.modify(lambda rows: rows[2].update(decision="core"))
        with self.assertRaisesRegex(ValueError, "不能作为核心评分项"):
            apply_reference_review(self.path, self.cases)


if __name__ == "__main__":
    unittest.main()
