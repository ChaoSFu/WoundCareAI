"""Verify blinded human review and evidence-bound adjudication materials."""

import csv
import json
import tempfile
import unittest
from pathlib import Path

from scripts.interviews.sop_dialogue_adjudication import compare_reviews, export_blind_review


class InterviewSopDialogueAdjudicationTest(unittest.TestCase):
    def setUp(self):
        self.workspace = tempfile.TemporaryDirectory()
        self.addCleanup(self.workspace.cleanup)
        self.root = Path(self.workspace.name)
        self.report = self.root / "run"
        (self.report / "review").mkdir(parents=True)
        (self.report / "report.json").write_text(json.dumps({"setup": {"doctor_model": "model-test-v2"}}))
        facts = [{
            "id": "private_original_fact_id", "field": "wound.pain", "state": "present", "value": "走路疼",
            "scope": "current", "temporal_status": "current", "scorable": True,
            "evidence": [{"segment_id": "seg_test_4", "quote": "走路疼"}],
        }, {
            "id": "private_context_fact_id", "field": "wound.onset", "state": "unknown", "value": "记不清哪天",
            "scope": "current", "temporal_status": "unspecified", "scorable": False,
            "evidence": [{"segment_id": "seg_test_6", "quote": "记不清哪天"}],
        }]
        dialogue = {
            "turns": [{"turn_id": "T001", "role": "doctor", "text": "这处伤口现在疼吗？"},
                      {"turn_id": "T002", "role": "patient", "text": "走路疼。"}],
            "initial_chart": [{"chart_id": "C001", "field": "wound.pain", "state": "absent", "value": "上次不疼",
                               "scope": "other_wound", "temporal_status": "past", "applicable_to_current_visit": False}],
            "doctor_record": {"summary": "走路疼。有SOP组／model-test-v2／private_case_45",
                              "entries": [{"field": "wound.pain", "value": "之前不疼", "turn_ids": ["C001"]}],
                              "handoff": []},
        }
        for arm in ("without_sop", "with_sop"):
            (self.report / "review" / f"0001-01-{arm}.json").write_text(json.dumps({
                "arm": arm, "repeat": 1, "case_id": "private_case_45", "source_revision": "private_revision_value",
                "reference_facts": facts, "dialogue": dialogue, "scoring": {"capture_rate": 0.95},
            }, ensure_ascii=False))
        self.blind = self.root / "blind"
        self.left = self.blind / "assessors/assessor_1/scores.csv"
        self.right = self.blind / "assessors/assessor_2/scores.csv"

    def fill(self, path, reviewer, changes=None):
        with path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            columns, rows = reader.fieldnames, list(reader)
        for row in rows:
            row.update(reviewer=reviewer, dialogue_grade="correct", dialogue_turn="T002",
                       record_grade="correct", record_item="summary", record_supported="yes")
        if changes:
            rows[0].update(changes)
        with path.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            writer.writerows(rows)

    def test_export_keeps_group_source_ids_and_machine_scores_private(self):
        self.assertEqual(export_blind_review(self.report, self.blind, seed=33), {"runs": 2, "scoring_rows": 2})
        self.assertEqual(self.left.read_bytes(), self.right.read_bytes())
        materials = "\n".join(path.read_text(encoding="utf-8-sig")
                              for path in (self.blind / "assessors").rglob("*") if path.is_file())
        self.assertIn("走路疼", materials)
        self.assertIn("记不清哪天", materials)
        self.assertIn("不适用于本次", materials)
        self.assertIn("引用既有资料　C001", materials)
        for private in ("without_sop", "with_sop", "有SOP组", "private_case_45", "private_revision_value",
                        "private_original_fact_id", "seg_test_4", "model-test-v2", "0.95"):
            self.assertNotIn(private, materials)
        allocation = (self.blind / "coordinator/allocation.csv").read_text(encoding="utf-8-sig")
        self.assertIn("private_case_45", allocation)
        self.assertIn("with_sop", allocation)
        self.assertEqual(self.left.stat().st_mode & 0o777, 0o600)

    def test_compare_preserves_agreement_and_leaves_disagreement_for_third_rater(self):
        export_blind_review(self.report, self.blind, seed=33)
        self.fill(self.left, "A")
        self.fill(self.right, "B", {"record_supported": "no"})
        target = self.root / "judgment"
        agreement = compare_reviews(self.blind, self.left, self.right, target)
        self.assertEqual(agreement["matching_ratings"], {"dialogue_grade": 2, "record_grade": 2, "record_supported": 1})
        self.assertEqual(agreement["rows_requiring_adjudication"], 1)
        with (target / "disagreements.csv").open(encoding="utf-8-sig", newline="") as stream:
            row, = csv.DictReader(stream)
        self.assertEqual(row["disagreements"], "record_supported")
        self.assertEqual(row["resolved_record_supported"], "")
        self.assertNotIn("arm", row)

    def test_compare_rejects_doctor_turn_and_changed_reference(self):
        export_blind_review(self.report, self.blind, seed=33)
        self.fill(self.left, "A")
        self.fill(self.right, "B", {"dialogue_turn": "T001"})
        with self.assertRaisesRegex(ValueError, "证据编号无效"):
            compare_reviews(self.blind, self.left, self.right, self.root / "bad-turn")
        self.fill(self.right, "B", {"reference_value": "替换答案"})
        with self.assertRaisesRegex(ValueError, "被更改"):
            compare_reviews(self.blind, self.left, self.right, self.root / "bad-reference")


if __name__ == "__main__":
    unittest.main()
