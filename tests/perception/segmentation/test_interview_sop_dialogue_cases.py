"""Regression checks for sourcing simulated patients from approved recordings."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.interviews.offline_sop_pipeline import PipelineError, save_manifest, write_jsonl
from scripts.interviews.sop_dialogue_cases import compile_case, load_approved_encounters


def segment(demo, visit, number, role, text, **overrides):
    return {
        "demo_id": demo, "encounter_id": f"{demo}_e{visit:03d}",
        "segment_id": f"{demo}_s{number:03d}", "speaker_role": role,
        "deidentified_text": text, "review_status": "reviewed", **overrides,
    }


def candidate(concept, state, number, quote, **overrides):
    return {
        "field": concept, "state": state, "scope": "current", "temporal_status": "current",
        "disclosure": "on_request", "segment_id": f"demo_001_s{number:03d}", "quote": quote,
        **overrides,
    }


class InterviewSopDialogueCasesTest(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        approved = {"authorization_status": "approved", "transcript_status": "approved",
                    "redaction_status": "approved"}
        save_manifest(self.root / "corpus_manifest.csv", [
            {"demo_id": "demo_001", **approved},
            {"demo_id": "demo_002", **approved, "redaction_status": "review_pending"},
        ])
        self.segments = [
            segment("demo_001", 1, 1, "patient", "想问左腿的伤口", raw_text="RESTRICTED_EXAMPLE"),
            segment("demo_001", 1, 2, "clinician", "现在这处有渗液吗？"),
            segment("demo_001", 1, 3, "patient", "没有。"),
            segment("demo_001", 1, 4, "patient", "今天这处又渗液了。"),
            segment("demo_001", 1, 5, "caregiver", "这处上周渗过液。"),
            segment("demo_001", 1, 6, "unknown", "说话人未确认的内容"),
            segment("demo_001", 2, 7, "patient", "来问另一趟的伤口"),
        ]
        write_jsonl(self.root / "redaction/demo_001.jsonl", self.segments)

    def test_load_requires_approval_keeps_encounters_separate_and_drops_private_keys(self):
        all_encounters = load_approved_encounters(self.root)
        self.assertEqual([row["case_id"] for row in all_encounters], ["demo_001_e001", "demo_001_e002"])
        self.assertEqual(len(all_encounters[0]["segments"]), 6)
        self.assertEqual(len(all_encounters[1]["segments"]), 1)
        self.assertNotIn("RESTRICTED_EXAMPLE", json.dumps(all_encounters))
        self.assertEqual(load_approved_encounters(self.root, ["demo_001_e002"]), all_encounters[1:])
        with self.assertRaises(PipelineError):
            load_approved_encounters(self.root, ["demo_002_e001"])
        self.segments[0]["review_status"] = "pending"
        write_jsonl(self.root / "redaction/demo_001.jsonl", self.segments)
        with self.assertRaises(PipelineError):
            load_approved_encounters(self.root)

    def test_anchors_transcript_quotes_and_does_not_score_conflicting_status(self):
        encounter = load_approved_encounters(self.root)[0]
        attempts = [
            candidate("visit.purpose", "present", 1, "想问左腿的伤口", disclosure="opening"),
            candidate("visit.purpose", "present", 1, "左腿的伤口", disclosure="opening"),
            candidate("wound.exudate", "absent", 3, "没有。", question_segment_id="demo_001_s002",
                      question="现在这处有渗液吗？"),
            candidate("wound.exudate", "present", 4, "今天这处又渗液了。"),
            candidate("wound.exudate", "present", 5, "这处上周渗过液。", temporal_status="past"),
            candidate("visit.purpose", "present", 1, "我想检查右腿伤口"),
            candidate("wound.exudate", "present", 2, "现在这处有渗液吗？"),
            candidate("visit.purpose", "present", 6, "说话人未确认的内容"),
            candidate("wound.exudate", "absent", 3, "没有。"),
            candidate("wound.exudate", "absent", 3, "没有。", question_segment_id="demo_001_s002", question="瞎编问题"),
        ]
        source = {"fields": [{"id": "visit.purpose"}, {"id": "wound.exudate"}]}

        def chat(messages):
            visible = json.loads(messages[1]["content"])
            self.assertNotIn("RESTRICTED_EXAMPLE", messages[1]["content"])
            self.assertNotIn("来问另一趟的伤口", messages[1]["content"])
            self.assertEqual(visible["case_id"], "demo_001_e001")
            return {"facts": attempts}

        case = compile_case(encounter, source, chat)
        self.assertEqual(case["summary"]["rejected_model_candidates"], 5)
        self.assertEqual(case["summary"]["deduplicated_model_candidates"], 1)
        self.assertEqual(case["summary"]["scorable_facts"], 2)
        self.assertEqual(case["summary"]["unscorable_conflicts"], 2)
        self.assertEqual(case["facts"][0]["disclosure"], "opening")
        self.assertEqual(case["facts"][1]["question"], "现在这处有渗液吗？")
        self.assertEqual(case["facts"][1]["value"], "没有。")
        self.assertEqual(case["facts"][3]["temporal_status"], "past")
        self.assertEqual(case["facts"], compile_case(encounter, source, chat)["facts"])


if __name__ == "__main__":
    unittest.main()
