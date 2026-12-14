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
            self.assertEqual(visible["eligible_answer_segment_ids"],
                             ["demo_001_s001", "demo_001_s003", "demo_001_s004", "demo_001_s005"])
            return {"facts": attempts}

        case = compile_case(encounter, source, chat)
        self.assertEqual(case["summary"]["rejected_model_candidates"], 5)
        self.assertEqual(case["summary"]["rejection_reasons"], {
            "answer_quote_mismatch": 1, "answer_not_patient_or_caregiver": 2,
            "short_answer_without_question": 1, "question_quote_mismatch": 1,
        })
        self.assertEqual(case["summary"]["deduplicated_model_candidates"], 1)
        self.assertEqual(case["summary"]["scorable_facts"], 2)
        self.assertEqual(case["summary"]["unscorable_conflicts"], 2)
        self.assertEqual(case["facts"][0]["disclosure"], "opening")
        self.assertEqual(case["facts"][1]["question"], "现在这处有渗液吗？")
        self.assertEqual(case["facts"][1]["value"], "没有。")
        self.assertEqual(case["facts"][3]["temporal_status"], "past")
        self.assertEqual(case["facts"], compile_case(encounter, source, chat)["facts"])

    def test_opt_in_reasks_once_for_an_all_rejected_chunk_using_the_same_evidence(self):
        encounter = load_approved_encounters(self.root)[0]
        source = {"fields": [{"id": "wound.exudate"}]}
        original = candidate("wound.exudate", "absent", 3, "没有。")
        corrected = {**original, "question_segment_id": "demo_001_s002", "question": "现在这处有渗液吗？"}
        rejected_replacement = {**corrected, "question": "并未问过的问题"}
        requests = []

        def chat(messages):
            request = json.loads(messages[1]["content"])
            requests.append(request)
            if len(requests) == 1:
                return {"facts": [original]}
            self.assertNotIn("并未问过的问题", messages[1]["content"])
            return {"facts": [corrected, rejected_replacement]}

        case = compile_case(encounter, source, chat, repair_rejected=True)

        first, replacement = requests
        self.assertEqual(replacement, {**first, "rejection_reasons": {"short_answer_without_question": 1}})
        self.assertEqual(case["summary"]["validation_repair_attempts"], 1)
        self.assertEqual(case["summary"]["rejected_model_candidates"], 2)
        self.assertEqual(case["summary"]["rejection_reasons"], {
            "short_answer_without_question": 1, "question_quote_mismatch": 1,
        })
        self.assertEqual([fact["value"] for fact in case["facts"]], ["没有。"])
        self.assertEqual(case["facts"][0]["question"], "现在这处有渗液吗？")

    def test_no_reask_by_default_or_when_chunk_has_no_proposals_or_any_accepted_fact(self):
        encounter = load_approved_encounters(self.root)[0]
        source = {"fields": [{"id": "wound.exudate"}]}
        bad = candidate("wound.exudate", "absent", 3, "没有。")
        good = candidate("wound.exudate", "present", 4, "今天这处又渗液了。")
        for repair, candidates in ((False, [bad]), (True, []), (True, [bad, good])):
            with self.subTest(repair=repair, candidates=candidates):
                calls = []

                def chat(messages):
                    calls.append(messages)
                    return {"facts": candidates}

                case = compile_case(encounter, source, chat, repair_rejected=repair)
                self.assertEqual(case["summary"]["validation_repair_attempts"], 0)
                self.assertEqual(len(calls), 1)

    def test_failed_optional_reask_preserves_rejections(self):
        encounter = load_approved_encounters(self.root)[0]
        source = {"fields": [{"id": "wound.exudate"}]}
        bad = candidate("wound.exudate", "absent", 3, "没有。")
        for replacement, rejected in (({"malformed": True}, 1), ({"facts": []}, 1), ({"facts": [bad]}, 2)):
            with self.subTest(replacement=replacement):
                def chat(messages):
                    if "rejection_reasons" in json.loads(messages[1]["content"]):
                        return replacement
                    return {"facts": [bad]}

                case = compile_case(encounter, source, chat, repair_rejected=True)

                self.assertEqual(case["facts"], [])
                self.assertEqual(case["summary"]["validation_repair_attempts"], 1)
                self.assertEqual(case["summary"]["validation_repair_failures"], 1)
                self.assertEqual(case["summary"]["rejection_reasons"], {"short_answer_without_question": rejected})


if __name__ == "__main__":
    unittest.main()
