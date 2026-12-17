"""Exercise research audit boundaries without model calls or patient data."""

import json
import tempfile
import unittest
from pathlib import Path

from scripts.interviews.sop_dialogue_evaluation import CASE_SCHEMA, public_report
from scripts.interviews.sop_evaluation import read_frozen
from scripts.interviews.sop_research_audit import audit_corpus, audit_experiments


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf-8")


def measures(capture, record):
    return {"eligible": 2, "correct_capture": capture, "correct_record": record,
            "capture_rate": capture / 2, "record_rate": record / 2,
            "patient_unsupported": 0, "summary_unsupported": 0}


class ResearchAuditTest(unittest.TestCase):
    def test_counts_only_manifest_linked_corpus_files_and_distinguishes_absent_manifest(self):
        with tempfile.TemporaryDirectory() as directory:
            project = Path(directory)
            batch = project / "data/processed/interviews/fixture"
            (batch / "redaction").mkdir(parents=True)
            (batch / "corpus_manifest.csv").write_text("demo_id\ndemo_001\ndemo_002\n")
            segment = {"segment_id": "S1", "deidentified_text": "private source", "speaker_role": "patient"}
            for name in ("demo_001.jsonl", "demo_001.redacted.jsonl", "demo_999.jsonl"):
                (batch / "redaction" / name).write_text(json.dumps(segment) + "\n")
            write_json(batch / "annotations/demo_001.json", {"items": [{"kind": "answer"}]})
            write_json(batch / "annotations/demo_999.json", {"items": [{"kind": "answer"}]})
            outcome = audit_corpus(project, "fixture")
            self.assertEqual(outcome["recordings"], 2)
            self.assertEqual(outcome["counts"]["deidentified_files"], 1)
            self.assertEqual(outcome["counts"]["candidate_annotations"], 1)
            self.assertEqual(outcome["raw_missing_annotation_fields"]["assertion_status"], 1)
            self.assertEqual(outcome["file_issues"], {"deidentified_transcript_missing": 1, "annotation_missing": 1})
            self.assertIsNone(outcome["unique_patients"])
            self.assertNotIn("private source", json.dumps(outcome))
            self.assertEqual(audit_corpus(project, "unavailable")["status"], "manifest_unavailable")

    def test_recounts_partial_dialogue_and_missing_score_separately_and_tracks_rescore(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            original = root / "original"
            setup = {"repeats": 1, "suite": "pair"}
            arms = {"without_sop": None, "with_sop": {}}
            contrasts = {"sop": ("with_sop", "without_sop")}
            cases = [{"id": f"case{number}", "revision": "r1", "group": f"g{number}"} for number in (1, 2)]
            plan = {"setup": setup, "arm_order": list(arms), "contrasts": contrasts, "cases": cases}
            rows = []
            for number, arm, success, rating in (
                (1, "without_sop", True, measures(1, 1)), (1, "with_sop", False, measures(2, 0)),
                (2, "without_sop", True, None), (2, "with_sop", True, measures(1, 1)),
            ):
                row = {"case": number, "repeat": 1, "arm": arm, "status": "completed" if success else "failed",
                       "scoring_failure": rating is None, "questions": 2, "measures": rating}
                rows.append(row)
                if number == 1:
                    reference = [{"id": str(i), "field": "wound.pain", "scorable": True, "value": "private"} for i in (1, 2)]
                    facts = [{"fact_id": str(i), "field": "wound.pain",
                              "dialogue": {"status": "correct" if i <= rating["correct_capture"] else "missing"},
                              "supported_record_status": "correct" if i <= rating["correct_record"] else "missing"} for i in (1, 2)]
                    write_json(original / "review" / f"0001-01-{arm}.json", {
                        "metrics": row, "case_id": "case1", "source_revision": "r1", "arm": arm, "repeat": 1,
                        "reference_facts": reference, "scoring": {"fact_scores": facts},
                    })
            report = public_report(rows, setup, arms, contrasts, {1: "g1", 2: "g2"}, final=True)
            write_json(original / "report.json", report)
            write_json(original / "run_plan.json", plan)
            write_json(root / "prepared/case_packet.json", {
                "schema": CASE_SCHEMA, "batch_id": "fixture", "cases": cases, "errors": [],
                "comparison_input_sha256": "fixture",
            })
            rescore = {**report, "rescore": {
                "source_report_sha256": read_frozen(original / "report.json")[1],
                "source_run_plan_sha256": read_frozen(original / "run_plan.json")[1],
            }}
            write_json(root / "rescored/report.json", rescore)

            inventory = audit_experiments(root, frozenset({"case1", "case2"}))
            first, second = inventory["reports"]
            self.assertEqual(first["contrasts_differing_from_report"], [])
            self.assertEqual(first["paired"]["sop"]["record_rate"]["difference_pp"], -50)
            self.assertEqual(first["paired"]["sop"]["record_rate"]["paired_runs"], 1)
            self.assertEqual(first["completed_only"]["sop"]["record_rate"]["paired_runs"], 0)
            self.assertEqual(first["arm_counts"]["with_sop"]["completed_and_scored"], 1)
            self.assertEqual(first["fact_pair_audit"]["capture"]["left_only_correct"], 1)
            self.assertEqual(first["fact_pair_audit"]["recording"]["right_only_correct"], 1)
            self.assertEqual(first["fact_pair_audit"]["verified_case_repeat_pairs"], 1)
            self.assertEqual(first["fact_pair_audit"]["fact_flow"]["with_sop"]["captured_not_correctly_recorded"], 2)
            first_case, second_case = first["fact_pair_audit"]["selected_cases"]
            self.assertEqual(first_case["fact_status"], "verified")
            self.assertEqual(first_case["facts"][0]["with_sop"], {"capture": "correct", "record": "missing"})
            self.assertEqual(second_case["fact_status"], "score_unavailable")
            self.assertNotIn("facts", second_case)
            self.assertEqual(second["kind"], "rescore")
            self.assertEqual(second["lineage"]["source_reports"], ["original/report.json"])
            self.assertEqual(second["fact_pair_audit"]["issues"], {"checkpoint_missing": 1})
            self.assertEqual(inventory["case_packets"][0]["prepared_cases"], 2)
            self.assertNotIn("private", json.dumps(inventory))

            checkpoint = original / "review/0001-01-with_sop.json"
            value, _ = read_frozen(checkpoint)
            value["reference_facts"][0]["value"] = "changed reference"
            write_json(checkpoint, value)
            fact_audit = audit_experiments(root)["reports"][0]["fact_pair_audit"]
            self.assertEqual(fact_audit["verified_case_repeat_pairs"], 0)
            self.assertEqual(fact_audit["issues"], {"checkpoint_or_reference_mismatch": 1})
