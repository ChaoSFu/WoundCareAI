"""Check paired coverage estimates, missing-score handling and safe exports."""

import csv
import stat
import tempfile
import unittest
from pathlib import Path

from scripts.interviews.sop_dialogue_analysis import compare_arms, write_run_metrics_csv


def run_row(case, repeat, arm, capture, record=None):
    measures = None if capture is None and record is None else {"capture_rate": capture, "record_rate": record}
    return {"case": case, "repeat": repeat, "arm": arm, "status": "completed" if measures else "failed",
            "measures": measures}


class InterviewSopDialogueAnalysisTest(unittest.TestCase):
    def test_cases_weighted_equally_after_combining_repeats(self):
        rows = [run_row(1, repeat, arm, capture, capture)
                for repeat in (1, 2, 3) for arm, capture in (("sop", 1), ("control", 0))]
        rows.extend((run_row(2, 1, "sop", 0, 0), run_row(2, 1, "control", 1, 1)))
        contrast = {"sop effect": ("sop", "control")}
        result = compare_arms(rows, contrast, {1: "same_audio", 2: "same_audio"})["sop effect"]["capture_rate"]
        self.assertEqual(result["difference_pp"], 0)
        self.assertEqual(result["paired_runs"], 4)
        self.assertEqual(result["cases"], 2)
        self.assertEqual(result["group_count"], 1)
        self.assertIsNone(result["ci95_pp"])
        independent = compare_arms(rows, contrast, bootstrap_samples=100)
        self.assertEqual(independent, compare_arms(list(reversed(rows)), contrast, bootstrap_samples=100))
        self.assertEqual(independent["sop effect"]["capture_rate"]["ci95_pp"], [-100, 100])

    def test_keeps_unscored_and_unrun_pairs_visible(self):
        rows = [run_row(1, 1, "sop", 0.7, 0.6), run_row(1, 1, "control", 0.3),
                run_row(1, 2, "sop", 0.8), run_row(2, 1, "control", None),
                run_row(3, 1, "other_arm", 0.7, 0.7)]
        result = compare_arms(rows, {"sop effect": ("sop", "control")}, bootstrap_samples=0)["sop effect"]
        capture = result["capture_rate"]
        self.assertEqual((capture["paired_runs"], capture["planned_pairs"], capture["planned_cases"]), (1, 3, 2))
        self.assertEqual((capture["missing_pairs"], capture["missing_left"], capture["missing_right"]), (2, 1, 2))
        self.assertAlmostEqual(capture["difference_pp"], 40)
        self.assertAlmostEqual(capture["bounded_difference_pp"][0], -45)
        self.assertAlmostEqual(capture["bounded_difference_pp"][1], 80)
        self.assertEqual(result["record_rate"]["paired_runs"], 0)
        self.assertIsNone(result["record_rate"]["difference_pp"])

    def test_duplicate_run_or_invalid_rate_rejected(self):
        row = run_row(1, 1, "sop", 0.5)
        contrast = {"sop effect": ("sop", "control")}
        with self.assertRaises(ValueError):
            compare_arms([row, row], contrast)
        with self.assertRaises(ValueError):
            compare_arms([run_row(1, 1, "sop", 1.01)], contrast)

    def test_csv_keeps_only_public_metrics(self):
        row = {**run_row(1, 1, "sop", 0.5, 0), "case_id": "private-original-id",
               "stop_reason": "private details", "trace": "病史原文", "scoring_failure": False}
        failed = {**run_row(1, 2, "control", None), "stop_reason": "patient_response_shape",
                  "failure_stage": "patient_reply", "patient_validation_retries": 1}
        with tempfile.TemporaryDirectory() as directory:
            csv_file = Path(directory) / "runs.csv"
            write_run_metrics_csv(csv_file, [row, failed])
            with csv_file.open(encoding="utf-8-sig", newline="") as stream:
                initial, second = list(csv.DictReader(stream))
            self.assertEqual(initial["record_rate"], "0")
            self.assertEqual(initial["stop_reason"], "")
            self.assertEqual(second["capture_rate"], "")
            self.assertEqual(second["stop_reason"], "patient_response_shape")
            self.assertEqual(second["failure_stage"], "patient_reply")
            self.assertEqual(second["patient_validation_retries"], "1")
            self.assertFalse({"case_id", "trace"} & set(initial))
            self.assertEqual(stat.S_IMODE(csv_file.stat().st_mode), 0o600)


if __name__ == "__main__":
    unittest.main()
