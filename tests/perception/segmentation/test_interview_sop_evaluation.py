"""Regression checks for synthetic evaluation and the separation of blinded outputs."""

import csv
import json
import tempfile
import unittest
from collections import Counter, defaultdict
from pathlib import Path

from scripts.interviews.sop_evaluation import DEFAULT_CASES, paired_difference, score_case
from scripts.interviews.sop_evaluation_model import run_model_case
from scripts.interviews.sop_evaluation_pilot import export_pilot
from scripts.interviews.sop_evaluation_runtime import Interview


class InterviewSopEvaluationTest(unittest.TestCase):
    def setUp(self):
        self.document = json.loads(DEFAULT_CASES.read_text(encoding="utf-8"))
        self.required = self.document["required_fields"]

    def case(self, case_id):
        row = next(case for case in self.document["cases"] if case["id"] == case_id)
        return {**row, "facts": {**self.document["defaults"], **row["facts"]}}

    def test_detail_gap_changes_between_pair_members(self):
        for case_id, completes_at_first_question in (("SP01", True), ("SP02", False)):
            with self.subTest(case=case_id):
                case = self.case(case_id)
                interview = Interview(case, self.required)
                event = interview.ask("wound.pain")
                self.assertEqual(completes_at_first_question, event["response"]["complete"])
                if not completes_at_first_question:
                    interview.ask("wound.pain", "detail")
                score = score_case(case, interview.close(), self.required)
                self.assertIn("wound.pain", score["acquired_fields"])
                self.assertEqual(score["followups"][0]["expected"], score["followups"][0]["asked"])

    def test_off_scope_record_cannot_satisfy_reference(self):
        case = self.case("SP01")
        case["initial"] = [{"field": "wound.location", "state": "present", "value": "另一处部位",
                            "scope": "other_wound", "source": "chart"}]
        interview = Interview(case, self.required)
        self.assertEqual(interview.reuse("wound.location")["action"], "skip")
        score = score_case(case, interview.close(), self.required)
        self.assertIn("wound.location", score["missed_fields"])
        self.assertTrue(score["closed_with_eligible_omissions"])

    def test_order_error_remains_visible_after_late_clarification(self):
        case = self.case("SP15")
        interview = Interview(case, self.required)
        interview.ask("wound.location")
        interview.ask("wound.onset")
        interview.ask("wound.location", "clarify")
        interview.ask("wound.cause")
        score = score_case(case, interview.close(), self.required)
        self.assertIn("wound.location", score["acquired_fields"])
        self.assertEqual([row["violated"] for row in score["prerequisites"]], [True, False])

    def test_unknown_or_declined_are_not_evidence_of_absence(self):
        case = self.case("SP01")
        case["facts"]["history.allergies"] = {"expected": {"state": "declined"}}
        interview = Interview(case, self.required)
        interview.ask("history.allergies")
        self.assertEqual(interview.ask("history.allergies", "clarify")["action"], "skip")
        result = interview.close()
        score = score_case(case, result, self.required)
        self.assertEqual(score["eligible"], len(self.required) - 1)
        self.assertEqual(score["status_handoff_correct"], ["history.allergies"])
        result["fields"]["history.allergies"]["state"] = "absent"
        score = score_case(case, result, self.required)
        self.assertIn("history.allergies", score["wrong_records"])
        self.assertEqual(score["status_handoff_correct"], [])

    def test_model_arms_share_visible_input_except_sop(self):
        case = self.case("SP02")
        inputs = []

        def chat(messages):
            visible = json.loads(messages[1]["content"])
            inputs.append(visible)
            if not visible["visible_dialogue"]:
                return {"action": "ask", "field": "wound.pain", "kind": "collect", "prompt": "现在疼吗？"}
            return {"action": "close", "prompt": "请核对已收集的信息。"}

        source = {"fields": [{"id": field, "label": field} for field in case["facts"]],
                  "required_fields": self.required}
        unaided = run_model_case(case, source, None, chat, 2)
        aided = run_model_case(case, source, {"steps": [], "closing": {}}, chat, 2)
        for without, with_sop in ((inputs[0], inputs[2]), (inputs[1], inputs[3])):
            self.assertNotIn("sop", without)
            self.assertEqual(without, {key: value for key, value in with_sop.items() if key != "sop"})
            self.assertNotIn("facts", with_sop)
            self.assertNotIn("expected", json.dumps(with_sop))
        self.assertEqual(unaided["acquired_fields"], aided["acquired_fields"])
        self.assertEqual(paired_difference([aided], [unaided])["capture_delta_pp"], 0)
        malformed = run_model_case(case, source, None, lambda _: {"action": "ask"}, 2)
        self.assertIn("error", malformed)
        self.assertEqual(malformed["capture_rate"], 0)

    def test_pilot_schedule_is_balanced_and_keeps_groups_out_of_scoring(self):
        with tempfile.TemporaryDirectory() as temp:
            directory = Path(temp) / "pilot"
            export_pilot(self.document, directory, 801)
            with (directory / "coordinator/allocation.csv").open(encoding="utf-8-sig", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), 96)
            self.assertEqual(set(Counter((row["case_id"], row["arm"]) for row in rows).values()), {1})
            self.assertEqual(set(Counter((row["clinician_id"], row["arm"]) for row in rows).values()), {2})
            self.assertEqual(set(Counter((row["encounter_order"], row["arm"]) for row in rows).values()), {3})
            pair_ids = {case["id"]: case["pair_id"] for case in self.document["cases"]}
            assignments = defaultdict(list)
            for row in rows:
                assignments[row["clinician_id"]].append(pair_ids[row["case_id"]])
            self.assertTrue(all(len(set(pairs)) == len(pairs) == 8 for pairs in assignments.values()))
            with (directory / "assessors/assessor_1/field_scores.csv").open(encoding="utf-8-sig", newline="") as file:
                ratings = list(csv.DictReader(file))
            self.assertEqual(len(ratings), 96 * 16)
            self.assertFalse(set(ratings[0]) & {"arm", "actor_id", "clinician_id"})


if __name__ == "__main__":
    unittest.main()
