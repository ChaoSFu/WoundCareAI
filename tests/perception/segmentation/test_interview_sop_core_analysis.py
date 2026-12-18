"""Check four-arm denominators, pairing, and the citation-based acquisition curve."""

import json
import unittest

from scripts.interviews.sop_core_analysis import CONTRASTS, analyze_core_run, summarize_core_runs


def _run(case, repeat, arm, correct, eligible, grades=None, *, ref=None, curve=None):
    return {
        "case": case, "repeat": repeat, "arm": arm, "status": "completed", "stop_reason": "natural_finish",
        "measures": {"eligible": eligible, "correct_capture": correct,
                     "capture_rate": correct / eligible if correct is not None else None,
                     "questions": 2},
        "fact_outcomes": grades, "reference_sha256": ref or f"case-{case}",
        "cumulative_capture": curve,
    }


class FourArmSummaryTest(unittest.TestCase):
    def test_macro_weights_cases_and_micro_weights_paired_facts(self):
        rows = [
            _run(1, 1, "M3", 2, 2, ["correct", "correct"]),
            _run(1, 1, "M2", 0, 2, ["missing", "wrong"]),
            _run(1, 2, "M3", 0, 2, ["missing", "missing"]),
            _run(1, 2, "M2", 0, 2, ["missing", "missing"]),
            _run(2, 1, "M3", 2, 6, ["correct"] * 2 + ["missing"] * 4),
            _run(2, 1, "M2", 4, 6, ["correct"] * 4 + ["missing"] * 2),
            _run(3, 1, "M2", 0, 3),
        ]

        result = summarize_core_runs(rows, {1: "r1", 2: "r2", 3: "r3"}, bootstrap_samples=80)

        self.assertEqual(set(result["contrasts"]), set(CONTRASTS))
        self.assertEqual(result["arms"]["M3"]["status_counts"], {"completed": 3, "planned": 1})
        self.assertEqual(result["arms"]["M0"]["planned_runs"], 4)
        self.assertEqual(result["arms"]["M0"]["attempted_runs"], 0)
        delta = result["contrasts"]["M3_minus_M2"]
        self.assertAlmostEqual(delta["capture_rate"]["difference_pp"], (1 / 2 - 2 / 6) * 50)
        self.assertEqual(delta["capture_rate"]["missing_pairs"], 1)
        macro = delta["paired_macro"]["capture_rate"]
        self.assertEqual(macro["cases"], 2)
        self.assertAlmostEqual(macro["leave_one_case_out"][1], -100 * 2 / 6)
        self.assertEqual(macro["leave_one_case_out"][2], 50)
        micro = delta["paired_micro_capture"]
        self.assertEqual(micro["eligible_per_arm"], 10)
        self.assertEqual(micro["difference_pp"], 0)
        self.assertEqual((micro["gained_facts"], micro["lost_facts"]), (2, 2))
        self.assertIsNotNone(micro["ci95_pp"])
        self.assertIsNone(result["contrasts"]["M1_minus_M0"]["paired_micro_capture"]["difference_pp"])

    def test_mismatched_reference_keeps_pair_planned_but_unavailable(self):
        rows = [_run(1, 1, "M1", 1, 2, ref="a"), _run(1, 1, "M0", 2, 2, ref="b")]

        result = summarize_core_runs(rows, {}, bootstrap_samples=0)["contrasts"]["M1_minus_M0"]

        self.assertEqual(result["reference_mismatch_pairs"], [{"case": 1, "repeat": 1}])
        self.assertEqual(result["capture_rate"]["planned_pairs"], 1)
        self.assertEqual(result["capture_rate"]["paired_runs"], 0)
        self.assertIsNone(result["paired_micro_capture"]["difference_pp"])

    def test_grouped_intervals_and_carry_forward_after_stopping(self):
        rows = [
            _run(1, 1, "M0", 1, 3, curve=[0, 1]), _run(1, 1, "M1", 0, 3),
            _run(2, 1, "M0", 3, 3, curve=[1, 2, 3]), _run(2, 1, "M1", 1, 3),
        ]

        result = summarize_core_runs(rows, {1: "same-recording", 2: "same-recording"})

        points = result["arms"]["M0"]["cumulative_capture"]
        self.assertEqual([point["mean_correct_facts"] for point in points], [0.5, 1.5, 2])
        self.assertEqual(points[-1]["runs_observed_at_question"], 1)
        self.assertEqual(points[-1]["scored_runs"], 2)
        delta = result["contrasts"]["M1_minus_M0"]
        self.assertIsNone(delta["capture_rate"]["ci95_pp"])
        self.assertIsNone(delta["paired_micro_capture"]["ci95_pp"])

    def test_runtime_costs_do_not_replace_token_usage_missing_from_backend(self):
        row = _run(1, 1, "M3", 1, 2)
        row["measures"].update(model_calls=3, model_calls_by_role={"extractor": 2, "patient": 1},
                               token_usage={"total_tokens": None})

        result = summarize_core_runs([row], {}, bootstrap_samples=0)["arms"]["M3"]["macro"]

        self.assertEqual(result["doctor_model_calls"]["mean"], 0)
        self.assertEqual(result["state_extraction_calls"]["mean"], 2)
        self.assertEqual(result["model_calls"]["mean"], 3)
        self.assertIsNone(result["total_tokens"]["mean"])


class FourArmCaseAnalysisTest(unittest.TestCase):
    def setUp(self):
        self.checkpoint = {
            "reference_facts": [
                {"id": "F1", "field": "wound.location", "scorable": True},
                {"id": "F2", "field": "wound.pain", "scorable": True},
            ],
            "field_labels": {"wound.location": "伤口部位", "wound.pain": "疼痛"},
            "dialogue": {
                "status": "completed", "stop_reason": "natural_finish",
                "turns": [
                    {"turn_id": "T001", "role": "patient", "action": "opening", "text": "左脚踝"},
                    {"turn_id": "T002", "role": "doctor", "action": "ask", "text": "伤口疼吗？"},
                    {"turn_id": "T003", "role": "patient", "action": "reply", "text": "没有疼痛"},
                ],
                "doctor_record": {"summary": "留档示例", "entries": [], "handoff": []},
            },
            "capture": {
                "correct_capture": 2,
                "fact_ratings": [
                    {"fact_id": fact, "rating_status": "complete",
                     "dialogue": {"status": "correct", "evidence": [{"turn_id": turn, "quote": quote}]}}
                    for fact, turn, quote in (("F1", "T001", "左脚踝"), ("F2", "T003", "没有疼痛"))
                ],
                "patient_claim_issues": [],
            },
            "record_score": {
                "correct_record": 1, "record_rate": 0.5, "evidence_retention": 0.5,
                "unsupported_claims": None,
                "fact_ratings": [{"fact_id": "F1", "rating_status": "complete", "record": {"status": "correct"},
                                  "supported_record_status": "correct", "counted_from_chart": False}],
            },
        }

    def test_run_reports_opening_separately_and_contains_no_source_text(self):
        result = analyze_core_run(self.checkpoint, max_questions=4)

        self.assertEqual(result["cumulative_capture"], [1, 2])
        self.assertEqual(result["opening_first_cited_correct_facts"], [1])
        self.assertEqual(result["questions"][0]["first_cited_correct_facts"], [2])
        self.assertEqual(result["measures"]["new_facts_per_question"], 1)
        self.assertEqual(result["measures"]["patient_turn_unflagged_rate"], 1)
        self.assertIsNone(result["measures"]["unsupported_record_item_rate"])
        self.assertIsNone(result["measures"]["semantic_repeat_rate"])
        self.assertEqual(result["fact_outcomes"], ["correct", "correct"])
        self.assertEqual(result["facts"][0]["supported_record_grade"], "correct")
        self.assertIsNone(result["facts"][1]["supported_record_grade"])
        text = json.dumps(result, ensure_ascii=False)
        for quote in ("左脚踝", "没有疼痛", "伤口疼吗", "留档示例"):
            self.assertNotIn(quote, text)

    def test_core_checkpoint_record_rate_uses_actual_items_and_independent_claim_audit(self):
        self.checkpoint["doctor_record"] = {"summary": "留档示例", "entries": [], "handoff": []}
        self.checkpoint["dialogue"].pop("doctor_record")
        self.checkpoint["record_score"]["unsupported_claims"] = [
            {"record_id": "summary", "quote": "留档示例"},
        ]

        result = analyze_core_run(self.checkpoint)

        self.assertEqual(result["measures"]["unsupported_claims"], 1)
        self.assertEqual(result["measures"]["unsupported_record_item_rate"], 1)
        self.assertNotIn("留档示例", json.dumps(result, ensure_ascii=False))

    def test_invalid_turn_pointer_leaves_acquisition_curve_and_efficiency_missing(self):
        self.checkpoint["capture"]["fact_ratings"][1]["dialogue"]["evidence"][0]["turn_id"] = "T002"

        result = analyze_core_run(self.checkpoint)

        self.assertEqual(result["measures"]["correct_capture"], 2)
        self.assertIsNone(result["cumulative_capture"])
        self.assertIsNone(result["measures"]["new_facts_per_question"])
        self.assertEqual(result["questions"][0]["first_cited_correct_facts"], [])
