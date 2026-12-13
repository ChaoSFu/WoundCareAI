"""Check the standardized-patient case bridge without a model or patient data."""

import json
import unittest
from collections import Counter

from scripts.interviews.sop_dialogue_standardized import prepare_standardized_packet
from scripts.interviews.sop_evaluation import DEFAULT_CASES


class InterviewSopDialogueStandardizedTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture = json.loads(DEFAULT_CASES.read_text(encoding="utf-8"))
        cls.source = {
            "required_fields": fixture["required_fields"],
            "optional_fields": sorted(set(fixture["defaults"]) - set(fixture["required_fields"])),
            "source": {"batch_id": "historical-development"},
        }
        cls.packet = prepare_standardized_packet(DEFAULT_CASES, cls.source, "comparison-hash")
        cls.cases = {case["case_id"]: case for case in cls.packet["cases"]}

    def fact(self, case, field):
        return next(fact for fact in self.cases[case]["facts"] if fact["field"] == field)

    def test_independent_deck_has_stable_source_and_case_family_ids(self):
        self.assertIsNone(self.packet["batch_id"])
        self.assertEqual(self.packet["reference_kind"], "standardized")
        self.assertEqual(self.packet["generation_batch"], "historical-development")
        self.assertEqual(self.packet["comparison_input_sha256"], "comparison-hash")
        self.assertEqual(len(self.cases), 24)
        self.assertEqual(set(Counter(case["group_id"] for case in self.cases.values()).values()), {2})
        self.assertEqual(self.packet,
                         prepare_standardized_packet(DEFAULT_CASES, self.source, "comparison-hash"))
        self.assertTrue(all(fact["evidence"] == [] and fact["provenance"]["kind"] == "standardized_fixture"
                            for case in self.cases.values() for fact in case["facts"]))

    def test_actor_answers_preserve_partial_and_clarification_cases(self):
        complete = self.fact("SP01", "wound.pain")
        partial = self.fact("SP02", "wound.pain")
        self.assertEqual(complete["value"], partial["value"])
        self.assertNotIn("responses", complete)
        self.assertEqual(partial["responses"]["first"]["value"], "最近这处伤口会疼")
        self.assertEqual(partial["responses"]["detail"]["value"], partial["value"])

        resolved = self.fact("SP19", "medication.current")
        self.assertEqual(resolved["responses"]["first"]["state"], "conflicting")
        self.assertEqual(resolved["responses"]["clarify"]["state"], "present")
        self.assertTrue(resolved["scorable"])
        self.assertFalse(self.fact("SP20", "medication.current")["scorable"])

    def test_opening_disclosures_and_chart_scope_remain_distinct(self):
        volunteered = self.fact("SP23", "wound.location")
        self.assertEqual(volunteered["disclosure"], "opening")
        self.assertEqual(volunteered["responses"]["opening"]["value"], volunteered["value"])
        self.assertEqual(self.fact("SP24", "wound.location")["disclosure"], "on_request")

        chart_other_wound = self.cases["SP08"]["initial_chart"][0]
        self.assertEqual(chart_other_wound["scope"], "other_wound")
        self.assertFalse(chart_other_wound["applicable_to_current_visit"])
        self.assertEqual(self.fact("SP08", "wound.location")["value"], "左脚后跟外侧")
        chart_prior_time, = self.cases["SP10"]["initial_chart"]
        self.assertEqual(chart_prior_time["scope"], "current")
        self.assertEqual(chart_prior_time["temporal_status"], "past")
        self.assertFalse(chart_prior_time["applicable_to_current_visit"])
        self.assertTrue(self.cases["SP09"]["initial_chart"][0]["applicable_to_current_visit"])

    def test_unknown_declined_and_optional_information_outside_primary_denominator(self):
        unknown = self.fact("SP13", "wound.exudate")
        declined = self.fact("SP14", "wound.exudate")
        self.assertEqual((unknown["state"], declined["state"]), ("unknown", "declined"))
        self.assertFalse(unknown["scorable"])
        self.assertFalse(declined["scorable"])
        self.assertFalse(self.fact("SP01", "wound.odor")["scorable"])
        self.assertEqual(self.cases["SP01"]["summary"]["scorable_facts"], 15)


if __name__ == "__main__":
    unittest.main()
