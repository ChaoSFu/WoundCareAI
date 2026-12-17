"""Question routes and held-out replay use only grounded, within-visit events."""

from collections import Counter
from unittest import TestCase

from src.perception.segmentation.interview_dialogue_flow import dialogue_flow_prompt, discover_dialogue_flow
from src.perception.segmentation.interview_topology_suggestion import (
    _followup_options, topology_suggestion_context,
)


class InterviewDialogueFlowTests(TestCase):
    def setUp(self):
        self.transcripts = {}
        self.observations = []

    def add_encounter(self, number, events, encounter=1):
        demo = f"demo_{number:03d}"
        visit = f"{demo}_e{encounter:03d}"
        segments = self.transcripts.setdefault(demo, [])
        for kind, concept, assertion in events:
            segment_id = f"{demo}_s{len(segments) + 1:03d}"
            text = f"合成{kind} {concept} {assertion or ''}".strip()
            role = "clinician" if kind == "question" else "patient"
            segments.append({"segment_id": segment_id, "encounter_id": visit,
                             "deidentified_text": text, "speaker_role": role})
            self.observations.append({
                "kind": kind, "concept_id": concept, "assertion_status": assertion, "demo_id": demo,
                "encounter_id": visit, "evidence": [{"demo_id": demo, "segment_id": segment_id, "quote": text}],
            })

    def test_same_answer_has_different_routes_by_previous_information(self):
        time = [("question", "care.time", None), ("answer", "care.time", "present")]
        treatment = [("question", "care.treatment", None), ("answer", "care.treatment", "present")]
        change = [("question", "wound.change", None)]
        self.add_encounter(1, time + treatment + change)
        self.add_encounter(2, time + treatment + change)
        self.add_encounter(3, treatment + time + change)
        self.add_encounter(4, treatment + time + change)
        self.add_encounter(4, treatment + change, encounter=2)
        self.add_encounter(5, treatment)
        self.add_encounter(5, change, encounter=2)

        flow = discover_dialogue_flow(list(reversed(self.observations)), self.transcripts)
        self.assertEqual(flow["traced_encounter_count"], 7)
        self.assertEqual(flow["traced_recording_count"], 5)
        route = next(row for row in flow["answer_transitions"] if row["concept_id"] == "care.treatment")
        self.assertEqual((route["encounters"], route["observed_next"]), (6, 5))
        self.assertEqual([(row["concept_id"], row["encounters"]) for row in route["next_questions"]],
                         [("wound.change", 3), ("care.time", 2)])
        self.assertAlmostEqual(sum(row["probability"] for row in route["next_questions"]), 1)
        contrast = next(row for row in flow["history_contrasts"] if row["concept_id"] == "care.treatment")
        self.assertEqual(contrast["earlier_concept_id"], "care.time")
        self.assertEqual(contrast["earlier_explicit"]["next_questions"][0]["concept_id"], "wound.change")
        self.assertEqual(contrast["earlier_unconfirmed"]["next_questions"][0]["concept_id"], "care.time")
        self.assertNotIn(("care.treatment", "care.time"), {(row["before"], row["after"]) for row in flow["precedence"]})
        self.assertIn(flow["paths"][0]["concept_ids"], [
            ["care.time", "care.treatment", "wound.change"], ["care.treatment", "care.time", "wound.change"],
            ["care.treatment", "wound.change"],
        ])
        self.assertEqual(route["next_questions"][0]["example"]["segments"][-1]["speaker_role"], "clinician")
        prompt = dialogue_flow_prompt(flow, budget=4000)
        self.assertTrue(prompt["history_contrasts"])
        self.assertNotIn("example", prompt["answer_transitions"][0]["next_questions"][0])

    def test_unmapped_question_and_ambiguous_answer_do_not_become_transitions(self):
        self.add_encounter(1, [
            ("question", "care.treatment", None), ("answer", "care.treatment", "present"),
            ("question", None, None), ("question", "wound.change", None),
        ])
        self.add_encounter(2, [("question", "care.treatment", None), ("answer", "care.treatment", "absent")])
        repeated = self.transcripts["demo_002"][1]
        repeated["deidentified_text"] = repeated["deidentified_text"] * 2
        flow = discover_dialogue_flow(self.observations, self.transcripts)
        self.assertEqual(flow["paired_answer_count"], 1)
        self.assertEqual(flow["unmapped_question_count"], 1)
        self.assertFalse(flow["paths"])
        self.assertEqual(flow["answer_transitions"][0]["observed_next"], 0)

    def test_transcript_alignment_supports_real_branch_and_replay(self):
        question = ("question", "care.treatment", None)
        followup = ("question", "care.time", None)
        common = ("question", "wound.change", None)
        for record in (1, 2):
            self.add_encounter(record, [question, ("answer", "care.treatment", "present"), followup, common])
        for record in (3, 4):
            self.add_encounter(record, [question, ("answer", "care.treatment", "absent"), common])
        # A repeat in the same recording must stay out of its replay training fold.
        self.add_encounter(1, [question, ("answer", "care.treatment", "present"), followup, common], encounter=2)

        concepts = [{"concept_id": concept, "allowed_states": ["present", "absent"]}
                    for concept in ("care.treatment", "care.time", "wound.change")]
        nodes = [{"question_id": f"Q{index:02d}", "concept_ids": [concept["concept_id"]],
                  "candidate_question": "合成问题", "question_intent": "", "trigger_hypothesis": "",
                  "next_step_hypothesis": ""}
                 for index, concept in enumerate(concepts, 1)]
        flow = discover_dialogue_flow(self.observations, self.transcripts)
        self.assertEqual(flow["next_question_replay"], {"evaluated": 8, "question_hits": 4, "answer_hits": 8})
        inputs, counts = topology_suggestion_context(nodes, nodes, self.observations, self.transcripts, concepts, [])
        self.assertEqual(counts["dialogue_answer_count"], 5)
        self.assertEqual(counts["aligned_excerpt_count"], 2)
        self.assertEqual(len({source["source_id"] for source in inputs["sources"]}), len(inputs["sources"]))
        option, = _followup_options(nodes, concepts, inputs["sources"])
        self.assertEqual((option["from_node_id"], option["to_node_id"], option["value"]), ("Q01", "Q03", "absent"))
        self.assertIn("全批问答对齐", option["basis"])
        examples = {source["source_id"]: source for source in inputs["sources"]}
        self.assertEqual([examples[source]["route_support"]["encounters"] for source in option["evidence_ids"]], [3, 2])

    def test_stage_diagnostics_leave_outputs_unchanged_and_explain_lost_events(self):
        self.add_encounter(1, [
            ("answer", "wound.location", "present"),
            ("question", "care.treatment", None), ("answer", "care.treatment", "present"),
            ("question", "wound.cause", None), ("question", "wound.change", None),
            ("answer", "wound.cause", "present"), ("answer", "wound.change", None),
            ("answer", "wound.change", "present"),
        ])
        early, question, answer, _, _, _, unknown, ambiguous = self.observations
        transcript = self.transcripts["demo_001"]
        transcript[-1]["deidentified_text"] *= 2
        self.observations.extend([
            dict(answer),
            {**answer, "directness": "inferred", "assertion_status": None},
            {**answer, "source_type": "clinician_statement"},
            {**question, "concept_id": "care.alternative"},
            {**answer, "encounter_id": "demo_001_e002"},
            {**answer, "evidence": [{**answer["evidence"][0], "quote": "没有这个合成片段"}]},
        ])
        diagnostics = Counter()

        traced = discover_dialogue_flow(self.observations, self.transcripts, diagnostics=diagnostics)

        self.assertEqual(traced, discover_dialogue_flow(self.observations, self.transcripts))
        self.assertEqual(diagnostics["candidate_answer_invalid_assertion"], 2)
        for reason in ("excluded_inferred", "excluded_answer_invalid_assertion", "excluded_source_role",
                       "excluded_encounter_mismatch", "excluded_quote_ambiguous", "excluded_quote_not_found",
                       "deduplicated_events", "overlapping_questions_merged", "multi_concept_boundaries_unresolved",
                       "questions_only_out_of_window_answers", "unlinked_answers_with_related_question"):
            self.assertEqual(diagnostics[reason], 1, reason)
        self.assertEqual(diagnostics["possible_spontaneous_answers"], 2)
        self.assertEqual(
            sum(value for key, value in diagnostics.items() if key.startswith("excluded_"))
            + diagnostics["anchored_question_events"] + diagnostics["anchored_answer_events"]
            + diagnostics["deduplicated_events"],
            diagnostics["input_observations"],
        )
