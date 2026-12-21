"""Check final reporting and scoped adjudication on synthetic frozen outcomes."""

import json
import unittest
from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

from scripts.interviews.sop_core_study import _digest
from scripts.interviews.offline_sop_pipeline import write_json
from scripts.interviews.sop_independent_scoring import _frozen_inputs, score_capture
from scripts.interviews import sop_mechanism_v2_finalize as final
from scripts.interviews.sop_mechanism_v2_complete_report import _summarize, measure, outcome_measures
from scripts.interviews.sop_mechanism_v2_finalize import review_three


class EvaluationFinalizationTest(unittest.TestCase):
    def test_sixty_two_conditional_values_four_na_all_end_to_end_valid(self):
        rows, measures = [], {}
        for scene in range(66):
            case, arm = divmod(scene, 6)
            key = f"{case}/{arm}"
            captured = scene >= 4
            counts = 1 + case % 2
            rows.append({"scene_key": key, "case_id": str(case)})
            info = {"eligible_facts": counts, "correct_capture": int(captured), "capture_rate": int(captured) / counts,
                    "correct_record": int(captured), "record_rate": int(captured) / counts,
                    "evidence_retention": 1.0 if captured else None}
            coverage = {"capture": {"fact_ratings": [{"fact_id": str(fact), "rating_status": "complete",
                                                       "dialogue": {"status": "correct" if fact == 0 and captured else "missing"}}
                                                      for fact in range(counts)]},
                        "doctor_record": {},
                        "record_score": {"fact_ratings": [{"fact_id": str(fact), "rating_status": "complete",
                                                            "supported_record_status": "correct" if fact == 0 and captured else "missing"}
                                                           for fact in range(counts)],
                                         "retained_fact_ids": ["0"] if captured else [], "unsupported_claims": []}}
            measures[key] = outcome_measures(info, coverage)
        conditional = _summarize(rows, measures, "evidence_retention")
        end_to_end = _summarize(rows, measures, "end_to_end_retention")
        self.assertEqual((conditional["completed_scenes"], conditional["valid"], conditional["not_applicable"],
                          conditional["missing_cases"], conditional["denominator"]), (66, 62, 4, 0, 62))
        self.assertIsNone(measures["0/0"]["evidence_retention"]["value"])
        self.assertEqual(measures["0/0"]["end_to_end_retention"]["value"], 0)
        self.assertEqual((end_to_end["valid"], end_to_end["macro_cases"], end_to_end["numerator"]), (66, 11, 62))
        self.assertAlmostEqual(end_to_end["macro"], (6 + 5 * 0.5 - 4 / 6) / 11)
        self.assertAlmostEqual(end_to_end["micro"], 62 / 96)

    def test_explicit_failure_states_and_chart_only_baseline(self):
        row = {"eligible_facts": 1, "correct_capture": 1, "capture_rate": 1.0, "correct_record": 1, "record_rate": 1.0,
               "evidence_retention": 0.0}
        saved = {"doctor_record": {},
                 "capture": {"fact_ratings": [{"fact_id": "f", "rating_status": "complete", "dialogue": {"status": "correct"}}]},
                 "record_score": {"fact_ratings": [{"fact_id": "f", "rating_status": "complete",
                                                    "supported_record_status": "correct", "counted_from_chart": True}],
                                  "retained_fact_ids": [], "unsupported_claims": None,
                                  "record_claim_adjudication": {"status": "pending_human_review"}}}
        results = outcome_measures(row, saved)
        self.assertEqual(results["evidence_retention"]["value"], 0)
        self.assertEqual(results["end_to_end_retention"]["value"], 1)
        self.assertEqual(results["unsupported_record"]["status"], "pending_human_review")
        failed = dict(row, record_rate=None, correct_record=None, evidence_retention=None)
        self.assertEqual(outcome_measures(failed, {**saved, "doctor_record": None})["record_rate"]["status"], "generation_failed")
        self.assertEqual(outcome_measures(failed, saved)["record_rate"]["status"], "evaluation_failed")
        self.assertEqual(measure(0)["status"], "valid")

    def _record(self):
        turns = [{"turn_id": "T001", "role": "patient", "action": "opening", "text": "感觉伤口疼"}]
        clinical = {"summary": "", "entries": [
            {"field": "wound.pain", "scope": "current", "value": "伤口疼", "state": "present", "turn_ids": ["T001"]},
            {"field": "wound.odor", "scope": "current", "value": "存在气味", "state": "present", "turn_ids": []},
            {"field": "wound.change", "scope": "current", "value": "范围扩大", "state": "present", "turn_ids": []},
        ], "handoff": []}
        facts = [{"id": "f", "field": "wound.pain", "scope": "current", "state": "present",
                  "value": "伤口疼", "scorable": True}]
        dialogue = {"turns": turns}
        _, _, hashes = _frozen_inputs({"facts": facts}, dialogue)
        score = {**hashes, "status": "partial", "record_claim_issue_status": "failed", "record_support_complete": True,
                 "record_rate": 1.0, "record_sha256": _digest(clinical), "unsupported_claims": None,
                 "verified_unsupported_claims": [], "errors": {"facts": [], "claims": [
                     {"index": index, "reason": f"评分引文未出现在引用位置 entry_{index:02d}。"}
                     for index in range(1, 4)]},
                 "fact_ratings": [{"fact_id": "f", "supported_record_status": "correct",
                                   "record_evidence": [{"record_id": "entry_01", "quote": "伤口疼"}]}]}
        return {"dialogue": dialogue, "reference_facts": facts, "doctor_record": clinical, "record_score": score}

    def _verdicts(self):
        specs = [("supported", "伤口疼"), ("unsupported", "存在气味"), ("unsupported", "范围扩大")]
        return [{"item_index": ix, "record_id": f"entry_{ix:02d}", "record_quote": text,
                 "verdict": verdict, "fact_id": None, "reason": "复核语义",
                 "sources": [{"turn_id": "T001", "quote": "伤口疼"}] if ix == 1 else []}
                for ix, (verdict, text) in enumerate(specs, 1)]

    def test_only_three_original_entries_reviewed_and_core_rating_is_unchanged(self):
        record = self._record()
        old = deepcopy(record)
        responses = self._verdicts()
        judge = Mock(side_effect=[responses[0], {**responses[1], "record_id": "entry_07"}, responses[1], responses[2]])
        result = review_three(record, judge)
        self.assertEqual(result["status"], "complete")
        self.assertEqual(judge.call_count, 4)
        payloads = [json.loads(call.args[0][1]["content"]) for call in judge.call_args_list]
        self.assertEqual([payload["record_entry"]["record_id"] for payload in payloads],
                         ["entry_01", "entry_02", "entry_02", "entry_03"])
        self.assertTrue(all("reference_facts" not in payload and "final_record" not in payload for payload in payloads))
        self.assertEqual(len(result["score"]["unsupported_claims"]), 2)
        self.assertEqual(result["score"]["fact_ratings"], old["record_score"]["fact_ratings"])
        self.assertEqual(result["score"]["record_rate"], old["record_score"]["record_rate"])
        self.assertEqual(record, old)

    def test_ambiguous_source_and_core_conflict_are_exported_for_review(self):
        record = self._record()
        record["record_score"]["errors"]["claims"][1]["reason"] = "评分引文缺失或来源编号无效（record_id）。"
        responses = self._verdicts()
        judge = Mock(side_effect=[{**responses[0], "verdict": "unsupported", "sources": []}, responses[2]])
        result = review_three(record, judge)
        self.assertEqual(result["status"], "pending_human_review")
        self.assertEqual(judge.call_count, 2)
        self.assertIsNone(result["score"]["unsupported_claims"])
        self.assertEqual([item["reason"] for item in result["items"] if "reason" in item],
                         ["claim_conflicts_with_existing_fact_rating", "original_reference_cannot_be_localized"])
        self.assertEqual(len(result["score"]["errors"]["claims"]), 2)
        self.assertEqual(result["manual_evidence"]["terminal_record"], record["doctor_record"])

    def test_finalizer_loads_the_repair_report_and_publishes_without_rejudging_core(self):
        record = self._record()
        capture = score_capture({"facts": record["reference_facts"]}, record["dialogue"], Mock(return_value={
            "facts": [{"fact_id": "f", "dialogue": {"status": "correct",
                                                  "evidence": [{"turn_id": "T001", "quote": "伤口疼"}]}}],
            "patient_claim_issues": [],
        }), judge_model="test")
        record["capture"] = capture
        record["record_score"].update(capture_sha256=capture["capture_sha256"], correct_record=1,
            evidence_retention=1.0, retained_fact_ids=["f"])
        record["record_score"]["fact_ratings"][0]["rating_status"] = "complete"
        row = {"case_id": "demo_006_e001", "arm": "M0", "repeat": 1, "scene_key": "0006-01-M0",
               "record_rate": 1.0, "capture_rate": 1.0, "evidence_retention": 1.0, "correct_record": 1,
               "correct_capture": 1, "eligible_facts": 1, "phase_errors": {}, "cqcr": 0.375}
        source = [{"row": row, "record": record, "evaluation": {"coverage": {"cqcr": 0.375}},
                   "target": {"targets": []}, "seed": 7}]
        repair_identity = {"schema": "fixture", "scenes": {}, "repair_provenance": {"git_commit": "original"}}
        prior_summary = {"scenes": 1}
        report = {"runs": [row], "plan": {"auxiliary_repair_identity_sha256": _digest(repair_identity),
                                          "auxiliary_repair": prior_summary}}
        with TemporaryDirectory() as folder:
            root = Path(folder)
            repair = root / "repair"
            write_json(repair / "repair_plan.json", repair_identity)
            write_json(repair / "repair_differences.json", {"summary": prior_summary})
            write_json(repair / "report.json", report)
            restored, identity = final.load_repaired(repair, source, {**repair_identity, "repair_provenance": {}})
            with (patch.object(final, "auxiliary_model_call", side_effect=self._verdicts()) as judge,
                  patch.object(final, "write_report") as publish):
                final.finalize(root / "out", {"setup": {}}, restored, identity)
                final.finalize(root / "out", {"setup": {}}, restored, identity)
            self.assertEqual(judge.call_count, 3)
            self.assertTrue(all(call.args[2] == "record_judge" for call in judge.call_args_list))
            _, rows, checkpoints, plan = publish.call_args.args
            self.assertEqual(rows[0]["cqcr"], 0.375)
            self.assertEqual(rows[0]["end_to_end_retention"], 1)
            self.assertEqual(checkpoints[row["scene_key"]]["dialogue"], record["dialogue"])
            self.assertEqual(plan["evaluation_finalization"]["status"], "complete")
            report["runs"][0] = {**row, "cqcr": 0.5}
            write_json(repair / "report.json", report)
            with self.assertRaisesRegex(ValueError, "改动了核心场次"):
                final.load_repaired(repair, source, repair_identity)
