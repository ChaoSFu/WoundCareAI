"""Exercise preparation of provisional speaker and reference facts across a batch."""

import argparse
import csv
import json
import tempfile
import unittest
from copy import deepcopy
from pathlib import Path
from unittest.mock import patch

from scripts.interviews.offline_sop_pipeline import PipelineError
from scripts.interviews.sop_dialogue_role_smoke import draft_roles, prepare_batch


ROLE_MODULE = "scripts.interviews.sop_dialogue_role_smoke"


class InterviewSopDialogueRoleBatchTest(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        self.args = argparse.Namespace(
            project_root=root, batch_id="evaluation", comparison_dir=root / "comparison",
            model="fixture-model", llm_base_url="http://127.0.0.1:8001/v1", out=root / "prepared",
            retry_evidence_from=None,
        )
        self.encounters = [
            self.encounter("demo_001", "e001", "demo_001_s0001"),
            self.encounter("demo_001", "e002", "demo_001_s0002"),
            self.encounter("demo_002", "e001", "demo_002_s0001"),
        ]
        self.empty_case_id = self.encounters[1]["case_id"]
        source = {"source": {"batch_id": "development"}, "fields": [{"id": "wound.pain", "label": "疼痛"}]}
        self.mock("load_approved_encounters", return_value=self.encounters)
        self.mock("load_comparison", return_value=(source, {}, {"sop_input.json": "frozen-source"}))
        self.draft = self.mock("draft_roles", side_effect=self.draft_roles)
        self.compile = self.mock("compile_case", side_effect=self.compile_case)

    def mock(self, name, **kwargs):
        patcher = patch(f"{ROLE_MODULE}.{name}", **kwargs)
        self.addCleanup(patcher.stop)
        return patcher.start()

    def encounter(self, demo_id, ordinal, segment_id):
        return {"case_id": f"{demo_id}_{ordinal}", "demo_id": demo_id, "source_revision": f"rev-{segment_id}",
                "segments": [{"segment_id": segment_id, "speaker_role": "unknown", "text": "走路时伤口疼。"}]}

    def draft_roles(self, encounter, chat, *, retry_output):
        self.assertTrue(retry_output)
        [segment] = encounter["segments"]
        revision = encounter["source_revision"]
        provisional = {**encounter, "source_revision": f"roles-{revision}",
                       "segments": [{**segment, "speaker_role": "patient"}]}
        role_report = {
            "case_id": encounter["case_id"], "source_revision": revision,
            "status": "model_inferred_unreviewed", "draft_roles": {segment["segment_id"]: "patient"},
            "role_counts": {"patient": 1},
        }
        return provisional, role_report

    def compile_case(self, encounter, source, chat, *, repair_rejected=False):
        [segment] = encounter["segments"]
        self.assertEqual(segment["speaker_role"], "patient")
        case_id = encounter["case_id"]
        scorable = repair_rejected or case_id != self.empty_case_id
        fact = {"id": f"{case_id}_F1", "field": "wound.pain", "state": "present" if scorable else "unknown",
                "scope": "current", "temporal_status": "current", "disclosure": "on_request",
                "value": segment["text"], "evidence": [{"segment_id": segment["segment_id"], "quote": segment["text"]}],
                "scorable": scorable}
        return {"case_id": case_id, "demo_id": encounter["demo_id"], "source_revision": encounter["source_revision"],
                "facts": [fact], "summary": {"source_segments": 1, "patient_segments": 1,
                                             "accepted_facts": 1, "scorable_facts": int(scorable)}}

    def read_json(self, name):
        return json.loads((self.args.out / name).read_text())

    def test_batch_exports_only_ready_cases_and_keeps_failed_case_in_denominators(self):
        original = deepcopy(self.encounters)

        packet = prepare_batch(self.args)

        self.assertEqual(packet, self.read_json("case_packet.json"))
        self.assertEqual(packet["speaker_role_status"], "model_inferred_unreviewed")
        self.assertEqual(packet["generation_batch"], "development")
        ready_ids = {self.encounters[0]["case_id"], self.encounters[2]["case_id"]}
        self.assertEqual({case["case_id"] for case in packet["cases"]}, ready_ids)
        self.assertEqual({error["case_id"] for error in packet["errors"]}, {self.empty_case_id})
        self.assertEqual(self.encounters, original)
        self.assertFalse((self.args.out / "results").exists())

        status = self.read_json("batch_status.json")
        self.assertEqual({key: status[key] for key in ("recording_count", "encounter_count", "processed", "ready")},
                         {"recording_count": 2, "encounter_count": 3, "processed": 3, "ready": 2})
        by_case = {row["case_id"]: row for row in status["cases"]}
        self.assertEqual(by_case[self.empty_case_id]["status"], "no_scorable_facts")
        self.assertEqual(by_case[self.empty_case_id]["scorable_facts"], 0)
        self.assertEqual(by_case[self.empty_case_id]["role_counts"], {"patient": 1})
        self.assertNotIn("走路时伤口疼", (self.args.out / "batch_status.json").read_text())
        with (self.args.out / "reference_review.csv").open(encoding="utf-8-sig", newline="") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual({row["case_id"] for row in rows}, ready_ids)
        self.assertTrue(all(not row["decision"] and not row["reviewer"] for row in rows))

    def test_same_plan_resumes_without_models_or_overwriting_saved_review(self):
        before = prepare_batch(self.args)
        review = self.args.out / "reference_review.csv"
        with review.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.DictReader(stream)
            rows = list(reader)
            columns = reader.fieldnames
        rows[0].update(decision="core", reviewer="R01")
        with review.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, columns)
            writer.writeheader()
            writer.writerows(rows)
        saved_review = review.read_bytes()
        self.draft.reset_mock()
        self.compile.reset_mock()

        self.assertEqual(prepare_batch(self.args), before)

        self.assertEqual(review.read_bytes(), saved_review)
        self.draft.assert_not_called()
        self.compile.assert_not_called()

    def test_changed_source_requires_new_output_before_calling_models(self):
        prepare_batch(self.args)
        case_packet = self.args.out / "case_packet.json"
        saved_packet = case_packet.read_bytes()
        self.encounters[-1]["source_revision"] = "new-reviewed-transcript"
        self.draft.reset_mock()
        self.compile.reset_mock()

        with self.assertRaises((PipelineError, ValueError)):
            prepare_batch(self.args)

        self.assertEqual(case_packet.read_bytes(), saved_packet)
        self.draft.assert_not_called()
        self.compile.assert_not_called()

    def test_interrupted_batch_resumes_at_first_uncached_encounter(self):
        last_case_id = self.encounters[-1]["case_id"]

        def interrupt_last(encounter, chat, *, retry_output):
            if encounter["case_id"] == last_case_id:
                raise KeyboardInterrupt
            return self.draft_roles(encounter, chat, retry_output=retry_output)

        self.draft.side_effect = interrupt_last
        with self.assertRaises(KeyboardInterrupt):
            prepare_batch(self.args)
        self.assertEqual(self.read_json("batch_status.json")["processed"], 2)
        self.assertFalse((self.args.out / "reference_review.csv").exists())
        self.draft.reset_mock(side_effect=True)
        self.draft.side_effect = self.draft_roles
        self.compile.reset_mock()

        packet = prepare_batch(self.args)

        self.draft.assert_called_once()
        self.assertEqual(self.draft.call_args.args[0]["case_id"], last_case_id)
        self.compile.assert_called_once()
        self.assertEqual(len(packet["cases"]), 2)

    def test_role_failure_is_recorded_without_stopping_other_encounters(self):
        last_case_id = self.encounters[-1]["case_id"]

        def fail_one(encounter, chat, *, retry_output):
            if encounter["case_id"] == last_case_id:
                raise PipelineError("本机模型角色输出失败")
            return self.draft_roles(encounter, chat, retry_output=retry_output)

        self.draft.side_effect = fail_one

        packet = prepare_batch(self.args)

        self.assertEqual([case["case_id"] for case in packet["cases"]], [self.encounters[0]["case_id"]])
        self.assertEqual(self.compile.call_count, 2)
        by_case = {row["case_id"]: row for row in self.read_json("batch_status.json")["cases"]}
        self.assertEqual(by_case[last_case_id]["status"], "role_draft_failed")

    def test_evidence_retry_uses_saved_patient_roles_in_a_separate_packet(self):
        no_patient = self.encounters[-1]["case_id"]

        def label_encounter(encounter, chat, *, retry_output):
            role = "unknown" if encounter["case_id"] == no_patient else "patient"

            def model(messages):
                target = json.loads(messages[1]["content"])["target"]
                return {"roles": [{"segment_id": segment_id, "role": role} for segment_id in target]}

            return draft_roles(encounter, model, retry_output=retry_output)

        self.draft.side_effect = label_encounter
        prior_packet = prepare_batch(self.args)
        self.assertEqual([case["case_id"] for case in prior_packet["cases"]], [self.encounters[0]["case_id"]])
        prior = self.args.out
        original_files = {path.relative_to(prior): path.read_bytes() for path in prior.rglob("*") if path.is_file()}
        saved_candidate = self.read_json(f"cases/{self.empty_case_id}.json")
        self.args.retry_evidence_from = prior
        self.args.out = prior.with_name("evidence-retry")
        self.draft.reset_mock()
        self.compile.reset_mock()

        retried = prepare_batch(self.args)

        self.draft.assert_not_called()
        self.compile.assert_called_once()
        self.assertEqual(self.compile.call_args.kwargs, {"repair_rejected": True})
        [segment] = self.encounters[1]["segments"]
        reused = self.compile.call_args.args[0]
        self.assertEqual(reused["case_id"], self.empty_case_id)
        self.assertEqual(reused["source_revision"], saved_candidate["speaker_role_draft"]["derived_revision"])
        self.assertEqual(reused["segments"], [{**segment, "speaker_role": "patient"}])
        self.assertEqual(segment["speaker_role"], "unknown")
        self.assertEqual([case["case_id"] for case in retried["cases"]], [self.empty_case_id])
        self.assertEqual(retried, self.read_json("case_packet.json"))
        self.assertEqual({path.relative_to(prior): path.read_bytes() for path in prior.rglob("*") if path.is_file()},
                         original_files)
