"""Verify provisional speaker labels stay scoped to unknown transcript segments."""

import json
import unittest

from scripts.interviews.sop_dialogue_role_smoke import draft_roles


class InterviewSopDialogueRoleSmokeTest(unittest.TestCase):
    def setUp(self):
        self.encounter = {
            "case_id": "demo_001_e001",
            "source_revision": "approved-deidentified-revision",
            "segments": [
                {"segment_id": "s0", "speaker_role": "clinician", "text": "什么时候开始的？"},
                {"segment_id": "s1", "speaker_role": "unknown", "text": "前天。"},
                {"segment_id": "s2", "speaker_role": "unknown", "text": "嗯。"},
            ],
        }

    def test_preserves_existing_roles_and_source_text(self):
        def chat(messages):
            payload = json.loads(messages[1]["content"])
            self.assertEqual(payload["target"], ["s1", "s2"])
            return {"roles": [{"segment_id": "s1", "role": "patient"},
                              {"segment_id": "s2", "role": "unknown"}]}

        provisional, review = draft_roles(self.encounter, chat)
        self.assertEqual([segment["speaker_role"] for segment in provisional["segments"]],
                         ["clinician", "patient", "unknown"])
        self.assertEqual([segment["text"] for segment in provisional["segments"]],
                         [segment["text"] for segment in self.encounter["segments"]])
        self.assertEqual(self.encounter["segments"][1]["speaker_role"], "unknown")
        self.assertEqual(review["status"], "model_inferred_unreviewed")
        self.assertEqual(review["source_revision"], self.encounter["source_revision"])
        self.assertNotEqual(provisional["source_revision"], self.encounter["source_revision"])

    def test_rejects_unscoped_malformed_or_incomplete_labels(self):
        patient = {"segment_id": "s1", "role": "patient"}
        for labels in ([patient, {"segment_id": "s0", "role": "patient"}],
                       [patient, patient], [patient, {"segment_id": "s2", "role": []}], [patient]):
            with self.subTest(labels=labels), self.assertRaises(ValueError):
                draft_roles(self.encounter, lambda _: {"roles": labels})

    def test_batch_splits_incomplete_response_without_losing_context(self):
        calls = []

        def chat(messages):
            payload = json.loads(messages[1]["content"])
            calls.append(payload)
            ids = payload["target"]
            if len(ids) > 1:
                return {"roles": []}
            return {"roles": [{"segment_id": ids[0], "role": "patient" if ids[0] == "s1" else "unknown"}]}

        provisional, review = draft_roles(self.encounter, chat, retry_output=True)
        self.assertEqual([segment["speaker_role"] for segment in provisional["segments"]],
                         ["clinician", "patient", "unknown"])
        before_s1 = next(call["before"] for call in calls if call["target"] == ["s1"])
        self.assertEqual([segment["segment_id"] for segment in before_s1], ["s0"])
        self.assertEqual(review["draft_roles"], {"s1": "patient", "s2": "unknown"})
