"""Exercise reviewed topology through the real workflow and session store."""

from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.interviews.offline_sop_pipeline import save_manifest, write_json
from src.perception.segmentation.interview_simulation_state import SimulationConflict
from src.perception.segmentation.interview_sop import SOP_CANDIDATE
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


class InterviewTopologyWorkflowTests(TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.service = InterviewWorkflowService(Path(tmp.name), reviewer="synthetic-reviewer")
        self.batch = "topology_synthetic"
        self.root = self.service._root(self.batch)
        self.draft = {"nodes": [
            {"question_id": "Q01", "candidate_question": "有糖尿病史吗？", "concept_ids": ["history.diabetes"]},
            {"question_id": "Q02", "candidate_question": "伤口在哪里？", "concept_ids": ["wound.location"]},
            {"question_id": "Q03", "candidate_question": "什么时候发现的？", "concept_ids": ["wound.onset"]},
        ]}
        save_manifest(self.root / "corpus_manifest.csv", [
            {"demo_id": "demo_001", "redaction_status": "approved"},
        ])
        write_json(self.root / SOP_CANDIDATE, self.draft)

    def routing_candidate(self, view: dict) -> dict:
        topology = view["topology"]
        topology["rules"].append({
            "from_node_id": "Q01", "concept_id": "history.diabetes", "field": "assertion_status",
            "operator": "eq", "value": "present", "to_node_id": "Q03", "priority": 1,
        })
        for rule in topology["rules"]:
            if rule["from_node_id"] == "Q02":
                rule["to_node_id"] = None
        return topology

    def approve(self) -> dict:
        view = self.service.get_topology(self.batch)
        return self.service.save_topology(
            self.batch, self.routing_candidate(view), view["editing_revision"], "approve",
        )

    def submit(self, session: dict, message: str, concept: str, value: object, assertion: str) -> dict:
        response = {"response_class": "normal", "facts": [
            {"concept_id": concept, "value": value, "assertion_status": assertion, "quote": message},
        ]}
        with patch.object(self.service, "_simulation_llm", return_value=response):
            return self.service.submit_simulation_turn(
                self.batch, session["session_id"], message, expected_revision=session["session_revision"],
            )

    def test_routes_distinct_answers_and_counts_only_reached_fields(self) -> None:
        approval = self.approve()
        self.assertEqual(approval["reviewer"], "synthetic-reviewer")
        self.assertTrue(approval["available"])
        for message, value, assertion, target in (
            ("有", True, "present", "Q03"), ("没有", False, "absent", "Q02"),
            ("不知道", None, "unknown", "Q02"),
        ):
            with self.subTest(message=message):
                session = self.service.start_simulation(self.batch, "topology")
                self.assertEqual(session["topology_revision"], approval["topology_revision"])
                session = self.submit(session, message, "history.diabetes", value, assertion)
                self.assertEqual(session["current_question"]["question_id"], target)
                self.assertEqual(session["node_outcomes"][0]["transition"]["to_node_id"], target)
                self.assertEqual(session["progress"]["completed_nodes"], 1)
                self.assertEqual(session["progress"]["unvisited_nodes"], 1)
                expected = "wound.onset" if target == "Q03" else "wound.location"
                self.assertEqual({s["concept_id"] for s in session["concept_states"]}, {"history.diabetes", expected})
                session = self.submit(session, "测试回答", expected, "测试回答", "present")
                self.assertEqual(session["status"], "completed")
                self.assertIsNone(session["node_outcomes"][-1]["transition"]["to_node_id"])
                self.assertEqual(session["progress"]["missing_concepts"], 0)

    def test_draft_does_not_enable_topology_and_legacy_default_is_sequential(self) -> None:
        view = self.service.get_topology(self.batch)
        view["topology"]["rules"].pop()
        saved = self.service.save_topology(self.batch, view["topology"], view["editing_revision"], "save")
        self.assertEqual(saved["status"], "draft")
        self.assertTrue(saved["validation_errors"])
        with self.assertRaises(ValueError):
            self.service.save_topology(self.batch, saved["topology"], saved["editing_revision"], "approve")
        with self.assertRaisesRegex(ValueError, "拓扑审核"):
            self.service.start_simulation(self.batch, "topology")
        sequential = self.service.start_simulation(self.batch)
        sequential = self.submit(sequential, "有", "history.diabetes", True, "present")
        self.assertEqual(sequential["current_question"]["question_id"], "Q02")

    def test_sop_change_invalidates_approval_and_freezes_old_session(self) -> None:
        approval = self.approve()
        historical = self.service.start_simulation(self.batch, "topology")
        self.draft["nodes"][2]["candidate_question"] = "请回忆首次发现的时间。"
        write_json(self.root / SOP_CANDIDATE, self.draft)
        stale = self.service.get_topology(self.batch)
        self.assertEqual(stale["status"], "stale")
        self.assertFalse(stale["available"])
        with self.assertRaises(SimulationConflict):
            self.service.save_topology(self.batch, approval["topology"], approval["editing_revision"], "approve")
        with self.assertRaisesRegex(ValueError, "拓扑审核"):
            self.service.start_simulation(self.batch, "topology")
        historical = self.submit(historical, "有", "history.diabetes", True, "present")
        self.assertEqual(historical["current_question"]["candidate_question"], "什么时候发现的？")
        self.assertEqual(historical["topology_revision"], approval["topology_revision"])
        new = self.service.save_topology(self.batch, stale["topology"], stale["editing_revision"], "approve")
        self.assertTrue(new["available"])
        self.assertNotEqual(new["topology_revision"], approval["topology_revision"])
