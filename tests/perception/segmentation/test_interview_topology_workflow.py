"""Exercise reviewed topology through the real workflow and session store."""

from contextlib import redirect_stderr, redirect_stdout
from copy import deepcopy
from io import StringIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from scripts.interviews import topology_comparison
from scripts.interviews.offline_sop_pipeline import save_manifest, write_json, write_jsonl
from src.perception.segmentation.interview_knowledge import KNOWLEDGE_BASE_ENV, KNOWLEDGE_BASE_PATH, load_knowledge_base
from src.perception.segmentation.interview_simulation_state import SimulationConflict
from src.perception.segmentation.interview_sop import SOP_CANDIDATE
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


class InterviewTopologyWorkflowTests(TestCase):
    def setUp(self) -> None:
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.project = Path(tmp.name)
        self.service = InterviewWorkflowService(self.project, reviewer="synthetic-reviewer", llm_config={
            "base_url": "http://127.0.0.1:8001/v1", "model_name": "synthetic-model",
        })
        environment = patch.dict(os.environ, {KNOWLEDGE_BASE_ENV: "", "WOUNDCARE_LLM_BASE_URL": "", "WOUNDCARE_LLM_MODEL": ""})
        environment.start()
        self.addCleanup(environment.stop)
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

    def test_model_suggestion_uses_authorized_text_and_reviewed_knowledge(self) -> None:
        approved = {"authorization_status": "approved", "transcript_status": "approved", "redaction_status": "approved"}
        save_manifest(self.root / "corpus_manifest.csv", [
            {"demo_id": "demo_001", **approved}, {"demo_id": "demo_002", **approved, "authorization_status": "pending"},
        ])
        for index, text in enumerate(("合成病史回答", "合成位置回答", "合成时间回答"), 1):
            self.draft["nodes"][index - 1]["evidence"] = [{"demo_id": "demo_001", "segment_id": f"s{index}", "quote": text}]
        segments = [
            {**node["evidence"][0], "deidentified_text": node["evidence"][0]["quote"],
             "encounter_id": "demo_001_e001" if index < 2 else "demo_001_e002"}
            for index, node in enumerate(self.draft["nodes"])
        ]
        segments.insert(2, {"demo_id": "demo_001", "segment_id": "s4", "encounter_id": "demo_001_e002",
                            "deidentified_text": "合成回答：不知道"})
        write_jsonl(self.root / "redaction/demo_001.jsonl", segments)
        write_jsonl(self.root / "redaction/demo_002.jsonl", [{"segment_id": "s1", "deidentified_text": "未授权测试文本"}])
        write_json(self.root / "annotations/demo_001.json", {"items": [
            {"kind": "answer", "directness": "direct", "concept_id": "history.diabetes",
             "observation": segment["deidentified_text"], "source_type": "patient_report", "encounter_id": segment["encounter_id"],
             "assertion_status": assertion, "value": value,
             "evidence": [{"demo_id": "demo_001", "segment_id": segment["segment_id"], "quote": segment["deidentified_text"]}]}
            for segment, assertion, value in ((segments[0], "absent", False), (segments[2], "unknown", None))
        ]})
        self.service.save_observation_reviews(self.batch, [
            {"observation_id": item["observation_id"], "decision": "approve"}
            for item in self.service.get_observations(self.batch)["items"]
        ])
        knowledge = {"chunk_id": "fixture.history", "title": "合成资料", "source_version": "1",
                     "locator": "示例", "text": "合成问诊资料", "concept_ids": ["history.diabetes"],
                     "review_status": "approved", "reviewer": "test", "reviewed_at": "2026-12-08"}
        write_json(self.project / KNOWLEDGE_BASE_PATH, {"schema_version": 1, "chunks": [
            knowledge, {**knowledge, "chunk_id": "fixture.pending", "review_status": "pending"},
        ]})
        self.draft["knowledge_retrieval"] = {"revision": load_knowledge_base(self.project)["revision"]}
        write_json(self.root / SOP_CANDIDATE, self.draft)
        serial = self.service.get_topology(self.batch)["topology"]
        approval = self.approve()
        topology = deepcopy(approval["topology"])
        branch = next(rule for rule in topology["rules"] if rule["field"] != "default")
        branch.update(field="state", value="unknown", reason="合成分支理由", evidence_ids=["T1", "K1", "伪造编号"])
        with patch("src.perception.segmentation.interview_workflow.local_chat", side_effect=[serial, topology]) as model:
            suggestion = self.service.suggest_topology(self.batch, approval["editing_revision"])
        self.assertEqual(model.call_count, 2)
        self.assertIn("没有可生效的回答分流", model.call_args.args[2][-1]["content"])
        self.assertEqual(suggestion["branch_node_ids"], ["Q01"])
        inputs = json.loads(model.call_args.args[2][1]["content"])
        self.assertEqual(inputs["observed_order"], [
            {"from_node_id": "Q01", "to_node_id": "Q02", "encounters": 1},
            {"from_node_id": "Q01", "to_node_id": "Q03", "encounters": 1},
        ])
        answer_routes = {source["encounter_id"]: source["answer_candidate"] for source in inputs["sources"]
                         if "answer_candidate" in source}
        self.assertEqual(answer_routes, {
            "demo_001_e001": {"concept_id": "history.diabetes", "assertion_status": "absent",
                              "example_value": False, "later_matched_node_id": "Q02"},
            "demo_001_e002": {"concept_id": "history.diabetes", "assertion_status": "unknown", "later_matched_node_id": "Q03"},
        })
        self.assertNotIn("未授权测试文本", model.call_args.args[2][1]["content"])
        self.assertEqual([source["chunk_id"] for source in inputs["sources"] if source["kind"] == "knowledge"],
                         ["fixture.history"])
        notes = suggestion["model_suggestion"]["notes"]
        self.assertEqual([source["source_id"] for source in notes[0]["sources"]], ["T1", "K1"])
        self.assertEqual(suggestion["model_suggestion"]["observed_encounter_count"], 2)
        self.assertEqual(self.service.get_topology(self.batch), approval)
        saved = self.service.save_topology(self.batch, suggestion["topology"], approval["editing_revision"], "save",
                                           suggestion_id=suggestion["model_suggestion"]["suggestion_id"])
        self.assertFalse(saved["available"])
        self.assertEqual(self.service.get_topology(self.batch)["model_suggestion"]["notes"], notes)
        final = self.service.save_topology(self.batch, saved["topology"], saved["editing_revision"], "approve")
        for answer, value, assertion, target in (("不知道", None, "unknown", "Q03"), ("没有", False, "absent", "Q02")):
            session = self.service.start_simulation(self.batch, "topology")
            self.assertEqual(session["topology_revision"], final["topology_revision"])
            result = self.submit(session, answer, "history.diabetes", value, assertion)
            self.assertEqual(result["current_question"]["question_id"], target)
        modified = deepcopy(final["topology"])
        next(rule for rule in modified["rules"] if rule["field"] == "state")["value"] = "declined"
        changed = self.service.save_topology(self.batch, modified, final["editing_revision"], "save")
        self.assertEqual(changed["model_suggestion"]["notes"], [])

    def test_invalid_suggestion_leaves_the_reviewed_topology_usable(self) -> None:
        serial = self.service.get_topology(self.batch)["topology"]
        approval = self.approve()
        with patch("src.perception.segmentation.interview_workflow.local_chat", return_value=serial) as model:
            with self.assertRaisesRegex(ValueError, "未生成可校验的拓扑草案"):
                self.service.suggest_topology(self.batch, approval["editing_revision"])
        self.assertEqual(model.call_count, 2)
        self.assertEqual(self.service.get_topology(self.batch), approval)

    def test_comparison_retains_serial_baseline_and_replays_same_answers(self) -> None:
        serial = self.service.get_topology(self.batch)["topology"]
        approval = self.approve()
        cli = ["--project-root", str(self.project)]

        def run(*arguments: str) -> Path:
            with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()) as error:
                self.assertEqual(topology_comparison.main([*cli, *arguments]), 0, error.getvalue())
            return Path(output.getvalue().strip())

        packet_path = run("export", "--batch-id", self.batch)
        packet = json.loads(packet_path.read_text(encoding="utf-8"))
        with patch.object(topology_comparison, "local_chat", return_value=serial) as model:
            baseline_path = run("baseline", "--packet", str(packet_path))
        self.assertEqual(model.call_count, 2)
        prompt = model.call_args.args[2]
        self.assertEqual(prompt[0]["content"], packet["system_prompt"])
        self.assertEqual(json.loads(prompt[1]["content"]), packet["inputs"])
        self.assertEqual(json.loads(baseline_path.read_text(encoding="utf-8"))["status"], "invalid")

        candidate_path = self.project / "codex.json"
        candidate = {
            "input_revision": packet["input_revision"], "topology": approval["topology"],
            "test_cases": [{"case_id": "明确提供", "states": [
                {"concept_id": "history.diabetes", "state": "known", "assertion_status": "present", "value": True},
            ]}],
        }
        write_json(candidate_path, {**candidate, "input_revision": "wrong revision"})
        with redirect_stderr(StringIO()) as error:
            self.assertEqual(topology_comparison.main([
                *cli, "import", "--packet", str(packet_path), "--candidate", str(candidate_path),
            ]), 2)
        self.assertIn("同一份导出的材料", error.getvalue())
        write_json(candidate_path, candidate)
        report_path = run("import", "--packet", str(packet_path), "--candidate", str(candidate_path))
        report = json.loads(report_path.read_text(encoding="utf-8"))
        self.assertEqual(report["cases"][0]["qwen_path"], ["Q01", "Q02", "Q03"])
        self.assertEqual(report["cases"][0]["codex_path"], ["Q01", "Q03"])
        self.assertEqual(self.service.get_topology(self.batch), approval)
