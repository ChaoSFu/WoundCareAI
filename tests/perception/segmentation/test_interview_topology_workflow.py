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
from src.perception.segmentation.interview_sop import SOP_CANDIDATE, SOP_REVIEW
from src.perception.segmentation.interview_topology import TopologyValidationError, choose_transition, questions_on_every_path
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

    def test_build_topology_rejoins_every_path_with_all_fifteen_sop_questions(self) -> None:
        fields = [
            ("Q01", "visit.purpose"), ("Q02", "wound.location"), ("Q03", "wound.onset"), ("Q04", "wound.cause"),
            ("Q05", "wound.change"), ("Q06", "wound.pain"), ("Q07", "wound.exudate"),
            ("Q09", "history.diabetes"), ("Q10", "history.hypertension"), ("Q11", "history.allergies"),
            ("Q12", "medication.current"), ("Q13", "care.current_treatment"), ("Q14", "care.dressing_change"),
            ("Q15", "care.support"), ("Q16", "patient.goal"),
        ]
        self.draft["nodes"] = [{"question_id": qid, "candidate_question": "合成问题", "concept_ids": [concept]}
                               for qid, concept in fields]
        write_json(self.root / SOP_CANDIDATE, self.draft)
        current = self.service.get_topology(self.batch)
        proposal = self.service.build_topology(self.batch, current["editing_revision"])
        graph = proposal["topology"]
        self.assertEqual(proposal["branch_node_ids"], ["Q06", "Q07"])
        self.assertEqual(len(proposal["nodes"]), 17)
        self.assertEqual(questions_on_every_path(graph), {question for question, _ in fields})
        for pain in ("present", "absent", "unknown"):
            for exudate in ("present", "absent", "unknown"):
                with self.subTest(pain=pain, exudate=exudate):
                    states = [{"concept_id": field, "state": "unknown" if status == "unknown" else "known",
                               "assertion_status": status} for field, status in (("wound.pain", pain), ("wound.exudate", exudate))]
                    path = topology_comparison.replay_path(graph, states)
                    self.assertEqual([node for node in path if not node.endswith(".detail")], [question for question, _ in fields])
                    self.assertEqual("Q06.detail" in path, pain == "present")
                    self.assertEqual("Q07.detail" in path, exudate == "present")
                    self.assertEqual(path[-1], "Q16")
        broken = deepcopy(graph)
        broken["rules"].append({
            "from_node_id": "Q01", "concept_id": "visit.purpose", "field": "state", "operator": "eq",
            "value": "unknown", "priority": 1, "to_node_id": "Q16",
        })
        with self.assertRaisesRegex(TopologyValidationError, "绕过主干问题"):
            self.service.save_topology(self.batch, broken, current["editing_revision"], "save")
        self.assertEqual(self.service.get_topology(self.batch)["status"], "missing")
        saved = self.service.save_topology(self.batch, graph, current["editing_revision"], "save",
                                           suggestion_id=proposal["model_suggestion"]["suggestion_id"])
        self.assertEqual(saved["status"], "draft")
        self.assertFalse(saved["available"])
        self.assertEqual(saved["bypassed_sop_node_ids"], [])
        self.assertEqual(self.service.get_topology(self.batch), saved)

    def test_reviewed_detail_path_returns_to_the_core_question_sequence(self) -> None:
        self.draft["nodes"][0].update(candidate_question="伤口疼不疼？", concept_ids=["wound.pain"])
        write_json(self.root / SOP_CANDIDATE, self.draft)
        current = self.service.get_topology(self.batch)
        proposed = self.service.build_topology(self.batch, current["editing_revision"])
        self.service.save_topology(self.batch, proposed["topology"], current["editing_revision"], "approve")
        session = self.service.start_simulation(self.batch, "topology")
        session = self.submit(session, "有点疼", "wound.pain", "有痛", "present")
        self.assertEqual(session["current_question"]["question_id"], "Q01.detail")
        session = self.submit(session, "偶尔轻微刺痛", "wound.pain", "轻微刺痛", "present")
        self.assertEqual(session["current_question"]["question_id"], "Q02")
        pain, = [state for state in session["concept_states"] if state["concept_id"] == "wound.pain"]
        self.assertEqual((pain["state"], pain["value"]), ("known", "轻微刺痛"))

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
        self.assertEqual(inputs["sop_modules"], [
            {"module_id": "wound_basics", "label": "伤口基本信息", "question_ids": ["Q02", "Q03"]},
            {"module_id": "patient_history", "label": "患者病史、过敏与用药", "question_ids": ["Q01"]},
        ])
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
        prompt = model.call_args_list[0].args[2]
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
        with self.assertRaisesRegex(ValueError, "最新 Qwen 对照结果未通过校验"):
            self.service.preview_topology_baseline(self.batch, approval["editing_revision"])
        self.assertEqual(self.service.get_topology(self.batch), approval)

    def test_coverage_preserves_node_ids_and_explains_exclusions(self) -> None:
        self.draft["nodes"][2]["question_id"] = "Q14"
        write_json(self.root / SOP_CANDIDATE, self.draft)
        review_path = self.root / SOP_REVIEW
        review_path.parent.mkdir(parents=True, exist_ok=True)
        review_path.write_text("question_id,decision\nQ02,reject\n", encoding="utf-8")
        current = self.service.get_topology(self.batch)
        self.assertEqual([node["question_id"] for node in current["nodes"]], ["Q01", "Q14"])
        self.assertEqual(current["node_coverage"], {
            "candidate_count": 3, "included_count": 2,
            "excluded_nodes": [{"question_id": "Q02", "reason": "已驳回"}],
        })

    def test_baseline_retries_invalid_result_on_same_frozen_packet(self) -> None:
        corrected = self.routing_candidate(self.service.get_topology(self.batch))
        for rule in corrected["rules"]:
            if rule["field"] == "default":
                rule["to_node_id"] = "Q12"
        condition = next(rule for rule in corrected["rules"] if rule["field"] != "default")
        condition["field"] = "state"
        corrected["rules"].append({**condition, "field": "assertion_status", "value": "absent", "to_node_id": "Q02",
                                   "reason": "合成对照的明确否定分支"})
        invalid = deepcopy(corrected)
        next(rule for rule in invalid["rules"] if rule["field"] != "default")["value"] = "affirmative"
        cli = ["--project-root", str(self.project)]
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            self.assertEqual(topology_comparison.main([*cli, "export", "--batch-id", self.batch]), 0)
        packet_path = Path(output.getvalue().strip())
        legacy_packet = json.loads(packet_path.read_text(encoding="utf-8"))
        del legacy_packet["node_coverage"]
        for field in ("batch_recording_count", "excerpt_recording_count", "excerpt_encounter_count"):
            del legacy_packet["counts"][field]
        del legacy_packet["input_revision"]
        legacy_packet["input_revision"] = topology_comparison.input_revision(legacy_packet)
        write_json(packet_path, legacy_packet)
        original = packet_path.read_bytes()
        baseline_args = [*cli, "baseline", "--packet", str(packet_path)]
        with patch.object(topology_comparison, "local_chat", return_value=invalid) as model:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(topology_comparison.main(baseline_args), 0)
            self.assertEqual(model.call_count, 2)
        baseline_path = packet_path.with_name("qwen_topology.json")
        failed = json.loads(baseline_path.read_text(encoding="utf-8"))
        self.assertEqual(failed["status"], "invalid")
        self.assertIn("字段状态无效", failed["error"])
        with patch.object(topology_comparison, "local_chat", return_value=corrected) as model:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()):
                self.assertEqual(topology_comparison.main([*baseline_args, "--retry-invalid"]), 0)
            self.assertEqual(model.call_count, 1)
            self.assertIn('"branches"', model.call_args.args[2][0]["content"])
        self.assertEqual(packet_path.read_bytes(), original)
        saved = json.loads(baseline_path.read_text(encoding="utf-8"))
        self.assertEqual(saved["input_revision"], failed["input_revision"])
        self.assertEqual(saved["status"], "valid")
        self.assertEqual(saved["default_route_source"], "sop_order")
        self.assertEqual(saved["adjusted_conditions"][0]["value"], "present")
        self.assertEqual(saved["topology"]["rules"][0]["field"], "assertion_status")
        self.assertEqual(saved["adjusted_priorities"], [{
            "rule_number": 2, "from_node_id": "Q01", "original_priority": 1, "normalized_priority": 2,
        }])
        self.assertEqual(saved["notes"][0]["rule"]["priority"], 2)
        archives = list(packet_path.parent.glob("qwen_topology_failed_*.json"))
        self.assertEqual(len(archives), 1)
        self.assertEqual(json.loads(archives[0].read_text(encoding="utf-8")), failed)
        current = self.service.get_topology(self.batch)
        preview = self.service.preview_topology_baseline(self.batch, current["editing_revision"])
        self.assertEqual(preview["topology"], saved["topology"])
        self.assertEqual(preview["model_suggestion"]["source"], "qwen_baseline")
        self.assertEqual(preview["model_suggestion"]["adjusted_priorities"], saved["adjusted_priorities"])
        self.assertEqual(self.service.get_topology(self.batch), current)
        with redirect_stdout(StringIO()) as output:
            self.assertEqual(topology_comparison.main([*cli, "inspect", "--packet", str(packet_path)]), 0)
        self.assertIn("候选 3 个 · 拓扑纳入 3 个", output.getvalue())
        self.assertIn("模型输入 0 组脱敏摘录", output.getvalue())

    def test_q07_overlapping_priorities_require_model_to_choose_order(self) -> None:
        for number, node in enumerate(self.draft["nodes"], 7):
            node["question_id"] = f"Q{number:02d}"
        write_json(self.root / SOP_CANDIDATE, self.draft)
        current = self.service.get_topology(self.batch)
        broad = {"from_node_id": "Q07", "field": "state", "operator": "eq", "concept_id": "history.diabetes",
                 "value": "known", "priority": 1, "to_node_id": "Q08"}
        narrow = {**broad, "field": "assertion_status", "value": "absent", "to_node_id": "Q09"}
        first = {"branches": [broad, narrow]}
        repaired = {"branches": [{**broad, "priority": 2}, narrow]}
        with patch("src.perception.segmentation.interview_workflow.local_chat", side_effect=[first, repaired]) as model:
            suggestion = self.service.suggest_topology(self.batch, current["editing_revision"])
        self.assertEqual(model.call_count, 2)
        self.assertIn("节点 Q07 的优先级 1 有条件可同时匹配", model.call_args.args[2][-1]["content"])
        self.assertEqual(suggestion["model_suggestion"]["adjusted_priorities"], [])
        self.assertEqual(suggestion["topology"]["rules"][0]["value"], "absent")
        self.assertEqual(choose_transition(suggestion["topology"], "Q07", [{
            "concept_id": "history.diabetes", "state": "known", "assertion_status": "absent", "value": False,
        }])["to_node_id"], "Q09")

    def test_model_selects_followup_and_shows_rule_engine_examples(self) -> None:
        self.draft["nodes"][1].update(candidate_question="如果有这段病史，当时是怎么了解到的？",
                                      concept_ids=["history.diabetes"])
        write_json(self.root / SOP_CANDIDATE, self.draft)
        current = self.service.get_topology(self.batch)
        response = {"selected_options": [{"option_id": "B1", "reason": "第二问用于补充已有病史的细节。"}]}
        with patch("src.perception.segmentation.interview_workflow.local_chat", return_value=response) as model:
            suggestion = self.service.suggest_topology(self.batch, current["editing_revision"])
        self.assertIn('"possible_followup_id": "Q02"', model.call_args.args[2][0]["content"])
        self.assertEqual(suggestion["branch_node_ids"], ["Q01"])
        self.assertEqual(suggestion["model_suggestion"]["branch_method"], "followup_selection")
        topology = suggestion["topology"]
        examples = suggestion["branch_examples"]["Q01"]
        self.assertEqual({example["to_node_id"] for example in examples}, {"Q02", "Q03"})
        for example in examples:
            self.assertEqual(choose_transition(topology, "Q01", example["states"])["to_node_id"], example["to_node_id"])
        for state in ("missing", "unknown", "uncertain"):
            self.assertEqual(choose_transition(topology, "Q01", [
                {"concept_id": "history.diabetes", "state": state},
            ])["to_node_id"], "Q02")
        with patch("src.perception.segmentation.interview_workflow.local_chat",
                   return_value={"selected_options": []}) as model:
            with self.assertRaisesRegex(ValueError, "未确认可以略过的补问"):
                self.service.suggest_topology(self.batch, current["editing_revision"])
        self.assertEqual(model.call_count, 1)

    def test_target_error_recovers_using_existing_sop_ids_and_generated_defaults(self) -> None:
        question_ids = [f"Q{i:02d}" for i in range(1, 15) if i != 12]
        self.draft["nodes"] = [
            {"question_id": question_id, "candidate_question": f"合成问题 {question_id}", "concept_ids": ["history.diabetes"]}
            for question_id in question_ids
        ]
        write_json(self.root / SOP_CANDIDATE, self.draft)
        current = self.service.get_topology(self.batch)
        rejected = deepcopy(current["topology"])
        rules = []
        for rule in rejected["rules"]:
            for priority, state in enumerate(("known", "unknown", "uncertain"), 1):
                rules.append({"from_node_id": rule["from_node_id"], "field": "state", "operator": "eq",
                              "concept_id": "history.diabetes", "value": state, "priority": priority, "to_node_id": None})
            rules.append({**rule, "to_node_id": "Q12"})
        rejected["rules"] = rules
        branch = {"from_node_id": "Q11", "to_node_id": "Q14", "concept_id": "history.diabetes",
                  "field": "state", "value": "unknown"}
        with patch("src.perception.segmentation.interview_workflow.local_chat",
                   side_effect=[rejected, {"branches": [branch]}]) as model:
            suggestion = self.service.suggest_topology(self.batch, current["editing_revision"])
        repair = model.call_args.args[2]
        self.assertIn("Q11 → Q13 → Q14 → 结束", repair[0]["content"])
        self.assertNotIn("example.field", repair[0]["content"])
        self.assertIn("第 4 条规则", repair[-1]["content"])
        self.assertIn("to_node_id='Q12'", repair[-1]["content"])
        self.assertEqual(suggestion["model_suggestion"]["default_route_source"], "sop_order")
        self.assertEqual(suggestion["branch_node_ids"], ["Q11"])
        topology = suggestion["topology"]
        self.assertEqual(topology_comparison.replay_path(topology, []), question_ids)
        answer = {"concept_id": "history.diabetes", "state": "unknown"}
        self.assertEqual(topology_comparison.replay_path(topology, [answer]), question_ids[:-2] + ["Q14"])
        with patch("src.perception.segmentation.interview_workflow.local_chat",
                   return_value={"branches": [{**branch, "to_node_id": "Q12"}]}):
            with self.assertRaisesRegex(ValueError, "to_node_id='Q12'"):
                self.service.suggest_topology(self.batch, current["editing_revision"])

    def test_retry_compiles_all_condition_rules_on_a_fifteen_node_draft(self) -> None:
        for index in range(4, 16):
            self.draft["nodes"].append({
                "question_id": f"Q{index:02d}", "candidate_question": "合成问题",
                "concept_ids": ["wound.location" if index % 2 == 0 else "wound.onset"],
            })
        write_json(self.root / SOP_CANDIDATE, self.draft)
        current = self.service.get_topology(self.batch)
        branches = [
            {"from_node_id": "Q01", "to_node_id": "Q03", "concept_id": "history.diabetes",
             "field": "assertion_status", "value": "present", "operator": "==", "priority": 4},
            {"from_node_id": "Q01", "to_node_id": "Q03", "concept_id": "history.diabetes",
             "field": "state", "value": "unknown", "reason": "合成复核依据"},
            {"from_node_id": "Q02", "to_node_id": "Q04", "concept_id": "wound.location",
             "field": "state", "value": "declined", "operator": "=", "priority": None},
        ]
        responses = [current["topology"], {"branches": branches}]
        with patch("src.perception.segmentation.interview_workflow.local_chat", side_effect=responses) as model:
            suggestion = self.service.suggest_topology(self.batch, current["editing_revision"])
        self.assertEqual(model.call_count, 2)
        self.assertIn("field 只可填 state、assertion_status 或 value", model.call_args.args[2][0]["content"])
        topology = suggestion["topology"]
        self.assertEqual(suggestion["branch_node_ids"], ["Q01", "Q02"])
        conditions = [(rule["from_node_id"], rule["operator"], rule["priority"])
                      for rule in topology["rules"] if rule["field"] != "default"]
        self.assertEqual(conditions, [("Q01", "eq", 4), ("Q01", "eq", 5), ("Q02", "eq", 1)])
        self.assertEqual(choose_transition(topology, "Q01", [])["to_node_id"], "Q02")
        self.assertEqual(choose_transition(topology, "Q02", [
            {"concept_id": "wound.location", "state": "declined"},
        ])["to_node_id"], "Q04")
        self.assertEqual(suggestion["model_suggestion"]["notes"][0]["rule"]["priority"], 5)
        self.assertEqual(self.service.get_topology(self.batch), current)

    def test_retry_reports_invalid_fields_and_preserves_explicit_operators_for_validation(self) -> None:
        current = self.service.get_topology(self.batch)
        branch = {"from_node_id": "Q01", "to_node_id": "Q03", "concept_id": "history.diabetes",
                  "field": "state", "value": "unknown"}
        for changes, message in [
            ({"field": "answer", "operator": "eq"}, "field 须为 state, assertion_status, value 之一"),
            ({"operator": "contains"}, "operator 须为 eq"),
        ]:
            with self.subTest(changes=changes):
                response = {"branches": [{**branch, **changes}]}
                with patch("src.perception.segmentation.interview_workflow.local_chat", return_value=response):
                    with self.assertRaisesRegex(ValueError, message):
                        self.service.suggest_topology(self.batch, current["editing_revision"])

    def test_qwen_retry_collapses_repeated_conditions_across_the_frozen_packet(self) -> None:
        question_ids = [f"Q{i:02d}" for i in range(1, 15) if i != 12]
        self.draft["nodes"] = [
            {"question_id": question_id, "candidate_question": f"合成问题 {question_id}",
             "concept_ids": ["history.diabetes" if index % 2 == 0 else "wound.pain"]}
            for index, question_id in enumerate(question_ids)
        ]
        write_json(self.root / SOP_CANDIDATE, self.draft)
        cli = ["--project-root", str(self.project)]
        with redirect_stdout(StringIO()) as output, redirect_stderr(StringIO()):
            self.assertEqual(topology_comparison.main([*cli, "export", "--batch-id", self.batch]), 0)
        packet_path = Path(output.getvalue().strip())
        frozen = packet_path.read_bytes()
        packet = json.loads(frozen)
        baseline_path = packet_path.with_name("qwen_topology.json")
        write_json(baseline_path, {"input_revision": packet["input_revision"], "status": "invalid",
                                   "error": "节点 Q07 存在重复条件。"})
        branches = []
        for index, node in enumerate(self.draft["nodes"]):
            if node["question_id"] == "Q10":
                continue
            target = question_ids[index + 2] if index + 2 < len(question_ids) else None
            first = {"from_node_id": node["question_id"], "to_node_id": target,
                     "concept_id": node["concept_ids"][0], "field": "state", "operator": "eq",
                     "value": "absent", "priority": 1, "reason": "合成理由一。"}
            branches.extend([first, {**first, "field": "assertion_status", "reason": "合成理由二。"}])
        with patch.object(topology_comparison, "local_chat", return_value={"branches": branches}) as model:
            with redirect_stdout(StringIO()), redirect_stderr(StringIO()) as output:
                self.assertEqual(topology_comparison.main([
                    *cli, "baseline", "--packet", str(packet_path), "--retry-invalid",
                ]), 0)
            self.assertIn("12 条重复条件已归并", output.getvalue())
        self.assertEqual(model.call_count, 1)
        self.assertEqual(packet_path.read_bytes(), frozen)
        baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
        self.assertEqual(baseline["status"], "valid")
        self.assertEqual(len(baseline["deduplicated_conditions"]), 12)
        self.assertEqual(len(baseline["topology"]["rules"]), 25)
        note = next(note for note in baseline["notes"] if note["rule"]["from_node_id"] == "Q07")
        self.assertEqual(note["reason"], "合成理由一。\n合成理由二。")
        answer = {"concept_id": "history.diabetes", "state": "known", "assertion_status": "absent", "value": False}
        self.assertEqual(choose_transition(baseline["topology"], "Q07", [answer])["to_node_id"], "Q09")
        self.assertEqual(choose_transition(baseline["topology"], "Q07", [])["to_node_id"], "Q08")
