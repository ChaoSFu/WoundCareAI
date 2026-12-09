"""Synthetic SOP lineage fixtures without patient data or a live model."""

from __future__ import annotations

import argparse
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from scripts.interviews import offline_sop_pipeline as pipeline
from src.perception.segmentation.interview_sop import (
    SOP_CANDIDATE, SOP_REVIEW, SOP_REVISIONS, select_sop_observations,
)
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


class SOPProvenanceTests(unittest.TestCase):
    def setUp(self) -> None:
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.project = Path(temp.name)
        self.batch = "sop_demo"
        self.root = pipeline.batch_root(self.batch, self.project)
        self.service = InterviewWorkflowService(self.project, llm_config={
            "base_url": "http://127.0.0.1:8001/v1", "model_name": "test-model",
        })
        self.rows = [{
            "demo_id": "demo_001", "authorization_status": "approved", "transcript_status": "approved",
            "redaction_status": "approved", "annotation_status": "complete",
        }]
        pipeline.save_manifest(self.root / "corpus_manifest.csv", self.rows)
        self.evidence = [{"demo_id": "demo_001", "segment_id": "s01", "quote": "左脚"}]
        self.extra_evidence = [{"demo_id": "demo_001", "segment_id": "s02", "quote": "两周"}]
        self.redaction_path = self.root / "redaction" / "demo_001.jsonl"
        pipeline.write_jsonl(self.redaction_path, [
            {"segment_id": "s01", "deidentified_text": "患者说左脚"},
            {"segment_id": "s02", "deidentified_text": "患者说两周"},
        ])
        pipeline.write_json(self.root / "annotations" / "demo_001.json", {"items": [
            {"kind": "answer", "concept_id": "wound.location", "observation": "患者说伤口在左脚", "evidence": self.evidence},
            {"kind": "answer", "concept_id": "wound.onset", "observation": "患者说两周", "evidence": self.extra_evidence},
        ]})
        self.node = {"question_id": "Q01", "candidate_question": "伤口在哪里？", "question_intent": "位置",
                     "concept_ids": ["wound.location"], "evidence": self.evidence}

    def review(self, concept_id: str, decision: str, **fields) -> None:
        state = self.service.get_observations(self.batch)
        item = next(item for item in state["items"] if item["concept_id"] == concept_id)
        self.service.save_observation_reviews(self.batch, [
            {"observation_id": item["observation_id"], "decision": decision, **fields},
        ], state["revision"], state["source_revision"])

    def args(self, *, rebuild: bool = False, include_pending_observations: bool = False) -> argparse.Namespace:
        return argparse.Namespace(project_root=self.project, batch_id=self.batch, rebuild=rebuild,
                                  include_pending_observations=include_pending_observations,
                                  llm_base_url="http://127.0.0.1:8001/v1", model="test", timeout=1, max_tokens=1000)

    def build(self, *, rebuild: bool = False) -> None:
        with patch.object(pipeline, "local_chat", return_value={"nodes": [{**self.node}]}):
            pipeline.cmd_build_sop(self.args(rebuild=rebuild))
        pipeline.cmd_review_pack(self.args())

    def approve_sources(self) -> None:
        self.review("wound.location", "approve")
        self.review("wound.onset", "reject", reason="不在该轮范围")

    def test_new_draft_preserves_the_encounter_of_each_quote(self):
        ids = ["demo_001_e001", "demo_001_e002"]
        segments = pipeline.read_jsonl(self.redaction_path)
        for segment, encounter_id in zip(segments, ids):
            segment["encounter_id"] = encounter_id
        pipeline.write_jsonl(self.redaction_path, segments)
        annotation = self.root / "annotations" / "demo_001.json"
        observations = pipeline.read_json(annotation)
        for item, encounter_id in zip(observations["items"], ids):
            item["encounter_id"] = encounter_id
        pipeline.write_json(annotation, observations)
        self.review("wound.location", "approve")
        self.review("wound.onset", "approve")
        model_nodes = [self.node, {
            "question_id": "Q02", "candidate_question": "什么时候发现的？",
            "concept_ids": ["wound.onset"], "evidence": self.extra_evidence,
        }]
        with patch.object(pipeline, "local_chat", return_value={"nodes": model_nodes}):
            pipeline.cmd_build_sop(self.args())
        draft = pipeline.read_json(self.root / SOP_CANDIDATE)
        self.assertEqual([node["evidence"][0]["encounter_id"] for node in draft["nodes"]], ids)
        self.assertEqual(draft["generation"], {
            "model": "test", "reviewed_observation_count": 2, "prompt_observation_count": 2,
            "source_encounter_count": 2,
            "evidence_coverage": {"input_recording_count": 1, "cited_recording_count": 1,
                                  "citation_count": 2, "needs_review_count": 2},
            "node_validation": {"returned_count": 2, "excluded_nodes": []},
        })

    def test_bounded_context_prioritizes_distinct_concepts_and_encounters(self):
        items = [
            {"concept_id": "wound.location", "demo_id": "demo_001", "encounter_id": "demo_001_e002",
             "observation_id": "obs_a"},
            {"concept_id": "wound.location", "demo_id": "demo_001", "encounter_id": "demo_001_e002",
             "observation_id": "obs_b"},
            {"concept_id": "wound.location", "demo_id": "demo_001", "encounter_id": "demo_001_e001",
             "observation_id": "obs_c"},
            {"concept_id": "wound.onset", "demo_id": "demo_001", "encounter_id": "demo_001_e001",
             "observation_id": "obs_d"},
        ]
        self.assertEqual([item["observation_id"] for item in select_sop_observations(items, char_budget=400)],
                         ["obs_a", "obs_d", "obs_c"])

        balanced = [{"concept_id": concept, "demo_id": demo} for concept in ("wound.pain", "wound.change")
                    for demo in ("demo_042", "demo_001")]
        budget = len(json.dumps(balanced[0])) + len(json.dumps(balanced[2])) + 6
        self.assertEqual([item["demo_id"] for item in select_sop_observations(balanced, char_budget=budget)],
                         ["demo_042", "demo_001"])

    def test_sop_uses_field_supported_quotes_and_keeps_dressing_plans_distinct(self):
        demo = "demo_001"
        excerpts = [
            ("s03", "付费后上来取药", "visit.purpose", "answer", "patient_report", "current"),
            ("s04", "约在下周换药", "care.dressing_change", "plan", "clinician_statement", "planned"),
            ("s05", "按说明换敷料", "care.dressing_change", "other", "clinician_statement", None),
            ("s06", "您这次主要想解决什么问题", "visit.purpose", "question", "clinician_statement", "current"),
        ]
        pipeline.write_jsonl(self.redaction_path, [*pipeline.read_jsonl(self.redaction_path), *[
            {"segment_id": segment, "deidentified_text": text, "speaker_role": "clinician"}
            for segment, text, *_ in excerpts
        ]])
        items = [{
            "kind": kind, "concept_id": concept, "observation": text, "source_type": source,
            "temporal_status": time_status,
            "evidence": [{"demo_id": demo, "segment_id": segment, "quote": text}],
        } for segment, text, concept, kind, source, time_status in excerpts]
        proposed = [self.node, *[
            {**self.node, "question_id": f"Q{index:02}", "concept_ids": [item["concept_id"]], "evidence": item["evidence"]}
            for index, item in enumerate(items, 2)
        ], {**self.node, "question_id": "Q06", "concept_ids": ["care.current_treatment"], "evidence": items[1]["evidence"]}]
        with patch.object(pipeline, "local_chat", side_effect=[{"items": items}, {"nodes": proposed}]):
            pipeline.cmd_build_sop(self.args(include_pending_observations=True))
        draft = pipeline.read_json(self.root / SOP_CANDIDATE)
        self.assertEqual([node["question_id"] for node in draft["nodes"]], ["Q05", "Q01", "Q03"])
        plan, = draft["nodes"][-1]["evidence"]
        self.assertEqual((plan["evidence_kind"], plan["temporal_status"], plan["support_status"]),
                         ("plan", "planned", "typed"))
        self.assertEqual([row["question_id"] for row in draft["generation"]["node_validation"]["excluded_nodes"]],
                         ["Q02", "Q04", "Q06"])

    def test_full_corpus_retains_typed_turns_even_when_their_quotes_are_already_used(self):
        write = pipeline.write_jsonl
        write(self.redaction_path, [
            {"segment_id": "q01", "deidentified_text": "伤口在哪里？"},
            {"segment_id": "s01", "deidentified_text": "患者说左脚"},
            {"segment_id": "s02", "deidentified_text": "什么时候发现的？患者说两周"},
        ])
        items = [
            {**self.node, "kind": "question", "concept_id": "wound.location", "source_type": "clinician_statement",
             "observation": "询问伤口位置", "evidence": [
                 {"demo_id": "demo_001", "segment_id": "q01", "quote": "伤口在哪里？"},
             ]},
            {"kind": "answer", "concept_id": "wound.location", "source_type": "patient_report",
             "assertion_status": "present", "observation": "回答伤口位置", "evidence": self.evidence},
            {"kind": "question", "concept_id": "wound.onset", "source_type": "clinician_statement",
             "observation": "询问出现时间", "evidence": [
                 {"demo_id": "demo_001", "segment_id": "s02", "quote": "什么时候发现的？"},
             ]},
        ]
        onset = {**self.node, "question_id": "Q02", "concept_ids": ["wound.onset"], "evidence": self.extra_evidence}
        response = {"nodes": [self.node, onset]}
        with patch.object(pipeline, "local_chat", side_effect=[{"items": items}, response]) as model:
            pipeline.cmd_build_sop(self.args(include_pending_observations=True))
        inputs = json.loads(model.call_args.args[2][1]["content"])
        self.assertEqual(inputs["dialogue_flow"]["paired_answer_count"], 1)
        draft = pipeline.read_json(self.root / SOP_CANDIDATE)
        answer, = draft["dialogue_flow"]["answer_transitions"]
        self.assertEqual(answer["next_questions"][0]["concept_id"], "wound.onset")
        self.assertEqual(answer["next_questions"][0]["encounters"], 1)
        _, topology_inputs, counts = self.service.prepare_topology_suggestion(self.batch)
        aligned, = [source for source in topology_inputs["sources"] if "route_support" in source]
        self.assertEqual((aligned["question_id"], aligned["answer_candidate"]["later_matched_node_id"]), ("Q01", "Q02"))
        self.assertEqual([segment["segment_id"] for segment in aligned["segments"]], ["q01", "s01", "s02"])
        self.assertEqual(counts["dialogue_answer_count"], 1)

    def test_candidate_draft_preserves_observation_review_and_supports_node_rejection(self):
        annotation_path = self.root / "annotations" / "demo_001.json"
        annotation = pipeline.read_json(annotation_path)
        annotation["items"][1]["concept_id"] = "suggested.duration"
        rejected_quote = [{"demo_id": "demo_001", "segment_id": "s01", "quote": "患者说"}]
        annotation["items"].extend([
            {"concept_id": "visit.purpose", "observation": "待排除", "evidence": rejected_quote},
            {"concept_id": "wound.onset", "observation": "引文不匹配", "evidence": [
                {"demo_id": "demo_001", "segment_id": "s02", "quote": "不存在"},
            ]},
        ])
        pipeline.write_json(annotation_path, annotation)
        self.review("visit.purpose", "reject", reason="与问诊无关")
        before = self.service.get_observations(self.batch)
        pipeline.write_json(self.root / SOP_CANDIDATE, {
            "version": "old-draft", "source_demo_ids": ["demo_002"], "nodes": [self.node],
        })
        args = self.args(rebuild=True, include_pending_observations=True)
        duration_node = {**self.node, "question_id": "Q05", "candidate_question": "什么时候发现的？",
                         "concept_ids": ["wound.onset"], "evidence": self.extra_evidence}
        model_nodes = [
            self.node,
            {**duration_node, "question_id": "Q02", "concept_ids": ["suggested.duration"]},
            {**duration_node, "question_id": "Q03", "evidence": rejected_quote},
            {**duration_node, "question_id": "Q04", "evidence": self.evidence},
            duration_node,
            {**duration_node, "question_id": "Q06", "concept_ids": ["wound.cause"]},
        ]
        def model_response(*call):
            if "transcript_segments" in json.loads(call[2][1]["content"]):
                return {"items": [
                    {"concept_id": "visit.purpose", "observation": "待排除", "evidence": rejected_quote},
                    {"concept_id": "wound.onset", "kind": "answer", "source_type": "patient_report",
                     "observation": "明确出现时间", "evidence": self.extra_evidence},
                ]}
            return {"nodes": model_nodes}

        with patch.object(pipeline, "local_chat", side_effect=model_response) as llm:
            pipeline.cmd_build_sop(args)
        inputs = json.loads(llm.call_args.args[2][1]["content"])["candidate_observations"]
        self.assertEqual([item["concept_id"] for item in inputs], ["wound.location", None, "wound.onset"])
        self.assertEqual(inputs[1]["suggested_concept_id"], "suggested.duration")
        pipeline.cmd_review_pack(args)
        sop = self.service.get_sop(self.batch)
        self.assertEqual(sop["provenance_status"], "current")
        self.assertEqual([archive["version"] for archive in sop["archives"]], ["old-draft"])
        self.assertTrue(sop["candidate"]["candidate_input_revision"])
        self.assertEqual(sop["candidate"]["generation"]["candidate_observation_count"], 2)
        self.assertEqual([node["question_id"] for node in sop["candidate"]["nodes"]], ["Q01", "Q05"])
        self.assertEqual(sop["candidate"]["generation"]["node_validation"], {
            "returned_count": 6,
            "excluded_nodes": [
                {"position": 2, "question_id": "Q02", "reason": "采集字段缺失、无效或未登记"},
                {"position": 3, "question_id": "Q03", "reason": "缺少可核验的本次输入引文"},
                {"position": 4, "question_id": "Q04", "reason": "引文未支持所选采集字段"},
                {"position": 6, "question_id": "Q06", "reason": "引文未支持所选采集字段"},
            ],
        })
        self.assertEqual(sop["candidate"]["nodes"][1]["source_observation_ids"], [])
        self.service.save_sop_reviews(self.batch, [
            {"question_id": "Q01", "decision": "approve"},
            {"question_id": "Q05", "decision": "reject", "reason": "本轮优先核对位置"},
        ], expected_revision=sop["review_revision"])
        self.assertEqual(self.service.start_simulation(self.batch)["progress"]["total_nodes"], 1)
        self.assertEqual(self.service.get_observations(self.batch), before)
        self.review("wound.location", "approve")
        self.assertEqual(self.service.get_sop(self.batch)["provenance_status"], "current")
        self.review("wound.location", "reject", reason="后续复核排除")
        self.assertTrue(self.service.get_sop(self.batch)["needs_rebuild"])

    def test_start_candidate_draft_rebuild_with_pending_observations(self):
        observations = self.service.get_observations(self.batch)
        pipeline.write_json(self.root / SOP_CANDIDATE, {
            "source_demo_ids": ["demo_001"], "nodes": [self.node], "candidate_input_revision": "sampled",
            "concept_catalog_revision": observations["catalog_revision"],
            "generation": {"prompt_observation_count": 1},
        })
        self.assertIn("抽样", self.service.get_sop(self.batch)["stale_reason"])
        with patch.object(self.service, "_start_job", return_value={"job_id": "test"}) as job:
            self.service.start_sop_build(self.batch, rebuild=True, include_pending_observations=True)
        steps = job.call_args.args[2]
        build = pipeline.build_parser().parse_args(steps[0][1])
        self.assertTrue(build.rebuild)
        self.assertTrue(build.include_pending_observations)
        self.assertEqual(steps[1][1][0], "review-pack")
        self.rows[0]["annotation_status"] = "pending"
        pipeline.save_manifest(self.root / "corpus_manifest.csv", self.rows)
        with self.assertRaisesRegex(ValueError, "完成结构化观察抽取"):
            self.service.start_sop_build(self.batch, rebuild=True, include_pending_observations=True)

    def test_full_corpus_reads_last_recording_and_retrieves_knowledge_for_new_topic(self):
        long_text = "合成长片段。" * (pipeline.SOP_TRANSCRIPT_CHAR_BUDGET // 5)
        for index in range(2, 43):
            demo_id = f"demo_{index:03d}"
            self.rows.append({**self.rows[0], "demo_id": demo_id})
            segments = [{"segment_id": "s01", "deidentified_text": "合成问诊", "encounter_id": f"{demo_id}_e001"}]
            if index == 42:
                segments[0]["deidentified_text"] = long_text
                segments.append({"segment_id": "s02", "deidentified_text": "合成渗液提问",
                                 "encounter_id": f"{demo_id}_e002"})
            pipeline.write_jsonl(self.root / "redaction" / f"{demo_id}.jsonl", segments)
            pipeline.write_json(self.root / "annotations" / f"{demo_id}.json", {"items": []})
        pipeline.save_manifest(self.root / "corpus_manifest.csv", self.rows)
        reference = {"chunk_id": "reference.exudate", "title": "合成专业资料", "source_version": "1",
                     "locator": "示例", "text": "合成参考内容", "concept_ids": ["wound.exudate"],
                     "review_status": "approved", "reviewer": "tester", "reviewed_at": "2026-12-07"}
        pipeline.write_json(self.project / "data/knowledge/interview_sop.json", {"schema_version": 1, "chunks": [
            reference, {**reference, "chunk_id": "reference.pending", "review_status": "pending"},
        ]})
        last_evidence = [{"demo_id": "demo_042", "segment_id": "s02", "quote": "合成渗液提问"}]
        last_node = {**self.node, "question_id": "Q02", "concept_ids": ["wound.exudate"], "evidence": last_evidence,
                     "knowledge_evidence": [{"chunk_id": "reference.exudate", "quote": "合成参考内容"}]}
        seen = {}

        def model_response(*call):
            inputs = json.loads(call[2][1]["content"])
            if "transcript_segments" not in inputs:
                self.assertEqual(inputs["concept_encounter_counts"]["wound.exudate"], 1)
                self.assertEqual([chunk["chunk_id"] for chunk in inputs["reviewed_knowledge_chunks"]], ["reference.exudate"])
                module_fields = {module["label"]: module["concept_ids"] for module in inputs["sop_modules"]}
                self.assertEqual(module_fields["伤口基本信息"], ["wound.location", "wound.onset", "wound.cause"])
                self.assertIn("wound.exudate", module_fields["伤口现状与变化"])
                return {"nodes": [last_node, self.node]}
            for segment in inputs["transcript_segments"]:
                seen.setdefault((inputs["demo_id"], inputs["encounter_id"], segment["segment_id"]), []).append(segment["text"])
            if inputs["encounter_id"] == "demo_042_e002":
                return {"items": [{"concept_id": "wound.exudate", "observation": "合成渗液线索", "evidence": last_evidence}]}
            return {"items": []}

        with patch.object(pipeline, "local_chat", side_effect=model_response):
            pipeline.cmd_build_sop(self.args(include_pending_observations=True))
        draft = pipeline.read_json(self.root / SOP_CANDIDATE)
        self.assertEqual(draft["generation"]["transcript_coverage"], {
            "recording_count": 42, "covered_recording_count": 42, "encounter_count": 43, "segment_count": 44,
        })
        self.assertEqual({demo for demo, _, _ in seen}, {row["demo_id"] for row in self.rows})
        self.assertEqual("".join(seen["demo_042", "demo_042_e001", "s01"]), long_text)
        self.assertEqual([node["question_id"] for node in draft["nodes"]], ["Q01", "Q02"])
        self.assertEqual(draft["nodes"][1]["evidence"][0]["encounter_id"], "demo_042_e002")
        self.assertEqual(draft["nodes"][1]["source_observation_ids"], [])
        self.assertEqual(draft["nodes"][1]["knowledge_evidence"][0]["chunk_id"], "reference.exudate")
        self.assertEqual(draft["knowledge_retrieval"]["cited_chunk_count"], 1)

        raw_only_source = self.root / "redaction" / "demo_042.jsonl"
        segments = pipeline.read_jsonl(raw_only_source)
        segments[0]["deidentified_text"] += "转写已修订。"
        pipeline.write_jsonl(raw_only_source, segments)
        self.assertIn("脱敏文本", self.service.get_sop(self.batch)["stale_reason"])

    def test_changed_admitted_observation_blocks_new_simulations_but_keeps_old_session(self):
        self.approve_sources()
        self.build()
        old_session = self.service.start_simulation(self.batch)
        self.review("wound.location", "reject", reason="证据应排除")
        summary = self.service.get_batch(self.batch)
        self.assertTrue(summary["sop_candidate_exists"])
        self.assertTrue(summary["sop_needs_rebuild"])
        self.assertFalse(summary["sop_candidate_ready"])
        self.assertTrue(self.service.get_sop(self.batch)["needs_rebuild"])
        with self.assertRaisesRegex(ValueError, "重新生成 SOP"):
            self.service.start_simulation(self.batch)
        with self.assertRaisesRegex(ValueError, "观察复核"):
            self.service.start_sop_build(self.batch, rebuild=True)
        self.assertEqual(self.service.get_simulation(self.batch, old_session["session_id"])["protocol_revision"],
                         old_session["protocol_revision"])

    def test_confirming_same_content_or_changing_exclusion_reason_does_not_make_sop_stale(self):
        self.approve_sources()
        self.build()
        self.review("wound.location", "approve", reason="再次复核内容一致")
        self.review("wound.onset", "reject", reason="仍不纳入")
        self.assertEqual(self.service.get_sop(self.batch)["provenance_status"], "current")
        self.assertTrue(self.service.get_batch(self.batch)["sop_candidate_ready"])

    def test_distinct_candidate_requires_explicit_rebuild_and_preserves_archive(self):
        self.approve_sources()
        self.build()
        first_candidate = self.root / SOP_CANDIDATE
        old_bytes = first_candidate.read_bytes()
        old_review = (self.root / SOP_REVIEW).read_bytes()
        old = self.service.start_simulation(self.batch)
        self.review("wound.location", "edit", observation="根据自述定位在左脚", reason="增加来源说明")
        with self.assertRaisesRegex(ValueError, "重新生成 SOP"):
            self.service.start_sop_build(self.batch)
        with patch.object(self.service, "_start_job") as start_job:
            self.service.start_sop_build(self.batch, rebuild=True)
        self.assertIn("--rebuild", start_job.call_args.args[2][0][1])
        self.build(rebuild=True)
        rebuilt = self.service.get_sop(self.batch)
        self.assertEqual(rebuilt["provenance_status"], "current")
        archive_id = rebuilt["candidate"]["previous_archive_id"]
        archive = self.root / SOP_REVISIONS / archive_id
        self.assertEqual(old_bytes, (archive / SOP_CANDIDATE).read_bytes())
        self.assertEqual(old_review, (archive / SOP_REVIEW).read_bytes())
        self.assertEqual(rebuilt["archives"][0]["archive_id"], archive_id)
        historical = self.service.get_sop(self.batch, archive_id=archive_id)
        self.assertEqual(historical["provenance_status"], "archived")
        self.assertNotEqual(historical["candidate"]["sop_candidate_id"], rebuilt["candidate"]["sop_candidate_id"])
        new = self.service.start_simulation(self.batch)
        self.assertNotEqual(old["protocol_revision"], new["protocol_revision"])

    def test_can_regenerate_full_trial_from_current_draft_and_archive_its_review(self):
        self.approve_sources()
        self.build()
        current = self.service.get_sop(self.batch)
        self.assertEqual(current["provenance_status"], "current")
        self.service.save_sop_reviews(self.batch, [
            {"question_id": "Q01", "decision": "approve"},
        ], expected_revision=current["review_revision"])
        prior_candidate = (self.root / SOP_CANDIDATE).read_bytes()
        prior_review = (self.root / SOP_REVIEW).read_bytes()
        with self.assertRaisesRegex(ValueError, "请使用重新生成入口"):
            self.service.start_sop_build(self.batch)
        with patch.object(self.service, "_start_job") as start_job:
            self.service.start_sop_build(self.batch, rebuild=True, include_pending_observations=True)
        steps = start_job.call_args.args[2]
        self.assertIn("--rebuild", steps[0][1])
        self.assertIn("--include-pending-observations", steps[0][1])
        self.assertEqual(steps[1][1][0], "review-pack")

        def model_response(*call):
            if "transcript_segments" in json.loads(call[2][1]["content"]):
                return {"items": []}
            return {"nodes": [self.node]}

        with patch.object(pipeline, "local_chat", side_effect=model_response):
            pipeline.cmd_build_sop(self.args(rebuild=True, include_pending_observations=True))
        pipeline.cmd_review_pack(self.args())
        rebuilt = self.service.get_sop(self.batch)
        archive_id = rebuilt["candidate"]["previous_archive_id"]
        archive = self.root / SOP_REVISIONS / archive_id
        self.assertEqual(rebuilt["provenance_status"], "current")
        self.assertTrue(rebuilt["candidate"]["generation"]["transcript_coverage"])
        self.assertEqual(rebuilt["reviewed_count"], 0)
        self.assertEqual((archive / SOP_CANDIDATE).read_bytes(), prior_candidate)
        self.assertEqual((archive / SOP_REVIEW).read_bytes(), prior_review)
        historical = self.service.get_sop(self.batch, archive_id=archive_id)
        self.assertEqual(historical["candidate"]["nodes"][0]["review"]["decision"], "approve")

    def test_failed_rebuild_keeps_active_files_and_does_not_archive(self):
        self.approve_sources()
        self.build()
        self.assertEqual(self.service.get_sop(self.batch)["provenance_status"], "current")
        prior_candidate = (self.root / SOP_CANDIDATE).read_bytes()
        prior_review = (self.root / SOP_REVIEW).read_bytes()
        with patch.object(pipeline, "local_chat", return_value={"nodes": []}):
            with self.assertRaisesRegex(pipeline.PipelineError, "逐字证据"):
                pipeline.cmd_build_sop(self.args(rebuild=True))
        self.assertEqual(prior_candidate, (self.root / SOP_CANDIDATE).read_bytes())
        self.assertEqual(prior_review, (self.root / SOP_REVIEW).read_bytes())
        self.assertEqual(self.service.get_sop(self.batch)["archives"], [])

    def test_failed_active_write_restores_prior_review_and_candidate(self):
        self.approve_sources()
        self.build()
        self.review("wound.location", "edit", observation="另一读法", reason="纠正说明")
        prior_candidate = (self.root / SOP_CANDIDATE).read_bytes()
        prior_review = (self.root / SOP_REVIEW).read_bytes()
        with (patch.object(pipeline, "local_chat", return_value={"nodes": [{**self.node}]}),
              patch.object(pipeline, "write_json", side_effect=OSError("模拟写入失败"))):
            with self.assertRaisesRegex(OSError, "写入失败"):
                pipeline.cmd_build_sop(self.args(rebuild=True))
        self.assertEqual(prior_candidate, (self.root / SOP_CANDIDATE).read_bytes())
        self.assertEqual(prior_review, (self.root / SOP_REVIEW).read_bytes())
        self.assertEqual(self.service.get_sop(self.batch)["archives"], [])

    def test_batch_list_does_not_scan_sop_sources(self):
        self.approve_sources()
        self.build()
        with patch("src.perception.segmentation.interview_workflow.sop_source_state") as source_scan:
            self.assertEqual(self.service.list_batches(), [{"batch_id": self.batch, "file_count": 1, "job": None}])
        source_scan.assert_not_called()

    def test_pre_fingerprint_draft_checks_all_recorded_revisions(self):
        self.approve_sources()
        self.build()
        path = self.root / SOP_CANDIDATE
        old_format = pipeline.read_json(path)
        old_format.pop("accepted_input_revision")
        pipeline.write_json(path, old_format)
        self.assertEqual(self.service.get_sop(self.batch)["provenance_status"], "current")
        self.review("wound.location", "approve", reason="改动记录版本")
        self.assertTrue(self.service.get_sop(self.batch)["needs_rebuild"])

    def test_legacy_draft_remains_usable_until_relevant_observation_is_corrected(self):
        pipeline.write_json(self.root / SOP_CANDIDATE, {
            "version": "0.1-draft", "generated_at": "2020-01-01T00:00:00+00:00", "nodes": [self.node],
        })
        self.assertEqual(self.service.get_sop(self.batch)["provenance_status"], "legacy")
        self.review("wound.onset", "reject", reason="与草案引用不相关")
        self.assertEqual(self.service.get_sop(self.batch)["provenance_status"], "legacy")
        self.assertEqual(self.service.start_simulation(self.batch)["current_question"]["question_id"], "Q01")
        self.review("wound.location", "edit", observation="已重新解释该证据", reason="更正")
        self.assertTrue(self.service.get_sop(self.batch)["needs_rebuild"])

    def test_legacy_draft_removed_quote_is_stale_and_readable(self):
        pipeline.write_json(self.root / SOP_CANDIDATE, {"version": "0.1-draft", "nodes": [self.node]})
        pipeline.write_jsonl(self.redaction_path, [{"segment_id": "s01", "deidentified_text": "已修订"}])
        state = self.service.get_sop(self.batch)
        self.assertEqual(state["provenance_status"], "stale")
        self.assertEqual(state["candidate"]["nodes"][0]["question_id"], "Q01")


if __name__ == "__main__":
    unittest.main()
