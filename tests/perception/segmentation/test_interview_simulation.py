"""Behavioral regression tests for the local interview simulation sandbox.

All conversations are synthetic; no audio, GPU, network, or model is required.
The suite uses unittest so it can run in the lightweight server environment.
"""

from __future__ import annotations

import json
import tempfile
import threading
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest.mock import patch

from src.perception.segmentation.interview_simulation_state import WOUND_STATUS_TRIAL
from src.perception.segmentation.interview_workflow import InterviewWorkflowService


BATCH = "synthetic_review"


class InterviewSimulationTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temporary = tempfile.TemporaryDirectory()
        self.addCleanup(self.temporary.cleanup)
        self.service = InterviewWorkflowService(
            Path(self.temporary.name),
            llm_config={"model_name": "synthetic-model", "base_url": "http://127.0.0.1:8001/v1"},
            reviewer="test-clinician",
        )

    def start(self, concepts: list[str] | None = None) -> dict:
        candidate = {
            "protocol_id": "synthetic_intake",
            "version": "0.1-draft",
            "nodes": [{
                "question_id": "Q01",
                "candidate_question": "伤口在哪里，什么时候出现的？",
                "question_intent": "收集部位和出现时间",
                "concept_ids": concepts or ["wound.site", "wound.onset"],
                "answer_type": "text",
            }],
        }
        with patch.object(self.service, "get_sop", return_value={"candidate": candidate}):
            return self.service.start_simulation(BATCH)

    @staticmethod
    def fact(concept: str, value: object, quote: str, assertion: str = "present", **extra) -> dict:
        return {"concept_id": concept, "value": value, "quote": quote,
                "assertion_status": assertion, **extra}

    @staticmethod
    def result(facts: list[dict], response_class: str = "normal", **extra) -> dict:
        return {"response_class": response_class, "decision": "answer", "facts": facts, **extra}

    @staticmethod
    def states(view: dict) -> dict[str, dict]:
        return {state["concept_id"]: state for state in view["concept_states"]}

    @staticmethod
    def active_facts(view: dict, concept: str | None = None) -> list[dict]:
        return [fact for fact in view["facts"]
                if fact.get("review_status") not in {"rejected", "superseded"}
                and (concept is None or fact["concept_id"] == concept)]

    def submit(self, view: dict, message: str, request_id: str) -> dict:
        return self.service.submit_simulation_turn(
            BATCH, view["session_id"], message,
            request_id=request_id, expected_revision=view["session_revision"],
        )

    def start_wound_status(self, routing_mode: str = WOUND_STATUS_TRIAL) -> dict:
        nodes = [
            ("Q05", "伤口最近有什么变化？", "wound.change"),
            ("Q06", "伤口疼不疼，程度如何？", "wound.pain"),
            ("Q07", "伤口有渗液吗，颜色和量如何？", "wound.exudate"),
            ("Q09", "您有什么最关心的问题？", "patient.goal"),
        ]
        draft = {"version": "synthetic-module-draft", "nodes": [
            {"question_id": question, "candidate_question": wording, "concept_ids": [concept]}
            for question, wording, concept in nodes
        ]}
        with patch.object(self.service, "get_sop", return_value={"candidate": draft}):
            return self.service.start_simulation(BATCH, routing_mode=routing_mode)

    def test_wound_status_trial_reuses_explicit_answers_with_auditable_evidence(self) -> None:
        trial = self.start_wound_status()
        sequential = self.start_wound_status("sequential")
        message = "伤口没有变化，现在不疼，也没有渗液。"
        result = self.result([
            self.fact("wound.change", "没有变化", "没有变化"),
            self.fact("wound.pain", None, "现在不疼", "absent", same_current_wound=True),
            self.fact("wound.exudate", None, "没有渗液", "absent", same_current_wound=True),
        ])
        with patch.object(self.service, "_simulation_llm", return_value=result) as model:
            sequential = self.submit(sequential, message, "same-answer")
            trial = self.submit(trial, message, "same-answer")
            replay = self.submit(trial, message, "same-answer")
        self.assertEqual(model.call_count, 2)
        self.assertEqual(json.loads(model.call_args.args[0][1]["content"])["additional_concept_ids"],
                         ["wound.pain", "wound.exudate"])
        self.assertEqual(sequential["current_question"]["question_id"], "Q06")
        self.assertEqual(trial["current_question"]["question_id"], "Q09")
        self.assertEqual(trial["progress"]["reused_nodes"], 2)
        self.assertEqual(trial, replay)
        self.assertEqual(self.service.get_simulation(BATCH, trial["session_id"]), trial)
        facts = {fact["fact_id"]: fact for fact in trial["facts"]}
        reused = [outcome for outcome in trial["node_outcomes"] if outcome["reason"] == "reused_answer"]
        self.assertEqual([(item["question_id"], item["source_question_id"], facts[item["fact_ids"][0]]["original_quote"])
                          for item in reused], [("Q06", "Q05", "现在不疼"), ("Q07", "Q05", "没有渗液")])

    def test_wound_status_trial_keeps_questions_when_scope_is_unconfirmed(self) -> None:
        cases = (
            ("没有变化", "没有变化", True),
            ("没有变化，另一处伤口不疼", "另一处伤口不疼", False),
            ("没有变化，昨天不疼", "昨天不疼", False),
        )
        for message, quote, same_wound in cases:
            with self.subTest(message=message):
                trial = self.start_wound_status()
                result = self.result([
                    self.fact("wound.change", "没有变化", "没有变化"),
                    self.fact("wound.pain", None, quote, "absent", same_current_wound=same_wound),
                ])
                with patch.object(self.service, "_simulation_llm", return_value=result):
                    trial = self.submit(trial, message, "scope-check")
                self.assertEqual(trial["current_question"]["question_id"], "Q06")
                self.assertEqual(trial["progress"]["reused_nodes"], 0)
                self.assertEqual(self.states(trial)["wound.pain"]["state"], "missing")

    def test_wound_status_trial_asks_for_details_on_present_symptoms(self) -> None:
        trial = self.start_wound_status()
        overview = self.result([
            self.fact("wound.change", "和之前一样", "和之前一样"),
            self.fact("wound.pain", "还是疼", "还是疼", same_current_wound=True),
            self.fact("wound.exudate", None, "没有渗液", "absent", same_current_wound=True),
        ])
        with patch.object(self.service, "_simulation_llm", return_value=overview):
            trial = self.submit(trial, "和之前一样，还是疼，没有渗液。", "overview")
        self.assertEqual(trial["current_question"]["question_id"], "Q06")
        self.assertEqual(trial["turns"][-1]["kind"], "sop_followup")
        self.assertIn("具体感觉和程度", trial["turns"][-1]["text"])
        before, = self.active_facts(trial, "wound.pain")
        detail = self.result([
            self.fact("wound.pain", "轻微疼痛", "轻微疼痛", same_current_wound=True, replaces_fact_ids=[before["fact_id"]]),
        ], same_current_wound=True)
        with patch.object(self.service, "_simulation_llm", return_value=detail):
            trial = self.submit(trial, "这处伤口现在是轻微疼痛。", "detail")
        self.assertEqual(trial["current_question"]["question_id"], "Q09")
        self.assertEqual(trial["progress"]["reused_nodes"], 1)
        self.assertEqual(self.states(trial)["wound.pain"]["value"], "轻微疼痛")
        self.assertEqual(next(fact for fact in trial["facts"] if fact["fact_id"] == before["fact_id"])["review_status"], "superseded")

    def test_wound_status_trial_requires_scope_continuity_after_clarification(self) -> None:
        for same_wound in (True, False):
            with self.subTest(same_wound=same_wound):
                trial = self.start_wound_status()
                first = self.result([self.fact("wound.pain", None, "不疼", "absent", same_current_wound=True)])
                followup = self.result([self.fact("wound.change", "没变化", "没变化")], same_current_wound=same_wound)
                with patch.object(self.service, "_simulation_llm", side_effect=[first, followup]):
                    trial = self.submit(trial, "现在不疼。", "unclear-change")
                    trial = self.submit(trial, "这处没变化。" if same_wound else "刚才说的是另一处，这处没变化。", "scope-followup")
                self.assertEqual(trial["current_question"]["question_id"], "Q07" if same_wound else "Q06")
                self.assertEqual(trial["progress"]["reused_nodes"], int(same_wound))

    def test_partial_answer_keeps_question_open_and_does_not_fabricate_missing_fact(self) -> None:
        view = self.start()
        result = self.result([self.fact("wound.site", "左脚", "左脚")])
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "左脚", "partial-1")
        self.assertEqual(view["status"], "in_progress")
        self.assertEqual(view["current_question"]["question_id"], "Q01")
        self.assertEqual(self.states(view)["wound.site"]["state"], "known")
        self.assertEqual(self.states(view)["wound.onset"]["state"], "missing")
        self.assertEqual(self.active_facts(view, "wound.onset"), [])
        self.assertEqual(view["progress"]["known_concepts"], 1)
        self.assertEqual(view["progress"]["missing_concepts"], 1)

    def test_clarification_receives_previous_answer_and_actual_question(self) -> None:
        view = self.start()
        first = self.result(
            [self.fact("wound.site", "左脚", "左脚")],
            decision="clarify", clarification_question="两周是指出现，还是最近加重？",
            clarification_concept_ids=["wound.onset"],
        )
        with patch.object(self.service, "_simulation_llm", return_value=first):
            view = self.submit(view, "左脚，两周左右", "context-1")
        self.assertEqual(len(self.active_facts(view, "wound.site")), 1)

        def complete(messages):
            payload = json.loads(messages[-1]["content"])
            history = payload["relevant_turns"]
            serialized = json.dumps(history, ensure_ascii=False)
            self.assertIn("左脚，两周左右", serialized)
            self.assertIn("两周是指出现，还是最近加重？", serialized)
            self.assertTrue(payload["known_facts"])
            self.assertEqual(payload["missing_concept_ids"], ["wound.onset"])
            previous = next(turn for turn in history if turn.get("text") == "左脚，两周左右")
            current = next(turn for turn in history if turn.get("text") == "出现的")
            return self.result([self.fact(
                "wound.onset", "约两周", "出现的", assertion="uncertain",
                evidence=[
                    {"source_turn_id": previous["turn_id"], "quote": "两周左右"},
                    {"source_turn_id": current["turn_id"], "quote": "出现的"},
                ],
            )])

        with patch.object(self.service, "_simulation_llm", side_effect=complete):
            view = self.submit(view, "出现的", "context-2")
        self.assertEqual(view["status"], "completed")
        onset = self.active_facts(view, "wound.onset")[-1]
        self.assertEqual(onset["value"], "约两周")
        self.assertEqual(len(onset["source_turn_ids"]), 2)
        self.assertEqual(self.states(view)["wound.site"]["state"], "known")

    def test_mixed_unknown_and_negative_are_saved_per_concept(self) -> None:
        view = self.start(["history.diabetes", "history.hypertension"])
        result = self.result([
            self.fact("history.diabetes", False, "没有糖尿病", "absent"),
            self.fact("history.hypertension", None, "高血压记不清", "unknown"),
        ], response_class="unknown")
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "没有糖尿病，高血压记不清", "mixed-1")
        facts = {fact["concept_id"]: fact for fact in self.active_facts(view)}
        self.assertEqual(facts["history.diabetes"]["assertion_status"], "absent")
        self.assertIs(facts["history.diabetes"]["value"], False)
        self.assertEqual(facts["history.hypertension"]["assertion_status"], "unknown")
        self.assertIsNone(facts["history.hypertension"]["value"])
        self.assertEqual(self.states(view)["history.diabetes"]["state"], "known")
        self.assertEqual(self.states(view)["history.hypertension"]["state"], "unknown")

    def test_uncertain_turn_does_not_downgrade_an_explicit_fact(self) -> None:
        view = self.start()
        result = self.result([
            self.fact("wound.site", "左脚", "左脚"),
            self.fact("wound.onset", "约两周", "大概两周", "uncertain"),
        ], response_class="uncertain")
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "左脚，大概两周", "uncertain-1")
        facts = {fact["concept_id"]: fact for fact in self.active_facts(view)}
        self.assertEqual(facts["wound.site"]["assertion_status"], "present")
        self.assertEqual(facts["wound.onset"]["assertion_status"], "uncertain")

    def test_uncertain_without_an_estimated_value_remains_missing(self) -> None:
        view = self.start(["wound.onset"])
        with patch.object(self.service, "_simulation_llm", return_value=self.result([
            self.fact("wound.onset", None, "不好说", "uncertain"),
        ], response_class="uncertain")):
            view = self.submit(view, "不好说", "empty-estimate")
        self.assertEqual(self.active_facts(view), [])
        self.assertEqual(self.states(view)["wound.onset"]["state"], "missing")
        self.assertEqual(view["progress"]["processed_concepts"], 0)

    def test_catalog_rejects_wrong_value_types_and_disallowed_assertions(self) -> None:
        cases = [
            ("wound.location", {"site": "左脚"}, "present"),
            ("history.diabetes", "没有", "absent"),
            ("history.diabetes", 0, "absent"),
            ("history.diabetes", False, "present"),
            ("history.diabetes", True, "absent"),
            ("wound.onset", None, "absent"),
        ]
        for index, (concept, value, assertion) in enumerate(cases):
            with self.subTest(concept=concept, value=value, assertion=assertion):
                view = self.start([concept])
                with patch.object(self.service, "_simulation_llm", return_value=self.result([
                    self.fact(concept, value, "测试回答", assertion),
                ])):
                    view = self.submit(view, "测试回答", f"typed-value-{index}")
                self.assertEqual(self.active_facts(view), [])
                self.assertEqual(self.states(view)[concept]["state"], "missing")
                self.assertIsNone(view["pending_request"])

    def test_legacy_schema_keeps_its_original_permissive_value_types(self) -> None:
        for version in ["1.0.0", "1.1.0"]:
            with self.subTest(schema=version):
                view = self.start(["wound.location"])
                raw = self.service._load_simulation(BATCH, view["session_id"])
                raw["fact_schema_version"] = version
                self.service._save_simulation(BATCH, raw)
                structured_value = {"site": "左脚"}
                with patch.object(self.service, "_simulation_llm", return_value=self.result([
                    self.fact("wound.location", structured_value, "左脚"),
                ])):
                    view = self.submit(view, "左脚", "legacy-typed-" + version.replace(".", "-"))
                self.assertEqual(view["facts"][0]["value"], structured_value)
                self.assertEqual(view["facts"][0]["fact_schema_version"], version)

    def test_invalid_concept_and_fabricated_evidence_are_rejected(self) -> None:
        view = self.start()
        result = self.result([
            self.fact("wound.site", "左脚", "左脚"),
            self.fact("wound.onset", "两周", "两周"),
            self.fact("unapproved.diagnosis", "something", "左脚"),
        ])
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "左脚", "evidence-1")
        self.assertEqual([fact["concept_id"] for fact in self.active_facts(view)], ["wound.site"])
        self.assertEqual(self.states(view)["wound.onset"]["state"], "missing")

    def test_fabricated_source_turn_cannot_validate_an_existing_quote(self) -> None:
        view = self.start(["wound.site"])
        result = self.result([self.fact(
            "wound.site", "左脚", "左脚",
            evidence=[{"source_turn_id": "not-a-real-turn", "quote": "左脚"}],
        )])
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "左脚", "source-1")
        self.assertEqual(self.active_facts(view), [])
        self.assertEqual(self.states(view)["wound.site"]["state"], "missing")

    def test_malformed_fact_concept_does_not_discard_a_valid_fact(self) -> None:
        view = self.start()
        result = self.result([
            {"concept_id": ["wound.onset"], "value": "两周", "quote": "两周", "assertion_status": "present"},
            self.fact("wound.site", "左脚", "左脚"),
        ])
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "左脚，两周", "malformed-1")
        self.assertIsNone(view["pending_request"])
        self.assertEqual([fact["concept_id"] for fact in self.active_facts(view)], ["wound.site"])

    def test_conflicting_values_are_retained_until_review(self) -> None:
        view = self.start()
        responses = [
            self.result([self.fact("wound.site", "左脚", "左脚")]),
            self.result([self.fact("wound.site", "右脚", "右脚")]),
        ]
        with patch.object(self.service, "_simulation_llm", side_effect=responses):
            view = self.submit(view, "左脚", "conflict-1")
            view = self.submit(view, "右脚", "conflict-2")
        self.assertEqual(self.states(view)["wound.site"]["state"], "conflicting")
        self.assertEqual(view["progress"]["conflicting_concepts"], 1)
        facts = self.active_facts(view, "wound.site")
        self.assertEqual({fact["value"] for fact in facts}, {"左脚", "右脚"})
        discarded = next(fact for fact in facts if fact["value"] == "左脚")
        view = self.review(view, discarded["fact_id"], "reject", reason="确认前一次回答有误")
        self.assertEqual(self.states(view)["wound.site"]["state"], "known")
        self.assertEqual(self.states(view)["wound.site"]["value"], "右脚")

    def test_generic_unknown_does_not_fill_all_concepts_of_a_multi_field_question(self) -> None:
        view = self.start()
        with patch.object(self.service, "_simulation_llm", return_value=self.result([], "unknown")):
            view = self.submit(view, "不知道", "scope-1")
        self.assertEqual(self.active_facts(view), [])
        self.assertEqual(self.states(view)["wound.site"]["state"], "missing")
        self.assertEqual(self.states(view)["wound.onset"]["state"], "missing")

    def test_exhausted_clarifications_leave_missing_information_explicit(self) -> None:
        view = self.start(["wound.onset"])
        result = self.result([], decision="clarify", clarification_question="能再说明出现时间吗？")
        with patch.object(self.service, "_simulation_llm", return_value=result):
            for index in range(3):
                view = self.submit(view, f"不相关的话题{index}", f"unrelated-{index}")
        self.assertEqual(view["status"], "completed")
        self.assertEqual(self.active_facts(view), [])
        self.assertEqual(self.states(view)["wound.onset"]["state"], "missing")
        self.assertEqual(view["progress"]["processed_concepts"], 0)

    def test_unknown_is_not_saved_as_negative(self) -> None:
        view = self.start(["wound.onset"])
        result = self.result([
            self.fact("wound.onset", None, "记不清", "unknown"),
        ], response_class="unknown")
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "记不清", "unknown-1")
        fact = self.active_facts(view)[0]
        self.assertEqual(fact["assertion_status"], "unknown")
        self.assertIsNone(fact["value"])
        self.assertEqual(view["progress"]["known_concepts"], 0)

    def test_clarification_does_not_reask_a_field_marked_unknown(self) -> None:
        view = self.start()
        result = self.result([
            self.fact("wound.site", "左脚", "左脚"),
            self.fact("wound.onset", None, "记不清", "unknown"),
        ], decision="clarify", clarification_question="具体是什么时候？",
            clarification_concept_ids=["wound.onset"])
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "左脚，记不清", "no-repeat-unknown")
        self.assertEqual(view["status"], "completed")
        self.assertEqual(self.states(view)["wound.onset"]["state"], "unknown")
        self.assertFalse(any(turn["kind"] == "clarification" for turn in view["turns"]))

    def test_clarification_cannot_target_a_field_already_collected(self) -> None:
        view = self.start()
        result = self.result([self.fact("wound.site", "左脚", "左脚")],
                             decision="clarify", clarification_question="是左脚还是右脚？",
                             clarification_concept_ids=["wound.site"])
        with patch.object(self.service, "_simulation_llm", return_value=result):
            view = self.submit(view, "左脚", "wrong-target")
        self.assertEqual(view["turns"][-1]["missing_concept_ids"], ["wound.onset"])
        self.assertIn("伤口出现时间", view["turns"][-1]["text"])

    def test_failed_model_call_preserves_answer_and_same_request_can_retry(self) -> None:
        view = self.start(["wound.site"])
        with patch.object(self.service, "_simulation_llm", side_effect=RuntimeError("synthetic timeout")):
            with self.assertRaises(RuntimeError):
                self.submit(view, "左脚", "retry-1")
        failed = self.service.get_simulation(BATCH, view["session_id"])
        self.assertEqual(failed["pending_request"]["message"], "左脚")
        self.assertEqual(failed["pending_request"]["status"], "failed")
        patients = [turn for turn in failed["turns"] if turn["role"] == "patient"]
        self.assertEqual(len(patients), 1)
        result = self.result([self.fact("wound.site", "左脚", "左脚")])
        with patch.object(self.service, "_simulation_llm", return_value=result) as model:
            # A failed HTTP response need not have delivered the server's new revision.
            retried = self.submit(view, "左脚", "retry-1")
            repeated = self.service.submit_simulation_turn(
                BATCH, view["session_id"], "左脚", request_id="retry-1",
                expected_revision=view["session_revision"],
            )
        self.assertEqual(model.call_count, 1)
        self.assertIsNone(retried["pending_request"])
        self.assertEqual(retried["session_revision"], repeated["session_revision"])
        self.assertEqual(len([turn for turn in retried["turns"] if turn["role"] == "patient"]), 1)

    def test_request_id_cannot_be_reused_with_a_different_answer(self) -> None:
        view = self.start()
        with patch.object(self.service, "_simulation_llm", return_value=self.result([
            self.fact("wound.site", "左脚", "左脚"),
        ])):
            updated = self.submit(view, "左脚", "one-answer-only")
        with patch.object(self.service, "_simulation_llm") as model:
            with self.assertRaises(ValueError):
                self.service.submit_simulation_turn(
                    BATCH, view["session_id"], "右脚", request_id="one-answer-only",
                    expected_revision=updated["session_revision"],
                )
        model.assert_not_called()
        persisted = self.service.get_simulation(BATCH, view["session_id"])
        self.assertEqual(persisted["session_revision"], updated["session_revision"])

    def test_stale_revision_is_rejected_without_calling_model(self) -> None:
        view = self.start()
        result = self.result([self.fact("wound.site", "左脚", "左脚")])
        with patch.object(self.service, "_simulation_llm", return_value=result):
            updated = self.submit(view, "左脚", "revision-1")
        with patch.object(self.service, "_simulation_llm") as model:
            with self.assertRaises(ValueError):
                self.submit(view, "两周", "revision-2")
        model.assert_not_called()
        persisted = self.service.get_simulation(BATCH, view["session_id"])
        self.assertEqual(persisted["session_revision"], updated["session_revision"])

    def test_concurrent_submissions_cannot_overwrite_the_same_revision(self) -> None:
        view = self.start()
        entered = threading.Event()
        release = threading.Event()
        other_service = InterviewWorkflowService(self.service.project_root)

        def model_result(_messages):
            entered.set()
            if not release.wait(3):
                raise RuntimeError("test synchronization timed out")
            return self.result([self.fact("wound.site", "左脚", "左脚")])

        def competing_submit():
            try:
                return other_service.submit_simulation_turn(
                    BATCH, view["session_id"], "左脚", request_id="concurrent-2",
                    expected_revision=view["session_revision"],
                )
            except ValueError:
                return "stale"

        with patch.object(self.service, "_simulation_llm", side_effect=model_result) as model:
            with patch.object(other_service, "_simulation_llm") as other_model:
                with ThreadPoolExecutor(max_workers=2) as pool:
                    first = pool.submit(self.submit, view, "左脚", "concurrent-1")
                    self.assertTrue(entered.wait(3))
                    second = pool.submit(competing_submit)
                    release.set()
                    first.result(timeout=5)
                    self.assertEqual(second.result(timeout=5), "stale")
            other_model.assert_not_called()
        self.assertEqual(model.call_count, 1)
        persisted = self.service.get_simulation(BATCH, view["session_id"])
        self.assertEqual(len([turn for turn in persisted["turns"] if turn["role"] == "patient"]), 1)

    def test_new_schema_and_old_session_schema_are_preserved(self) -> None:
        view = self.start(["wound.onset"])
        self.assertEqual(view["fact_schema_version"], "1.2.0")
        for version, expected in [("1.0.0", "uncertain"), ("1.1.0", "unknown")]:
            with self.subTest(schema=version):
                legacy = self.start(["wound.onset"])
                raw = self.service._load_simulation(BATCH, legacy["session_id"])
                raw["fact_schema_version"] = version
                raw.pop("session_revision", None)
                self.service._save_simulation(BATCH, raw)
                result = self.result([
                    self.fact("wound.onset", None, "不知道", "unknown"),
                ], response_class="unknown")
                with patch.object(self.service, "_simulation_llm", return_value=result):
                    answer = self.service.submit_simulation_turn(
                        BATCH, legacy["session_id"], "不知道",
                        request_id="legacy-" + version.replace(".", "-"),
                    )
                self.assertEqual(answer["fact_schema_version"], version)
                self.assertEqual(answer["facts"][0]["fact_schema_version"], version)
                self.assertEqual(answer["facts"][0]["assertion_status"], expected)
                self.assertEqual(answer["facts"][0]["collection_status"], "unknown")

    def completed_site(self) -> dict:
        view = self.start(["wound.site"])
        with patch.object(self.service, "_simulation_llm", return_value=self.result([
            self.fact("wound.site", "左脚", "左脚"),
        ])):
            return self.submit(view, "左脚", "complete-site")

    def review(self, view: dict, fact_id: str, decision: str, **extra) -> dict:
        return self.service.review_simulation_fact(
            BATCH, view["session_id"], fact_id, decision,
            expected_revision=view["session_revision"], **extra,
        )

    def test_fact_approval_retains_simulation_provenance(self) -> None:
        view = self.completed_site()
        fact_id = view["facts"][0]["fact_id"]
        view = self.review(view, fact_id, "approve", request_id="approve-site")
        fact = next(fact for fact in view["facts"] if fact["fact_id"] == fact_id)
        self.assertEqual(fact["review_status"], "approved")
        self.assertEqual(fact["reviewer"], "test-clinician")
        self.assertEqual(fact["source_type"], "simulation_patient_input")
        self.assertEqual(fact["simulation_mode"], "admin_sandbox")
        self.assertEqual(fact["original_quote"], "左脚")
        self.assertTrue(view["fact_reviews"])

    def test_fact_edit_appends_replacement_with_reason_without_rewriting_original(self) -> None:
        view = self.completed_site()
        original = dict(view["facts"][0])
        view = self.review(
            view, original["fact_id"], "edit", value="左足", assertion_status="present",
            reason="规范部位用语", request_id="edit-site",
        )
        retained = next(fact for fact in view["facts"] if fact["fact_id"] == original["fact_id"])
        replacement = next(fact for fact in view["facts"]
                           if fact.get("supersedes_fact_id") == original["fact_id"])
        self.assertEqual(retained["value"], "左脚")
        self.assertEqual(retained["original_quote"], original["original_quote"])
        self.assertEqual(retained["review_status"], "superseded")
        self.assertEqual(replacement["value"], "左足")
        self.assertEqual(replacement["original_quote"], original["original_quote"])
        self.assertEqual(replacement["review_status"], "approved")
        event = view["fact_reviews"][-1]
        self.assertEqual(event["reason"], "规范部位用语")
        self.assertEqual(event["reviewer"], "test-clinician")
        self.assertEqual(event["replacement_fact_id"], replacement["fact_id"])

    def test_fact_rejection_preserves_original_value_and_removes_known_coverage(self) -> None:
        view = self.completed_site()
        original = dict(view["facts"][0])
        view = self.review(
            view, original["fact_id"], "reject", reason="测试错误概念映射", request_id="reject-site",
        )
        fact = next(fact for fact in view["facts"] if fact["fact_id"] == original["fact_id"])
        self.assertEqual(fact["value"], "左脚")
        self.assertEqual(fact["review_status"], "rejected")
        self.assertEqual(view["progress"]["known_concepts"], 0)
        self.assertEqual(self.states(view)["wound.site"]["state"], "missing")
        self.assertEqual(view["fact_reviews"][-1]["decision"], "reject")

    def test_edit_and_reject_require_reasons_and_do_not_mutate_on_failure(self) -> None:
        view = self.completed_site()
        original = dict(view["facts"][0])
        for decision in ["edit", "reject"]:
            with self.subTest(decision=decision):
                with self.assertRaises(ValueError):
                    self.review(view, original["fact_id"], decision, value="左足", reason="")
        persisted = self.service.get_simulation(BATCH, view["session_id"])
        self.assertEqual(persisted["facts"], view["facts"])
        self.assertEqual(persisted["session_revision"], view["session_revision"])

    def test_fact_edit_validates_frozen_catalog_without_mutating_original_on_error(self) -> None:
        cases = [
            ("wound.location", "左脚", {"site": "左脚"}, "present"),
            ("history.diabetes", True, "没有", "absent"),
            ("wound.onset", "两周", None, "absent"),
            ("wound.onset", "两周", None, "uncertain"),
        ]
        for index, (concept, initial_value, replacement_value, assertion) in enumerate(cases):
            with self.subTest(concept=concept, assertion=assertion):
                view = self.start([concept])
                with patch.object(self.service, "_simulation_llm", return_value=self.result([
                    self.fact(concept, initial_value, "测试回答"),
                ])):
                    view = self.submit(view, "测试回答", f"review-typed-init-{index}")
                fact_id = view["facts"][0]["fact_id"]
                with self.assertRaises(ValueError):
                    self.review(
                        view, fact_id, "edit", value=replacement_value, assertion_status=assertion,
                        reason="测试类型不一致", request_id=f"review-typed-invalid-{index}",
                    )
                persisted = self.service.get_simulation(BATCH, view["session_id"])
                self.assertEqual(persisted["session_revision"], view["session_revision"])
                self.assertEqual(persisted["facts"], view["facts"])
                self.assertEqual(persisted.get("fact_reviews", []), view.get("fact_reviews", []))

    def test_duplicate_fact_review_does_not_create_a_second_revision(self) -> None:
        view = self.completed_site()
        original_revision = view["session_revision"]
        fact_id = view["facts"][0]["fact_id"]
        reviewed = self.review(view, fact_id, "approve", request_id="review-idempotent")
        repeated = self.service.review_simulation_fact(
            BATCH, view["session_id"], fact_id, "approve",
            request_id="review-idempotent", expected_revision=original_revision,
        )
        self.assertEqual(reviewed["session_revision"], repeated["session_revision"])
        self.assertEqual(len(reviewed["fact_reviews"]), len(repeated["fact_reviews"]))

    def test_stale_fact_review_does_not_overwrite_later_review(self) -> None:
        view = self.completed_site()
        fact_id = view["facts"][0]["fact_id"]
        approved = self.review(view, fact_id, "approve", request_id="review-first")
        with self.assertRaises(ValueError):
            self.review(view, fact_id, "reject", reason="旧页面操作", request_id="review-stale")
        persisted = self.service.get_simulation(BATCH, view["session_id"])
        self.assertEqual(persisted["session_revision"], approved["session_revision"])
        self.assertEqual(persisted["facts"][0]["review_status"], "approved")

    def test_missing_fact_review_fails_without_persisting_an_event(self) -> None:
        view = self.completed_site()
        with self.assertRaises(ValueError):
            self.review(view, "missing-fact", "reject", reason="未知事实", request_id="missing-fact")
        persisted = self.service.get_simulation(BATCH, view["session_id"])
        self.assertEqual(persisted["session_revision"], view["session_revision"])
        self.assertEqual(persisted.get("fact_reviews", []), view.get("fact_reviews", []))


if __name__ == "__main__":
    unittest.main()
