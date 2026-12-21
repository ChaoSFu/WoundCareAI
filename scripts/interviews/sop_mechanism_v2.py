#!/usr/bin/env python3
"""Freeze, replay or run the six-arm wound interview mechanism study."""

from __future__ import annotations

import argparse
import json
import os
import random
import subprocess
import sys
from collections import Counter
from contextlib import contextmanager
from pathlib import Path
from time import monotonic

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts.interviews.offline_sop_pipeline import PipelineError, digest_file, local_chat, secure_write, write_json
from scripts.interviews.sop_clinical_field_catalog import build_frozen_field_catalog
from scripts.interviews.sop_core_dialogue import doctor_chart_view, prepare_patient, public_initial_chart
from scripts.interviews.sop_core_executable import map_qwen_static, run_qwen_executable, run_qwen_static
from scripts.interviews.sop_core_study import (
    PHASE_ERRORS, SCHEMA as LEGACY_SCHEMA, _digest, _judge_config, _order, core_code_hashes,
    generate_terminal_record, load_source, select_cases,
)
from scripts.interviews.sop_dialogue_evaluation import DEFAULT_URL
from scripts.interviews.sop_evaluation import DEFAULT_COMPARISON, read_frozen
from scripts.interviews.sop_independent_scoring import score_capture, score_record
from scripts.interviews.sop_mechanism_v2_audit import audit_behavior, audit_patient, recalculate_behavior, replay_observed
from scripts.interviews.sop_mechanism_v2_coverage import (
    ATTRIBUTE_UNION_PROTOCOL, CONTEXT_COVERAGE_PROTOCOL, COVERAGE_PROTOCOL, REFERENCE_SCHEMA, REPEAT_AUDITED_PROTOCOL,
    CoverageOutputError,
    freeze_reference, score_key_questions, score_questions, validate_key_questions,
)
from scripts.interviews.sop_mechanism_v2_ledger import BRANCH_RISK_CODES, LiveAssessment, UNAVAILABLE_REPLY, evidence_dialogue
from scripts.interviews.sop_mechanism_v2_policy import (
    ALTERNATE_RECOVERY, ARMS, AUTONOMOUS_REVISIONS, CONTROLLED_REVISIONS, DEFAULT_QUESTION_BUDGET, EARLY_RECOVERY,
    ATTRIBUTE_UNION_REVISIONS, INTEGRATED_REVISION, INTENT_REVISION, INTENT_REVISIONS, MECHANISM_REVISION, P0_REVISION, PROMPT_ARMS,
    REVIEW_GATED_REVISION, prompt_for, run_policy,
)
from scripts.interviews.sop_mechanism_v2_review import (
    BEHAVIOR_PROTOCOL, PATIENT_PROTOCOL, audit_behavior_attributes, audit_disclosure, review_question_behavior,
)
from scripts.interviews.sop_mechanism_v2_report import write_report
from scripts.interviews.sop_mechanism_v2_wire import safe_wire, traced_completion
from scripts.interviews.sop_dialogue_runtime import _comparison_text
from scripts.interviews.sop_terminal_record_repair import auxiliary_model_call
from src.perception.segmentation.interview_simulation_state import session_write_lock


SCHEMA = "wound-sop-mechanism-study/v2"
PILOT = ("demo_002_e001", "demo_004_e001", "demo_010_e001", "demo_011_e001")
CATALOG = ROOT / "configs/interview_evaluation_catalog_v2_candidate.json"
ATTRIBUTE_RECOVERY_LIMIT = 32
RECOVERABLE_COVERAGE_REFERENCES = frozenset({"unknown_component", "unknown_clause", "unknown_scope", "conflicting_scope"})
ROLES = {
    "opening": ("patient", 900), "patient": ("patient", 900), "doctor": ("doctor", 1800),
    "extractor": ("doctor", 3000), "record": ("doctor", 1800),
    "repeat_guard": ("judge", 900), "coverage_judge": ("judge", 2000), "behavior_judge": ("judge", 8500),
    "progress_review": ("judge", 2000),
    "patient_judge": ("judge", 6500), "observed_extractor": ("judge", 4000),
    "capture_judge": ("judge", 9000), "record_judge": ("judge", 9000),
}


class Calls:
    def __init__(self, setup: dict, seed: int):
        self.setup, self.seed, self.rows = setup, seed, []
        self._in_recovery = False

    @contextmanager
    def recovery_scope(self):
        previous = self._in_recovery
        self._in_recovery = True
        try:
            yield
        finally:
            self._in_recovery = previous

    def chat(self, role: str, *, trace_doctor: bool = False):
        service, tokens = ROLES[role]

        def call(messages):
            entry = {"role": role, "usage": None, "status": "failed", "recovery": self._in_recovery}
            self.rows.append(entry)
            start = monotonic()
            try:
                def usage_observer(usage):
                    entry["usage"] = usage if isinstance(usage, dict) else None

                if trace_doctor:
                    entry["private_transport"] = {}
                    output = traced_completion(local_chat, self.setup, role, messages, self.seed,
                                               entry["private_transport"], usage_observer=usage_observer)
                else:
                    output = local_chat(self.setup["endpoints"][service], self.setup["models"][service], messages,
                                        self.setup["timeout_seconds"], tokens, seed=self.seed, usage_observer=usage_observer)
                entry["status"] = "returned"
                return output
            finally:
                entry["elapsed_seconds"] = round(monotonic() - start, 3)
        return call


def _checkpoint(path: Path, identity: dict, generate) -> tuple[dict, str]:
    if path.is_file():
        saved, sha = read_frozen(path)
        if saved.get("identity") != identity or saved.get("value_sha256") != _digest(saved["value"]):
            raise ValueError("检查点校验失败。")
        return saved["value"], sha
    value = generate()
    write_json(path, {"identity": identity, "value": value, "value_sha256": _digest(value)})
    return value, digest_file(path)


def _provenance() -> dict:
    dirty = False
    try:
        commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True, stderr=subprocess.DEVNULL).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=no"], cwd=ROOT, text=True))
    except (OSError, subprocess.SubprocessError):
        commit = None
    files = sorted(Path(__file__).parent.glob("sop_mechanism_v2*.py"))
    files += [Path(__file__).with_name(file) for file in ("sop_clinical_fact_ledger.py", "sop_clinical_record_methods.py",
                                                         "sop_clinical_field_catalog.py")]
    return {"git_commit": commit, "working_tree_dirty": dirty,
            "code_sha256": core_code_hashes() | {path.name: digest_file(path) for path in files}}


def _setup(args: argparse.Namespace) -> dict:
    revision = (args.model_revision or "").strip()
    if not revision:
        raise ValueError("须登记本机模型部署版本。")
    endpoint = args.llm_base_url or os.environ.get("WOUNDCARE_LLM_BASE_URL") or DEFAULT_URL
    if args.timeout <= 0:
        raise ValueError("模型超时须为正整数。")
    mechanism = getattr(args, "mechanism_revision", None)
    budget = getattr(args, "max_questions", None)
    if budget is not None and (type(budget) is not int or budget < 1):
        raise ValueError("提问预算须为正整数。")
    setup = {
        "max_questions": budget if budget is not None else
        (DEFAULT_QUESTION_BUDGET if mechanism in AUTONOMOUS_REVISIONS else 25), "seed": 20261216, "repeats": 1, "max_corrections": 3,
        "model_revision": revision, "sampling": {"temperature": 0.1, "paired_provider_seed": True},
        "timeout_seconds": args.timeout, "models": {key: getattr(args, f"{key}_model") for key in ("doctor", "patient", "judge")},
        "endpoints": dict.fromkeys(("doctor", "patient", "judge"), endpoint),
        "max_tokens": {role: spec[1] for role, spec in ROLES.items()},
    }
    if getattr(args, "repeat_recovery", None) is not None:
        setup["repeat_recovery"] = args.repeat_recovery
    if mechanism is not None:
        setup["mechanism_revision"] = mechanism
    if mechanism in AUTONOMOUS_REVISIONS:
        if "repeat_recovery" in setup:
            raise ValueError("自主问诊版本使用独立评价阶段的重复审查。")
        setup["repeat_review"] = "after_interview"
    if mechanism in ATTRIBUTE_UNION_REVISIONS:
        if setup["max_questions"] != 32:
            raise ValueError(f"{mechanism} 固定为 32 问。")
        setup["max_corrections"] = 1
    if mechanism == REVIEW_GATED_REVISION and getattr(args, "command", None) == "run":
        if setup.get("repeat_recovery", EARLY_RECOVERY) != EARLY_RECOVERY:
            raise ValueError("controlled-v2.3 已预登记首次重复后恢复策略。")
        setup["repeat_recovery"] = EARLY_RECOVERY
    return setup


def _build_scene(case: dict, arm: str, opening: dict, mapping: dict, labels: dict, calls: Calls,
                 targets: list[dict], atomic_catalog: dict, doctor_guidance: dict | str | None = None) -> dict:
    started = monotonic()
    setup = calls.setup
    chart = public_initial_chart(case)
    patient = prepare_patient(case, calls.chat("patient"))
    mechanism = setup.get("mechanism_revision")
    controlled = mechanism in CONTROLLED_REVISIONS
    live_calls = Calls(setup, calls.seed)
    live = LiveAssessment(targets, atomic_catalog, chart, live_calls) if mechanism == REVIEW_GATED_REVISION else None
    patient_errors = []
    extraction_errors = []
    if live is not None:
        live.add({"turn_id": "T001", "role": "patient", "action": "opening", **opening})

    def reply(turns):
        if live is not None:
            live.add(turns[-1])
        key = f"T{len(turns) + 1:03d}"
        try:
            response = patient.reply(turns)
        except PHASE_ERRORS as exc:
            if not controlled:
                raise
            patient_errors.append({"turn_id": key, "doctor_turn_id": turns[-1]["turn_id"],
                                   "reason": type(exc).__name__})
            response = {"text": UNAVAILABLE_REPLY, "disclosures": [], "response_unavailable": True}
        else:
            if live is not None:
                live.add({"turn_id": key, "role": "patient", "action": "reply", **response})
        return response

    extract_chat = calls.chat("extractor")

    def extract_visible(messages):
        if controlled and patient_errors:
            last = json.loads(messages[1]["content"])["dialogue"][-1]
            if last["turn_id"] == patient_errors[-1]["turn_id"]:
                return {"observations": []}
        if not controlled:
            return extract_chat(messages)
        for attempt in range(2):
            try:
                response = extract_chat(messages)
                if not isinstance(response, dict) or set(response) != {"observations"} or not isinstance(
                    response["observations"], list
                ):
                    raise ValueError("invalid_state_observations")
                return response
            except PHASE_ERRORS as exc:
                key = json.loads(messages[1]["content"])["dialogue"][-1]["turn_id"]
                extraction_errors.append({"turn_id": key, "attempt": attempt + 1, "reason": type(exc).__name__})
                messages = [{**messages[0], "content": messages[0]["content"]
                             + '\n请重试同一话轮并严格返回 {"observations":[...]}。'}, *messages[1:]]
        return {"observations": []}

    if arm == "M3":
        dialogue = run_qwen_executable(mapping, labels, doctor_chart_view(chart), extract_visible, reply,
                                      opening=opening, max_questions=setup["max_questions"])
    elif arm == "M3_static":
        dialogue = run_qwen_static(map_qwen_static(mapping), labels, doctor_chart_view(chart), reply,
                                  opening=opening, max_questions=setup["max_questions"])
    else:
        dialogue = run_policy(arm, labels, mapping["knowledge"], chart, opening,
                              calls.chat("doctor", trace_doctor=mechanism in ATTRIBUTE_UNION_REVISIONS),
                              reply, None if mechanism in AUTONOMOUS_REVISIONS else calls.chat("repeat_guard"),
                              max_questions=setup["max_questions"],
                              corrections=setup["max_corrections"], recovery_policy=setup.get("repeat_recovery"),
                              mechanism_revision=setup.get("mechanism_revision"),
                              progress_judge=calls.chat("progress_review"), recovery_scope=calls.recovery_scope,
                              doctor_guidance=doctor_guidance)
    if mechanism in AUTONOMOUS_REVISIONS:
        sent = sum(turn.get("action") == "ask" for turn in dialogue["turns"] if turn["role"] == "doctor")
        if sent != dialogue["doctor_questions"] or sent > setup["max_questions"]:
            raise ValueError("实际问句数量和统一预算不一致。")
        dialogue["question_budget"] = setup["max_questions"]
    if mechanism in ATTRIBUTE_UNION_REVISIONS and arm in PROMPT_ARMS:
        trace_calls = [item for item in calls.rows if item["role"] == "doctor"]
        prefixes = [dialogue["turns"][:idx] for idx, turn in enumerate(dialogue["turns"]) if turn["role"] == "doctor"]
        prefixes.append(dialogue["turns"])
        for call, decision in zip(trace_calls, dialogue["doctor_diagnostics"], strict=True):
            invocation = decision["questions_sent"]
            call["transport_diagnostics"] = {
                "case_id": case["case_id"], "arm": arm, "decision_index": invocation + 1, "attempt": decision["attempt"],
                **safe_wire(call["private_transport"], prefixes[invocation]),
            }
    dialogue["initial_chart"] = chart
    dialogue["actor_flags"] = patient.flags
    if controlled:
        dialogue["patient_response_errors"] = patient_errors
        dialogue["state_extraction_errors"] = extraction_errors
    live_evaluation = None
    if live is not None:
        for turn in dialogue["turns"]:
            if turn["role"] == "doctor" and turn.get("action") == "finish":
                live.add(turn)
        live_evaluation = {"coverage": live.coverage(), "observed": live.observed.events, "calls": live_calls.rows}
    return finish_interview_scene(case, arm, dialogue, labels, calls, started, live_evaluation=live_evaluation)


def finish_interview_scene(case: dict, arm: str, dialogue: dict, labels: dict, calls: Calls, started: float, *,
                           live_evaluation: dict | None = None) -> dict:
    """Use the same terminal generation path for full and frozen-prefix experiments."""
    setup = calls.setup
    evidence = evidence_dialogue(dialogue)
    question_seconds = round(monotonic() - started, 3)
    capture, record, final = None, None, None
    errors = {}
    def auxiliary_chat(role):
        def call(messages, transport=None, increase=False):
            return auxiliary_model_call(setup, calls.seed, role, calls.rows, messages, transport, increase,
                                        transport_chat=local_chat, recovery=any(row["role"] == role for row in calls.rows))
        return call

    try:
        capture = score_capture(case, evidence, auxiliary_chat("capture_judge"), judge_model=setup["models"]["judge"],
                                judge_configuration=_judge_config(setup, "capture_judge"))
    except PHASE_ERRORS as exc:
        errors["capture_scoring"] = type(exc).__name__
    terminal_attempts = []
    try:
        record_chat = auxiliary_chat("record")
        record, _ = generate_terminal_record(evidence, labels, record_chat, attempts=terminal_attempts, traced_chat=record_chat)
    except PHASE_ERRORS as exc:
        errors["record_generation"] = type(exc).__name__
    if capture is not None and record is not None:
        try:
            final = score_record(case, evidence, record, capture, auxiliary_chat("record_judge"),
                                 judge_model=setup["models"]["judge"], judge_configuration=_judge_config(setup, "record_judge"))
        except PHASE_ERRORS as exc:
            errors["record_scoring"] = type(exc).__name__
    return {"case_id": case["case_id"], "reference_facts": case["facts"], "arm": arm, "dialogue": dialogue,
            "capture": capture, "doctor_record": record, "record_score": final, "phase_errors": errors,
            "live_evaluation": live_evaluation, "terminal_record_attempts": terminal_attempts,
            "runtime_metrics": {"model_calls_detail": calls.rows, "elapsed_question_phase": question_seconds,
                                "elapsed_seconds": round(monotonic() - started, 3)}}


def _evaluate_scene(record: dict, case_targets: dict, atomic_catalog: dict, calls: Calls,
                    reused: tuple[dict, str] | None = None) -> dict:
    dialogue = evidence_dialogue(record["dialogue"])
    targets = case_targets["targets"]
    started = monotonic()
    mechanism = calls.setup.get("mechanism_revision")
    controlled = mechanism in CONTROLLED_REVISIONS
    live = record.get("live_evaluation") if mechanism not in AUTONOMOUS_REVISIONS else None
    behavior_judge = calls.chat("behavior_judge")
    question_review = None
    repeats = None
    if mechanism in AUTONOMOUS_REVISIONS:
        question_review = review_question_behavior(dialogue, behavior_judge)
        repeats = {key for key, item in question_review[0].items() if item["grade"] == "semantic_repeat"}
    coverage_judge = calls.chat("coverage_judge")
    coverage = live["coverage"] if live else score_questions(
        dialogue["turns"], targets, coverage_judge, use_prior_context=controlled, repeat_turn_ids=repeats,
        suppress_semantic_repeats=mechanism not in ATTRIBUTE_UNION_REVISIONS)
    coverage_recovery = None
    if mechanism == INTEGRATED_REVISION:
        attempts = coverage["attempt_errors_by_turn"]
        candidates = [turn for turn in coverage["scoring_failed_turns"]
                      if attempts[turn][-1] in RECOVERABLE_COVERAGE_REFERENCES]
        initial = coverage
        review_calls = 0

        def bounded_attribute_review(messages):
            nonlocal review_calls
            if review_calls >= ATTRIBUTE_RECOVERY_LIMIT:
                raise CoverageOutputError("attribute_recheck_budget_exhausted")
            review_calls += 1
            return coverage_judge(messages)

        if candidates:
            coverage = score_questions(dialogue["turns"], targets, bounded_attribute_review,
                                       use_prior_context=True, repeat_turn_ids=repeats, suppress_semantic_repeats=False,
                                       archived_coverage=initial, recheck_turn_ids=set(candidates), recheck_individual_attributes=True)
        coverage_recovery = {"method": "attribute_bound_v1", "turn_ids": candidates, "model_calls": review_calls,
                             "max_model_calls": ATTRIBUTE_RECOVERY_LIMIT, "initial_bounds": initial["coverage_bounds"],
                             "initial_errors": {turn: attempts[turn] for turn in candidates},
                             "remaining_failed_turn_ids": coverage["scoring_failed_turns"]}
    if reused is not None:
        prior, revision = reused
        return {**prior, "coverage": coverage,
                "behavior": recalculate_behavior(prior["behavior"], dialogue, coverage, targets),
                "calls": calls.rows, "reused_diagnostics_sha256": revision,
                "prior_cqcr": prior["coverage"]["cqcr"]}
    patient_review = audit_disclosure if controlled else audit_patient
    behavior = (audit_behavior_attributes(dialogue, coverage, targets, behavior_judge, question_review=question_review)
                if controlled else audit_behavior(dialogue, coverage, targets, behavior_judge))
    patient = patient_review(dialogue, record["reference_facts"], calls.chat("patient_judge"))
    observed_error = None
    if live:
        observed = live["observed"]
    else:
        try:
            observed = replay_observed(dialogue, atomic_catalog, calls.chat("observed_extractor"))
        except PHASE_ERRORS as exc:
            observed, observed_error = [], type(exc).__name__
    unavailable = dialogue.get("patient_response_errors", [])
    if unavailable:
        patient["turns"].extend({**item, "codes": ["response_unavailable"]} for item in unavailable)
        patient["code_counts"]["response_unavailable"] = len(unavailable)
        patient["planned_turns"] += len(unavailable)
        patient["status"] = "partial_candidate"
    return {"coverage": coverage, "behavior": behavior, "patient": patient, "observed": observed,
            **({"coverage_recovery": coverage_recovery} if coverage_recovery is not None else {}),
            "observed_error": observed_error, "elapsed_seconds": round(monotonic() - started, 3),
            "calls": [*(live["calls"] if live else []), *calls.rows]}


def _phase_cost(calls: list[dict] | None) -> dict:
    if calls is None:
        return {"calls": None, "tokens": None, "call_seconds": None}
    tokens = [(item.get("usage") or {}).get("total_tokens") for item in calls]
    return {"calls": len(calls), "tokens": sum(tokens) if all(type(value) is int for value in tokens) else None,
            "call_seconds": round(sum(item.get("elapsed_seconds", 0) for item in calls), 3)}


def _repeat_metrics(dialogue: dict) -> dict:
    decisions = dialogue.get("doctor_diagnostics", [])
    recovery = dialogue.get("recovery_events", [])
    options = [item for event in recovery for item in event.get("candidates", [])]
    proposed = sum(isinstance(item.get("model_output"), dict) and item["model_output"].get("action") == "ask"
                   for item in decisions)
    generated = sum(sum(isinstance(item, dict) and item.get("action") == "ask"
                        for item in event["model_output"]["actions"])
                    for event in recovery if isinstance(event.get("model_output"), dict)
                    and isinstance(event["model_output"].get("actions"), list))
    checked = [item for item in [*decisions, *options] if item.get("semantic_check") is not None
               or item.get("reason") == "previously_blocked_candidate"]
    repeats = sum((item.get("semantic_check") or {}).get("relation") == "repeat"
                  or item.get("reason") == "previously_blocked_candidate" for item in checked)
    rescued = [item for item in options if item["status"] == "accepted"]
    return {"ask_candidates_generated": proposed + generated,
            "candidate_repeat_count": repeats, "candidate_repeat_denominator": len(checked),
            "candidate_repeat_rate": repeats / len(checked) if checked else None,
            "repeat_recovery_new_asks": sum(item.get("action") == "ask" for item in rescued),
            "repeat_recovery_finishes": sum(item.get("action") == "finish" for item in rescued),
            "repeat_recovery_rate": len(rescued) / len(recovery) if recovery else None,
            "candidate_review_errors": sum(item["status"] == "review_failed" for item in [*decisions, *options]),
            "review_retry_recoveries": sum(len((item.get(key) or {}).get("review_retry_errors", []))
                                           for item in [*decisions, *options] for key in ("semantic_check", "progress_check")),
            "recovery_exhaustions": sum(item["status"] != "accepted" for item in recovery)}


def _execution_summary(record: dict, mapping: dict, evaluation: dict | None = None) -> dict:
    dialogue = record["dialogue"]
    rules = {rule["executable_rule_id"]: rule for rule in mapping["rules"]}
    if not dialogue.get("trace"):
        return {}
    events = Counter()
    route = []
    condition_risks = []
    audited_turns = {item["turn_id"]: item for item in (evaluation or {}).get("patient", {}).get("turns", [])}
    ambiguous_state_turns = {item["turn_id"] for item in dialogue.get("state_extraction_errors", [])
                             if item["attempt"] == 2}
    ask_fields = {turn["turn_id"]: turn.get("target_field") for turn in dialogue["turns"]
                  if turn.get("action") == "ask"}
    positions = {turn["turn_id"]: index for index, turn in enumerate(dialogue["turns"])}
    prior_rule_turn = -1
    for entry in dialogue["trace"]:
        action = entry.get("action")
        rule_id = entry.get("executable_rule_id")
        rule = rules.get(rule_id, {})
        conditions = (rule.get("executable_condition") or {}).get("all") or []
        condition = bool(conditions)
        condition_fields = {item["field"] for item in conditions}
        current_position = positions.get(entry.get("turn_id"), prior_rule_turn + 2)
        if record.get("arm") == "M3" and condition_fields and action in {"ask", "skip", "reuse"}:
            relevant = [key for key, audit in audited_turns.items()
                        if positions[key] < current_position
                        and ask_fields.get(audit.get("doctor_turn_id")) in condition_fields
                        and BRANCH_RISK_CODES.intersection(audit["codes"])]
            unavailable_extractions = [
                key for key in sorted(ambiguous_state_turns) if 0 < positions[key] < current_position
                and ask_fields.get(dialogue["turns"][positions[key] - 1]["turn_id"]) in condition_fields
            ]
            if relevant or unavailable_extractions:
                condition_risks.append({"rule_id": rule_id, "actual_action": action,
                                        "condition_fields": sorted(condition_fields), "patient_turn_ids": relevant,
                                        "state_extraction_unavailable_turn_ids": unavailable_extractions})
        if action == "ask":
            prior_rule_turn = current_position
        if action == "ask":
            route.append(rule_id)
            events["clarification_asks"] += int(rule.get("kind") == "clarify")
            events["conditional_asks"] += int(condition)
        if action == "skip":
            events["skipped_rules"] += 1
            events["conditions_not_met"] += int(entry.get("reason") == "conditions_not_met")
        events["reuse"] += int(action == "reuse")
        events["state_corrections"] += sum(item.get("corrects_turn_id") is not None
                                            for item in entry.get("state_update", {}).get("accepted", []))
    events["handoff_fields"] = len(dialogue.get("handoff") or [])
    return {"counts": dict(events), "asked_rule_ids": route,
            "conditional_observability_risks": condition_risks}


def _termination_category(dialogue: dict, arm: str) -> str:
    reason = dialogue["stop_reason"]
    if reason == "loop_guard":
        return "historical_repeat_guard"
    if dialogue["status"] == "failed":
        return "technical_failure"
    if reason == "budget_exhaustion":
        return "budget_exhaustion"
    return "doctor_finished" if arm in PROMPT_ARMS or arm == "M2" else "deterministic_schedule_finished"


def _shape_row(record: dict, scene: dict, arm: str, key: str, case_targets: dict, evaluation: dict,
               key_dimensions: dict | None = None) -> dict:
    dialogue, runtime = record["dialogue"], record.get("runtime_metrics", {})
    coverage = evaluation["coverage"]
    capture = record.get("capture") or {}
    final = record.get("record_score") or {}
    calls = runtime.get("model_calls_detail")
    by_role = Counter(item["role"] for item in calls or [])
    tokens = [item["usage"].get("total_tokens") if item.get("usage") else None for item in calls or []]
    historical_loop_eligible = (record.get("live_evaluation") is None and "question_budget" not in dialogue
                                and dialogue["stop_reason"] == "loop_guard")
    primary = bool(dialogue["turns"]) and (dialogue["status"] == "completed" or historical_loop_eligible)
    key_score = score_key_questions(coverage, case_targets["targets"], key_dimensions or {})
    question_count = len(coverage["questions"])
    wording = [_comparison_text(turn["text"]) for turn in dialogue["turns"]
               if turn["role"] == "doctor" and turn["action"] == "ask"]
    scored_questions = question_count - len(coverage["scoring_failed_turns"])
    progress = dialogue.get("sop_progress_events")
    phase = {"interview": {"doctor", "patient", "extractor", "repeat_guard", "progress_review"}, "record_generation": {"record"},
             "outcome_judging": {"capture_judge", "record_judge"}}
    return {
        "scene_key": key, "case_id": scene["case_id"], "group": scene["group"], "repeat": scene["repeat"], "arm": arm,
        "reference_sha256": case_targets["reference_sha256"], "target_sha256": case_targets["target_sha256"],
        "status": dialogue["status"], "stop_reason": dialogue["stop_reason"], "failure_stage": dialogue.get("failure_stage"),
        "program_success_rate": int(dialogue["status"] == "completed" and dialogue["stop_reason"] != "loop_guard"),
        "budget_exhausted": dialogue["stop_reason"] == "budget_exhaustion",
        "patient_visible_finish": any(turn["role"] == "doctor" and turn["action"] == "finish"
                                      for turn in dialogue["turns"]),
        "internal_handoff_fields": len(dialogue["handoff"]) if isinstance(dialogue.get("handoff"), list) else None,
        "internal_close_prepared": any(entry.get("source_close") for entry in dialogue.get("trace", [])),
        "information_sufficiency": evaluation["behavior"].get("sufficiency"),
        "termination_review": evaluation["behavior"].get("termination"),
        "handling_bounds": evaluation["behavior"].get("handling_bounds"),
        "followup_counts": evaluation["behavior"].get("followup_counts", {}),
        "abnormal_termination_rate": int(dialogue["status"] == "failed" or dialogue["stop_reason"] == "loop_guard"),
        "loop_interrupted": dialogue["stop_reason"] == "loop_guard",
        "repeat_recovery_attempts": len(dialogue.get("recovery_events", [])),
        "repeat_recovery_accepts": sum(item["status"] == "accepted" for item in dialogue.get("recovery_events", [])),
        "progress_nodes_visited": len(progress[-1]["visited_node_ids"]) if progress else None,
        "progress_nodes_deferred": len(progress[-1]["deferred_node_ids"]) if progress else None,
        "target_count": coverage["target_count"], "coverage_points": coverage["coverage_points"] if primary else None,
        "complete_target_count": coverage["complete_target_count"] if primary else None,
        "prefix_cqcr": coverage["cqcr"] if dialogue["turns"] else None, "cqcr": coverage["cqcr"] if primary else None,
        "prefix_cqcr_bounds": coverage.get("coverage_bounds") if dialogue["turns"] else None,
        "evaluation_scope": ("full_dialogue" if primary else "observed_prefix" if dialogue["turns"] else "unavailable"),
        "literal_repeat_rate": (len(wording) - len(set(wording))) / len(wording) if wording else None,
        "literal_unique_questions": len(set(wording)),
        "doctor_transport": [item["transport_diagnostics"] for item in calls or [] if "transport_diagnostics" in item],
        "scored_questions": scored_questions, "planned_question_reviews": question_count,
        "completion_class": _termination_category(dialogue, arm),
        "question_budget": dialogue.get("question_budget"),
        "key_question_coverage": key_score["rate"] if primary else None,
        "prefix_key_question_coverage_bounds": key_score["bounds"] if dialogue["turns"] else None,
        "key_question_target_count": key_score["target_count"],
        "progress_update_issues": sum(len(event.get("update_diagnostics", [])) for event in progress or []),
        "prefix_gain_per_question": coverage["coverage_points"] / question_count
        if coverage["coverage_points"] is not None and question_count else None,
        "complete_coverage": coverage["complete_coverage"] if primary else None,
        "coverage_gain_per_question": coverage["coverage_points"] / question_count if
        primary and coverage["coverage_points"] is not None and question_count else None,
        "questions": question_count if dialogue["turns"] else None,
        "correct_capture": capture.get("correct_capture"), "capture_rate": capture.get("capture_rate"),
        "old_capture_rate": record.get("historic_capture_rate"), "correct_record": final.get("correct_record"),
        "record_rate": final.get("record_rate"), "evidence_retention": final.get("evidence_retention"),
        "eligible_facts": sum(fact["scorable"] is True for fact in record["reference_facts"]),
        "elapsed_seconds": runtime.get("elapsed_seconds"),
        "elapsed_question_phase": runtime.get("elapsed_question_phase"),
        "elapsed_evaluation_seconds": evaluation.get("elapsed_seconds"),
        "model_calls": len(calls) if calls is not None else None,
        "doctor_calls": by_role["doctor"] if calls is not None else None,
        "patient_calls": by_role["patient"] if calls is not None else None,
        "cost_by_phase": {**{name: _phase_cost(None if calls is None else [item for item in calls if item["role"] in roles])
                             for name, roles in phase.items()},
                          "independent_evaluation": _phase_cost(evaluation["calls"])},
        "state_extraction_calls": by_role["extractor"] if calls is not None else None,
        "progress_review_calls": by_role["progress_review"] if calls is not None else None,
        "recovery_cost": _phase_cost([item for item in calls if item.get("recovery")] if calls is not None
                                     and all("recovery" in item for item in calls) else None),
        "repeat_guard_calls": by_role["repeat_guard"] if calls is not None else None,
        "total_tokens": sum(tokens) if calls is not None and all(type(item) is int for item in tokens) else None,
        "evaluation_model_calls": len(evaluation["calls"]), "scoring_failed_turns": coverage["scoring_failed_turns"],
        "evaluation_tokens": sum(item["usage"]["total_tokens"] for item in evaluation["calls"])
        if all(item.get("usage") and type(item["usage"].get("total_tokens")) is int for item in evaluation["calls"])
        else None,
        "behavior_status": evaluation["behavior"]["status"], "patient_diagnostics_status": evaluation["patient"]["status"],
        "observed_replay_error": evaluation["observed_error"],
        "coverage_protocol": coverage["protocol"], "coverage_attempt_errors": coverage["attempt_errors_by_turn"],
        "coverage_recovery": evaluation.get("coverage_recovery"),
        "phase_errors": record.get("phase_errors", {}),
        "patient_response_unavailable": len(dialogue.get("patient_response_errors", [])),
        "state_extraction_review_errors": len(dialogue.get("state_extraction_errors", [])),
        "prior_cqcr": evaluation.get("prior_cqcr"),
        "observed_extraction_issues": sum(item["status"] in {"partial_candidate", "extraction_failed"}
                                          for item in evaluation["observed"]),
        "evaluation_denominators": evaluation["behavior"].get("effective_denominators", {}),
        "patient_diagnostic_counts": evaluation["patient"].get("code_counts", {}),
        "patient_judged_turns": evaluation["patient"].get("validated_turns"),
        "patient_planned_turns": evaluation["patient"].get("planned_turns"),
        **_repeat_metrics(dialogue),
        **evaluation["behavior"]["measures"],
    }


def _historical(source_dir: Path, target_cases: dict, provenance: dict) -> tuple[list[dict], dict, dict]:
    saved, report_sha = read_frozen(source_dir / "report.json")
    plan = saved["plan"]
    if plan.get("schema") == SCHEMA and plan.get("phase") == "pilot":
        from scripts.interviews.sop_mechanism_v2_repeat_probe import load_pilot

        pilot, _, archived = load_pilot(source_dir)
        if any(pilot["provenance"].get(key) != value for key, value in provenance.items()):
            raise ValueError("历史试跑与冻结 SOP 不一致。")
        checkpoints = {}
        for row, record, sha in archived:
            if _digest(record["reference_facts"]) != target_cases[row["case_id"]]["reference_sha256"]:
                raise ValueError("历史试跑病例与当前参照不一致。")
            checkpoints[row["scene_key"]] = ({**record, "historic_capture_rate": row.get("capture_rate")}, sha)
        return pilot["scenes"], checkpoints, {"historical_report_sha256": report_sha,
                                               "historical_interview_setup": pilot["setup"],
                                               "historical_provenance": pilot["provenance"]}
    if (saved["schema"] != LEGACY_SCHEMA or plan["provenance"]["source_sop_sha256"] != provenance["source_sop_sha256"]
            or plan["provenance"]["sop_input_sha256"] != provenance["sop_input_sha256"]):
        raise ValueError("历史运行不匹配冻结实验。")
    plan_path = source_dir / "run_plan.json"
    if plan_path.is_file() and read_frozen(plan_path)[0] != plan:
        raise ValueError("历史计划与报告不一致。")
    rows = {}
    for row in saved["runs"]:
        key = row["case"], row["repeat"], row["arm"]
        if key in rows:
            raise ValueError("历史报告有重复场次。")
        rows[key] = row
    scenes, checkpoints = [], {}
    for historical in plan["scenes"]:
        index, repeat = historical["case"], historical["repeat"]
        case = plan["cases"][index - 1]
        case_id = case["case_id"]
        frozen = target_cases[case_id]
        if case["source_revision"] != frozen["source_revision"]:
            raise ValueError("历史病例与冻结适用目标的版本不符。")
        scenes.append({"case": index, "case_id": case_id, "group": case["group"], **historical})
        for arm in historical["order"]:
            key = f"{index:04d}-{repeat:02d}-{arm}"
            record, sha = read_frozen(source_dir / "review" / f"{key}.json")
            expected = rows.pop((index, repeat, arm))
            if (record["case_id"] != case_id or record["seed"] != historical["seed"]
                    or (record["case"], record["repeat"], record["arm"]) != (index, repeat, arm)
                    or _digest(record["reference_facts"]) != frozen["reference_sha256"]
                    or record["dialogue"]["stop_reason"] != expected["stop_reason"]
                    or record["dialogue"]["status"] != expected["status"]):
                raise ValueError("历史检查点和报告或参照不一致。")
            checkpoints[key] = ({**record, "historic_capture_rate": expected.get("measures", {}).get("capture_rate")}, sha)
    if rows:
        raise ValueError("原报告有计划外运行。")
    return scenes, checkpoints, {"historical_report_sha256": report_sha, "historical_interview_setup": plan["setup"],
                                  "historical_provenance": plan["provenance"]}


def _freeze(args, labels: dict, provenance: dict) -> None:
    cases, case_source = select_cases(args.case_packet, args.original_run_dir, provenance["sop_input_sha256"],
                                      None, True, [])
    catalog, catalog_sha = read_frozen(args.catalog)
    overrides = read_frozen(args.targets_override)[0] if args.targets_override is not None else None
    data = freeze_reference(cases, catalog, set(labels), overrides=overrides)
    data.update(provenance, **case_source, catalog_file_sha256=catalog_sha,
                overrides_sha256=digest_file(args.targets_override) if args.targets_override else None,
                mode="retrospective_development_targets")
    with session_write_lock(args.out):
        if args.out.exists():
            raise ValueError("冻结目标文件已存在。")
        write_json(args.out, data)
    print(args.out)


def _destination(out: Path, source: Path | None, project: Path) -> Path:
    out = out.resolve()
    research = (project / "data/processed/interviews/sop_evaluation").resolve()
    if research not in out.parents or (source and source.resolve() in (out, *out.parents)):
        raise ValueError("输出须在独立的 sop_evaluation 子目录。")
    return out


def _load_or_start(out: Path, plan: dict, frozen: dict, *, resume: bool) -> str:
    planfile = out / "experiment_plan.json"
    targets_file = out / "case_evaluation_targets.json"
    if resume:
        previous, _ = read_frozen(planfile)
        if previous != plan or (targets_file.is_file() and read_frozen(targets_file)[0] != frozen):
            raise ValueError("续跑须使用相同源文件、评价目标和模型设置。")
    else:
        if planfile.is_file() or any(path != planfile.with_suffix(".lock") for path in out.iterdir()):
            raise ValueError("结果目录已存在，请使用新目录或 --resume。")
        write_json(planfile, plan)
    if not targets_file.is_file():
        write_json(targets_file, frozen)
    if plan["phase"] != "historical-rescore":
        for arm in PROMPT_ARMS:
            prompt = out / f"doctor_prompt_{arm}.txt"
            mechanism = plan["setup"].get("mechanism_revision")
            system = prompt_for(arm, mechanism in CONTROLLED_REVISIONS, advisory=mechanism in AUTONOMOUS_REVISIONS,
                                intent_planning=mechanism in INTENT_REVISIONS) + "\n"
            if prompt.is_file():
                if prompt.read_text(encoding="utf-8") != system:
                    raise ValueError("保存的医生提示词与运行计划实现不符。")
            else:
                secure_write(prompt, system)
    return digest_file(planfile)


def _check_pilot(path: Path, plan: dict) -> str:
    report, revision = read_frozen(path)
    pilot = report["plan"]
    expected = {(case, arm) for case in PILOT for arm in ARMS}
    found = {(row["case_id"], row["arm"]) for row in report["runs"] if row["repeat"] == 1}
    if (pilot["phase"] != "pilot" or pilot["setup"] != plan["setup"]
            or pilot["targets_sha256"] != plan["targets_sha256"] or pilot["provenance"] != plan["provenance"]
            or pilot["arms"] != list(ARMS) or {scene["case_id"] for scene in pilot["scenes"]} != set(PILOT)
            or len(report["runs"]) != len(expected) or found != expected
            or any(row["cqcr"] is None or row["patient_diagnostics_status"] != "automatic_candidate"
                   or row["behavior_status"] != "automatic_candidate" for row in report["runs"])):
        raise ValueError("完整六组运行须匹配已完成 CQCR 和诊断校验的小规模试跑。")
    return revision


def _reuse_diagnostics(directory: Path, out: Path, setup: dict, targets_sha: str,
                       case_source: dict, checkpoints: dict, target_cases: dict) -> tuple[dict, dict]:
    directory = directory.resolve()
    if directory in (out, *out.parents):
        raise ValueError("CQCR 复评需要独立输出目录。")
    prior, prior_plan_sha = read_frozen(directory / "experiment_plan.json")
    prior_source = prior["cases_source"]
    if (prior["schema"] != SCHEMA or prior["phase"] != "historical-rescore" or prior["targets_sha256"] != targets_sha
            or prior["setup"] != setup or prior_source["historical_report_sha256"] != case_source["historical_report_sha256"]
            or prior_source["historical_checkpoints_sha256"] != case_source["historical_checkpoints_sha256"]):
        raise ValueError("已有诊断与历史问诊、目标版本或评审模型配置不一致。")
    items = {}
    for key, (record, source_sha) in checkpoints.items():
        saved, sha = read_frozen(directory / "evaluation" / f"{key}.json")
        identity = saved["identity"]
        if (identity["source_sha256"] != source_sha or identity["plan_sha256"] != prior_plan_sha
                or identity["target_sha256"] != target_cases[record["case_id"]]["target_sha256"]
                or saved["value_sha256"] != _digest(saved["value"])):
            raise ValueError(f"既有诊断检查点校验失败 · {key}")
        items[key] = (saved["value"], sha)
    return items, {"prior_evaluation_plan_sha256": prior_plan_sha,
                   "prior_evaluation_checkpoints_sha256": {key: item[1] for key, item in items.items()}}


def _reuse_openings(directory: Path, setup: dict, targets_sha: str, scenes: list[dict]) -> dict:
    prior, prior_sha = read_frozen(directory / "experiment_plan.json")
    old = prior["setup"]
    if (prior["schema"] != SCHEMA or prior["targets_sha256"] != targets_sha
            or old["models"]["patient"] != setup["models"]["patient"]
            or old["endpoints"]["patient"] != setup["endpoints"]["patient"]
            or any(old[key] != setup[key] for key in ("model_revision", "sampling", "seed"))):
        raise ValueError("冻结开场的病例、模拟患者或采样配置不一致。")
    indexed = {(scene["case_id"], scene["repeat"]): scene for scene in prior["scenes"]}
    result = {}
    for scene in scenes:
        key = scene["case_id"], scene["repeat"]
        origin = indexed.get(key)
        if origin is None or origin["seed"] != scene["seed"]:
            raise ValueError("冻结开场缺少同病例、同轮次和同种子来源。")
        saved, sha = read_frozen(directory / "openings" / f"{origin['case']:04d}-{origin['repeat']:02d}.json")
        if (saved["identity"] != {"plan_sha256": prior_sha, "case_id": key[0], "seed": scene["seed"]}
                or saved["value_sha256"] != _digest(saved["value"]) or "opening" not in saved["value"]):
            raise ValueError("原开场未成功或检查点校验失败。")
        result[key] = {"opening": saved["value"]["opening"], "calls": [], "source_opening_sha256": sha}
    return result


def validated_expression(directory: Path, setup: dict, mapping: dict, provenance: dict, targets_sha: str) -> tuple:
    """Admit an alternative presentation only after the scoped expression and M1 validations."""
    from scripts.interviews.sop_mechanism_sop_expression import render_expression

    report, study_sha = read_frozen(directory / "sop-expression.json")
    m1, m1_sha = read_frozen(directory / "m1-end-to-end.json")
    selected = report.get("selected_expression")
    stability = report.get("stability", {}).get(selected, {})
    before = report["setup"]
    if (report.get("schema") != "wound-sop-expression-study/v1" or selected not in {"S2", "S3"}
            or not stability.get("passed") or len(set(stability.get("qualifying_cases", []))) < 2
            or stability.get("regression_cases") or m1.get("passed") is not True
            or m1.get("case_id") != "demo_004_e001" or m1.get("questions") != 32
            or m1.get("stop_reason") != "budget_exhaustion" or not m1.get("checks")
            or not all(m1["checks"].values()) or report.get("targets_sha256") != targets_sha
            or m1.get("input_source_sha256") != report.get("input_source_sha256")
            or m1.get("targets_sha256") != targets_sha
            or report.get("source_provenance") != provenance or report.get("maximum_questions") != 32
            or any(before[name] != setup[name] for name in ("models", "endpoints", "model_revision", "sampling", "seed"))):
        raise ValueError("未达到同配置下的 SOP 表达筛选与 M1 端到端验收。")
    guidance, manifest = render_expression(mapping["knowledge"], mapping["source_sop_sha256"], selected)
    if report["sop_expression_mappings"].get(selected) != manifest:
        raise ValueError("通过验证的 SOP 表达与当前代码中的呈现版本不符。")
    return guidance, {"manifest": manifest, "study_report_sha256": study_sha, "m1_report_sha256": m1_sha,
                      "arm_presentations": {"M2-R": selected, "M2-P": selected,
                                            "M3_static": "canonical_executable", "M3": "canonical_executable"}}


def execute(args, source: dict, mapping: dict, provenance: dict, labels: dict) -> dict:
    setup = _setup(args)
    mechanism = setup.get("mechanism_revision")
    controlled = mechanism in CONTROLLED_REVISIONS
    if getattr(args, "reuse_evaluation", None) is not None and controlled:
        raise ValueError("新版按属性行为评审须重新评分，不能复用旧合并评审。")
    targets, targets_sha = read_frozen(args.targets)
    if (targets["schema"] != REFERENCE_SCHEMA or any(targets.get(key) != provenance[key] for key in
            ("sop_input_sha256", "source_sop_sha256", "m2_m3_shared_knowledge_sha256"))):
        raise ValueError("病例评价目标版本或 SOP 来源不符。")
    for frozen in targets["cases"].values():
        if frozen["target_sha256"] != _digest(frozen["targets"]):
            raise ValueError("病例目标被改动。")
    key_cases, key_spec_sha = {}, None
    key_evidence = None
    if getattr(args, "key_questions", None) is not None:
        spec, key_spec_sha = read_frozen(args.key_questions)
        key_cases = validate_key_questions(spec, targets, targets_sha)
        key_evidence = spec
    out = _destination(args.out, getattr(args, "source", None), args.project_root)
    historical = args.command == "replay"
    doctor_guidance, expression_provenance, intent_provenance, integrated_source = None, None, None, None
    intent_study = getattr(args, "intent_study", None)
    integrated_evidence = [getattr(args, name, None) for name in
                           ("protocol_source", "protocol_regression", "attribute_regression")]
    if mechanism == INTEGRATED_REVISION:
        if historical or args.phase not in {"pilot", "full"} or intent_study is None or args.reuse_openings is None or None in integrated_evidence:
            raise ValueError("集成版须提供原试跑、两个定点回归、意图对照及冻结开场。")
        from scripts.interviews.sop_mechanism_v2_integrated import validate_integrated_promotion
        for origin in (intent_study, args.reuse_openings, *integrated_evidence):
            _destination(out, origin, args.project_root)
        integrated_source, intent_provenance = validate_integrated_promotion(args, setup, targets, targets_sha, provenance)
    elif any(integrated_evidence):
        raise ValueError("定点回归证据参数仅适用于集成版试跑。")
    if mechanism == INTENT_REVISION:
        if historical or args.phase != "pilot" or intent_study is None or args.reuse_openings is None:
            raise ValueError("controlled-v2.6-intent 仅用于通过冻结前缀验收并复用原开场的四病例试跑。")
        from scripts.interviews.sop_mechanism_intent_study import validate_promotion
        _destination(out, intent_study, args.project_root)
        intent_provenance = validate_promotion(intent_study, args.reuse_openings, setup, targets_sha, provenance)
    elif mechanism != INTEGRATED_REVISION and intent_study is not None:
        raise ValueError("--intent-study 仅用于意图规划版本。")
    if getattr(args, "expression_study", None) is not None:
        if historical or args.phase != "pilot" or mechanism != P0_REVISION:
            raise ValueError("已验证表达只用于 controlled-v2.5-p0 的四病例配对。")
        doctor_guidance, expression_provenance = validated_expression(
            args.expression_study, setup, mapping, provenance, targets_sha)
    checkpoints, by_id = {}, {}
    reused = {}
    reused_openings = {}
    integrated_full = mechanism == INTEGRATED_REVISION and args.phase == "full"
    independent_reason = getattr(args, "independent_cohort_reason", None)
    if independent_reason is not None and (not integrated_full or not independent_reason.strip()
                                           or getattr(args, "pilot_auxiliary", None) is not None):
        raise ValueError("独立66场须记录兼容性原因，且不能复用辅助评分副本。")
    prior_scenes = {}
    bundle = None
    case_source = {}
    if historical:
        phase = "historical-rescore"
        scenes, checkpoints, case_source = _historical(args.source, targets["cases"], provenance)
        arms = list(dict.fromkeys(arm for scene in scenes for arm in scene["order"]))
        case_source["historical_checkpoints_sha256"] = {key: entry[1] for key, entry in checkpoints.items()}
        if getattr(args, "reuse_evaluation", None) is not None:
            reused, lineage = _reuse_diagnostics(args.reuse_evaluation, out, setup, targets_sha, case_source, checkpoints,
                                                targets["cases"])
            case_source.update(lineage)
    else:
        phase = args.phase
        cases, case_source = select_cases(args.case_packet, args.original_run_dir, provenance["sop_input_sha256"],
                                          list(PILOT), phase == "full", [])
        if any(case_source[key] != targets[key] for key in ("case_packet_sha256", "source_run_plan_sha256")):
            raise ValueError("当前病例包与冻结目标来源不一致。")
        by_id = {case["case_id"]: case for case in cases}
        if phase == "full" and len(cases) != 11:
            raise ValueError("本轮完整开发计划固定为已登记的 11 例。")
        scenes = []
        for index, case in enumerate(cases, 1):
            case_id = case["case_id"]
            if _digest(case["facts"]) != targets["cases"][case_id]["reference_sha256"]:
                raise ValueError("实跑参照事实和评价目标的参照版本不一致。")
            scenes.append({"case": index, "case_id": case_id, "repeat": 1,
                           "group": case.get("group_id") or case.get("demo_id") or case_id,
                           "order": _order(setup["seed"], index, 1, ARMS),
                           "seed": random.Random(f"{setup['seed']}:{case_id}:1").randrange(2**31)})
        arms = list(ARMS)
        if integrated_full:
            from scripts.interviews.sop_mechanism_v2_extension import pilot_bundle, reviewed_overlay
            from scripts.interviews.sop_mechanism_v2_key_catalog import validate_frozen_catalog
            if key_evidence is None or args.accepted_pilot is None and independent_reason is None:
                raise ValueError("集成完整试跑须提供冻结关键问题目录及已验收 pilot，或明确登记独立运行原因。")
            validate_frozen_catalog(key_evidence, set(by_id))
            predecessor, admission = integrated_source
            if independent_reason is None:
                pilot_dir = args.accepted_pilot.parent
                _destination(out, pilot_dir, args.project_root)
                bundle = pilot_bundle(pilot_dir, targets, targets_sha, setup)
                if (bundle["plan"]["validated_integrated_repairs"] != admission
                        or bundle["plan"]["validated_intent_study"] != intent_provenance):
                    raise ValueError("完整试跑的已验收定点修复来源不一致。")
            originals = {item["case_id"]: item for item in (bundle["plan"] if bundle else predecessor)["scenes"]}
            predecessor_openings = _reuse_openings(args.reuse_openings, setup, targets_sha, list(originals.values()))
            if (list(originals.values()) != predecessor["scenes"]
                    or bundle is not None and any(bundle["plan"]["cases_source"].get(key) != value
                                                  for key, value in predecessor["cases_source"].items())
                    or any(case_source["source_checkpoint_sha256"].get(case) != hashes for case, hashes in
                           predecessor["cases_source"]["source_checkpoint_sha256"].items())
                    or bundle is not None and any(item["opening"] != bundle["openings"][key]["opening"]
                                                  for key, item in predecessor_openings.items())):
                raise ValueError("集成试跑的病例、历史开场或配对配置不一致。")
            for scene in scenes:
                origin = originals.get(scene["case_id"])
                if origin:
                    if any(scene[key] != origin[key] for key in ("seed", "repeat", "group")):
                        raise ValueError("已验收病例种子或分组改变。")
                    scene["order"] = origin["order"]
                    scene["original_case_number"] = origin["case"]
            reused_openings = bundle["openings"] if bundle else predecessor_openings
            prior_scenes = bundle["scenes"] if bundle else {}
            auxiliary = getattr(args, "pilot_auxiliary", None)
            if auxiliary is not None:
                _destination(out, auxiliary, args.project_root)
                prior_scenes = reviewed_overlay(auxiliary, bundle, key_spec_sha)
        elif getattr(args, "reuse_openings", None) is not None:
            reused_openings = _reuse_openings(args.reuse_openings, setup, targets_sha, scenes)
        if reused_openings:
            case_source["source_opening_sha256_by_case"] = {
                f"{case}:{repeat}": record["source_opening_sha256"] for (case, repeat), record in reused_openings.items()}
    plan = {"schema": SCHEMA, "phase": phase, "setup": setup, "provenance": {**provenance, **_provenance()},
            "coverage_protocol": (ATTRIBUTE_UNION_PROTOCOL if mechanism in ATTRIBUTE_UNION_REVISIONS else
                                  REPEAT_AUDITED_PROTOCOL if mechanism == MECHANISM_REVISION else
                                  CONTEXT_COVERAGE_PROTOCOL if controlled else COVERAGE_PROTOCOL),
            "targets_sha256": targets_sha, "catalog_version": targets["catalog_version"], "cases_source": case_source,
            "scenes": scenes, "arms": arms}
    if expression_provenance is not None:
        plan["validated_sop_expression"] = expression_provenance
    if intent_provenance is not None:
        plan["validated_intent_study"] = intent_provenance
    if key_spec_sha is not None:
        plan["key_questions"] = {"sha256": key_spec_sha, "cases": key_cases}
        if key_evidence.get("review_status"):
            plan["key_questions"]["review_status"] = key_evidence["review_status"]
    if integrated_source is not None:
        predecessor, admission = integrated_source
        if not integrated_full and (set(by_id) != set(PILOT) or any(predecessor.get(key) != plan.get(key)
                                                                    for key in ("scenes", "arms", "cases_source", "key_questions"))):
            raise ValueError("集成试跑须复用原四病例清单、开场、组别、运行顺序和独立关键问题。")
        plan["validated_integrated_repairs"] = admission
        plan["coverage_recovery"] = {"method": "attribute_bound_v1", "max_model_calls_per_scene": ATTRIBUTE_RECOVERY_LIMIT,
                                     "error_codes": sorted(RECOVERABLE_COVERAGE_REFERENCES)}
    if controlled:
        plan.update(behavior_protocol=BEHAVIOR_PROTOCOL, patient_protocol=PATIENT_PROTOCOL,
                    metric_formula_version=("weighted-attribute-union/v5" if mechanism in ATTRIBUTE_UNION_REVISIONS else
                                            "weighted-components-and-independent-repeat/v4" if mechanism == MECHANISM_REVISION
                                            else "weighted-components-and-observed-prefix/v3"))
    if phase == "full":
        if args.accepted_pilot is None and independent_reason is None:
            raise ValueError("完整实验需要 --accepted-pilot。")
        if independent_reason is not None:
            plan["independent_cohort_reason"] = independent_reason.strip()
            plan["cohorts"] = {"pilot_cases_new_dialogues": sorted(PILOT), "new_prospective": sorted(set(by_id) - set(PILOT))}
        elif bundle is None:
            plan["accepted_pilot_sha256"] = _check_pilot(args.accepted_pilot, plan)
        else:
            plan["accepted_pilot_sha256"] = bundle["report_sha256"]
            plan["reused_core_sha256"] = bundle["core_sha256"]
            plan["source_pilot_reference_ledger_sha256"] = bundle["ledger_sha256"]
            plan["cohorts"] = {"pilot_retrospective": sorted(PILOT), "new_prospective": sorted(set(by_id) - set(PILOT))}
            plan["reused_scenes"] = {":".join((case, arm, str(repeat))): {name: entry[name] for name in
                                      ("review_sha256", "evaluation_sha256", "auxiliary_sha256") if name in entry}
                                     for (case, arm, repeat), entry in prior_scenes.items()}
    atomic_catalog = build_frozen_field_catalog(source, provenance)
    rows, processed = [], {}
    planfile = out / "experiment_plan.json"
    with session_write_lock(planfile):
        plan_sha = _load_or_start(out, plan, targets, resume=args.resume)
        references = {record["case_id"]: record["reference_facts"] for record, _ in checkpoints.values()} if historical else {
            case_id: case["facts"] for case_id, case in by_id.items()
        }
        _, reference_ledger_sha = _checkpoint(
            out / "reference_fact_ledger.json", {"plan_sha256": plan_sha, "targets_sha256": targets_sha},
            lambda: {case_id: {"facts": facts, **targets["cases"][case_id]} for case_id, facts in references.items()},
        )
        shared_openings = []
        for scene in scenes:
            case_id, seed = scene["case_id"], scene["seed"]
            frozen = targets["cases"][case_id]
            prefix = f"{scene['case']:04d}-{scene['repeat']:02d}"
            shared, opening_sha = {}, None
            if not historical:
                def generate_opening():
                    prior_opening = reused_openings.get((case_id, scene["repeat"]))
                    if prior_opening is not None:
                        return prior_opening
                    calls = Calls(setup, seed)
                    patient = prepare_patient(by_id[case_id], calls.chat("opening"))
                    try:
                        return {"opening": patient.opening(), "calls": calls.rows}
                    except PHASE_ERRORS as exc:
                        return {"error": type(exc).__name__, "calls": calls.rows}

                shared, opening_sha = _checkpoint(out / "openings" / f"{prefix}.json",
                                                    {"plan_sha256": plan_sha, "case_id": case_id, "seed": seed}, generate_opening)
                shared_openings.append({"case_id": case_id, "opening_sha256": opening_sha, "calls": shared["calls"],
                                        **({"origin": "reused_pilot" if (case_id, scene["repeat"]) in reused_openings
                                            else "new_shared"} if integrated_full else {}),
                                        "source_opening_sha256": shared.get("source_opening_sha256")})
            for arm in scene["order"]:
                key = f"{prefix}-{arm}"
                prior = prior_scenes.get((case_id, arm, scene["repeat"]))
                if historical:
                    record, source_sha = checkpoints[key]
                else:
                    def generate_scene():
                        if prior is not None:
                            return prior["record"]
                        if "opening" in shared:
                            return _build_scene(by_id[case_id], arm, shared["opening"], mapping, labels,
                                                Calls(setup, seed), frozen["targets"], atomic_catalog,
                                                doctor_guidance=doctor_guidance)
                        return {"case_id": case_id, "arm": arm, "reference_facts": by_id[case_id]["facts"],
                                "dialogue": {"turns": [], "status": "failed", "stop_reason": "opening_failed",
                                             "failure_stage": "opening"}, "phase_errors": {"opening": shared["error"]}}

                    record, source_sha = _checkpoint(out / "review" / f"{key}.json",
                                                     {"plan_sha256": plan_sha, "opening_sha256": opening_sha, "scene_key": key},
                                                     generate_scene)
                evaluation, _ = _checkpoint(
                    out / "evaluation" / f"{key}.json",
                    {"source_sha256": source_sha, "plan_sha256": plan_sha, "target_sha256": frozen["target_sha256"]},
                    lambda: prior["evaluation"] if prior is not None else
                    _evaluate_scene(record, frozen, atomic_catalog, Calls(setup, seed), reused.get(key)),
                )
                row = _shape_row(record, scene, arm, key, frozen, evaluation, key_cases.get(case_id))
                row["execution_summary"] = _execution_summary(record, mapping, evaluation)
                if integrated_full:
                    row["cohort"] = ("pilot_retrospective" if prior is not None else "pilot_cases_new_dialogues"
                                     if independent_reason is not None and case_id in PILOT else "new_prospective")
                    if prior is not None and "auxiliary_diagnostics" in prior:
                        row["auxiliary_diagnostics"] = prior["auxiliary_diagnostics"]
                processed[key] = {**record, "evaluation": evaluation, "targets": frozen["targets"]}
                rows.append(row)
                detail = ""
                if mechanism == INTEGRATED_REVISION:
                    total = sum(len(item["order"]) for item in scenes)
                    detail = f"{len(rows)}/{total} · "
                print(f"{detail}{case_id} · {arm} · {row['status']} · CQCR {row['cqcr']}", flush=True)
        write_json(out / "evaluation_manifest.json", {
            "schema": SCHEMA, "experiment_plan_sha256": plan_sha, "frozen_targets_sha256": targets_sha,
            "reference_fact_ledger_sha256": reference_ledger_sha,
            "shared_openings": shared_openings, "clinical_review_status": "pending_clinical_review",
            "statistics_include_historical_as_independent_cases": False,
        })
        return write_report(out, rows, processed, plan)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    freeze, replay, run = [sub.add_parser(command) for command in ("freeze", "replay", "run")]
    for command in (freeze, replay, run):
        command.add_argument("--comparison-dir", type=Path, default=DEFAULT_COMPARISON)
        command.add_argument("--out", type=Path, required=True)
        command.add_argument("--project-root", type=Path, default=ROOT)
    for command in (freeze, run):
        command.add_argument("--original-run-dir", type=Path, required=True)
        command.add_argument("--case-packet", type=Path)
    freeze.add_argument("--catalog", type=Path, default=CATALOG)
    freeze.add_argument("--targets-override", type=Path)
    replay.add_argument("--source", type=Path, required=True)
    replay.add_argument("--reuse-evaluation", type=Path, help="复用已核对的患者和行为诊断，重评全部历史 CQCR。")
    run.add_argument("--phase", choices=("pilot", "full"), required=True)
    run.add_argument("--accepted-pilot", type=Path)
    run.add_argument("--pilot-auxiliary", type=Path, help="只读的原24场辅助复评副本。")
    run.add_argument("--independent-cohort-reason", help="原24场不可兼容时登记原因，独立生成66场。")
    run.add_argument("--expression-study", type=Path, help="已通过表达筛选及 M1 端到端验收的目录。")
    run.add_argument("--intent-study", type=Path, help="已通过冻结前缀开发验收的单次意图规划对照目录。")
    run.add_argument("--protocol-source", type=Path, help="集成版原 controlled-v2.6-intent 四病例试跑目录。")
    run.add_argument("--protocol-regression", type=Path, help="集成版已通过的两场首问定点回归目录。")
    run.add_argument("--attribute-regression", type=Path, help="集成版已通过的单属性评分定点复评目录。")
    run.add_argument("--max-questions", type=int, help="六组共用每场实际提问预算，controlled-v2.4 默认 32。")
    run.add_argument("--reuse-openings", type=Path, help="复用前一轮六组试跑的同病例开场。")
    run.add_argument("--repeat-recovery", choices=(ALTERNATE_RECOVERY, EARLY_RECOVERY),
                     help="登记共用多候选恢复的触发点。")
    for command in (replay, run):
        command.add_argument("--targets", type=Path, required=True)
        command.add_argument("--key-questions", type=Path, help="预登记的独立关键问题清单。")
        command.add_argument("--model-revision", required=True)
        command.add_argument("--llm-base-url")
        command.add_argument("--timeout", type=int, default=240)
        command.add_argument("--resume", action="store_true")
        command.add_argument("--mechanism-revision", choices=CONTROLLED_REVISIONS,
                             default=MECHANISM_REVISION if command is run else None)
        for role in ("doctor", "patient", "judge"):
            command.add_argument(f"--{role}-model", default="qwen-vl-wound")
    args = parser.parse_args()
    try:
        source, mapping, provenance = load_source(args.comparison_dir)
        labels = {field["id"]: field["label"] for field in source["fields"]}
        if args.command == "freeze":
            args.out = _destination(args.out, args.original_run_dir, args.project_root)
            _freeze(args, labels, provenance)
        else:
            execute(args, source, mapping, provenance, labels)
            print(args.out / "report.md")
    except PHASE_ERRORS as exc:
        parser.exit(1, f"问诊机制 V2 · {exc}\n")


if __name__ == "__main__":
    main()
