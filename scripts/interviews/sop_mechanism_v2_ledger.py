"""Private turn-by-turn research ledgers for the six-arm evaluation."""

from __future__ import annotations

from collections import defaultdict

from scripts.interviews.sop_mechanism_v2_audit import ObservedTimeline
from scripts.interviews.sop_mechanism_v2_coverage import score_questions


UNAVAILABLE_REPLY = "（模拟患者回复不可用，本轮没有患者证据。）"
BRANCH_RISK_CODES = {"incorrect_disclosure", "contradicted", "self_contradiction", "unsupported",
                     "wrong_subject", "wrong_time", "missing_detail", "unresponsive", "response_unavailable"}


def evidence_dialogue(dialogue: dict) -> dict:
    unavailable = {item["turn_id"] for item in dialogue.get("patient_response_errors", [])}
    return {**dialogue, "turns": [turn for turn in dialogue["turns"] if turn["turn_id"] not in unavailable]}


class LiveAssessment:
    """Maintain independent ledgers without returning any result to the interview."""

    def __init__(self, targets: list[dict], catalog: dict, chart: list[dict], calls):
        self.targets = targets
        self.calls = calls
        self.cache = {}
        self.turns = []
        self.observed = ObservedTimeline(chart, catalog, calls.chat("observed_extractor"))

    def add(self, turn: dict) -> None:
        self.turns.append(dict(turn))
        self.observed.add(turn)
        if turn.get("action") == "ask":
            self.coverage()

    def coverage(self) -> dict:
        return score_questions(self.turns, self.targets, self.calls.chat("coverage_judge"),
                               use_prior_context=True, cache=self.cache)


def _match_target(fact: dict, targets: list[dict]) -> tuple[dict | None, str]:
    if not fact["scorable"]:
        return None, "reference_not_scorable"
    relevant = [target for target in targets if target["concept_id"] == fact["field"]
                and target["scope"] == fact["scope"]]
    exact = [target for target in relevant if target["period"] == fact["temporal_status"]]
    if len(exact) == 1:
        return exact[0], "applicable"
    if not exact and fact["temporal_status"] == "unspecified" and len(relevant) == 1:
        return relevant[0], "applicable_unique_period"
    if len(exact) > 1 or fact["temporal_status"] == "unspecified" and len(relevant) > 1:
        return None, "ambiguous_target"
    return None, "period_not_registered" if relevant else "outside_frozen_targets"


def fact_turn_rows(record: dict, labels: dict):
    """Join by explicit scope/period and evidence IDs. Repeated facts share one scoring target."""
    evaluation = record["evaluation"]
    coverage = evaluation["coverage"]
    turns = record["dialogue"]["turns"]
    unavailable = {item["turn_id"] for item in record["dialogue"].get("patient_response_errors", [])}
    rated_questions = {item["turn_id"]: item for item in coverage["questions"]}
    patient_ratings = {item["turn_id"]: item for item in evaluation["patient"]["turns"]}
    capture = {row["fact_id"]: row.get("dialogue") or {}
               for row in (record.get("capture") or {}).get("fact_ratings", [])}
    behavior = evaluation["behavior"]
    question_grades = {item["turn_id"]: item["grade"] for item in behavior.get("questions", [])}
    target_by_fact = {fact["id"]: _match_target(fact, record["targets"]) for fact in record["reference_facts"]}
    disclosures = defaultdict(set)
    reached_capture = defaultdict(set)
    covered = defaultdict(set)
    unknown = set()
    doctor, patient = None, None
    structure = {snapshot["turn_id"]: snapshot for snapshot in coverage["snapshots"] if snapshot.get("turn_id")}
    for turn in turns:
        key = turn["turn_id"]
        if turn["role"] == "doctor":
            doctor, patient = turn if turn.get("action") == "ask" else None, None
            if key in structure:
                snapshot = structure[key]
                for target_id, dim in snapshot["covered_components"]:
                    covered[target_id].add(dim)
                unknown = set(map(tuple, snapshot.get("unknown_components", [])))
        else:
            patient = turn
            for item in turn.get("disclosures", []):
                disclosures[item["fact_id"]].add(key)
            for fact_id, rating in capture.items():
                if any(ref["turn_id"] == key for ref in rating.get("evidence", [])):
                    reached_capture[fact_id].add(key)
        doctor_id = doctor["turn_id"] if doctor else None
        patient_id = patient["turn_id"] if patient else None
        for fact in record["reference_facts"]:
            fact_id = fact["id"]
            target, applicability = target_by_fact[fact_id]
            target_id = target["target_id"] if target else None
            weights = {item["id"]: item["weight"] for item in target["components"]} if target else {}
            refs = reached_capture[fact_id]
            asked = covered.get(target_id, set())
            unresolved = {dim for dim in weights if (target_id, dim) in unknown}
            dimension_scores = {key: None if key in unresolved else int(key in asked) for key in weights}
            bounds = [sum(weights[key] for key in dims) / sum(weights.values())
                      for dims in (asked, asked | unresolved)] if weights else None
            grade = bounds[0] if bounds is not None and not unresolved else None
            question = rated_questions.get(doctor_id, {})
            matches = [item for item in (question.get("matches") or question.get("validated_partial_matches") or [])
                       if item["target_id"] == target_id]
            codes = patient_ratings.get(patient_id, {}).get("codes", [])
            if not patient:
                answer_status = "not_observed"
            elif patient_id in unavailable:
                answer_status = "response_unavailable"
            elif patient_id in refs:
                answer_status = f"capture_{capture[fact_id].get('status')}"
            elif patient_id in disclosures[fact_id]:
                answer_status = "disclosure_candidate"
            elif matches and "declined_answer" in codes:
                answer_status = "declined"
            elif matches and "unknown_answer" in codes:
                answer_status = "unknown"
            elif matches and BRANCH_RISK_CODES.intersection(codes):
                answer_status = "possible_disclosure_problem"
            elif matches and "uncertain" in codes:
                answer_status = "unclear"
            else:
                answer_status = "no_validated_fact_link"
            attribute_reviews = {dim: behavior.get("attributes", {}).get(f"{target_id}/{dim}", {}).get("followup")
                                 for dim in weights}
            followups = {}
            for dim, item in attribute_reviews.items():
                if not item:
                    continue
                trigger = item.get("patient_turn_id")
                fulfillment = item.get("fulfillment") or {}
                fulfilling_turn = fulfillment.get("doctor_turn_id")
                if (patient_id and trigger == patient_id) or (doctor_id and fulfilling_turn == doctor_id):
                    followups[dim] = {"grade": item["grade"], "patient_turn_id": trigger,
                                      "fulfillment": fulfillment if doctor_id and fulfilling_turn == doctor_id else None}
            anchor_ids = set(refs) | disclosures[fact_id]
            if matches:
                anchor_ids.add(doctor_id)
            yield {**labels, "turn_id": key, "fact_id": fact_id, "concept_id": fact["field"],
                   "reference_value": fact.get("value"), "reference_scope": fact["scope"],
                   "reference_period": fact["temporal_status"], "target_id": target_id,
                   "required_dimensions": weights, "applicability": applicability,
                   "doctor_question": doctor["text"] if doctor else None, "doctor_turn_id": doctor_id,
                   "patient_answer": patient["text"] if patient and answer_status != "response_unavailable" else None,
                   "patient_turn_id": patient_id, "question_coverage_score": grade,
                   "question_coverage_bounds": bounds, "dimension_scores": dimension_scores,
                   "covered_dimensions": sorted(asked), "missing_dimensions": sorted(weights.keys() - asked - unresolved),
                   "unscored_dimensions": sorted(unresolved), "patient_answer_status": answer_status,
                   "patient_turn_diagnostic_codes": codes, "fact_acquisition_status": capture[fact_id].get("status") if refs
                   else "not_yet_evidenced" if fact_id in capture else "not_scored",
                   "repeat_status": question_grades.get(doctor_id), "follow_up_status": followups,
                   "evidence_turn_ids": sorted(anchor_ids),
                   "scoring_reason": {"question_matches": matches, "question_review_errors":
                                      coverage["attempt_errors_by_turn"].get(doctor_id, [])}}
