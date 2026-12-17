"""Discover observed question routes from evidence in deidentified encounters."""

from __future__ import annotations

import json
from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, replace
from itertools import combinations, pairwise
from typing import Any


ANSWER_ASSERTIONS = ("present", "absent", "uncertain", "unknown", "declined", "not_applicable")
_EXPLICIT = {"present", "absent"}
_SOURCE_ROLE = {
    "clinician_statement": "clinician", "patient_report": "patient", "caregiver_report": "caregiver",
}


@dataclass(frozen=True)
class Event:
    kind: str
    concept_id: str | None
    start: tuple[int, int]
    end: tuple[int, int]
    quotes: tuple[tuple[str, str], ...]
    assertion: str | None


@dataclass(frozen=True)
class Turn:
    question: Event
    answer: str | None
    following: Event | None
    previous_fields: frozenset[str]
    evidence: dict[str, Any]


def _count(diagnostics: Counter[str] | None, key: str, number: int = 1) -> None:
    if diagnostics is not None:
        diagnostics[key] += number


def _anchored_events(
    observations: list[dict[str, Any]], transcripts: dict[str, list[dict[str, Any]]],
    diagnostics: Counter[str] | None = None,
) -> tuple[dict[tuple[str, str], list[Event]], int]:
    index = {}
    encounters = set()
    for demo_id, segments in transcripts.items():
        for position, segment in enumerate(segments):
            text = segment.get("deidentified_text")
            if not isinstance(text, str) or not text.strip():
                continue
            encounter = demo_id, segment.get("encounter_id") or f"{demo_id}_e001"
            index[demo_id, segment["segment_id"]] = (encounter, position, text, segment.get("speaker_role"))
            encounters.add(encounter)

    events: dict[tuple[str, str], set[Event]] = defaultdict(set)
    for item in observations:
        kind, concept, assertion = (item.get(key) for key in ("kind", "concept_id", "assertion_status"))
        _count(diagnostics, "input_observations")
        if kind not in ("question", "answer"):
            _count(diagnostics, "excluded_non_question_answer")
            continue
        _count(diagnostics, f"input_{kind}")
        if kind == "answer" and assertion not in ANSWER_ASSERTIONS:
            _count(diagnostics, "candidate_answer_invalid_assertion")
        if item.get("directness") == "inferred":
            _count(diagnostics, "excluded_inferred")
            continue
        if kind == "answer" and not isinstance(concept, str):
            _count(diagnostics, "excluded_answer_unmapped")
            continue
        if kind == "answer" and assertion not in ANSWER_ASSERTIONS:
            _count(diagnostics, "excluded_answer_invalid_assertion")
            continue
        roles = {"clinician"} if kind == "question" else {"patient", "caregiver"}
        source = _SOURCE_ROLE.get(str(item.get("source_type")))
        if source and source not in roles:
            _count(diagnostics, "excluded_source_role")
            continue
        refs = item.get("evidence")
        if not isinstance(refs, list) or not refs:
            _count(diagnostics, "excluded_no_evidence")
            continue
        anchors = []
        rejection = None
        for ref in refs:
            if not isinstance(ref, dict):
                rejection = "excluded_malformed_reference"
                break
            demo_id, segment_id, quote = (ref.get(key) for key in ("demo_id", "segment_id", "quote"))
            if not all(isinstance(value, str) and value.strip() for value in (demo_id, segment_id, quote)):
                rejection = "excluded_malformed_reference"
                break
            segment = index.get((demo_id, segment_id))
            if not segment:
                rejection = "excluded_segment_unavailable"
                break
            encounter, position, text, role = segment
            offset = text.find(quote)
            # An ambiguous occurrence cannot establish chronological order within a segment.
            if offset < 0:
                rejection = "excluded_quote_not_found"
                break
            if text.find(quote, offset + 1) >= 0:
                rejection = "excluded_quote_ambiguous"
                break
            if role not in roles and (role not in (None, "", "unknown") or source not in roles):
                rejection = "excluded_speaker_role"
                break
            if source and role in roles and source != role:
                _count(diagnostics, "candidate_source_speaker_mismatch_references")
            anchors.append((encounter, (position, offset), (position, offset + len(quote)), (segment_id, quote[:220])))
        if rejection:
            _count(diagnostics, rejection)
            continue
        anchored_encounters = {anchor[0] for anchor in anchors}
        if len(anchored_encounters) != 1:
            _count(diagnostics, "excluded_encounter_mismatch")
            continue
        encounter = anchored_encounters.pop()
        if item.get("demo_id", encounter[0]) != encounter[0] or item.get("encounter_id", encounter[1]) != encounter[1]:
            _count(diagnostics, "excluded_encounter_mismatch")
            continue
        ordered = sorted(anchors, key=lambda anchor: anchor[1])
        event = Event(
            kind, concept if isinstance(concept, str) else None, ordered[0][1],
            max(anchor[2] for anchor in ordered), tuple(dict.fromkeys(anchor[3] for anchor in ordered)),
            assertion if kind == "answer" else None,
        )
        bucket = events[encounter]
        if diagnostics is not None:
            diagnostics["deduplicated_events" if event in bucket else f"anchored_{kind}_events"] += 1
        bucket.add(event)
    return {encounter: sorted(items, key=lambda event: (
        event.start, event.end, event.concept_id or "", event.assertion or "", event.quotes,
    )) for encounter, items in events.items()}, len(encounters)


def _questions(events: list[Event], diagnostics: Counter[str] | None = None) -> list[Event]:
    questions: list[Event] = []
    for event in events:
        if event.kind != "question":
            continue
        if questions and event.start < questions[-1].end:
            prior = questions[-1]
            _count(diagnostics, "overlapping_questions_merged")
            if prior.concept_id is not None and event.concept_id is not None and prior.concept_id != event.concept_id:
                _count(diagnostics, "multi_concept_boundaries_unresolved")
            # Several labels over the same speech become an unresolved boundary.
            questions[-1] = replace(
                prior, end=max(prior.end, event.end),
                concept_id=prior.concept_id if prior.concept_id == event.concept_id else None,
                quotes=tuple(dict.fromkeys((*prior.quotes, *event.quotes))),
            )
        else:
            questions.append(event)
    return questions


def _turns(
    questions: list[Event], events: list[Event], encounter: tuple[str, str],
    diagnostics: Counter[str] | None = None,
) -> list[Turn]:
    answers = sorted((event for event in events if event.kind == "answer"), key=lambda event: event.end)
    ends = [answer.end for answer in answers]
    previous: dict[str, set[str]] = defaultdict(set)
    consumed = 0
    turns = []
    matched_answers: set[Event] = set()
    first_related: dict[str, Event] = {}
    if diagnostics is not None:
        for question in questions:
            if question.concept_id is not None:
                first_related.setdefault(question.concept_id, question)
        answers_with_concept = {answer.concept_id for answer in answers}
    for index, question in enumerate(questions):
        while consumed < len(answers) and answers[consumed].end <= question.start:
            previous_answer = answers[consumed]
            if previous_answer.concept_id and previous_answer.assertion in _EXPLICIT:
                previous[previous_answer.concept_id].add(previous_answer.assertion)
            consumed += 1
        if question.concept_id is None:
            continue
        following = questions[index + 1] if index + 1 < len(questions) else None
        stop = bisect_right(ends, following.start) if following else len(answers)
        matches = [answer for answer in answers[consumed:stop]
                   if answer.concept_id == question.concept_id and answer.start >= question.end]
        if diagnostics is not None:
            matched_answers.update(matches)
            if not matches and question.concept_id in answers_with_concept:
                diagnostics["questions_only_out_of_window_answers"] += 1
        statuses = {answer.assertion for answer in matches}
        status = next(iter(statuses)) if len(statuses) == 1 else "conflicting" if statuses else None
        evidence = {
            "demo_id": encounter[0], "encounter_id": encounter[1],
            "segments": [
                {"segment_id": segment_id, "quote": quote, "speaker_role": role}
                for role, quotes in (
                    ("clinician", question.quotes[:1]),
                    ("patient_or_caregiver", tuple(dict.fromkeys(ref for answer in matches for ref in answer.quotes))[:2]),
                    ("clinician", following.quotes[:1] if following else ()),
                )
                for segment_id, quote in quotes
            ],
        }
        fields = frozenset(concept for concept, states in previous.items() if len(states) == 1)
        turns.append(Turn(question, status, following if following and following.concept_id else None, fields, evidence))
    if diagnostics is not None:
        for answer in answers:
            if answer in matched_answers:
                diagnostics["linked_answer_events"] += 1
                continue
            related = first_related.get(answer.concept_id)
            if related:
                diagnostics["unlinked_answers_with_related_question"] += 1
            if related is None or answer.end <= related.start:
                diagnostics["possible_spontaneous_answers"] += 1
        diagnostics["conflicting_paired_questions"] += sum(turn.answer == "conflicting" for turn in turns)
    return turns


def _distribution(
    group: list[Turn], *, vocabulary: set[str] | None = None, evidence: bool = False,
) -> dict[str, Any]:
    destinations = Counter(turn.following.concept_id for turn in group if turn.following)
    observed = sum(destinations.values())
    # Use the same destination vocabulary across answer groups for the question.
    vocabulary = vocabulary if vocabulary is not None else set(destinations)
    denominator = observed + 0.5 * len(vocabulary)
    examples = {}
    if evidence:
        for turn in group:
            if turn.following:
                examples.setdefault(turn.following.concept_id, turn.evidence)
    return {
        "encounters": len(group), "observed_next": observed,
        "next_questions": [
            {"concept_id": concept, "encounters": destinations[concept],
             "probability": round((destinations[concept] + 0.5) / denominator, 4),
             **({"example": examples[concept]} if concept in examples else {})}
            for concept in sorted(vocabulary, key=lambda target: (-destinations[target], target))
            if observed
        ],
    }


def _history_contrasts(concept: str, status: str, group: list[Turn]) -> list[dict[str, Any]]:
    contrasts = []
    vocabulary = {turn.following.concept_id for turn in group if turn.following}
    for field in sorted(set().union(*(turn.previous_fields for turn in group)) - {concept}):
        parts = {
            known: _distribution([turn for turn in group if (field in turn.previous_fields) == known], vocabulary=vocabulary)
            for known in (True, False)
        }
        known, other = parts[True], parts[False]
        left, right = known["next_questions"], other["next_questions"]
        if any(not values or (len(values) > 1 and values[0]["encounters"] == values[1]["encounters"])
               for values in (left, right)):
            continue
        if left[0]["concept_id"] != right[0]["concept_id"]:
            contrasts.append({"concept_id": concept, "answer": status, "earlier_concept_id": field,
                              "earlier_explicit": known, "earlier_unconfirmed": other})
    return contrasts


def _next_question_replay(question_groups: dict[str, list[Turn]]) -> dict[str, int]:
    """Compare next-question prediction on turns from held-out recordings."""
    report = {"evaluated": 0, "question_hits": 0, "answer_hits": 0}
    for group in question_groups.values():
        totals: dict[str | None, Counter] = defaultdict(Counter)
        per_recording: dict[tuple[str, str | None], Counter] = defaultdict(Counter)
        examples = [turn for turn in group if turn.following]
        for turn in examples:
            for state in dict.fromkeys((None, turn.answer)):
                target = turn.following.concept_id
                totals[state][target] += 1
                per_recording[turn.evidence["demo_id"], state][target] += 1
        for turn in examples:
            demo_id = turn.evidence["demo_id"]
            question_only = totals[None] - per_recording[demo_id, None]
            if not question_only:
                continue
            by_answer = totals[turn.answer] - per_recording[demo_id, turn.answer]
            actual = turn.following.concept_id
            answer_counts = by_answer or question_only
            report["evaluated"] += 1
            report["question_hits"] += min(question_only, key=lambda key: (-question_only[key], key)) == actual
            report["answer_hits"] += min(answer_counts, key=lambda key: (-answer_counts[key], key)) == actual
    return report


def discover_dialogue_flow(
    observations: list[dict[str, Any]], transcripts: dict[str, list[dict[str, Any]]],
    *, diagnostics: Counter[str] | None = None,
) -> dict[str, Any]:
    """Compare observed routes and optionally count losses without changing the result."""
    events_by_encounter, encounter_count = _anchored_events(observations, transcripts, diagnostics)
    question_groups: dict[str, list[Turn]] = defaultdict(list)
    answer_groups: dict[tuple[str, str], list[Turn]] = defaultdict(list)
    edge_counts: Counter[tuple[str, str]] = Counter()
    path_counts: Counter[tuple[str, ...]] = Counter()
    precedence: Counter[tuple[str, str]] = Counter()
    traced_encounters = answered = question_count = unmapped = 0
    for encounter, events in sorted(events_by_encounter.items()):
        questions = _questions(events, diagnostics)
        turns = _turns(questions, events, encounter, diagnostics)
        question_count += len(turns)
        unmapped += len(questions) - len(turns)
        if not turns:
            continue
        traced_encounters += 1
        answered += sum(turn.answer is not None for turn in turns)
        # One decision opportunity per standard question and encounter. Repeated
        # questions still appear in observed trajectories and can update history.
        first_turns = {}
        for turn in turns:
            first_turns.setdefault(turn.question.concept_id, turn)
        for concept, turn in first_turns.items():
            question_groups[concept].append(turn)
            if turn.answer is not None:
                answer_groups[concept, turn.answer].append(turn)
        precedence.update(combinations(first_turns, 2))

        chunks: set[tuple[str, ...]] = set()
        path: list[str] = []
        for question in questions:
            if question.concept_id is None:
                if len(path) > 1:
                    chunks.add(tuple(path))
                path = []
            else:
                path.append(question.concept_id)
        if len(path) > 1:
            chunks.add(tuple(path))
        path_counts.update(chunks)
        edge_counts.update({edge for chunk in chunks for edge in pairwise(chunk)})

    paths = [{"concept_ids": list(path), "encounters": count,
              "weakest_edge_encounters": min(edge_counts[edge] for edge in pairwise(path))}
             for path, count in path_counts.items()]
    paths.sort(key=lambda path: (-path["weakest_edge_encounters"], -path["encounters"], path["concept_ids"]))
    orders = [
        {"before": left, "after": right, "encounters": count, "cooccurrences": count + precedence[right, left]}
        for (left, right), count in precedence.items() if count >= 4 * precedence[right, left]
    ]
    orders.sort(key=lambda row: (-row["encounters"], row["before"], row["after"]))
    vocabularies = {concept: {turn.following.concept_id for turn in group if turn.following}
                    for concept, group in question_groups.items()}
    answer_routes = [{"concept_id": concept, "answer": status,
                      **_distribution(group, vocabulary=vocabularies[concept], evidence=True)}
                     for (concept, status), group in sorted(answer_groups.items())]
    contrasts = [row for (concept, status), group in sorted(answer_groups.items())
                 for row in _history_contrasts(concept, status, group)]
    contrasts.sort(key=lambda row: -min(row["earlier_explicit"]["observed_next"], row["earlier_unconfirmed"]["observed_next"]))
    return {
        "recording_count": len(transcripts), "encounter_count": encounter_count,
        "traced_recording_count": len({turn.evidence["demo_id"] for group in question_groups.values() for turn in group}),
        "traced_encounter_count": traced_encounters, "question_count": question_count,
        "paired_answer_count": answered, "unmapped_question_count": unmapped,
        "question_transitions": [{"concept_id": concept, **_distribution(group)}
                                 for concept, group in sorted(question_groups.items())],
        "answer_transitions": answer_routes, "precedence": orders,
        # Rank whole observed paths by their least-supported edges. An observed
        # path can end at a recording boundary, so it carries no stop rule.
        "paths": paths, "history_contrasts": contrasts,
        "next_question_replay": _next_question_replay(question_groups),
    }


def dialogue_flow_prompt(
    flow: dict[str, Any], *, budget: int, included_fields: set[str] | None = None,
) -> dict[str, Any]:
    """Fit counts and observed paths into the model prompt without copying excerpts."""
    if not flow.get("traced_encounter_count"):
        return {}
    context = {key: flow[key] for key in ("traced_encounter_count", "question_count", "paired_answer_count")}
    remaining = budget - len(json.dumps(context, ensure_ascii=False))
    if remaining <= 0:
        return {}
    groups = {
        "paths": flow["paths"][:4],
        "question_transitions": sorted(flow["question_transitions"], key=lambda row: -row["observed_next"]),
        "answer_transitions": sorted(flow["answer_transitions"], key=lambda row: -row["observed_next"]),
        "history_contrasts": flow["history_contrasts"],
        "precedence": flow["precedence"],
    }
    for section, rows in groups.items():
        # Let all kinds of evidence reach the prompt, including lower-frequency
        # directions that would be eclipsed by the main path statistics.
        allowance = min(remaining, budget // len(groups)) - len(section) - 8
        selected = []
        for entry in rows:
            origin = entry.get("concept_id", entry.get("before"))
            if included_fields is not None and origin and origin not in included_fields:
                continue
            row = dict(entry)
            for field in ("earlier_explicit", "earlier_unconfirmed"):
                if field in row:
                    row[field] = _compact_distribution(row[field], limit=2)
            if "next_questions" in entry:
                row = _compact_distribution(row, limit=4)
            size = len(json.dumps(row, ensure_ascii=False)) + 2
            if size <= allowance:
                selected.append(row)
                allowance -= size
                remaining -= size
        if selected:
            context[section] = selected
            remaining -= len(section) + 8
    return context


def _compact_distribution(row: dict[str, Any], *, limit: int) -> dict[str, Any]:
    destinations = [item for item in row["next_questions"] if item["encounters"]]
    visible = destinations[:limit]
    return {
        **row, "next_questions": [{key: value for key, value in item.items() if key != "example"} for item in visible],
        **({"other_observed_next": sum(item["encounters"] for item in destinations[limit:])} if len(destinations) > limit else {}),
    }
