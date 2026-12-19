"""Literal, role and privacy checks for the standalone observation audit."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

from scripts.interviews.offline_sop_pipeline import (
    DIRECT_PATTERNS, PipelineError, digest_file, read_jsonl, validate_evidence,
)
from src.perception.segmentation.interview_encounters import group_encounters


ROLES = {"patient", "caregiver", "clinician", "other", "unknown"}
SOURCE_ROLES = {
    "patient_report": "patient", "caregiver_report": "caregiver",
    "clinician_observation": "clinician", "clinician_statement": "clinician",
}
ASSERTIONS = {"present", "absent", "uncertain", "unknown", "declined", "not_applicable"}
TEMPORAL = {"past", "current", "planned"}
KINDS = {"question", "answer", "clinician_observation", "plan", "decision", "handoff", "missing_information"}
SUSPECT = {
    "identity_or_contact_cue": re.compile(r"姓名|身份证|手机号|电话号码|联系方式|家庭住址|详细地址|出生日期|病历号|住院号|门牌"),
    "paging_or_staff_name_cue": re.compile(r"请.{0,12}(?:到|前往|进入).{0,8}(?:诊室|窗口)|候诊叫号|[\u4e00-\u9fff]{1,4}(?:医生|主任|护士)(?:您好|好|说|在|吗|吧)"),
}
MASK = re.compile(r"\[(?:PERSON|PHONE|EMAIL|ADDRESS|DATE_OF_BIRTH|ID|CHINA_ID|OTHER)\]")
SHORT_REPLY = re.compile(r"^[\s，。！.?？、]*(?:没有|没|无|是|对|不是|有|不清楚|不知道|说不准|不记得)(?:[的啊呀呢吧])?[\s，。！.?？、]*$")
QUESTION_LOOKBACK_SEGMENTS = 8


def pick(value: object, allowed: set[str]) -> str | None:
    return value if isinstance(value, str) and value in allowed else None


def privacy_flags(value: object) -> set[str]:
    if not isinstance(value, str):
        return set()
    text = MASK.sub("", value)
    flags = {code for code, pattern in SUSPECT.items() if pattern.search(text)}
    flags.update(f"identifier_{kind.lower()}" for kind, pattern in DIRECT_PATTERNS if pattern.search(text))
    return flags


def annotation_privacy_flags(value: object) -> set[str]:
    if isinstance(value, dict):
        # Project-generated identifiers are validated separately before export.
        return set().union(*(annotation_privacy_flags(item) for key, item in value.items()
                             if key not in {"observation_id", "demo_id", "segment_id", "encounter_id"}))
    if isinstance(value, list):
        return set().union(*(annotation_privacy_flags(item) for item in value))
    return privacy_flags(value)


def encounter_id(value: object, demo: str) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(rf"{demo}_e\d{{3}}", value) else None


def segment_id(value: object, demo: str) -> str | None:
    return value if isinstance(value, str) and re.fullmatch(rf"{demo}_s\d{{4,}}", value) else None


@dataclass(frozen=True)
class Transcript:
    by_id: dict[str, dict]
    encounters: dict[str, str]
    sha256: str | None
    risks: list[dict]
    issue: str | None


def read_transcript(path: Path, demo: str, approved: bool) -> Transcript:
    if not approved:
        return Transcript({}, {}, None, [], "source_approval_missing")
    if not path.is_file():
        return Transcript({}, {}, None, [], "transcript_missing")
    try:
        revision = digest_file(path)
        segments = read_jsonl(path)
        groups = group_encounters(demo, segments, stored=True)
        known = {}
        encounters = {}
        risks = []
        if not groups or not any(str(row.get("deidentified_text") or "").strip() for row in segments):
            raise ValueError("empty transcript")
        for encounter, group in groups:
            encounters[encounter] = "declared" if "encounter_id" in group[0] else "legacy_projection"
            for index, row in enumerate(group):
                key = row.get("segment_id")
                if not isinstance(key, str) or not key or key in known or not isinstance(row.get("deidentified_text"), str):
                    raise ValueError("invalid transcript segment")
                flags = sorted(privacy_flags(row["deidentified_text"]))
                known[key] = {"row": row, "encounter": encounter, "index": index, "risk_flags": flags}
                if flags:
                    risks.append({"encounter_id": encounter, "segment_id": segment_id(key, demo),
                                  "segment_position_in_encounter": index + 1, "flags": flags})
        if digest_file(path) != revision:
            return Transcript({}, {}, None, [], "transcript_changed_during_read")
    except (OSError, ValueError, PipelineError):
        return Transcript({}, {}, None, [], "transcript_invalid")
    return Transcript(known, encounters, revision, risks, None)


def audit_evidence(item: dict, demo: str, declared: str | None, transcript: Transcript) -> tuple[list[dict], set[str], set[str]]:
    flags: set[str] = set()
    risks = annotation_privacy_flags(item)
    refs = item.get("evidence")
    if not isinstance(refs, list) or not refs:
        return [], {"evidence_missing" if refs is None or refs == [] else "evidence_malformed"}, risks
    locations = []
    kind = pick(item.get("kind"), KINDS)
    expected = {"question": {"clinician"}, "answer": {"patient", "caregiver"},
                "clinician_observation": {"clinician"}}.get(kind)
    source_type = pick(item.get("source_type"), set(SOURCE_ROLES))
    source_role = SOURCE_ROLES.get(source_type)
    for position, ref in enumerate(refs, 1):
        if not isinstance(ref, dict):
            flags.add("evidence_malformed")
            continue
        quote = ref.get("quote")
        key = ref.get("segment_id")
        meta = transcript.by_id.get(key) if isinstance(key, str) else None
        role = pick(meta["row"].get("speaker_role"), ROLES) if meta else None
        actual = meta["encounter"] if meta else None
        if meta:
            risks.update(meta["risk_flags"])
        if (not isinstance(key, str) or not key.strip() or not isinstance(quote, str) or not quote.strip()
                or not isinstance(ref.get("demo_id"), str) or not ref["demo_id"].strip()):
            result = "evidence_malformed"
        elif ref["demo_id"] != demo:
            result = "evidence_recording_mismatch"
        elif meta is None:
            result = "evidence_transcript_unavailable" if transcript.issue else "evidence_segment_missing"
        elif declared and actual != declared:
            result = "evidence_encounter_mismatch"
        else:
            source = meta["row"]["deidentified_text"]
            if not validate_evidence([ref], {(demo, key): source}):
                result = "evidence_quote_not_found"
            elif source.find(quote, source.find(quote) + 1) >= 0:
                result = "evidence_quote_ambiguous"
            else:
                result = "literal_match"
        if result != "literal_match":
            flags.add(result)
        if role in {None, "unknown"}:
            flags.add("speaker_role_missing")
        elif (expected and role not in expected) or (source_role and role != source_role):
            flags.add("source_speaker_role_mismatch")
        locations.append({"reference_index": position, "segment_id": segment_id(key, demo),
                          "segment_position_in_encounter": meta["index"] + 1 if meta else None,
                          "encounter_id": actual, "speaker_role": role, "literal_status": result,
                          "short_reply": bool(isinstance(quote, str) and SHORT_REPLY.fullmatch(quote))})
    linked_encounters = {value["encounter_id"] for value in locations if value["literal_status"] == "literal_match"}
    if len(linked_encounters) > 1:
        flags.add("evidence_multiple_encounters")
    return locations, flags, risks
