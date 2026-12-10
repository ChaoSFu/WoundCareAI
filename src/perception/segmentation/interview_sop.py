"""SOP modules, sources and archived drafts for the interview workbench."""

from __future__ import annotations

import hashlib
import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

from .interview_observations import accepted_observations, get_observations, observation_eligible_for_sop


SOP_CANDIDATE = Path("sop_candidates/sop_candidate_v0.1.json")
SOP_REVIEW = Path("review/sop_review.csv")
SOP_REVISIONS = Path("review/sop_revisions")
SOP_PREVIEW = Path("review/sop_preview.json")
REDACTION_REVISIONS = Path("review/redaction_revisions")
_OBSERVATION_FIELDS = (
    "observation_id", "demo_id", "kind", "concept_id", "observation", "question_intent",
    "answer_type", "directness", "source_type", "assertion_status", "effective_time", "value",
    "unit", "evidence",
)
SOP_OBSERVATION_CHAR_BUDGET = 48_000
SOP_MODULES = (
    ("visit_purpose", "就诊目的", ("visit.purpose",)),
    ("wound_basics", "伤口基本信息", ("wound.location", "wound.onset", "wound.cause")),
    ("wound_status", "伤口现状与变化", ("wound.change", "wound.pain", "wound.exudate", "wound.odor")),
    ("patient_history", "患者病史、过敏与用药", (
        "history.diabetes", "history.hypertension", "history.allergies", "medication.current",
    )),
    ("wound_care", "伤口处理与后续照护", ("care.current_treatment", "care.dressing_change", "care.support")),
    ("unassigned", "待归类", ()),
    ("review_close", "患者期望与结束核对", ("patient.goal",)),
)
_SOP_FIELD_ORDER = {
    concept_id: (module_index, field_index)
    for module_index, (_, _, concepts) in enumerate(SOP_MODULES)
    for field_index, concept_id in enumerate(concepts)
}
_UNASSIGNED_ORDER = (next(i for i, (key, _, _) in enumerate(SOP_MODULES) if key == "unassigned"), 0)
_SOURCE_ROLES = {
    "patient_report": "patient", "caregiver_report": "caregiver",
    "clinician_statement": "clinician", "clinician_observation": "clinician",
}
_REPORTERS = {"patient", "caregiver"}
_SELF_REPORTED_FIELDS = {"visit.purpose", "patient.goal", "care.support", "wound.cause", "wound.pain"}
_EVIDENCE_KINDS = {"question", "answer", "clinician_observation", "plan", "unknown"}


def sop_node_order_key(node: dict[str, Any]) -> tuple[int, int]:
    """Sort by the collection fields, keeping ambiguous nodes together for review."""
    concepts = node.get("concept_ids")
    if not isinstance(concepts, list) or not concepts or any(not isinstance(field, str) for field in concepts):
        return _UNASSIGNED_ORDER
    positions = [_SOP_FIELD_ORDER.get(field, _UNASSIGNED_ORDER) for field in concepts]
    first = min(positions)
    return first if all(index == first[0] for index, _ in positions) else _UNASSIGNED_ORDER


def sop_node_modules(nodes: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Return a grouped view that preserves the node IDs and the stored draft."""
    groups: dict[int, list[str | None]] = {}
    for node in sorted(nodes, key=sop_node_order_key):
        module_index, _ = sop_node_order_key(node)
        groups.setdefault(module_index, []).append(node.get("question_id"))
    return [
        {"module_id": module_id, "label": label, "question_ids": groups[index]}
        for index, (module_id, label, _) in enumerate(SOP_MODULES) if index in groups
    ]


def sop_preview_payload(value: object, concepts: list[dict[str, Any]]) -> dict[str, Any]:
    """Validate a read-only imported flow and attach the catalog's display labels."""
    if not isinstance(value, dict) or not isinstance(value.get("draft"), dict):
        raise ValueError("SOP 预览文件格式无效。")
    draft = value["draft"]
    steps = draft.get("steps")
    closing = draft.get("closing")
    if (draft.get("schema") != "sop-comparison/v1" or not isinstance(steps, list) or not steps
            or not isinstance(closing, dict)):
        raise ValueError("SOP 预览须含有采集步骤和结束核对。")
    text_fields = [value.get("model"), value.get("source_sop_version"), draft.get("title"),
                   *(closing.get(key) for key in ("summary_prompt", "complete", "unresolved"))]
    if any(not isinstance(item, str) or not item.strip() for item in text_fields):
        raise ValueError("SOP 预览缺少来源版本、标题或结束核对内容。")
    modules = {key: label for key, label, _ in SOP_MODULES}
    fields = {item["concept_id"]: item["label"] for item in concepts}
    allowed_tests = (
        "present", "absent", "uncertain", "unknown", "declined", "conflicting", "not_applicable",
        "missing", "known", "needs_clarification", "detail_missing",
    )
    for position, step in enumerate(steps, 1):
        if not isinstance(step, dict):
            raise ValueError(f"SOP 预览第 {position} 步格式无效。")
        prompts = step.get("prompts")
        conditions = step.get("when")
        if (step.get("module") not in tuple(modules) or step.get("kind") not in ("collect", "detail", "clarify")
                or not isinstance(prompts, dict) or not prompts or not isinstance(conditions, list)
                or type(step.get("reuse_confirmed")) is not bool):
            raise ValueError(f"SOP 预览第 {position} 步的模块、问法或条件格式无效。")
        if any(field not in fields or not isinstance(prompt, str) or not prompt.strip()
               for field, prompt in prompts.items()):
            raise ValueError(f"SOP 预览第 {position} 步的采集字段或问法无效。")
        if any(not isinstance(condition, dict) or not isinstance(condition.get("field"), str)
               or condition["field"] not in fields or condition.get("test") not in allowed_tests
               for condition in conditions):
            raise ValueError(f"SOP 预览第 {position} 步的触发条件无效。")
    return {"model": value["model"], "source_sop_version": value["source_sop_version"], "draft": draft,
            "module_labels": modules, "concept_labels": fields}


def sop_input_observations(state: dict[str, Any], *, include_pending: bool = False) -> list[dict[str, Any]]:
    """Keep source content separate from mutable review metadata."""
    observations = []
    for item in state["items"]:
        if not observation_eligible_for_sop(item, include_pending=include_pending):
            continue
        observation = {
            **{field: item.get(field) for field in _OBSERVATION_FIELDS},
            **({"encounter_id": item["encounter_id"]} if item.get("encounter_id") else {}),
            **({"temporal_status": item["temporal_status"]}
               if item.get("temporal_status") in ("past", "current", "planned") else {}),
        }
        if not item["concept_registered"]:
            suggested = observation["concept_id"]
            observation["concept_id"] = None
            if isinstance(suggested, str) and suggested:
                observation["suggested_concept_id"] = suggested
        observations.append(observation)
    return sorted(observations, key=lambda item: (item["concept_id"] is None, item["observation_id"]))


def sop_build_inputs(
    project_root: Path, batch_id: str, *, include_pending: bool = False,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    if include_pending:
        state = get_observations(project_root, batch_id)
        if not state["ready_for_candidate_sop"]:
            raise ValueError("请先完成结构化观察抽取，并保留至少一条有可核验脱敏证据的候选观察。")
    else:
        state = accepted_observations(project_root, batch_id)
    return state, sop_input_observations(state, include_pending=include_pending)


def observation_encounter(item: dict[str, Any]) -> str:
    return item.get("encounter_id") or f'{item["demo_id"]}_e001'


def qualify_sop_evidence(
    observations: list[dict[str, Any]], transcripts: dict[str, list[dict[str, Any]]],
) -> list[dict[str, Any]]:
    """Keep evidence whose recorded speech act, speaker and time fit its collection field."""
    roles = {(demo, segment["segment_id"]): segment.get("speaker_role")
             for demo, segments in transcripts.items() for segment in segments}
    qualified = []
    for item in observations:
        kind = str(item.get("kind") or "unknown")
        if kind not in _EVIDENCE_KINDS:
            continue
        concept = item["concept_id"]
        time_status = item.get("temporal_status")
        if kind == "plan" or (kind != "question" and time_status == "planned"):
            if concept != "care.dressing_change" or time_status != "planned":
                continue
            kind = "plan"
        report_only = concept in _SELF_REPORTED_FIELDS or str(concept or "").startswith("history.")
        if kind == "clinician_observation" and report_only:
            continue
        expected_roles = {
            "question": {"clinician"}, "answer": _REPORTERS,
            "clinician_observation": {"clinician"},
        }.get(kind, _REPORTERS if report_only else set(_SOURCE_ROLES.values()))
        observed_role = _SOURCE_ROLES.get(str(item.get("source_type")))
        refs = []
        for ref in item["evidence"]:
            transcript_role = roles.get((ref["demo_id"], ref["segment_id"]))
            if transcript_role not in _SOURCE_ROLES.values():
                transcript_role = None
            if transcript_role and observed_role and transcript_role != observed_role:
                continue
            role = transcript_role or observed_role
            if role and role not in expected_roles:
                continue
            review = kind == "unknown" or not transcript_role or item.get("directness") == "inferred"
            refs.append({
                **ref, "evidence_kind": kind, "speaker_role": role or "unknown",
                "temporal_status": time_status if time_status in ("past", "current", "planned") else "unknown",
                "support_status": "needs_review" if review else "typed",
            })
        if refs:
            qualified.append({**item, "kind": kind, "evidence": refs})
    return qualified


def select_sop_observations(
    accepted: list[dict[str, Any]], *, char_budget: int = SOP_OBSERVATION_CHAR_BUDGET,
) -> list[dict[str, Any]]:
    """Round-robin by concept and prefer recordings underrepresented across all concepts."""
    groups: dict[str | None, list[tuple[int, dict[str, Any]]]] = {}
    for item in accepted:
        concept = item["concept_id"] or item.get("suggested_concept_id")
        groups.setdefault(concept, []).append((len(json.dumps(item, ensure_ascii=False)) + 2, item))
    selected = []
    remaining = char_budget - 2
    recordings: Counter[str] = Counter()
    encounters: Counter[tuple[str | None, str]] = Counter()
    while groups and remaining > 0:
        for concept, items in list(groups.items()):
            fitting = [index for index, (size, _) in enumerate(items) if size <= remaining]
            if not fitting:
                del groups[concept]
                continue
            def rank(index: int) -> tuple[int, bool, int, int]:
                item = items[index][1]
                typed = any(ref.get("support_status") == "typed" for ref in item.get("evidence", []))
                return (
                    encounters[concept, observation_encounter(item)], not typed,
                    recordings[item["demo_id"]], index,
                )

            size, item = items.pop(min(fitting, key=rank))
            selected.append(item)
            remaining -= size
            recordings[item["demo_id"]] += 1
            encounters[concept, observation_encounter(item)] += 1
    return selected


def sop_input_revision(accepted: list[dict[str, Any]]) -> str:
    payload = json.dumps(accepted, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(payload.encode()).hexdigest()


def _read_json(path: Path) -> dict[str, Any]:
    result = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(result, dict):
        raise ValueError("SOP 文件内容无效。")
    return result


def _legacy_refs(nodes: list[dict[str, Any]]) -> list[dict[str, str]]:
    refs = []
    for node in nodes:
        for ref in node.get("evidence") or []:
            if isinstance(ref, dict) and all(isinstance(ref.get(key), str) and ref[key].strip()
                                              for key in ("demo_id", "segment_id", "quote")):
                refs.append(ref)
    return refs


def _find_legacy_source_change(
    project_root: Path, batch_id: str, root: Path, candidate: dict[str, Any], demo_ids: set[str],
) -> str:
    nodes = [node for node in candidate.get("nodes", []) if isinstance(node, dict)]
    refs = _legacy_refs(nodes)
    cited_ids = {observation_id for node in nodes for observation_id in node.get("source_observation_ids", [])
                 if isinstance(observation_id, str)}
    text_by_demo: dict[str, dict[str, str]] = {}
    for ref in refs:
        demo = ref["demo_id"]
        if demo not in demo_ids:
            return "旧草案引用的样本已不在批次中。"
        if demo not in text_by_demo:
            path = root / "redaction" / f"{demo}.jsonl"
            try:
                segments = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
                text_by_demo[demo] = {segment["segment_id"]: segment.get("deidentified_text", "") for segment in segments}
            except (OSError, ValueError, KeyError, TypeError):
                return "旧草案引用的脱敏材料已无法核对。"
        if ref["quote"] not in text_by_demo[demo].get(ref["segment_id"], ""):
            return "旧草案的引用与当前脱敏材料不一致。"

    if not (refs or cited_ids) or not (root / "review" / "observation_reviews.json").is_file():
        return ""

    def timestamp(value: Any) -> float | None:
        try:
            return datetime.fromisoformat(value).timestamp()
        except (TypeError, ValueError):
            return None

    generated = timestamp(candidate.get("generated_at"))
    state = get_observations(project_root, batch_id)
    items_by_id = {item["observation_id"]: item for item in state["items"]}
    matching_ids = cited_ids | {
        item["observation_id"] for item in state["items"] if any(
            existing.get("demo_id") == ref["demo_id"] and existing.get("segment_id") == ref["segment_id"]
            and isinstance(existing.get("quote"), str)
            and (existing["quote"] in ref["quote"] or ref["quote"] in existing["quote"])
            for existing in (item.get("evidence") or []) if isinstance(existing, dict) for ref in refs
        )
    }
    for event in state.get("history", []):
        observation_id = event.get("observation_id")
        decision = event.get("decision")
        if observation_id not in matching_ids or decision not in {"edit", "reject"}:
            continue
        reviewed = timestamp(event.get("reviewed_at"))
        if generated is not None and reviewed is not None and reviewed < generated:
            continue
        previous = event.get("previous") or {}
        if decision == "reject" and previous.get("decision") == "reject":
            continue
        if decision == "edit":
            original = items_by_id.get(observation_id, {}).get("original_observation", {})
            earlier = previous.get("edited", original)
            updated = (event.get("updated") or {}).get("edited", {})
            if previous.get("decision") != "reject" and earlier == updated:
                continue
        return "旧草案引用的观察已被修订或排除。"
    return ""


def sop_source_state(
    project_root: Path, batch_id: str, root: Path, candidate: dict[str, Any], rows: list[dict[str, str]],
) -> dict[str, str]:
    if not rows or any(row.get("redaction_status") != "approved" for row in rows):
        return {"status": "stale", "reason": "批次仍有脱敏稿待确认。"}
    source_demo_ids = candidate.get("source_demo_ids")
    if isinstance(source_demo_ids, list) and all(isinstance(demo_id, str) for demo_id in source_demo_ids):
        if set(source_demo_ids) != {row["demo_id"] for row in rows}:
            return {"status": "stale", "reason": "批次样本已变化，请完成新增样本的观察抽取后重建草案。"}

    from .interview_knowledge import knowledge_rebuild_reason

    knowledge_reason = knowledge_rebuild_reason(project_root, candidate)
    if knowledge_reason:
        return {"status": "stale", "reason": knowledge_reason}

    fields = ("observation_review_revision", "observation_source_revision", "concept_catalog_revision")
    if not any(key in candidate for key in (*fields, "accepted_input_revision", "candidate_input_revision")):
        try:
            reason = _find_legacy_source_change(project_root, batch_id, root, candidate,
                                                {row["demo_id"] for row in rows})
        except (OSError, ValueError, TypeError, KeyError):
            reason = "暂时无法核对旧草案引用的观察。"
        return {"status": "stale", "reason": reason} if reason else {"status": "legacy", "reason": ""}

    try:
        state = get_observations(project_root, batch_id)
    except (OSError, ValueError, TypeError, KeyError):
        return {"status": "stale", "reason": "暂时无法核对草案的观察来源。"}
    if candidate.get("concept_catalog_revision") != state["catalog_revision"]:
        return {"status": "stale", "reason": "标准概念目录已更改。"}
    includes_pending = bool(candidate.get("candidate_input_revision"))
    input_revision = candidate.get("candidate_input_revision") or candidate.get("accepted_input_revision")
    if includes_pending:
        generation = candidate.get("generation") or {}
        if not isinstance(generation, dict) or not generation.get("transcript_coverage"):
            return {"status": "stale", "reason": "这版试审草案基于抽样观察。可用全批脱敏文本重新生成。"}
        if not state["extraction_complete"]:
            return {"status": "stale", "reason": "试审草案的观察来源尚未完成抽取。"}
        if candidate.get("observation_source_revision") != state["source_revision"]:
            return {"status": "stale", "reason": "全批研读使用的脱敏文本或抽取稿已变化。"}
    elif ((candidate.get("dialogue_flow") or {}).get("question_count")
          and candidate.get("observation_source_revision") != state["source_revision"]):
        return {"status": "stale", "reason": "问答轨迹使用的脱敏文本或抽取稿已变化。"}
    if input_revision:
        observations = sop_input_observations(state, include_pending=includes_pending)
        if input_revision != sop_input_revision(observations):
            return {"status": "stale", "reason": "草案纳入的观察内容或来源已更改。"}
    elif (candidate.get("observation_source_revision") != state["source_revision"]
          or candidate.get("observation_review_revision") != state["revision"]
          or not state["ready_for_sop"]):
        # Drafts created before semantic fingerprints stored only batch revisions.
        return {"status": "stale", "reason": "草案记录的观察来源或复核版本已更改。"}
    return {"status": "current", "reason": ""}


def sop_archive_paths(root: Path) -> dict[str, Path]:
    paths = {}
    for directory in (SOP_REVISIONS, REDACTION_REVISIONS):
        archive_root = root / directory
        if archive_root.is_dir():
            for path in archive_root.iterdir():
                if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,79}", path.name) and (path / SOP_CANDIDATE).is_file():
                    paths[path.name] = path
    return paths


def sop_archive_metadata(paths: dict[str, Path]) -> list[dict[str, Any]]:
    archives = []
    for archive_id, path in paths.items():
        try:
            metadata = _read_json(path / "revision.json")
            candidate = _read_json(path / SOP_CANDIDATE)
        except (OSError, ValueError):
            continue
        archives.append({
            "archive_id": archive_id,
            "version": candidate.get("version"),
            "generated_at": candidate.get("generated_at"),
            "archived_at": metadata.get("archived_at"),
            "reason": metadata.get("reason", ""),
        })
    return sorted(archives, key=lambda entry: entry["archived_at"] or "", reverse=True)
